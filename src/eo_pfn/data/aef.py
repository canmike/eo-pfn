"""AlphaEarth Foundations (AEF) annual embeddings on the grid of the PhiSat-2 dataset's Sentinel-2 scene crops.

AEF tiles (Google Satellite Embedding V1, annual) are public COGs: 64 bands, int8, 10 m, UTM, nodata -128, stored
south-up. `fetch_scene` copies the part covering one S2 scene crop onto exactly that crop's grid (CRS, transform,
shape), still quantised as int8. `dequantize` turns the int8 values into the published float embedding.

Written by a Claude agent (Claude Code), 2026-12-07. See docs/SETUP.md.
"""
from __future__ import annotations

import ast
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import Window
from rasterio.windows import transform as window_transform

AEF_BANDS = 64
AEF_NODATA = -128
S3_PREFIX = "s3://us-west-2.opendata.source.coop/"
HTTPS_PREFIX = "https://data.source.coop/"

# GDAL settings for reading remote COGs: no directory listings, retries on transient errors, and parallel block
# requests over HTTP/2. The tiles are band-interleaved (one 1024 x 1024 block per band), so a scene window is ~1,000
# range requests; fetched in parallel this is ~16x faster than one after the other (30 s instead of 490 s per tile).
GDAL_HTTP_ENV = {
    "GDAL_NUM_THREADS": "16",
    "GDAL_HTTP_VERSION": "2",
    "GDAL_HTTP_MULTIPLEX": "YES",
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tiff",
    "GDAL_HTTP_MULTIRANGE": "YES",
    "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
    "GDAL_HTTP_MAX_RETRY": "5",
    "GDAL_HTTP_RETRY_DELAY": "2",
    "GDAL_HTTP_TIMEOUT": "120",
    "VSI_CACHE": "TRUE",
}


def dequantize(q: np.ndarray) -> np.ndarray:
    """int8 AEF values -> float32 embedding: sign(v) * (|v| / 127.5)^2; nodata (-128) -> NaN."""
    q = np.asarray(q)
    x = q.astype(np.float32) / 127.5
    out = np.sign(x) * x * x
    out[q == AEF_NODATA] = np.nan
    return out


def https_url(path: str) -> str:
    """Index paths are s3:// URIs of the Source Cooperative bucket; read them over plain HTTPS."""
    return HTTPS_PREFIX + path[len(S3_PREFIX):] if path.startswith(S3_PREFIX) else path


def load_tile_index(index_csv: str | Path) -> pd.DataFrame:
    """The AEF tile index (one row per tile and year), without the WKT footprints."""
    cols = ["path", "year", "crs", "wgs84_west", "wgs84_south", "wgs84_east", "wgs84_north"]
    return pd.read_csv(index_csv, usecols=cols)


def tiles_for(index: pd.DataFrame, bounds_wgs84: tuple[float, float, float, float], year: int) -> list[str]:
    """HTTPS URLs of the tiles of `year` whose WGS84 box intersects `bounds_wgs84` (west, south, east, north).

    Candidates only: a tile that turns out not to cover any pixel is dropped by `fetch_scene`.
    """
    w, s, e, n = bounds_wgs84
    t = index[index.year == year]
    hit = t[(t.wgs84_west < e) & (t.wgs84_east > w) & (t.wgs84_south < n) & (t.wgs84_north > s)]
    return [https_url(p) for p in hit.path]


def scene_years(acquisitions_csv: str | Path) -> dict[str, int]:
    """product_id -> year of its Sentinel-2 products (from `list_of_s2`; all products of a scene share a day)."""
    acq = pd.read_csv(acquisitions_csv, dtype=str)
    years = {}
    for pid, names in zip(acq.product_id, acq.list_of_s2):
        if not isinstance(names, str):
            continue
        ys = {int(n.split("_MSIL2A_")[1][:4]) for n in ast.literal_eval(names)}
        if len(ys) != 1:
            raise ValueError(f"{pid}: Sentinel-2 products from several years {sorted(ys)}")
        years[pid] = ys.pop()
    return years


def src_window(src: rasterio.io.DatasetReader, dst_crs, dst_bounds) -> Window | None:
    """Window of `src` covering `dst_bounds` (in `dst_crs`) plus a 1-pixel margin; None if they don't overlap.

    Computed from the inverse transform, because rasterio's `from_bounds` rejects the south-up AEF tiles.
    """
    l, b, r, t = transform_bounds(dst_crs, src.crs, *dst_bounds, densify_pts=21)
    inv = ~src.transform
    cols, rows = zip(*(inv * (x, y) for x in (l, r) for y in (b, t)))
    c0, c1 = max(0, math.floor(min(cols)) - 1), min(src.width, math.ceil(max(cols)) + 1)
    r0, r1 = max(0, math.floor(min(rows)) - 1), min(src.height, math.ceil(max(rows)) + 1)
    return Window(c0, r0, c1 - c0, r1 - r0) if c1 > c0 and r1 > r0 else None


@dataclass
class SceneResult:
    product_id: str
    year: int
    s2_path: str
    aef_path: str
    aef_tiles: str            # '|'-joined URLs of the tiles that contributed pixels
    s2_valid_fraction: float  # share of the crop where S2 has data
    aef_valid_fraction: float # share of the S2-valid pixels that received an embedding
    bytes: int


def fetch_scene(s2_path: str | Path, year: int, index: pd.DataFrame, out_path: str | Path,
                product_id: str = "") -> SceneResult:
    """Write the AEF embeddings of `year` on the grid of the S2 scene crop `s2_path` to `out_path`.

    The S2 file is only opened for reading. Pixels where S2 has no data (all bands 0) are set to nodata. The file is
    written to `<out_path>.tmp` and renamed at the end, so an existing `out_path` is always complete.
    """
    out_path = Path(out_path)
    with rasterio.open(s2_path) as s2:
        profile = s2.profile
        dst_crs, dst_transform, shape, dst_bounds = s2.crs, s2.transform, (s2.height, s2.width), s2.bounds
        s2_valid = (s2.read() > 0).any(axis=0)
        bounds = transform_bounds(s2.crs, "EPSG:4326", *s2.bounds, densify_pts=21)

    dst = np.full((AEF_BANDS, *shape), AEF_NODATA, dtype=np.int8)
    used = []
    with rasterio.Env(**GDAL_HTTP_ENV):
        for url in tiles_for(index, bounds, year):
            with rasterio.open("/vsicurl/" + url) as src:
                if src.count != AEF_BANDS or src.dtypes[0] != "int8":
                    raise ValueError(f"unexpected AEF tile layout: {url} ({src.count} bands, {src.dtypes[0]})")
                win = src_window(src, dst_crs, dst_bounds)
                if win is None:
                    continue
                block = src.read(window=win)  # one read: all blocks of all bands are fetched in parallel
                src_crs, src_transform = src.crs, window_transform(win, src.transform)
            part = np.full_like(dst, AEF_NODATA)
            # Nearest neighbour: an exact copy where the grids align (both on the 10 m UTM grid), and no blending
            # of quantised values where the UTM zones differ.
            reproject(block, part, src_transform=src_transform, src_crs=src_crs, src_nodata=AEF_NODATA,
                      dst_transform=dst_transform, dst_crs=dst_crs, dst_nodata=AEF_NODATA,
                      resampling=Resampling.nearest, init_dest_nodata=True)
            del block
            fill = (dst[0] == AEF_NODATA) & (part[0] != AEF_NODATA)
            if fill.any():
                dst[:, fill] = part[:, fill]
                used.append(url)
    dst[:, ~s2_valid] = AEF_NODATA
    aef_valid = dst[0] != AEF_NODATA

    profile.update(driver="GTiff", count=AEF_BANDS, dtype="int8", nodata=AEF_NODATA, compress="zstd", zstd_level=9,
                   predictor=2, tiled=True, blockxsize=512, blockysize=512, interleave="pixel", bigtiff="IF_SAFER")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with rasterio.open(tmp, "w", **profile) as f:
        f.write(dst)
        f.descriptions = tuple(f"A{i:02d}" for i in range(AEF_BANDS))
        f.update_tags(AEF_YEAR=str(year), AEF_SOURCE="GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL",
                      AEF_TILES="|".join(used), S2_SOURCE=str(s2_path),
                      DEQUANTIZE="x = sign(v) * (|v| / 127.5)^2; -128 = nodata")
    os.replace(tmp, out_path)

    n_valid = int(s2_valid.sum())
    return SceneResult(product_id=product_id, year=year, s2_path=str(s2_path), aef_path=str(out_path),
                       aef_tiles="|".join(used), s2_valid_fraction=n_valid / s2_valid.size,
                       aef_valid_fraction=int(aef_valid.sum()) / n_valid if n_valid else 0.0,
                       bytes=out_path.stat().st_size)
