"""Matched AlphaEarth / TerraMind subset: the packed patches whose scene has AlphaEarth (AEF) embeddings.

Usage:
    sbatch jobs/extract_aef.sbatch                 # all splits, grid 64 (~20-40 min on one CPU node)
    python scripts/13_extract_aef.py --splits val --limit-scenes 2      # quick check

AEF exists for the 2024-2025 scenes only (docs/SETUP.md), so the AEF study runs on a subset of every split. To keep the
tasks identical for every encoder, this script writes a packed subset with its own row numbering, and a feature
cache aligned with it for AEF and for each `--copy-encoders` cache (TerraMind-base by default):

    <data_root>/packed_aef/index_<split>.parquet   subset of packed/index_<split>.parquet; `row` renumbered from 0,
                                                   `row_full` = row in packed/
    <data_root>/packed_aef/dw_<split>.npy          labels; pixels where AEF has no data are set to 255 (ignored)
    <data_root>/features_aef/alphaearth/feats_<split>.npy          float16 (N, G, G, 64), dequantised AEF averaged
                                                                   over (128 / G)^2 pixels, nodata ignored (0 if none)
    <data_root>/features_aef/<encoder>/feats_<split>.npy           the encoder's cached grids of the subset rows

Pixel methods upsample the G x G grid bilinearly to 128 x 128 as for TerraMind (eo_pfn.data.features). G = 64 (20 m)
keeps most of AEF's 10 m detail while the train split still fits on the GPU next to the evaluation (27k patches:
14 GB); G = 128 would be the native grid (57 GB). Each patch is cut from the scene's AEF file with the window of the
patch GeoTIFF (the AEF file has the grid of the S2 scene crop).

Written by a Claude agent (Claude Code), 2026-12-11.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

from eo_pfn.config import load_data_config
from eo_pfn.data.aef import dequantize
from eo_pfn.data.features import feature_path
from eo_pfn.data.s2lc import IGNORE_INDEX, PATCH_SIZE, SPLITS, load_packed_index, packed_paths, patch_paths

AEF_DIM = 64


def aef_scenes(aef_dir: Path) -> dict[str, Path]:
    """product_id -> AEF GeoTIFF of every scene downloaded without error."""
    with open(aef_dir / "manifest.csv") as f:
        return {r["product_id"]: Path(r["aef_path"]) for r in csv.DictReader(f) if r["status"] == "ok"}


def pool_grid(x: np.ndarray, grid: int) -> np.ndarray:
    """(64, 128, 128) float32 with NaN -> (grid, grid, 64) float16, NaN-aware mean over blocks, 0 where all NaN."""
    s = PATCH_SIZE // grid
    blocks = x.reshape(AEF_DIM, grid, s, grid, s)
    valid = ~np.isnan(blocks)
    n = valid.sum((2, 4))
    total = np.where(valid, blocks, 0).sum((2, 4))
    out = np.where(n > 0, total / np.maximum(n, 1), 0.0)
    return out.transpose(1, 2, 0).astype(np.float16)


def scene_job(args) -> tuple[str, int, int]:
    """Fill the AEF grids and the AEF-nodata label mask of one scene's subset rows (written into the memmaps)."""
    pid, aef_path, items, s2_lc_root, feats_file, dw_file, grid = args
    feats = np.load(feats_file, mmap_mode="r+")
    dw = np.load(dw_file, mmap_mode="r+")
    n_masked = 0
    with rasterio.open(aef_path) as src:
        for row, patch in items:
            with rasterio.open(patch_paths(s2_lc_root, pid, patch)[0]) as p:
                w = src.window(*p.bounds)
            col, r0 = int(round(w.col_off)), int(round(w.row_off))
            if abs(w.col_off - col) > 1e-6 or abs(w.row_off - r0) > 1e-6 or round(w.width) != PATCH_SIZE:
                raise ValueError(f"{patch}: window {w} is not on the AEF grid")
            q = src.read(window=Window(col, r0, PATCH_SIZE, PATCH_SIZE), boundless=True, fill_value=-128)
            x = dequantize(q)
            nodata = np.isnan(x).any(0)
            if nodata.any():
                lab = np.array(dw[row])
                n_masked += int((nodata & (lab != IGNORE_INDEX)).sum())
                lab[nodata] = IGNORE_INDEX
                dw[row] = lab
            feats[row] = pool_grid(x, grid)
    feats.flush()
    dw.flush()
    return pid, len(items), n_masked


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", nargs="+", default=list(SPLITS))
    ap.add_argument("--grid", type=int, default=64, help="AEF grid per patch (divides 128)")
    ap.add_argument("--copy-encoders", nargs="*", default=["terramind_v1_base"])
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit-scenes", type=int, help="only the first n AEF scenes per split (checks)")
    ap.add_argument("--data-root")
    args = ap.parse_args()
    if PATCH_SIZE % args.grid:
        raise ValueError(f"grid {args.grid} does not divide {PATCH_SIZE}")

    cfg = load_data_config(data_root=args.data_root)
    packed, out_packed = cfg.data_root / "packed", cfg.check_writable_path(cfg.data_root / "packed_aef")
    out_feats = cfg.check_writable_path(cfg.data_root / "features_aef")
    aef = aef_scenes(cfg.data_root / "aef")
    out_packed.mkdir(parents=True, exist_ok=True)
    meta = {"source": str(packed), "aef_scenes": len(aef), "grid": args.grid, "splits": {}}
    for split in args.splits:
        t0 = time.time()
        idx = load_packed_index(packed, split)
        sub = idx[idx["product_id"].astype(str).isin(aef)].copy()
        if args.limit_scenes:
            sub = sub[sub["product_id"].isin(sub["product_id"].unique()[:args.limit_scenes])]
        rows_full = sub["row"].to_numpy()
        sub = sub.rename(columns={"row": "row_full"}).reset_index(drop=True)
        sub.insert(0, "row", np.arange(len(sub)))
        sub.to_parquet(packed_paths(out_packed, split)["index"])

        dw_file = packed_paths(out_packed, split)["dw"]
        np.save(dw_file, np.load(packed_paths(packed, split)["dw"], mmap_mode="r")[rows_full])
        (out_feats / "alphaearth").mkdir(parents=True, exist_ok=True)
        feats_file = feature_path(out_feats / "alphaearth", split)
        np.lib.format.open_memmap(feats_file, mode="w+", dtype=np.float16,
                                  shape=(len(sub), args.grid, args.grid, AEF_DIM)).flush()
        jobs = [(pid, str(aef[pid]), list(zip(g["row"], g["patch"])), str(cfg.s2_lc_root), str(feats_file),
                 str(dw_file), args.grid) for pid, g in sub.groupby("product_id", sort=False)]
        masked = 0
        with Pool(args.workers) as pool:
            for pid, n, m in pool.imap_unordered(scene_job, jobs):
                masked += m
        for enc in args.copy_encoders:
            src = np.load(feature_path(cfg.data_root / "features" / enc, split), mmap_mode="r")
            (out_feats / enc).mkdir(parents=True, exist_ok=True)
            dst = np.lib.format.open_memmap(feature_path(out_feats / enc, split), mode="w+", dtype=src.dtype,
                                            shape=(len(sub),) + src.shape[1:])
            for s in range(0, len(sub), 2048):
                dst[s:s + 2048] = src[rows_full[s:s + 2048]]
            dst.flush()
        meta["splits"][split] = {"patches": len(sub), "of": len(idx), "scenes": len(jobs),
                                 "labelled_pixels_masked_for_aef_nodata": masked, "seconds": round(time.time() - t0)}
        print(f"{split}: {len(sub)} of {len(idx)} patches, {len(jobs)} scenes, {masked} labelled pixels without AEF "
              f"set to {IGNORE_INDEX} | {time.time() - t0:.0f} s", flush=True)
    for d in [out_packed, out_feats / "alphaearth"] + [out_feats / e for e in args.copy_encoders]:
        (d / "meta_aef_subset.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
