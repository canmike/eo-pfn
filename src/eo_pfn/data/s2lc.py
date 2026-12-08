"""Sentinel-2 land-cover patches of the PhiSat-2 / S2 dataset: index, splits, GeoTIFF reading and packed memmaps.

A patch is 12 S2 L2A bands x 128 x 128 (uint16 DN, L2A offset included) with a Dynamic World label (uint8, classes
0-8, 255 = cloud / no data). `pack_split` reads the GeoTIFFs once into `.npy` memmaps, sorted by scene so the
patches of a scene are contiguous rows; training and feature extraction then read only the memmaps.

Packed layout in `<data_root>/packed/` (see docs/EXPERIMENTS.md):
    s2_<split>.npy      uint16 (N, 12, 128, 128)
    dw_<split>.npy      uint8  (N, 128, 128)
    index_<split>.parquet   one row per patch, in memmap order: row, patch, product_id, dw_valid_fraction, ...
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch
from torch.utils.data import Dataset

CLASSES = ("water", "trees", "grass", "flooded_vegetation", "crops", "shrub_and_scrub", "built", "bare", "snow_and_ice")
NUM_CLASSES = len(CLASSES)
IGNORE_INDEX = 255
S2_BANDS = ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12")
PATCH_SIZE = 128
SPLITS = ("train", "val", "test")
INDEX_COLUMNS = ["patch", "product_id", "dw_valid_fraction", "majority_class", "lat", "lon", "s2_date"]


def patch_paths(root: str | Path, product_id: str, patch: str) -> tuple[Path, Path]:
    """(S2 image, Dynamic World 10 m label) GeoTIFF paths of one patch."""
    scene = Path(root) / "s2_phisat2_pairs" / product_id
    return (scene / "patches_coregistered_to_s2" / f"{patch}_sentinel2_10m.tif",
            scene / "labels_coregistered_to_s2" / f"{patch}_dynamicworld_10m.tif")


def load_index(root: str | Path, split_file: str = "terraverse_split.csv") -> pd.DataFrame:
    """Patch index joined with its split, without unusable patches, sorted by (split, product_id, patch).

    Dropped: patches without a Dynamic World file (scene 000004269) and patches with no valid label pixel.
    """
    root = Path(root)
    idx = pd.read_parquet(root / "overview" / "patches.parquet", columns=INDEX_COLUMNS)
    split = pd.read_csv(root / "splits" / split_file, dtype={"product_id": str}, usecols=["patch", "split"])
    idx = idx.merge(split, on="patch", how="inner", validate="one_to_one")
    idx["product_id"] = idx["product_id"].astype(str)
    idx = idx[idx["dw_valid_fraction"].fillna(0) > 0]
    return idx.sort_values(["split", "product_id", "patch"]).reset_index(drop=True)


def read_patch(root: str | Path, product_id: str, patch: str) -> tuple[np.ndarray, np.ndarray]:
    """(S2 uint16 (12, 128, 128), Dynamic World class uint8 (128, 128)) of one patch, as stored."""
    s2_path, dw_path = patch_paths(root, product_id, patch)
    with rasterio.open(s2_path) as f:
        s2 = f.read()
    with rasterio.open(dw_path) as f:
        dw = f.read(1)
    if s2.shape != (len(S2_BANDS), PATCH_SIZE, PATCH_SIZE) or dw.shape != (PATCH_SIZE, PATCH_SIZE):
        raise ValueError(f"{patch}: unexpected shapes {s2.shape} / {dw.shape}")
    return s2, dw


def packed_paths(packed_dir: str | Path, split: str) -> dict[str, Path]:
    d = Path(packed_dir)
    return {"s2": d / f"s2_{split}.npy", "dw": d / f"dw_{split}.npy", "index": d / f"index_{split}.parquet"}


def load_packed_index(packed_dir: str | Path, split: str) -> pd.DataFrame:
    return pd.read_parquet(packed_paths(packed_dir, split)["index"])


def scene_ranges(index: pd.DataFrame) -> list[tuple[str, int, int]]:
    """(product_id, first row, end row) of each scene in a packed split; rows of a scene are contiguous."""
    out = []
    for pid, g in index.groupby("product_id", sort=False):
        rows = g["row"].to_numpy()
        if not np.array_equal(rows, np.arange(rows[0], rows[0] + len(rows))):
            raise ValueError(f"rows of scene {pid} are not contiguous")
        out.append((pid, int(rows[0]), int(rows[-1]) + 1))
    return out


class PackedS2LC(Dataset):
    """Patches of one packed split: (S2 DN as float32 (12, 128, 128), label int64 (128, 128)).

    Normalisation and resizing happen on the GPU (`eo_pfn.models.terramind.TerraMindInput`).
    `augment`: random flips and 90-degree rotations, the same for image and label.
    """

    def __init__(self, packed_dir: str | Path, split: str, augment: bool = False, rows: np.ndarray | None = None):
        p = packed_paths(packed_dir, split)
        self.s2_path, self.dw_path = p["s2"], p["dw"]
        self.augment = augment
        self.rows = np.arange(len(np.load(self.dw_path, mmap_mode="r"))) if rows is None else np.asarray(rows)
        self._s2 = self._dw = None  # opened lazily in each DataLoader worker

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self._s2 is None:
            self._s2 = np.load(self.s2_path, mmap_mode="r")
            self._dw = np.load(self.dw_path, mmap_mode="r")
        r = self.rows[i]
        x = torch.from_numpy(self._s2[r].astype(np.float32))
        y = torch.from_numpy(self._dw[r].astype(np.int64))
        if self.augment:
            k = int(torch.randint(4, ()))
            if k:
                x, y = torch.rot90(x, k, (-2, -1)), torch.rot90(y, k, (-2, -1))
            if torch.rand(()) < 0.5:
                x, y = x.flip(-1), y.flip(-1)
            x, y = x.contiguous(), y.contiguous()
        return x, y
