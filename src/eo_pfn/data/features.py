"""Cached encoder tokens and pixel embeddings obtained by bilinear upsampling of the token grid.

The feature cache holds one (G, G, D) token grid per patch (TerraMind-base: 14 x 14 x 768). The PFN works on pixels:
a pixel's embedding is the token grid bilinearly upsampled to 128 x 128 at that pixel. The full upsampled maps would
be ~25 MB per patch, so `PixelFeatures.gather` computes only the requested pixels, with exactly the weights of
`F.interpolate(grid, size=128, mode="bilinear", align_corners=False)` (checked in tests/test_features.py).

Written by a Claude agent (Claude Code), 2026-12-08.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from eo_pfn.data.s2lc import PATCH_SIZE


def feature_path(features_dir: str | Path, split: str) -> Path:
    return Path(features_dir) / f"feats_{split}.npy"


def load_to_device(path: str | Path, device: torch.device | str, rows: np.ndarray | None = None,
                   chunk: int = 2048) -> torch.Tensor:
    """Load a .npy array (or some of its rows) into a tensor on `device`, chunk by chunk (no full host copy)."""
    arr = np.load(path, mmap_mode="r")
    rows = np.arange(len(arr)) if rows is None else np.asarray(rows)
    out = torch.empty((len(rows),) + arr.shape[1:], dtype=torch.from_numpy(arr[:1].copy()).dtype, device=device)
    for s in range(0, len(rows), chunk):
        r = rows[s:s + chunk]
        contiguous = np.array_equal(r, np.arange(r[0], r[0] + len(r)))
        block = arr[r[0]:r[-1] + 1] if contiguous else arr[r]
        out[s:s + len(r)] = torch.from_numpy(np.ascontiguousarray(block)).to(device)
    return out


def bilinear_taps(in_size: int, out_size: int = PATCH_SIZE, device=None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """For each output index: (i0, i1, w1) of PyTorch's bilinear resize with align_corners=False.

    value(out i) = (1 - w1[i]) * in[i0[i]] + w1[i] * in[i1[i]]
    """
    scale = in_size / out_size
    src = ((torch.arange(out_size, device=device, dtype=torch.float64) + 0.5) * scale - 0.5).clamp(min=0)
    i0 = src.floor().long().clamp(max=in_size - 1)
    i1 = torch.where(i0 < in_size - 1, i0 + 1, i0)
    w1 = (src - i0).float()
    return i0, i1, w1


class PixelFeatures:
    """Pixel embeddings of patches from their token grids `feats` (N, G, G, D), on the grids' device."""

    def __init__(self, feats: torch.Tensor, out_size: int = PATCH_SIZE):
        self.feats = feats
        self.grid = feats.shape[1]
        self.dim = feats.shape[-1]
        self.i0, self.i1, self.w1 = bilinear_taps(self.grid, out_size, feats.device)

    def gather(self, patch: torch.Tensor, row: torch.Tensor, col: torch.Tensor) -> torch.Tensor:
        """(n,) patch indices, pixel rows and columns -> (n, D) float32 embeddings."""
        f = self.feats
        r0, r1, wr = self.i0[row], self.i1[row], self.w1[row].unsqueeze(-1)
        c0, c1, wc = self.i0[col], self.i1[col], self.w1[col].unsqueeze(-1)
        top = (1 - wc) * f[patch, r0, c0].float() + wc * f[patch, r0, c1].float()
        bottom = (1 - wc) * f[patch, r1, c0].float() + wc * f[patch, r1, c1].float()
        return (1 - wr) * top + wr * bottom

    def patch_pixels(self, patch: int, size: int = PATCH_SIZE) -> torch.Tensor:
        """All pixels of one patch, row-major: (size * size, D) float32."""
        rr, cc = torch.meshgrid(torch.arange(size, device=self.feats.device),
                                torch.arange(size, device=self.feats.device), indexing="ij")
        p = torch.full((size * size,), patch, device=self.feats.device, dtype=torch.long)
        return self.gather(p, rr.reshape(-1), cc.reshape(-1))
