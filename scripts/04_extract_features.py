"""Cache frozen TerraMind last-layer tokens of every packed patch, for the PFNs and the linear probe.

Usage:
    sbatch jobs/extract.sbatch                                  # TerraMind-base, all splits (~20-30 min on one A100)
    sbatch jobs/extract.sbatch --encoder terramind_v1_large     # another TerraMind v1 size (tiny, small, large)

Writes <data_root>/features/<encoder>/feats_<split>.npy, float16 (N, 14, 14, D), in the row order of
<data_root>/packed/index_<split>.parquet. Pixel embeddings are obtained later by bilinear upsampling of this token
grid to 128 x 128 (eo_pfn.data.features). Also prints the band-mean check of the input normalisation.

Written by a Claude agent (Claude Code), 2026-12-08.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from eo_pfn.config import load_data_config
from eo_pfn.data.s2lc import S2_BANDS, SPLITS, PackedS2LC
from eo_pfn.models.terramind import ENCODER_NAME, GRID, TERRAMIND_V1, TerraMindInput, build_encoder, s2l2a_stats

warnings.filterwarnings("ignore", message="Unknown input modality")


def band_mean_check(packed: Path, n: int = 1000) -> None:
    """Our per-band DN means vs TerraMind's pretraining means (a ~1000 DN gap would mean a wrong offset convention)."""
    s2 = np.load(packed / "s2_train.npy", mmap_mode="r")
    rows = np.random.default_rng(0).choice(len(s2), size=min(n, len(s2)), replace=False)
    ours = np.stack([s2[r].reshape(len(S2_BANDS), -1).mean(1) for r in np.sort(rows)]).mean(0)
    tm_mean, _ = s2l2a_stats()
    print("band   ours    TerraMind  ratio")
    for b, o, t in zip(S2_BANDS, ours, tm_mean):
        print(f"{b:4s} {o:8.0f} {t:9.0f}   {o / t:5.2f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root")
    ap.add_argument("--packed-dir", help="default <data_root>/packed")
    ap.add_argument("--encoder", default=ENCODER_NAME, choices=sorted(TERRAMIND_V1))
    ap.add_argument("--out-dir", help="default <data_root>/features/<encoder>")
    ap.add_argument("--splits", nargs="+", default=list(SPLITS))
    ap.add_argument("--batch-size", type=int, default=256)
    args = ap.parse_args()

    cfg = load_data_config(data_root=args.data_root)
    packed = Path(args.packed_dir) if args.packed_dir else cfg.data_root / "packed"
    out_dir = cfg.check_writable_path(Path(args.out_dir) if args.out_dir else cfg.data_root / "features" / args.encoder)
    dim = TERRAMIND_V1[args.encoder]
    out_dir.mkdir(parents=True, exist_ok=True)
    band_mean_check(packed)

    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    prep = TerraMindInput().to(dev)
    enc = build_encoder(name=args.encoder).to(dev).eval()
    workers = max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", 8)) - 2)
    meta = {"encoder": args.encoder, "layer": "last (after encoder norm)", "grid": GRID, "dim": dim,
            "dtype": "float16", "input": "raw DN standardised with TerraMind S2L2A stats, bilinear 128->224",
            "packed_dir": str(packed), "splits": {}}
    for split in args.splits:
        ds = PackedS2LC(packed, split)
        dl = DataLoader(ds, batch_size=args.batch_size, num_workers=workers, pin_memory=True)
        final = out_dir / f"feats_{split}.npy"
        tmp = final.with_name(final.name + ".tmp")
        out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(len(ds), GRID, GRID, dim))
        t0, i = time.time(), 0
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for x, _ in dl:
                tok = enc(prep(x.to(dev, non_blocking=True)))[-1]
                out[i:i + len(x)] = tok.float().view(len(x), GRID, GRID, dim).half().cpu().numpy()
                i += len(x)
        out.flush()
        del out
        os.replace(tmp, final)
        meta["splits"][split] = {"patches": len(ds), "seconds": round(time.time() - t0)}
        print(f"{split}: {len(ds)} patches in {time.time() - t0:.0f} s -> {final}", flush=True)
    (out_dir / f"meta_{'_'.join(args.splits)}.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
