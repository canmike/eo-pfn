"""Pack the S2 land-cover patches (GeoTIFFs) of each Terraverse split into .npy memmaps, sorted by scene.

Usage:
    python scripts/02_pack_s2lc.py --limit 200     # quick test into <data_root>/packed_test
    sbatch jobs/pack.sbatch                        # all splits (~30 min, CPU)

Reads `DataConfig.s2_lc_root` (our copy of the dataset); writes `<data_root>/packed/` (see eo_pfn.data.s2lc).
Each split is written to `*.npy.tmp` files first and renamed when complete, so a finished split is never half-written.

Written by a Claude agent (Claude Code), 2026-12-08.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from eo_pfn.config import load_data_config
from eo_pfn.data.s2lc import PATCH_SIZE, S2_BANDS, SPLITS, load_index, packed_paths, read_patch

CHUNK = 256


def _fill(args) -> int:
    root, s2_tmp, dw_tmp, start, product_ids, patches = args
    s2 = np.load(s2_tmp, mmap_mode="r+")
    dw = np.load(dw_tmp, mmap_mode="r+")
    for i, (pid, patch) in enumerate(zip(product_ids, patches)):
        s2[start + i], dw[start + i] = read_patch(root, pid, patch)
    s2.flush()
    dw.flush()
    return len(patches)


def pack_split(root: Path, out_dir: Path, split: str, idx, workers: int) -> dict:
    sub = idx[idx["split"] == split].reset_index(drop=True)
    sub.insert(0, "row", np.arange(len(sub)))
    paths = packed_paths(out_dir, split)
    tmp = {k: v.with_name(v.name + ".tmp") for k, v in paths.items()}
    n = len(sub)
    np.lib.format.open_memmap(tmp["s2"], mode="w+", dtype=np.uint16, shape=(n, len(S2_BANDS), PATCH_SIZE, PATCH_SIZE))
    np.lib.format.open_memmap(tmp["dw"], mode="w+", dtype=np.uint8, shape=(n, PATCH_SIZE, PATCH_SIZE))
    jobs = [(str(root), str(tmp["s2"]), str(tmp["dw"]), s, sub["product_id"].iloc[s:s + CHUNK].tolist(),
             sub["patch"].iloc[s:s + CHUNK].tolist()) for s in range(0, n, CHUNK)]
    t0, done = time.time(), 0
    with ProcessPoolExecutor(workers) as ex:
        for k in ex.map(_fill, jobs):
            done += k
            if done % (CHUNK * 40) < CHUNK or done == n:
                print(f"  {split}: {done}/{n} patches, {done / (time.time() - t0):.0f} patches/s", flush=True)
    sub.to_parquet(tmp["index"], index=False)
    for k in ("s2", "dw", "index"):
        os.replace(tmp[k], paths[k])
    return {"patches": n, "scenes": int(sub["product_id"].nunique()), "seconds": round(time.time() - t0)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", help="override data_root of configs/data.yaml")
    ap.add_argument("--source", choices=["copy", "original"], default="copy",
                    help="copy = DataConfig.s2_lc_root (default), original = dataset_root")
    ap.add_argument("--splits", nargs="+", default=list(SPLITS))
    ap.add_argument("--limit", type=int, help="pack only the first N patches of each split (test) into packed_test/")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    args = ap.parse_args()

    cfg = load_data_config(data_root=args.data_root)
    root = cfg.s2_lc_root if args.source == "copy" else cfg.dataset_root
    out_dir = cfg.check_writable_path(cfg.data_root / ("packed_test" if args.limit else "packed"))
    out_dir.mkdir(parents=True, exist_ok=True)

    idx = load_index(root)
    if args.limit:
        idx = idx.groupby("split", group_keys=False).head(args.limit)
    print(f"source {root}\noutput {out_dir}\n{idx['split'].value_counts().to_dict()} patches", flush=True)
    meta = {"source": str(root), "split_file": "terraverse_split.csv", "splits": {}}
    for split in args.splits:
        meta["splits"][split] = pack_split(root, out_dir, split, idx, args.workers)
        print(f"{split}: {meta['splits'][split]}", flush=True)
    (out_dir / f"meta_{'_'.join(args.splits)}.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
