"""Throughput and sanity check of the frozen TabPFN on real P1 tasks (experiment 8), before the full evaluation.

Usage:
    sbatch jobs/bench_tabpfn.sbatch [--configs default cache est1] [--tasks 4]

For each TabPFNClassifier configuration: fit + predict on `--tasks` P1 tasks (val, k = 4, seed 0, `--targets` targets
each, 4,096 support pixels; every `--query-stride`-th pixel predicted) and print predicted pixels per second, seconds
per task, peak GPU memory and the mIoU next to kNN on the same tasks.

Written by a Claude agent (Claude Code), 2026-12-09.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from eo_pfn.config import load_data_config
from eo_pfn.eval.incontext import KNNMethod, TabPFNMethod, load_split, p1_tasks, run
from eo_pfn.models.terramind import ENCODER_NAME

CONFIGS = {
    "default": {},                                         # package defaults
    "cache": {"fit_mode": "fit_with_cache"},
    "est1": {"n_estimators": 1},
    "est1_cache": {"n_estimators": 1, "fit_mode": "fit_with_cache"},
    "est4_cache": {"n_estimators": 4, "fit_mode": "fit_with_cache"},
    "default_pp8": {"n_preprocessing_jobs": 8},
    "default_pp8_cache": {"n_preprocessing_jobs": 8, "fit_mode": "fit_with_cache"},
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS))
    ap.add_argument("--tasks", type=int, default=4)
    ap.add_argument("--model-path", help="default <data_root>/models/tabpfn/tabpfn-v3.5-20260909.safetensors")
    ap.add_argument("--query-rows", type=int, default=131072)
    ap.add_argument("--targets", type=int, default=4, help="target patches per task")
    ap.add_argument("--query-stride", type=int, default=4)
    args = ap.parse_args()

    cfg = load_data_config()
    model_path = Path(args.model_path or cfg.data_root / "models" / "tabpfn" / "tabpfn-v3.5-20260909.safetensors")
    dev = torch.device("cuda")
    val = load_split(cfg.data_root / "features" / ENCODER_NAME, cfg.data_root / "packed", "val", dev)
    tasks = p1_tasks(val, 4, [0], args.targets)[: args.tasks]
    n_px = sum(len(t.targets) for t in tasks) * (128 // args.query_stride) ** 2      # predicted pixels
    t0 = time.time()
    knn = run(KNNMethod(query_stride=args.query_stride), tasks, val, val)
    print(f"knn: mIoU {knn['mIoU_mean']:.4f} | {time.time() - t0:.1f} s | {len(tasks)} tasks, {n_px} query pixels",
          flush=True)
    for name in args.configs:
        torch.cuda.reset_peak_memory_stats()
        m = TabPFNMethod(f"tabpfn_{name}", query_rows=args.query_rows, query_stride=args.query_stride,
                         tabpfn_kw={"model_path": str(model_path), **CONFIGS[name]})
        run(m, tasks[:1], val, val)                                  # warm-up (weights, kernels)
        torch.cuda.synchronize()
        t0 = time.time()
        r = run(m, tasks, val, val)
        torch.cuda.synchronize()
        dt = time.time() - t0
        if name == args.configs[0]:
            from tabpfn import TabPFNClassifier
            clf = TabPFNClassifier(model_path=str(model_path), **CONFIGS[name])
            print(f"(n_estimators resolves from {clf.n_estimators!r})", flush=True)
        print(f"{m.name} {CONFIGS[name]}: mIoU {r['mIoU_mean']:.4f} | {dt:.1f} s | {n_px / dt:,.0f} px/s | "
              f"{dt / len(tasks):.1f} s/task | peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)


if __name__ == "__main__":
    main()
