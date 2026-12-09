"""Merge results_<split>.json files of one evaluation split over several jobs (06_eval_pfn.py --sections/--ks/--p2-seeds/
--control-kinds) into one report.

Usage:
    python scripts/11_merge_results.py --out report_exp8 --split val \\
        report_exp8_p1 report_exp8_p2_s0 report_exp8_p2_s1 report_exp8_p2_s2 report_exp8_sweep report_exp8_ctrl ...

Entries (section, key, method) found in one file are copied. An entry found in several files (P2 split by seed) is
merged over its seeds: per_seed is joined, mIoU/accuracy mean and std are recomputed over all seeds, iou_pooled
becomes the mean of the per-seed class IoUs. Output: <data_root>/runs/<out>/results_<split>.{json,md}.

Written by a Claude agent (Claude Code), 2026-12-09.
"""
from __future__ import annotations

import argparse
import importlib.util
import json

import numpy as np

from eo_pfn.config import REPO_ROOT, load_data_config

SECTIONS = ("P1", "P2", "sweep", "controls")


def merge_entries(entries: list[dict]) -> dict:
    if len(entries) == 1:
        return entries[0]
    per_seed = {}
    for e in entries:
        overlap = set(per_seed) & set(e["per_seed"])
        if overlap:
            raise ValueError(f"seeds {sorted(overlap)} appear in two files")
        per_seed.update(e["per_seed"])
    miou = np.array([v["mIoU"] for v in per_seed.values()])
    acc = np.array([v["accuracy"] for v in per_seed.values()])
    names = list(next(iter(per_seed.values()))["iou"])
    iou = np.array([[np.nan if v["iou"][n] is None else v["iou"][n] for n in names] for v in per_seed.values()], float)
    with np.errstate(all="ignore"):
        pooled = np.nanmean(iou, 0)
    return {"mIoU_mean": float(miou.mean()), "mIoU_std": float(miou.std()), "accuracy_mean": float(acc.mean()),
            "iou_pooled": dict(zip(names, pooled.tolist())), "n_tasks": sum(e["n_tasks"] for e in entries),
            "per_seed": per_seed, "merged_from_seed_splits": True}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="report dirs under <data_root>/runs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--data-root")
    args = ap.parse_args()

    runs = load_data_config(data_root=args.data_root).data_root / "runs"
    parts = [json.loads((runs / d / f"results_{args.split}.json").read_text()) for d in args.inputs]
    merged = {k: v for k, v in parts[0].items() if k not in SECTIONS}
    merged["merged_from"] = args.inputs
    merged["seeds"] = sorted({s for p in parts for s in p["seeds"]})
    for p in parts:
        for k in ("P2_support", "supervised"):
            if k in p:
                merged.setdefault(k, {}).update(p[k])
    for sec in SECTIONS:
        collected: dict = {}
        for p in parts:
            for key, methods in p.get(sec, {}).items():
                for name, res in methods.items():
                    collected.setdefault(key, {}).setdefault(name, []).append(res)
        merged[sec] = {key: {n: merge_entries(v) for n, v in ms.items()} for key, ms in collected.items()}

    spec = importlib.util.spec_from_file_location("eval_pfn", REPO_ROOT / "scripts" / "06_eval_pfn.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = runs / args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / f"results_{args.split}.json").write_text(json.dumps(merged, indent=2, default=float))
    (out / f"results_{args.split}.md").write_text(mod.report(merged))
    print(f"wrote {out}/results_{args.split}.{{json,md}} from {len(parts)} files")


if __name__ == "__main__":
    main()
