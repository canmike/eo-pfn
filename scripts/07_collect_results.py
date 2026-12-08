"""Collect the results of all runs into markdown tables (input for docs/RESULTS.md).

Usage:
    python scripts/07_collect_results.py > <file>.md

Reads <data_root>/runs/: seg_frozen, seg_finetune, linear_probe (metrics.json); pfn_decoder, pfn_decoder_shuffle,
pfn_tabular (history.json); report/results_{val,test}.json (scripts/06_eval_pfn.py).

Written by a Claude agent (Claude Code), 2026-12-08.
"""
from __future__ import annotations

import argparse
import json

from eo_pfn.config import load_data_config
from eo_pfn.data.s2lc import CLASSES

SUPERVISED = {"seg_frozen": "1a TerraMind (frozen) + UNet", "seg_finetune": "1b TerraMind (fine-tuned) + UNet",
              "linear_probe": "linear probe on frozen tokens"}
PFNS = {"pfn_decoder": "decoder PFN (exp 3)", "pfn_decoder_shuffle": "decoder PFN, shuffled features (exp 4)",
        "pfn_tabular": "tabular PFN (reference)"}


def f3(x):
    return "–" if x is None else f"{x:.3f}"


def ms(r):
    return f"{r['mIoU_mean']:.3f} ± {r['mIoU_std']:.3f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root")
    ap.add_argument("--report", default="report")
    args = ap.parse_args()
    runs = load_data_config(data_root=args.data_root).data_root / "runs"
    out = []

    # supervised
    out += ["## Supervised references (whole split, pixel mIoU)", "",
            "| model | val mIoU | val acc | test mIoU | test acc | train h |", "|---|---|---|---|---|---|"]
    sup = {}
    for name, label in SUPERVISED.items():
        p = runs / name / "metrics.json"
        if p.exists():
            r = sup[name] = json.loads(p.read_text())
            out.append(f"| {label} | {f3(r['val']['mIoU'])} | {f3(r['val']['accuracy'])} | {f3(r['test']['mIoU'])} | "
                       f"{f3(r['test']['accuracy'])} | {r.get('train_hours', '–')} |")
    if sup:
        out += ["", "Per-class IoU on val:", "", "| class | " + " | ".join(SUPERVISED[n] for n in sup) + " |",
                "|---" * (len(sup) + 1) + "|"]
        for c in CLASSES:
            out.append(f"| {c} | " + " | ".join(f3(sup[n]["val"]["iou"][c]) for n in sup) + " |")

    # PFN training
    out += ["", "## PFN training (in-training validation: P1, k = 4, seed 0, 4 targets per val scene)", "",
            "| model | steps | best val mIoU | at step | final val mIoU |", "|---|---|---|---|---|"]
    curves = {}
    for name, label in PFNS.items():
        p = runs / name / "history.json"
        if p.exists():
            h = curves[name] = json.loads(p.read_text())
            best = max(h, key=lambda x: x["val_mIoU"])
            out.append(f"| {label} | {h[-1]['step']} | {f3(best['val_mIoU'])} | {best['step']} | "
                       f"{f3(h[-1]['val_mIoU'])} |")
    if curves:
        steps = sorted({e["step"] for h in curves.values() for e in h})
        out += ["", "Validation curve:", "", "| step | " + " | ".join(PFNS[n] for n in curves) + " |",
                "|---" * (len(curves) + 1) + "|"]
        for s in steps:
            row = [next((f3(e["val_mIoU"]) for e in curves[n] if e["step"] == s), "–") for n in curves]
            out.append(f"| {s} | " + " | ".join(row) + " |")

    # in-context evaluation
    for split in ("val", "test"):
        p = runs / args.report / f"results_{split}.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        out += ["", f"## In-context evaluation on {split} (pixel mIoU, mean ± std over seeds)", ""]
        cols = list(r["P1"]) + ["P2 global"]
        names = list(dict.fromkeys([n for v in r["P1"].values() for n in v] + list(r["P2"].get("global", {}))))
        out += ["| method | " + " | ".join(f"P1 {c}" if c != "P2 global" else c for c in cols) + " |",
                "|---" * (len(cols) + 1) + "|"]
        for n in names:
            cells = [ms(r["P1"][c][n]) if n in r["P1"][c] else "–" for c in r["P1"]]
            cells.append(ms(r["P2"]["global"][n]) if n in r["P2"].get("global", {}) else "–")
            out.append(f"| {n} | " + " | ".join(cells) + " |")
        for section, title in (("sweep", "context-size sweep, P1 k = 16"), ("controls", "controls, P1 k = 16")):
            if not r.get(section):
                continue
            keys = list(r[section])
            mnames = list(dict.fromkeys(n for v in r[section].values() for n in v))
            out += ["", f"{split}: {title}", "", "| method | " + " | ".join(keys) + " |",
                    "|---" * (len(keys) + 1) + "|"]
            for n in mnames:
                out.append(f"| {n} | " + " | ".join(ms(r[section][k][n]) if n in r[section][k] else "–"
                                                    for k in keys) + " |")
        # per-class IoU, P2
        if r["P2"].get("global"):
            g = r["P2"]["global"]
            out += ["", f"{split}: per-class IoU in P2 (pooled over seeds)", "",
                    "| class | " + " | ".join(g) + " |", "|---" * (len(g) + 1) + "|"]
            for c in range(len(CLASSES)):
                out.append(f"| {CLASSES[c]} | " + " | ".join(f3(g[n]["iou_pooled"].get(str(c))) for n in g) + " |")
    print("\n".join(out))


if __name__ == "__main__":
    main()
