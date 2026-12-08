"""Evaluate the PFNs and baselines in context (P1, P2), with the controls; write the report table.

Usage:
    sbatch jobs/eval_pfn.sbatch                       # defaults below
    python scripts/06_eval_pfn.py --decoder-runs pfn_decoder pfn_decoder_shuffle --tabular-run pfn_tabular \
        --linear-probe linear_probe --seg-runs seg_frozen seg_finetune --split val

Protocols (identical support for every method; docs/EXPERIMENTS.md):
- P1 few-shot in-scene: k in {1, 4, 16} support patches of a scene, up to 16 other patches as targets, 5 seeds;
  pixel methods use 4,096 uniformly sampled support pixels.
- P2 global context: 16 train patches covering every class (per seed), all patches of the split as targets, 3 seeds;
  pixel methods use 4,096 class-balanced support pixels.
- Context-size sweep (pixel methods): P1 k = 16 with 256 / 1,024 / 4,096 pixels.
- Controls on P1 k = 16: label maps permuted among the support patches (label shuffle); feature permutation (5) and random
  rotation (2) of the feature dims for the PFNs.
Output: <data_root>/runs/<out>/results_<split>.json and results_<split>.md.

Written by a Claude agent (Claude Code), 2026-12-08.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import torch

from eo_pfn.config import REPO_ROOT, load_data_config
from eo_pfn.data.s2lc import CLASSES
from eo_pfn.eval.incontext import (DecoderPFNMethod, FeatureTransform, KNNMethod, LinearProbeMethod, LogRegMethod,
                                   MajorityMethod, TabularPFNMethod, load_split, p1_tasks, p2_support, p2_tasks, run)
from eo_pfn.models.terramind import ENCODER_NAME


def _load_checkpoint():
    spec = importlib.util.spec_from_file_location("train_pfn", REPO_ROOT / "scripts" / "05_train_pfn.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.load_checkpoint


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--decoder-runs", nargs="*", default=["pfn_decoder", "pfn_decoder_shuffle"])
    ap.add_argument("--tabular-run", default="pfn_tabular")
    ap.add_argument("--linear-probe", default="linear_probe")
    ap.add_argument("--seg-runs", nargs="*", default=["seg_frozen", "seg_finetune"])
    ap.add_argument("--checkpoint", default="best.pt")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--out", default="report")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--max-targets", type=int, default=16)
    ap.add_argument("--n-context", type=int, default=4096)
    ap.add_argument("--quick", action="store_true", help="1 seed, 4 targets, no sweep/controls (smoke test)")
    ap.add_argument("--data-root")
    ap.add_argument("--packed-dir")
    ap.add_argument("--features-dir")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    cfg = load_data_config(data_root=args.data_root)
    runs = cfg.data_root / "runs"
    packed = Path(args.packed_dir) if args.packed_dir else cfg.data_root / "packed"
    features = Path(args.features_dir) if args.features_dir else cfg.data_root / "features" / ENCODER_NAME
    out_dir = cfg.check_writable_path(runs / args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    seeds = list(range(1 if args.quick else args.seeds))
    max_t = 4 if args.quick else args.max_targets
    nc = args.n_context

    t0 = time.time()
    train = load_split(features, packed, "train", dev)
    target = load_split(features, packed, args.split, dev)
    print(f"loaded in {time.time() - t0:.0f} s", flush=True)

    load_checkpoint = _load_checkpoint()
    decoders = {}
    for name in args.decoder_runs:
        p = runs / name / args.checkpoint
        if p.exists():
            decoders[name] = load_checkpoint(p, dev)[0]
        else:
            print(f"skip {name}: no {p}")
    tabular = None
    if args.tabular_run and (runs / args.tabular_run / args.checkpoint).exists():
        tabular = load_checkpoint(runs / args.tabular_run / args.checkpoint, dev)[0]
    probe = None
    if args.linear_probe and (runs / args.linear_probe / "probe.pt").exists():
        probe = torch.load(runs / args.linear_probe / "probe.pt", map_location=dev)

    def methods(balanced: bool, n_context: int = nc, transform=None, pfn_only: bool = False):
        kw = dict(n_context=n_context, balanced=balanced, transform=transform)
        m = [DecoderPFNMethod(mdl, name, transform=transform) for name, mdl in decoders.items()]
        if tabular is not None:
            m.append(TabularPFNMethod(tabular, args.tabular_run, **kw))
        if not pfn_only:
            m += [KNNMethod(**kw), LogRegMethod(**kw), MajorityMethod(**kw)]
            if probe is not None:
                m.append(LinearProbeMethod(probe, args.linear_probe))
        return m

    results: dict = {"split": args.split, "seeds": seeds, "max_targets": max_t, "n_context": nc,
                     "checkpoint": args.checkpoint, "P1": {}, "P2": {}, "sweep": {}, "controls": {}}

    def log(section, key, name, res):
        results[section].setdefault(key, {})[name] = res
        print(f"{section} {key} {name}: mIoU {res['mIoU_mean']:.4f} ± {res['mIoU_std']:.4f} "
              f"({res['n_tasks']} tasks) | {time.time() - t0:.0f} s", flush=True)

    # P1 few-shot in-scene
    for k in (1, 4, 16):
        tasks = p1_tasks(target, k, seeds, max_t)
        for m in methods(balanced=False):
            log("P1", f"k={k}", m.name, run(m, tasks, target, target))

    # P2 global context (support from train, class-covering, one per seed)
    p2_seeds = seeds[:3]
    tasks = [t for s in p2_seeds for t in p2_tasks(p2_support(train, 16, s), target, [s], chunk=64)]
    results["P2_support"] = {s: p2_support(train, 16, s).tolist() for s in p2_seeds}
    for m in methods(balanced=True):
        log("P2", "global", m.name, run(m, tasks, train, target))

    if not args.quick:
        ctrl_tasks = p1_tasks(target, 16, seeds[:3], 8)
        # context-size sweep for the pixel methods
        for n in (256, 1024, 4096):
            for m in [x for x in methods(balanced=False, n_context=n) if not isinstance(x, (DecoderPFNMethod,
                                                                                            LinearProbeMethod))]:
                log("sweep", f"N_c={n}", m.name, run(m, ctrl_tasks, target, target))
        # controls
        for m in methods(balanced=False, pfn_only=True):
            log("controls", "identity", m.name, run(m, ctrl_tasks, target, target))
            log("controls", "label_shuffle", m.name, run(m, ctrl_tasks, target, target, label_shuffle=True))
        for m in [KNNMethod(n_context=nc), LogRegMethod(n_context=nc)]:
            log("controls", "label_shuffle", m.name, run(m, ctrl_tasks, target, target, label_shuffle=True))
        dim = train.feats.shape[-1]
        for kind, n_tr in (("permutation", 5), ("rotation", 2)):
            for s in range(n_tr):
                tf = FeatureTransform(kind, dim, seed=s, device=dev)
                for m in methods(balanced=False, transform=tf, pfn_only=True):
                    log("controls", f"{kind}_{s}", m.name, run(m, ctrl_tasks, target, target))

    # supervised references (exp 1), evaluated on the whole split by their own scripts
    for name in [args.linear_probe, *args.seg_runs]:
        p = runs / name / "metrics.json"
        if p.exists():
            r = json.loads(p.read_text())
            results.setdefault("supervised", {})[name] = {"mIoU": r[args.split]["mIoU"],
                                                          "accuracy": r[args.split]["accuracy"]}

    (out_dir / f"results_{args.split}.json").write_text(json.dumps(results, indent=2, default=float))
    (out_dir / f"results_{args.split}.md").write_text(report(results))
    print(f"wrote {out_dir}/results_{args.split}.{{json,md}} in {time.time() - t0:.0f} s")


def report(r: dict) -> str:
    """Markdown tables: mean ± std of mIoU over seeds."""
    f = lambda x: f"{x['mIoU_mean']:.3f} ± {x['mIoU_std']:.3f}"  # noqa: E731
    lines = [f"# In-context evaluation on `{r['split']}` ({r['checkpoint']}, seeds {r['seeds']})", ""]
    cols = list(r["P1"]) + ["P2 global"]
    names = list(dict.fromkeys([n for v in r["P1"].values() for n in v] + [n for v in r["P2"].values() for n in v]))
    lines += ["## P1 (few-shot in-scene) and P2 (global context): pixel mIoU", "",
              "| method | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for n in names:
        cells = [f(r["P1"][c][n]) if n in r["P1"].get(c, {}) else "–" for c in r["P1"]]
        cells.append(f(r["P2"]["global"][n]) if n in r["P2"].get("global", {}) else "–")
        lines.append(f"| {n} | " + " | ".join(cells) + " |")
    if r.get("supervised"):
        lines += ["", "## Supervised references (whole split)", "", "| model | mIoU | accuracy |", "|---|---|---|"]
        lines += [f"| {n} | {v['mIoU']:.3f} | {v['accuracy']:.3f} |" for n, v in r["supervised"].items()]
    for section, title in (("sweep", "Context-size sweep (P1, k = 16)"), ("controls", "Controls (P1, k = 16)")):
        if not r[section]:
            continue
        keys = list(r[section])
        ms = list(dict.fromkeys(n for v in r[section].values() for n in v))
        lines += ["", f"## {title}", "", "| method | " + " | ".join(keys) + " |", "|---" * (len(keys) + 1) + "|"]
        for n in ms:
            lines.append(f"| {n} | " + " | ".join(f(r[section][k][n]) if n in r[section][k] else "–" for k in keys)
                         + " |")
    lines += ["", "Per-class IoU (pooled over seeds) is in the JSON file (`iou_pooled`); classes: "
              + ", ".join(CLASSES) + "."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
