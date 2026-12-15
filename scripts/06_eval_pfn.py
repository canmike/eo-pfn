"""Evaluate the PFNs and baselines in context (P1, P2), with the controls; write the report table.

Usage:
    sbatch jobs/eval_pfn.sbatch                       # defaults below
    python scripts/06_eval_pfn.py --decoder-runs pfn_decoder pfn_decoder_shuffle pfn_decoder_rotate \
        --tabular-run pfn_tabular \
        --linear-probe linear_probe --seg-runs seg_frozen seg_finetune --split val

Protocols (identical support for every method; docs/EXPERIMENTS.md):
- P1 few-shot in-scene: k in {1, 4, 16} support patches of a scene, up to 16 other patches as targets, 5 seeds;
  pixel methods use 4,096 uniformly sampled support pixels.
- P2 global context: 16 train patches covering every class (per seed), all patches of the split as targets, 3 seeds;
  pixel methods use 4,096 class-balanced support pixels.
- Context-size sweep (pixel methods): P1 k = 16 with 256 / 1,024 / 4,096 pixels.
- Controls on P1 k = 16: label maps permuted among the support patches (label shuffle); feature permutation (5) and random
  rotation (2) of the feature dims for the PFNs.
- Similarity PFNs (experiment 6, opt-in): `--similarity-runs pfn_similarity ...` adds them and the matched baseline
  `knn_centered` (cosine kNN, k = 10, on support-mean-centred, L2-normalised embeddings: identical preprocessing and
  pixels). With `--features-dir <data_root>/features/<encoder>` they are evaluated on another encoder's features; pass
  `--decoder-runs --tabular-run '' --linear-probe '' --seg-runs` then, as those models only fit TerraMind-base.
- Anchor PFNs (experiment 7, opt-in): `--anchor-runs pfn_anchor ...`, also with `knn_centered`.
- Column-set PFNs (experiment 9, opt-in): `--colset-runs pfn_colset ...`, also with `knn_centered`. They use the whole
  support patches (no context-size sweep) and honour `--query-stride`.
- Frozen pretrained TabPFN (experiment 8, opt-in): `--tabpfn` adds `TabPFNMethod` (default checkpoint TabPFN-3.5,
  `<data_root>/models/tabpfn/tabpfn-v3.5-20260909.safetensors`; `--tabpfn-kw` passes JSON options to
  `TabPFNClassifier`). It is in every section, including the permutation/rotation controls. Cheaper variants
  (experiment 11): `--tabpfn-pca N` (support PCA to N dims first), `--tabpfn-grid G` (classify the G x G token grid,
  upsample the probabilities; ignores `--query-stride` for TabPFN only).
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
from eo_pfn.eval.incontext import (AnchorPFNMethod, ColSetPFNMethod, DecoderPFNMethod, FeatureTransform, KNNMethod, LinearProbeMethod,
                                   LogRegMethod, MajorityMethod, SimilarityPFNMethod, TabPFNMethod, TabularPFNMethod,
                                   load_split, p1_tasks, p2_support, p2_tasks, run)
from eo_pfn.models.pfn_similarity import SimilarityPFN, SimilarityPFNConfig
from eo_pfn.models.terramind import ENCODER_NAME


def _load_checkpoint():
    spec = importlib.util.spec_from_file_location("train_pfn", REPO_ROOT / "scripts" / "05_train_pfn.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.load_checkpoint


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--decoder-runs", nargs="*", default=["pfn_decoder", "pfn_decoder_shuffle", "pfn_decoder_rotate"])
    ap.add_argument("--tabular-run", default="pfn_tabular")
    ap.add_argument("--similarity-runs", nargs="*", default=[], help="similarity PFN runs (adds knn_centered)")
    ap.add_argument("--anchor-runs", nargs="*", default=[], help="anchor PFN runs (adds knn_centered)")
    ap.add_argument("--colset-runs", nargs="*", default=[], help="column-set PFN runs (adds knn_centered)")
    ap.add_argument("--tabpfn", action="store_true", help="add the frozen pretrained TabPFN (experiment 8)")
    ap.add_argument("--tabpfn-model", help="default <data_root>/models/tabpfn/tabpfn-v3.5-20260909.safetensors")
    ap.add_argument("--tabpfn-kw", default="{}", help="JSON options for TabPFNClassifier, e.g. '{\"n_estimators\": 4}'")
    ap.add_argument("--tabpfn-name", default="tabpfn_3.5")
    ap.add_argument("--tabpfn-pca", type=int, default=0,
                    help="project onto the first N principal directions of the support pixels first (experiment 11)")
    ap.add_argument("--tabpfn-grid", type=int, default=0,
                    help="classify the target token grid (G x G) and upsample the probabilities (experiment 11)")
    ap.add_argument("--query-stride", type=int, default=1,
                    help="pixel methods predict the centre of every s x s block of a target (s > 1: for slow methods)")
    # parts of the evaluation, to split a slow method over parallel jobs (merge with scripts/11_merge_results.py)
    ap.add_argument("--sections", nargs="+", default=["P1", "P2", "sweep", "controls"],
                    choices=["P1", "P2", "sweep", "controls"])
    ap.add_argument("--ks", nargs="+", type=int, default=[1, 4, 16], help="P1 support sizes")
    ap.add_argument("--p2-seeds", nargs="+", type=int, help="default: the first 3 seeds")
    ap.add_argument("--sweep-sizes", nargs="+", type=int, default=[256, 1024, 4096])
    ap.add_argument("--control-kinds", nargs="+", default=["identity", "label_shuffle", "permutation", "rotation"],
                    choices=["identity", "label_shuffle", "permutation", "rotation"])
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
    similarity, anchor, colset = {}, {}, {}
    for runs_arg, store in ((args.similarity_runs, similarity), (args.anchor_runs, anchor),
                            (args.colset_runs, colset)):
        for name in runs_arg:
            p = runs / name / args.checkpoint
            if p.exists():
                store[name] = load_checkpoint(p, dev)[0]
            else:
                print(f"skip {name}: no {p}")
    knn_centered = SimilarityPFN(SimilarityPFNConfig()).to(dev) if similarity or anchor or colset else None  # params unused
    tabpfn_kw = None
    if args.tabpfn:
        model_path = Path(args.tabpfn_model or cfg.data_root / "models" / "tabpfn" / "tabpfn-v3.5-20260909.safetensors")
        tabpfn_kw = {"model_path": str(model_path), **json.loads(args.tabpfn_kw)}
        print(f"TabPFN: {tabpfn_kw}", flush=True)
    probe = None
    if args.linear_probe and (runs / args.linear_probe / "probe.pt").exists():
        probe = torch.load(runs / args.linear_probe / "probe.pt", map_location=dev)

    def methods(balanced: bool, n_context: int = nc, transform=None, pfn_only: bool = False):
        kw = dict(n_context=n_context, balanced=balanced, transform=transform, query_stride=args.query_stride)
        m = [DecoderPFNMethod(mdl, name, transform=transform) for name, mdl in decoders.items()]
        m += [ColSetPFNMethod(mdl, name, transform=transform, query_stride=args.query_stride)
              for name, mdl in colset.items()]
        if tabular is not None:
            m.append(TabularPFNMethod(tabular, args.tabular_run, **kw))
        m += [SimilarityPFNMethod(mdl, name, **kw) for name, mdl in similarity.items()]
        m += [AnchorPFNMethod(mdl, name, **kw) for name, mdl in anchor.items()]
        if tabpfn_kw is not None:
            m.append(TabPFNMethod(args.tabpfn_name, tabpfn_kw=tabpfn_kw, pca_dims=args.tabpfn_pca,
                                  query_grid=args.tabpfn_grid, **kw))
        if not pfn_only:
            m += [KNNMethod(**kw), LogRegMethod(**kw), MajorityMethod(**kw)]
            if knn_centered is not None:
                m.append(SimilarityPFNMethod(knn_centered, "knn_centered", knn_only=True, **kw))
            if probe is not None:
                m.append(LinearProbeMethod(probe, args.linear_probe))
        return m

    results: dict = {"split": args.split, "features": str(features), "seeds": seeds, "max_targets": max_t, "n_context": nc,
                     "checkpoint": args.checkpoint, "tabpfn": tabpfn_kw, "tabpfn_pca": args.tabpfn_pca,
                     "tabpfn_grid": args.tabpfn_grid, "query_stride": args.query_stride,
                     "P1": {}, "P2": {}, "sweep": {}, "controls": {}}

    def log(section, key, name, res):
        results[section].setdefault(key, {})[name] = res
        print(f"{section} {key} {name}: mIoU {res['mIoU_mean']:.4f} ± {res['mIoU_std']:.4f} "
              f"({res['n_tasks']} tasks) | {time.time() - t0:.0f} s", flush=True)

    # P1 few-shot in-scene
    for k in args.ks if "P1" in args.sections else []:
        tasks = p1_tasks(target, k, seeds, max_t)
        for m in methods(balanced=False):
            log("P1", f"k={k}", m.name, run(m, tasks, target, target))

    # P2 global context (support from train, class-covering, one per seed)
    if "P2" in args.sections:
        p2_seeds = args.p2_seeds if args.p2_seeds is not None else seeds[:3]
        tasks = [t for s in p2_seeds for t in p2_tasks(p2_support(train, 16, s), target, [s], chunk=64)]
        results["P2_support"] = {s: p2_support(train, 16, s).tolist() for s in p2_seeds}
        for m in methods(balanced=True):
            log("P2", "global", m.name, run(m, tasks, train, target))

    if not args.quick:
        ctrl_tasks = p1_tasks(target, 16, seeds[:3], 8)
        # context-size sweep for the pixel methods
        for n in args.sweep_sizes if "sweep" in args.sections else []:
            for m in [x for x in methods(balanced=False, n_context=n) if not isinstance(x, (DecoderPFNMethod, ColSetPFNMethod,
                                                                                            LinearProbeMethod))]:
                log("sweep", f"N_c={n}", m.name, run(m, ctrl_tasks, target, target))
        # controls
        kinds = args.control_kinds if "controls" in args.sections else []
        for m in methods(balanced=False, pfn_only=True):
            if "identity" in kinds:
                log("controls", "identity", m.name, run(m, ctrl_tasks, target, target))
            if "label_shuffle" in kinds:
                log("controls", "label_shuffle", m.name, run(m, ctrl_tasks, target, target, label_shuffle=True))
        bkw = dict(n_context=nc, query_stride=args.query_stride)
        baselines = [KNNMethod(**bkw), LogRegMethod(**bkw)]
        if knn_centered is not None:
            baselines.append(SimilarityPFNMethod(knn_centered, "knn_centered", knn_only=True, **bkw))
        for m in baselines if "label_shuffle" in kinds else []:
            log("controls", "label_shuffle", m.name, run(m, ctrl_tasks, target, target, label_shuffle=True))
        dim = train.feats.shape[-1]
        for kind, n_tr in (("permutation", 5), ("rotation", 2)):
            if kind not in kinds:
                continue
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
    enc = Path(r["features"]).name if "features" in r else ENCODER_NAME
    lines = [f"# In-context evaluation on `{r['split']}`, {enc} features ({r['checkpoint']}, seeds {r['seeds']})", ""]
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
