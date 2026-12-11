"""Train a PFN on frozen TerraMind features with episodes from the train split (experiments 3 and 4).

Usage:
    python scripts/05_train_pfn.py --model decoder --name pfn_decoder                     # experiment 3
    python scripts/05_train_pfn.py --model decoder --name pfn_decoder_shuffle --shuffle-features   # experiment 4
    python scripts/05_train_pfn.py --model decoder --name pfn_decoder_rotate --feature-transform rotation  # exp 5
    python scripts/05_train_pfn.py --model tabular --name pfn_tabular                     # reference (no shuffle)
    sbatch jobs/pfn.sbatch --model decoder --name pfn_decoder [...]

`--feature-transform permutation` (alias `--shuffle-features`) draws a new random permutation of the 768 feature dims
for every episode; `--feature-transform rotation` a new Haar-random orthogonal rotation of the embedding vectors. Support
and targets of an episode get the same transform; nothing else changes.
Every `eval_every` steps the model is validated on fixed P1 tasks of the val split (k = 4 support patches, seed 0);
`best.pt` keeps the best val mIoU, `last.pt` the latest state. Output: <data_root>/runs/<name>/.

Written by a Claude agent (Claude Code), 2026-12-08.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.tensorboard import SummaryWriter

from eo_pfn.config import REPO_ROOT, load_data_config
from eo_pfn.data.episodes import FEATURE_TRANSFORMS, EpisodeSampler, PatchEpisodeSampler
from eo_pfn.data.s2lc import PATCH_SIZE
from eo_pfn.eval.incontext import DecoderPFNMethod, TabularPFNMethod, load_split, p1_tasks, run
from eo_pfn.models.pfn import EOPFN, PFNConfig
from eo_pfn.models.pfn_decoder import DecoderPFN, DecoderPFNConfig, decoder_loss
from eo_pfn.models.pfn_anchor import AnchorPFN, AnchorPFNConfig
from eo_pfn.models.pfn_colset import ColSetPFN, ColSetPFNConfig
from eo_pfn.models.pfn_similarity import SimilarityPFN, SimilarityPFNConfig
from eo_pfn.models.terramind import ENCODER_NAME


def build_model(kind: str, model_cfg: dict):
    if kind == "tabular":
        return EOPFN(PFNConfig(**model_cfg))
    if kind == "similarity":   # trained by scripts/09_train_pfn_similarity.py
        return SimilarityPFN(SimilarityPFNConfig(**model_cfg))
    if kind == "anchor":       # trained by scripts/09_train_pfn_similarity.py --model anchor
        return AnchorPFN(AnchorPFNConfig(**model_cfg))
    if kind == "colset":       # trained by scripts/12_train_pfn_colset.py
        return ColSetPFN(ColSetPFNConfig(**model_cfg))
    return DecoderPFN(DecoderPFNConfig(**model_cfg))


def load_checkpoint(path: str | Path, device="cpu"):
    """(model, checkpoint dict) of a run's best.pt / last.pt."""
    ck = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ck["model_kind"], ck["model_cfg"]).to(device)
    model.load_state_dict(ck["model"])
    return model.eval(), ck


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["tabular", "decoder"], required=True)
    ap.add_argument("--config", help="default configs/pfn_<model>.yaml")
    ap.add_argument("--name", required=True)
    ap.add_argument("--feature-transform", choices=FEATURE_TRANSFORMS, default="none",
                    help="random transform of the features per training episode")
    ap.add_argument("--shuffle-features", action="store_true", help="alias of --feature-transform permutation")
    ap.add_argument("--steps", type=int)
    ap.add_argument("--eval-every", type=int)
    ap.add_argument("--data-root")
    ap.add_argument("--packed-dir", help="default <data_root>/packed")
    ap.add_argument("--features-dir", help=f"default <data_root>/features/{ENCODER_NAME}")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.shuffle_features:
        if args.feature_transform not in ("none", "permutation"):
            ap.error("--shuffle-features means --feature-transform permutation")
        args.feature_transform = "permutation"

    cfg_data = load_data_config(data_root=args.data_root)
    cfg = yaml.safe_load(Path(args.config or REPO_ROOT / "configs" / f"pfn_{args.model}.yaml").read_text())
    tr, sm = cfg["train"], cfg["sampler"]
    steps = args.steps or tr["steps"]
    eval_every = args.eval_every or tr["eval_every"]
    packed = Path(args.packed_dir) if args.packed_dir else cfg_data.data_root / "packed"
    features = Path(args.features_dir) if args.features_dir else cfg_data.data_root / "features" / ENCODER_NAME
    run_dir = cfg_data.check_writable_path(cfg_data.data_root / "runs" / args.name)
    run_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    torch.manual_seed(tr["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    t0 = time.time()
    train = load_split(features, packed, "train", dev)
    val = load_split(features, packed, "val", dev)
    print(f"loaded train {tuple(train.feats.shape)} and val {tuple(val.feats.shape)} in {time.time() - t0:.0f} s",
          flush=True)
    common = dict(p_local=sm["p_local"], p_class_subset=sm["p_class_subset"], feature_transform=args.feature_transform,
                  seed=tr["seed"])
    if args.model == "tabular":
        sampler = EpisodeSampler(train.feats, train.labels, train.scenes, k_local=tuple(sm["k_local"]),
                                 k_global=tuple(sm["k_global"]), n_query_patches=sm["n_query_patches"], **common)
    else:
        sampler = PatchEpisodeSampler(train.feats, train.labels, train.scenes, min_pixels=sm["min_pixels"], **common)

    model = build_model(args.model, cfg["model"]).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=tr["lr"], weight_decay=tr["weight_decay"])

    def schedule(step):
        if step < tr["warmup_steps"]:
            return (step + 1) / tr["warmup_steps"]
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - tr["warmup_steps"]) / max(1, steps - tr["warmup_steps"]))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, schedule)
    val_tasks = p1_tasks(val, k=4, seeds=[0], max_targets=cfg["eval"]["val_max_targets"])
    method_cls = TabularPFNMethod if args.model == "tabular" else DecoderPFNMethod
    meta = {"model_kind": args.model, "model_cfg": cfg["model"], "config": cfg, "feature_transform": args.feature_transform,
            "shuffle_features": args.feature_transform == "permutation",
            "features": str(features), "packed": str(packed), "params": n_params}
    (run_dir / "run.json").write_text(json.dumps(meta, indent=2))
    print(f"run {run_dir} | {args.model} PFN, {n_params / 1e6:.1f} M params | feature_transform "
          f"{args.feature_transform} | {steps} steps | {len(val_tasks)} val tasks", flush=True)

    writer = SummaryWriter(str(run_dir / "tb"))
    rng = np.random.default_rng(tr["seed"])
    best, history = -1.0, []
    t_log, n_log, loss_sum = time.time(), 0, 0.0

    def validate(step):
        nonlocal best
        model.eval()
        kw = {"n_context": cfg["eval"]["n_context"]} if args.model == "tabular" else {}
        res = run(method_cls(model, **kw), val_tasks, val, val)
        model.train()
        writer.add_scalar("val/mIoU_p1_k4", res["mIoU_mean"], step)
        history.append({"step": step, "val_mIoU": res["mIoU_mean"], "val_accuracy": res["accuracy_mean"]})
        state = {"model": model.state_dict(), "step": step, "val_mIoU": res["mIoU_mean"], **meta}
        torch.save(state, run_dir / "last.pt")
        if res["mIoU_mean"] > best:
            best = res["mIoU_mean"]
            torch.save(state, run_dir / "best.pt")
        (run_dir / "history.json").write_text(json.dumps(history, indent=2))
        print(f"step {step}: val P1 k=4 mIoU {res['mIoU_mean']:.4f} acc {res['accuracy_mean']:.4f} "
              f"(best {best:.4f})", flush=True)

    model.train()
    for step in range(steps):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            if args.model == "tabular":
                nc = int(rng.integers(tr["n_context"][0], tr["n_context"][1] + 1))
                b = sampler.sample(tr["batch_size"], nc, tr["n_query"])
                logits = model(b.xc, b.yc, b.xq, b.slot_mask)
                loss = F.cross_entropy(logits.flatten(0, 1), b.yq.flatten(), ignore_index=-100)
                parts = {}
            else:
                k = int(rng.integers(tr["n_support"][0], tr["n_support"][1] + 1))
                b = sampler.sample(tr["batch_size"], k, tr["n_targets"])
                outs = model(b.fs, b.ys, b.slot_mask, b.ft, all_layers=True)
                loss, parts = decoder_loss(outs, b.yt, b.slot_mask, PATCH_SIZE, **cfg.get("loss", {}))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), tr["grad_clip"])
        opt.step()
        sched.step()
        loss_sum += loss.detach()
        n_log += 1
        if (step + 1) % tr["log_every"] == 0:
            dt = time.time() - t_log
            mean_loss = float(loss_sum) / n_log
            writer.add_scalar("train/loss", mean_loss, step + 1)
            writer.add_scalar("train/lr", sched.get_last_lr()[0], step + 1)
            writer.add_scalar("train/grad_norm", float(gn), step + 1)
            for k_, v in parts.items():
                writer.add_scalar(f"train/{k_}", float(v), step + 1)
            print(f"step {step + 1}/{steps} loss {mean_loss:.4f} lr {sched.get_last_lr()[0]:.2e} "
                  f"grad {float(gn):.2f} | {n_log / dt:.2f} steps/s | "
                  f"mem {torch.cuda.max_memory_allocated() / 2**30 if dev.type == 'cuda' else 0:.1f} GiB", flush=True)
            t_log, n_log, loss_sum = time.time(), 0, 0.0
        if (step + 1) % eval_every == 0 or step + 1 == steps:
            validate(step + 1)
    writer.close()
    print(f"done: best val P1 k=4 mIoU {best:.4f}; checkpoints in {run_dir}")


if __name__ == "__main__":
    main()
