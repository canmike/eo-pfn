"""Train an encoder-agnostic pixel PFN on episodes from one or more frozen encoders: the similarity PFN
(experiment 6, `--model similarity`, default) or the anchor PFN (experiment 7, `--model anchor`).

Usage:
    python scripts/09_train_pfn_similarity.py --name pfn_similarity                       # 6a: TerraMind-base only
    python scripts/09_train_pfn_similarity.py --name pfn_similarity_multi \\
        --encoders terramind_v1_tiny terramind_v1_small terramind_v1_large                 # 6b: base held out
    python scripts/09_train_pfn_similarity.py --model anchor --name pfn_anchor            # 7a (7b: --encoders ...)
    sbatch jobs/pfn_similarity.sbatch --name pfn_similarity [...]

The config defaults to configs/pfn_<model>.yaml. With `train.rows_per_step` the episodes per step are
min(batch_size, rows_per_step // (support + query pixels)), at least 1; `train.n_context_dist: loguniform` draws the
support size log-uniformly from `train.n_context` (default uniform).

Every training step draws one encoder (uniformly) from `--encoders`; all episodes of the step use its features for
support and queries alike. Episodes are those of the tabular PFN (eo_pfn.data.episodes.EpisodeSampler). Every
`eval_every` steps the model is validated on fixed P1 tasks of the val split (k = 4, seed 0) for each of
`--val-encoders` (default: the training encoders, so a held-out encoder is never used for model selection);
`best.pt` keeps the best mean val mIoU. Step 0 is validated too: the untrained head is the matched cosine kNN.
Output: <data_root>/runs/<name>/.

Written by a Claude agent (Claude Code), 2026-12-09.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.tensorboard import SummaryWriter

from eo_pfn.config import REPO_ROOT, load_data_config
from eo_pfn.data.episodes import QUERY_IGNORE, EpisodeSampler
from eo_pfn.data.features import feature_path, load_to_device
from eo_pfn.data.s2lc import load_packed_index, packed_paths, scene_ranges
from eo_pfn.eval.incontext import AnchorPFNMethod, SimilarityPFNMethod, SplitData, p1_tasks, run
from eo_pfn.models.pfn_anchor import AnchorPFN, AnchorPFNConfig
from eo_pfn.models.pfn_similarity import SimilarityPFN, SimilarityPFNConfig
from eo_pfn.models.terramind import ENCODER_NAME


def load_splits(features_root: Path, packed: Path, split: str, encoders: list[str], dev) -> dict[str, SplitData]:
    """One SplitData per encoder, sharing the labels and the scene index."""
    idx = load_packed_index(packed, split)
    labels = load_to_device(packed_paths(packed, split)["dw"], dev)
    out = {}
    for enc in encoders:
        feats = load_to_device(feature_path(features_root / enc, split), dev)
        if len(feats) != len(labels):
            raise ValueError(f"{enc} {split}: {len(feats)} feature rows, {len(labels)} label rows")
        out[enc] = SplitData(feats, labels, scene_ranges(idx))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["similarity", "anchor"], default="similarity")
    ap.add_argument("--config", help="default configs/pfn_<model>.yaml")
    ap.add_argument("--name", required=True)
    ap.add_argument("--encoders", nargs="+", default=[ENCODER_NAME], help="feature dirs under <data_root>/features")
    ap.add_argument("--val-encoders", nargs="+", help="default: --encoders")
    ap.add_argument("--steps", type=int)
    ap.add_argument("--eval-every", type=int)
    ap.add_argument("--data-root")
    ap.add_argument("--packed-dir", help="default <data_root>/packed")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    cfg_data = load_data_config(data_root=args.data_root)
    cfg = yaml.safe_load(Path(args.config or REPO_ROOT / "configs" / f"pfn_{args.model}.yaml").read_text())
    tr, sm = cfg["train"], cfg["sampler"]
    steps = args.steps or tr["steps"]
    eval_every = args.eval_every or tr["eval_every"]
    val_encoders = args.val_encoders or args.encoders
    packed = Path(args.packed_dir) if args.packed_dir else cfg_data.data_root / "packed"
    features_root = cfg_data.data_root / "features"
    run_dir = cfg_data.check_writable_path(cfg_data.data_root / "runs" / args.name)
    run_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    torch.manual_seed(tr["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False   # cosine rankings in full float32

    t0 = time.time()
    train = load_splits(features_root, packed, "train", args.encoders, dev)
    val = load_splits(features_root, packed, "val", val_encoders, dev)
    for name, d in {**{f"train/{k}": v for k, v in train.items()}, **{f"val/{k}": v for k, v in val.items()}}.items():
        print(f"{name}: {tuple(d.feats.shape)}", flush=True)
    print(f"loaded in {time.time() - t0:.0f} s", flush=True)

    samplers = [EpisodeSampler(d.feats, d.labels, d.scenes, p_local=sm["p_local"], p_class_subset=sm["p_class_subset"],
                               k_local=tuple(sm["k_local"]), k_global=tuple(sm["k_global"]),
                               n_query_patches=sm["n_query_patches"], seed=tr["seed"] + j)
                for j, d in enumerate(train.values())]
    if args.model == "anchor":
        model, method_cls = AnchorPFN(AnchorPFNConfig(**cfg["model"])).to(dev), AnchorPFNMethod
    else:
        model, method_cls = SimilarityPFN(SimilarityPFNConfig(**cfg["model"])).to(dev), SimilarityPFNMethod
    anchor_gen = torch.Generator(device=dev)
    anchor_gen.manual_seed(tr["seed"])
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=tr["lr"], weight_decay=tr["weight_decay"])

    def schedule(step):
        if step < tr["warmup_steps"]:
            return (step + 1) / tr["warmup_steps"]
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - tr["warmup_steps"]) / max(1, steps - tr["warmup_steps"]))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, schedule)
    val_tasks = {e: p1_tasks(d, k=4, seeds=[0], max_targets=cfg["eval"]["val_max_targets"]) for e, d in val.items()}
    meta = {"model_kind": args.model, "model_cfg": cfg["model"], "config": cfg, "encoders": args.encoders,
            "val_encoders": val_encoders, "packed": str(packed), "params": n_params}
    (run_dir / "run.json").write_text(json.dumps(meta, indent=2))
    print(f"run {run_dir} | {args.model} PFN, {n_params} params | train encoders {args.encoders} | val encoders "
          f"{val_encoders} | {steps} steps", flush=True)

    writer = SummaryWriter(str(run_dir / "tb"))
    rng = np.random.default_rng(tr["seed"])
    best, history = -1.0, []

    def validate(step):
        nonlocal best
        model.eval()
        per_enc = {}
        for e, d in val.items():
            res = run(method_cls(model, n_context=cfg["eval"]["n_context"]), val_tasks[e], d, d)
            per_enc[e] = res["mIoU_mean"]
            writer.add_scalar(f"val/mIoU_p1_k4/{e}", res["mIoU_mean"], step)
        model.train()
        mean = float(np.mean(list(per_enc.values())))
        writer.add_scalar("val/mIoU_p1_k4", mean, step)
        history.append({"step": step, "val_mIoU": mean, "per_encoder": per_enc})
        state = {"model": model.state_dict(), "step": step, "val_mIoU": mean, **meta}
        torch.save(state, run_dir / "last.pt")
        if mean > best:
            best = mean
            torch.save(state, run_dir / "best.pt")
        (run_dir / "history.json").write_text(json.dumps(history, indent=2))
        print(f"step {step}: val P1 k=4 mIoU {mean:.4f} " + " ".join(f"{e} {v:.4f}" for e, v in per_enc.items())
              + f" (best {best:.4f})", flush=True)

    validate(0)
    model.train()
    t_log, n_log, loss_sum = time.time(), 0, 0.0
    for step in range(steps):
        j = int(rng.integers(len(samplers)))
        lo, hi = tr["n_context"]
        if tr.get("n_context_dist", "uniform") == "loguniform":
            nc = int(round(math.exp(rng.uniform(math.log(lo), math.log(hi)))))
        else:
            nc = int(rng.integers(lo, hi + 1))
        bs = tr["batch_size"]
        if tr.get("rows_per_step"):
            bs = max(1, min(bs, tr["rows_per_step"] // (nc + tr["n_query"])))
        for _ in range(10):  # no query pixel of an episode class (possible with 1 episode per step): NaN loss, redraw
            b = samplers[j].sample(bs, nc, tr["n_query"])
            if bool((b.yq != QUERY_IGNORE).any()):
                break
        if args.model == "anchor":
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                logits = model(b.xc, b.yc, b.xq, b.slot_mask, gen=anchor_gen)
        else:
            logits = model(b.xc, b.yc, b.xq, b.slot_mask, b.pc)
        loss = F.cross_entropy(logits.flatten(0, 1), b.yq.flatten(), ignore_index=QUERY_IGNORE)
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
            print(f"step {step + 1}/{steps} loss {mean_loss:.4f} lr {sched.get_last_lr()[0]:.2e} grad {float(gn):.3f} "
                  f"| {n_log / dt:.2f} steps/s | mem "
                  f"{torch.cuda.max_memory_allocated() / 2**30 if dev.type == 'cuda' else 0:.1f} GiB", flush=True)
            t_log, n_log, loss_sum = time.time(), 0, 0.0
        if (step + 1) % eval_every == 0 or step + 1 == steps:
            validate(step + 1)
    writer.close()
    print(f"done: best val P1 k=4 mIoU {best:.4f}; checkpoints in {run_dir}")


if __name__ == "__main__":
    main()
