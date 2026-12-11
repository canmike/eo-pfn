"""Train the column-set PFN (experiment 9a) on whole-patch episodes from one or more frozen encoders.

Usage:
    python scripts/12_train_pfn_colset.py --name pfn_colset_multi \\
        --encoders terramind_v1_tiny terramind_v1_small terramind_v1_large          # 9a: base held out
    sbatch jobs/pfn_colset.sbatch --name pfn_colset_multi --encoders ...

Every step draws one encoder (uniformly) from `--encoders`; all episodes of the step use its token grids for support
and targets alike. Episodes are those of the decoder PFN (eo_pfn.data.episodes.PatchEpisodeSampler): K support
patches (drawn per step from `train.n_support`) and `train.n_targets` target patches, scene-local or global, random
class subsets and slots. At most `train.max_support_tokens` support tokens enter the transformer (the PCA uses all).
Every `eval_every` steps the model is validated on fixed P1 tasks of the val split (k = 4, seed 0) for each of
`--val-encoders` (default: the training encoders, so a held-out encoder is never used for model selection);
`best.pt` keeps the best mean val mIoU. Output: <data_root>/runs/<name>/.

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
import yaml
from torch.utils.tensorboard import SummaryWriter

from eo_pfn.config import REPO_ROOT, load_data_config
from eo_pfn.data.episodes import QUERY_IGNORE, PatchEpisodeSampler
from eo_pfn.data.s2lc import PATCH_SIZE
from eo_pfn.eval.incontext import ColSetPFNMethod, load_encoder_splits, p1_tasks, run
from eo_pfn.models.pfn_colset import ColSetPFN, ColSetPFNConfig, colset_loss
from eo_pfn.models.terramind import ENCODER_NAME


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "pfn_colset.yaml"))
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
    cfg = yaml.safe_load(Path(args.config).read_text())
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
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    t0 = time.time()
    train = load_encoder_splits(features_root, packed, "train", args.encoders, dev)
    val = load_encoder_splits(features_root, packed, "val", val_encoders, dev)
    for name, d in {**{f"train/{k}": v for k, v in train.items()}, **{f"val/{k}": v for k, v in val.items()}}.items():
        print(f"{name}: {tuple(d.feats.shape)}", flush=True)
    print(f"loaded in {time.time() - t0:.0f} s", flush=True)

    samplers = [PatchEpisodeSampler(d.feats, d.labels, d.scenes, p_local=sm["p_local"], p_class_subset=sm["p_class_subset"],
                                    min_pixels=sm["min_pixels"], seed=tr["seed"] + j)
                for j, d in enumerate(train.values())]
    model = ColSetPFN(ColSetPFNConfig(**cfg["model"])).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=tr["lr"], weight_decay=tr["weight_decay"])

    def schedule(step):
        if step < tr["warmup_steps"]:
            return (step + 1) / tr["warmup_steps"]
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - tr["warmup_steps"]) / max(1, steps - tr["warmup_steps"]))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, schedule)
    val_tasks = {e: p1_tasks(d, k=4, seeds=[0], max_targets=cfg["eval"]["val_max_targets"]) for e, d in val.items()}
    meta = {"model_kind": "colset", "model_cfg": cfg["model"], "config": cfg, "encoders": args.encoders,
            "val_encoders": val_encoders, "packed": str(packed), "params": n_params}
    (run_dir / "run.json").write_text(json.dumps(meta, indent=2))
    print(f"run {run_dir} | column-set PFN, {n_params / 1e6:.2f} M params | train encoders {args.encoders} | "
          f"val encoders {val_encoders} | {steps} steps", flush=True)

    writer = SummaryWriter(str(run_dir / "tb"))
    rng = np.random.default_rng(tr["seed"])
    gen = torch.Generator(device=dev)
    gen.manual_seed(tr["seed"])
    best, history = -1.0, []

    def validate(step):
        nonlocal best
        t_val = time.time()
        model.eval()
        per_enc = {}
        for e, d in val.items():
            res = run(ColSetPFNMethod(model), val_tasks[e], d, d)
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
              + f" (best {best:.4f}) | {time.time() - t_val:.0f} s", flush=True)

    model.train()
    accum = tr.get("accum_steps", 1)   # gradient accumulation (memory): same episodes per step, split in `accum`
    if tr["batch_size"] % accum:
        raise ValueError(f"batch_size {tr['batch_size']} is not divisible by accum_steps {accum}")
    micro = tr["batch_size"] // accum
    t_log, n_log, loss_sum, parts_sum = time.time(), 0, 0.0, {}
    for step in range(steps):
        j = int(rng.integers(len(samplers)))
        k = int(rng.integers(tr["n_support"][0], tr["n_support"][1] + 1))
        for _ in range(10):  # no labelled target pixel of an episode class: NaN cross-entropy, redraw
            b = samplers[j].sample(tr["batch_size"], k, tr["n_targets"])
            if bool((b.yt != QUERY_IGNORE).any()):
                break
        opt.zero_grad(set_to_none=True)
        loss, parts = 0.0, {}
        for a in range(accum):   # micro-batches of batch_size / accum episodes, gradients summed
            sl = slice(a * micro, (a + 1) * micro)
            if not bool((b.yt[sl] != QUERY_IGNORE).any()):
                continue             # no labelled target pixel in this micro-batch: it contributes nothing
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                logits = model(b.fs[sl], b.ys[sl], b.slot_mask[sl], b.ft[sl], gen=gen,
                               max_support_tokens=tr["max_support_tokens"], flip_p=tr["sign_flip_p"])
            loss_a, parts_a = colset_loss(logits, b.yt[sl], PATCH_SIZE, **cfg.get("loss", {}))
            (loss_a / accum).backward()
            loss = loss + loss_a.detach() / accum
            for k_, v in parts_a.items():
                parts[k_] = parts.get(k_, 0.0) + v / accum
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), tr["grad_clip"])
        opt.step()
        sched.step()
        loss_sum += loss
        for k_, v in parts.items():
            parts_sum[k_] = parts_sum.get(k_, 0.0) + v
        n_log += 1
        if (step + 1) % tr["log_every"] == 0:
            dt = time.time() - t_log
            mean_loss = float(loss_sum) / n_log
            writer.add_scalar("train/loss", mean_loss, step + 1)
            writer.add_scalar("train/lr", sched.get_last_lr()[0], step + 1)
            writer.add_scalar("train/grad_norm", float(gn), step + 1)
            for k_, v in parts_sum.items():
                writer.add_scalar(f"train/{k_}", float(v) / n_log, step + 1)
            print(f"step {step + 1}/{steps} loss {mean_loss:.4f} "
                  + " ".join(f"{k_} {float(v) / n_log:.4f}" for k_, v in parts_sum.items())
                  + f" lr {sched.get_last_lr()[0]:.2e} grad {float(gn):.2f} | {n_log / dt:.2f} steps/s | mem "
                  f"{torch.cuda.max_memory_allocated() / 2**30 if dev.type == 'cuda' else 0:.1f} GiB", flush=True)
            t_log, n_log, loss_sum, parts_sum = time.time(), 0, 0.0, {}
        if (step + 1) % eval_every == 0 or step + 1 == steps:
            validate(step + 1)
    writer.close()
    print(f"done: best val P1 k=4 mIoU {best:.4f}; checkpoints in {run_dir}")


if __name__ == "__main__":
    main()
