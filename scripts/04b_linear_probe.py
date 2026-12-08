"""Linear probe on the cached TerraMind tokens, trained on all train pixels (full-supervision reference).

Usage:
    sbatch jobs/linear_probe.sbatch      # needs the feature cache; ~10 min on one A100

A linear head on the bilinearly upsampled pixel embeddings equals the same head on the token grid with its logits
upsampled (both are linear), so it is trained on tokens with the loss on 128 x 128 pixels. Features are standardised
with the train mean/std per dimension. Output: <data_root>/runs/linear_probe/{probe.pt, metrics.json}.

Written by a Claude agent (Claude Code), 2026-12-08.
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

from eo_pfn.config import load_data_config
from eo_pfn.data.s2lc import CLASSES, IGNORE_INDEX, NUM_CLASSES, PATCH_SIZE
from eo_pfn.eval.incontext import load_split
from eo_pfn.eval.metrics import confusion_matrix, scores
from eo_pfn.models.terramind import ENCODER_NAME


def logits_of(feats, mean, std, head) -> torch.Tensor:
    x = (feats.float() - mean) / std
    return F.interpolate(head(x).permute(0, 3, 1, 2), size=(PATCH_SIZE, PATCH_SIZE), mode="bilinear",
                         align_corners=False)


@torch.no_grad()
def evaluate(data, mean, std, head, batch=256) -> dict:
    cm = 0
    for i in range(0, len(data.labels), batch):
        pred = logits_of(data.feats[i:i + batch], mean, std, head).argmax(1)
        cm = cm + confusion_matrix(pred, data.labels[i:i + batch], NUM_CLASSES, IGNORE_INDEX)
    return scores(cm, CLASSES)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root")
    ap.add_argument("--packed-dir")
    ap.add_argument("--features-dir")
    ap.add_argument("--name", default="linear_probe")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    cfg = load_data_config(data_root=args.data_root)
    packed = Path(args.packed_dir) if args.packed_dir else cfg.data_root / "packed"
    features = Path(args.features_dir) if args.features_dir else cfg.data_root / "features" / ENCODER_NAME
    run_dir = cfg.check_writable_path(cfg.data_root / "runs" / args.name)
    run_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    torch.manual_seed(0)

    train, val, test = (load_split(features, packed, s, dev) for s in ("train", "val", "test"))
    # per-dimension mean / std over all train tokens
    s1 = torch.zeros(train.feats.shape[-1], dtype=torch.float64, device=dev)
    s2 = torch.zeros_like(s1)
    for i in range(0, len(train.feats), 1024):
        x = train.feats[i:i + 1024].double().flatten(0, 2)
        s1 += x.sum(0)
        s2 += (x * x).sum(0)
    n = train.feats.shape[0] * train.feats.shape[1] * train.feats.shape[2]
    mean = (s1 / n).float()
    std = (s2 / n - (s1 / n) ** 2).clamp(min=1e-12).sqrt().float()

    head = torch.nn.Linear(train.feats.shape[-1], NUM_CLASSES).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * math.ceil(len(train.labels) / args.batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    t0 = time.time()
    for ep in range(args.epochs):
        perm = torch.randperm(len(train.labels), device=dev)
        tot = 0.0
        for i in range(0, len(perm), args.batch_size):
            r = perm[i:i + args.batch_size]
            loss = F.cross_entropy(logits_of(train.feats[r], mean, std, head), train.labels[r].long(),
                                   ignore_index=IGNORE_INDEX)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss) * len(r)
        v = evaluate(val, mean, std, head)
        print(f"epoch {ep + 1}: train loss {tot / len(perm):.4f} | val mIoU {v['mIoU']:.4f} acc {v['accuracy']:.4f} "
              f"| {time.time() - t0:.0f} s", flush=True)

    probe = {"mean": mean.cpu(), "std": std.cpu(), "weight": head.weight.detach().cpu(), "bias": head.bias.detach().cpu()}
    torch.save(probe, run_dir / "probe.pt")
    res = {"val": evaluate(val, mean, std, head), "test": evaluate(test, mean, std, head), "epochs": args.epochs,
           "lr": args.lr, "features": str(features)}
    (run_dir / "metrics.json").write_text(json.dumps(res, indent=2))
    print(f"val mIoU {res['val']['mIoU']:.4f} | test mIoU {res['test']['mIoU']:.4f} -> {run_dir}")


if __name__ == "__main__":
    main()
