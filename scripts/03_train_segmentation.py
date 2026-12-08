"""Experiment 1: TerraMind-base + UNet decoder for Dynamic World segmentation of the S2 patches.

Usage:
    python scripts/03_train_segmentation.py --freeze-encoder --name seg_frozen      # 1a (reference for the PFN)
    python scripts/03_train_segmentation.py --name seg_finetune                     # 1b (full fine-tuning)
    sbatch jobs/seg_frozen.sbatch / jobs/seg_finetune.sbatch
    add --packed-dir <data_root>/packed_test --epochs 2 for a smoke test

The decoder predicts at the encoder's 224 x 224; logits are bilinearly resized to the native 128 x 128 before the loss
and the metrics, so labels are never resampled. The best checkpoint (val mIoU) is evaluated on val and on the
CalVal test split at the end: <data_root>/runs/<name>/metrics.json.

Written by a Claude agent (Claude Code), 2026-12-08.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
import warnings
from pathlib import Path

import lightning as L
import torch
import torch.nn.functional as F
import yaml
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger, TensorBoardLogger
from torch.utils.data import DataLoader

from eo_pfn.config import REPO_ROOT, load_data_config
from eo_pfn.data.s2lc import CLASSES, IGNORE_INDEX, NUM_CLASSES, PATCH_SIZE, PackedS2LC
from eo_pfn.eval.metrics import confusion_matrix, scores
from eo_pfn.models.terramind import TerraMindInput, segmentation_model_args

# TerraMind warns about every non-modality keyword; harmless (same as fasteo-uq).
warnings.filterwarnings("ignore", message="Unknown input modality")


class SegmentationModule(L.LightningModule):
    def __init__(self, freeze_encoder: bool, lr: float, lr_encoder: float, weight_decay: float, warmup_steps: int,
                 total_steps: int, decoder_channels: list[int], head_dropout: float):
        super().__init__()
        self.save_hyperparameters()
        from terratorch.models import EncoderDecoderFactory
        self.prep = TerraMindInput()
        self.model = EncoderDecoderFactory().build_model(
            task="segmentation", **segmentation_model_args(NUM_CLASSES, decoder_channels, head_dropout))
        if freeze_encoder:
            self.model.freeze_encoder()
        self.register_buffer("cm", torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.long), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Raw S2 DN (B, 12, 128, 128) -> logits (B, 9, 128, 128)."""
        if self.hparams.freeze_encoder:
            self.model.encoder.eval()
        logits = self.model(self.prep(x)).output
        return F.interpolate(logits.float(), size=x.shape[-2:], mode="bilinear", align_corners=False)

    def training_step(self, batch, _):
        x, y = batch
        loss = F.cross_entropy(self(x), y, ignore_index=IGNORE_INDEX)
        self.log("train/loss", loss, prog_bar=True)
        return loss

    def _eval_step(self, batch):
        x, y = batch
        logits = self(x)
        self.cm += confusion_matrix(logits.argmax(1), y, NUM_CLASSES, IGNORE_INDEX)
        return F.cross_entropy(logits, y, ignore_index=IGNORE_INDEX)

    def validation_step(self, batch, _):
        self.log("val/loss", self._eval_step(batch), sync_dist=True)

    def test_step(self, batch, _):
        self._eval_step(batch)

    def on_validation_epoch_start(self):
        self.cm.zero_()

    on_test_epoch_start = on_validation_epoch_start

    def on_validation_epoch_end(self):
        s = scores(self.cm, CLASSES)
        self.log("val/mIoU", s["mIoU"])
        self.log("val/accuracy", s["accuracy"])

    def configure_optimizers(self):
        hp = self.hparams
        enc = [p for n, p in self.model.named_parameters() if n.startswith("encoder.") and p.requires_grad]
        rest = [p for n, p in self.model.named_parameters() if not n.startswith("encoder.") and p.requires_grad]
        groups = [{"params": rest, "lr": hp.lr}] + ([{"params": enc, "lr": hp.lr_encoder}] if enc else [])
        opt = torch.optim.AdamW(groups, weight_decay=hp.weight_decay)

        def schedule(step):
            if step < hp.warmup_steps:
                return (step + 1) / hp.warmup_steps
            t = (step - hp.warmup_steps) / max(1, hp.total_steps - hp.warmup_steps)
            return 0.5 * (1 + math.cos(math.pi * min(1.0, t)))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, schedule)
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "step"}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "seg_terramind.yaml"))
    ap.add_argument("--name", required=True, help="run name: <data_root>/runs/<name>/")
    ap.add_argument("--freeze-encoder", action="store_true")
    ap.add_argument("--data-root")
    ap.add_argument("--packed-dir", help="default <data_root>/packed")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--limit-train-batches", type=float, default=1.0)
    args = ap.parse_args()

    cfg_data = load_data_config(data_root=args.data_root)
    cfg = yaml.safe_load(Path(args.config).read_text())
    tr = cfg["train"]
    epochs = args.epochs or tr["epochs"]
    packed = Path(args.packed_dir) if args.packed_dir else cfg_data.data_root / "packed"
    run_dir = cfg_data.check_writable_path(cfg_data.data_root / "runs" / args.name)
    run_dir.mkdir(parents=True, exist_ok=True)
    L.seed_everything(tr["seed"], workers=True)
    torch.set_float32_matmul_precision("high")

    workers = int(os.environ.get("SLURM_CPUS_PER_TASK", tr["num_workers"])) - 2
    dl = dict(batch_size=tr["batch_size"], num_workers=max(1, workers), pin_memory=True, persistent_workers=True)
    train_dl = DataLoader(PackedS2LC(packed, "train", augment=True), shuffle=True, drop_last=True, **dl)
    val_dl = DataLoader(PackedS2LC(packed, "val"), **dl)
    test_dl = DataLoader(PackedS2LC(packed, "test"), **dl)

    steps_per_epoch = math.ceil(len(train_dl) * args.limit_train_batches)
    module = SegmentationModule(
        freeze_encoder=args.freeze_encoder, lr=tr["lr"], lr_encoder=tr["lr_encoder"],
        weight_decay=tr["weight_decay"], warmup_steps=int(tr["warmup_epochs"] * steps_per_epoch),
        total_steps=epochs * steps_per_epoch, decoder_channels=cfg["model"]["decoder_channels"],
        head_dropout=cfg["model"]["head_dropout"])
    n_train = sum(p.numel() for p in module.parameters() if p.requires_grad)
    print(f"run {run_dir}\npacked {packed}: train {len(train_dl.dataset)}, val {len(val_dl.dataset)}, "
          f"test {len(test_dl.dataset)} | trainable params {n_train / 1e6:.1f} M | {steps_per_epoch} steps/epoch",
          flush=True)

    ckpt = ModelCheckpoint(dirpath=run_dir / "checkpoints", monitor="val/mIoU", mode="max", save_top_k=1,
                           save_last=True, filename="best", auto_insert_metric_name=False)
    trainer = L.Trainer(accelerator="gpu", devices=1, precision=tr["precision"], max_epochs=epochs,
                        limit_train_batches=args.limit_train_batches,
                        logger=[CSVLogger(run_dir, name="logs"), TensorBoardLogger(run_dir, name="tb")],
                        callbacks=[ckpt, LearningRateMonitor("step")], log_every_n_steps=50,
                        enable_progress_bar=False, gradient_clip_val=tr.get("grad_clip"))
    t0 = time.time()
    trainer.fit(module, train_dl, val_dl)
    train_s = time.time() - t0

    best = ckpt.best_model_path or ckpt.last_model_path
    results = {"run": args.name, "freeze_encoder": args.freeze_encoder, "checkpoint": best,
               "best_val_mIoU": float(ckpt.best_model_score) if ckpt.best_model_score is not None else None,
               "train_hours": round(train_s / 3600, 2), "epochs": epochs, "config": cfg}
    for split, loader in (("val", val_dl), ("test", test_dl)):
        trainer.test(module, loader, ckpt_path=best, verbose=False)
        results[split] = scores(module.cm, CLASSES)
        print(f"{split}: mIoU {results[split]['mIoU']:.4f}, accuracy {results[split]['accuracy']:.4f}", flush=True)
    (run_dir / "metrics.json").write_text(json.dumps(results, indent=2))
    print(f"wrote {run_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
