"""Segmentation metrics from a confusion matrix (rows = target class, columns = predicted class)."""
from __future__ import annotations

import torch


def confusion_matrix(pred: torch.Tensor, target: torch.Tensor, num_classes: int,
                     ignore_index: int | None = None) -> torch.Tensor:
    """(C, C) int64 counts; target pixels equal to `ignore_index` (or outside 0..C-1) are skipped."""
    pred, target = pred.reshape(-1).long(), target.reshape(-1).long()
    keep = (target >= 0) & (target < num_classes)
    if ignore_index is not None:
        keep &= target != ignore_index
    pred = pred[keep].clamp(0, num_classes - 1)
    return torch.bincount(target[keep] * num_classes + pred, minlength=num_classes ** 2).view(num_classes, num_classes)


def scores(cm: torch.Tensor, class_names: tuple[str, ...] | None = None) -> dict:
    """mIoU over classes that occur in target or prediction, per-class IoU (NaN if absent) and overall accuracy."""
    cm = cm.double()
    tp = cm.diag()
    union = cm.sum(0) + cm.sum(1) - tp
    iou = torch.where(union > 0, tp / union.clamp(min=1), torch.full_like(tp, float("nan")))
    present = union > 0
    out = {
        "mIoU": float(iou[present].mean()) if present.any() else float("nan"),
        "accuracy": float(tp.sum() / cm.sum().clamp(min=1)),
        "pixels": int(cm.sum()),
    }
    names = class_names or tuple(str(i) for i in range(len(iou)))
    out["iou"] = {n: float(v) for n, v in zip(names, iou)}
    return out
