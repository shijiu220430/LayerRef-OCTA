"""Pooled segmentation evaluation metrics (IoU and Dice)."""
from __future__ import annotations

import numpy as np


class SegmentationMeter:
    """Accumulates global confusion counts across a dataset split."""

    def __init__(self, num_classes: int = 4):
        self.num_classes = num_classes
        self.tp = np.zeros(num_classes, dtype=np.float64)
        self.fp = np.zeros(num_classes, dtype=np.float64)
        self.fn = np.zeros(num_classes, dtype=np.float64)

    def update(self, pred: np.ndarray, gt: np.ndarray) -> None:
        for cls in range(self.num_classes):
            pred_cls = pred == cls
            gt_cls = gt == cls
            self.tp[cls] += float(np.logical_and(pred_cls, gt_cls).sum())
            self.fp[cls] += float(np.logical_and(pred_cls, ~gt_cls).sum())
            self.fn[cls] += float(np.logical_and(~pred_cls, gt_cls).sum())

    def compute(self, eps: float = 1e-8) -> dict[str, float | list[float]]:
        ious = self.tp / (self.tp + self.fp + self.fn + eps)
        dices = 2.0 * self.tp / (2.0 * self.tp + self.fp + self.fn + eps)
        return {
            'mIoU': float(np.mean(ious)),
            'mDice': float(np.mean(dices)),
            'per_class_IoU': [float(x) for x in ious],
            'per_class_Dice': [float(x) for x in dices],
        }


def compute_metrics(
    pred: np.ndarray, gt: np.ndarray, num_classes: int = 4
) -> dict[str, float | list[float]]:
    """Compute pooled per-class IoU/Dice and unweighted means for an array."""
    meter = SegmentationMeter(num_classes=num_classes)
    meter.update(pred, gt)
    return meter.compute()
