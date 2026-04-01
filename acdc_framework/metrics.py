from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt

from .settings import FOREGROUND_LABELS


def dice_score(pred: np.ndarray, target: np.ndarray) -> float:
    pred = pred.astype(bool)
    target = target.astype(bool)
    denom = pred.sum() + target.sum()
    if denom == 0:
        return 1.0
    return float(2.0 * np.logical_and(pred, target).sum() / denom)


def _surface_distances(mask_a: np.ndarray, mask_b: np.ndarray, spacing=(1.0, 1.0, 1.0)) -> np.ndarray:
    if not np.any(mask_a) and not np.any(mask_b):
        return np.asarray([0.0], dtype=np.float32)
    if not np.any(mask_a) or not np.any(mask_b):
        return np.asarray([np.inf], dtype=np.float32)

    border_a = np.logical_xor(mask_a, binary_erosion(mask_a))
    border_b = np.logical_xor(mask_b, binary_erosion(mask_b))
    dt_a = distance_transform_edt(~border_a, sampling=spacing)
    dt_b = distance_transform_edt(~border_b, sampling=spacing)
    return np.concatenate([dt_b[border_a], dt_a[border_b]]).astype(np.float32)


def hd95_score(pred: np.ndarray, target: np.ndarray, spacing=(1.0, 1.0, 1.0)) -> float:
    distances = _surface_distances(pred.astype(bool), target.astype(bool), spacing=spacing)
    if np.isinf(distances).any():
        return float("inf")
    return float(np.percentile(distances, 95))


def evaluate_multiclass(pred: np.ndarray, target: np.ndarray) -> Dict[str, object]:
    class_metrics: Dict[str, Dict[str, float]] = {}
    dice_values: List[float] = []
    hd95_values: List[float] = []

    for cls in FOREGROUND_LABELS:
        pred_cls = pred == cls
        target_cls = target == cls
        cls_dice = dice_score(pred_cls, target_cls)
        cls_hd95 = hd95_score(pred_cls, target_cls)
        class_metrics[str(cls)] = {"dice": cls_dice, "hd95": cls_hd95}
        dice_values.append(cls_dice)
        hd95_values.append(cls_hd95)

    return {
        "per_class": class_metrics,
        "mean_dice": float(np.mean(dice_values)),
        "mean_hd95": float(np.mean(hd95_values)),
    }


def save_metrics_report(metrics: Dict[str, object], path: str | Path) -> None:
    Path(path).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
