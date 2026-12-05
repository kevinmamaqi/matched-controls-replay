"""Image-level segmentation metrics inside the FOV: Dice, AUPR, clDice, sensitivity, specificity."""

from __future__ import annotations

import numpy as np
from skimage.morphology import skeletonize
from sklearn.metrics import average_precision_score

EPS = 1e-8


def _flat_in_fov(arr: np.ndarray, fov: np.ndarray) -> np.ndarray:
    return arr[fov > 0]


def dice(pred: np.ndarray, gt: np.ndarray, fov: np.ndarray) -> float:
    p = _flat_in_fov(pred, fov).astype(bool)
    g = _flat_in_fov(gt, fov).astype(bool)
    inter = np.logical_and(p, g).sum()
    return float((2.0 * inter + EPS) / (p.sum() + g.sum() + EPS))


def sensitivity(pred: np.ndarray, gt: np.ndarray, fov: np.ndarray) -> float:
    p = _flat_in_fov(pred, fov).astype(bool)
    g = _flat_in_fov(gt, fov).astype(bool)
    return float((np.logical_and(p, g).sum() + EPS) / (g.sum() + EPS))


def specificity(pred: np.ndarray, gt: np.ndarray, fov: np.ndarray) -> float:
    p = _flat_in_fov(pred, fov).astype(bool)
    g = _flat_in_fov(gt, fov).astype(bool)
    tn = np.logical_and(~p, ~g).sum()
    return float((tn + EPS) / ((~g).sum() + EPS))


def aupr(prob: np.ndarray, gt: np.ndarray, fov: np.ndarray) -> float:
    y = _flat_in_fov(gt, fov).astype(np.uint8)
    s = _flat_in_fov(prob, fov).astype(np.float32)
    if y.sum() == 0:
        return float("nan")
    return float(average_precision_score(y, s))


def _cl_score(v: np.ndarray, s: np.ndarray) -> float:
    return float((np.logical_and(v, s).sum() + EPS) / (s.sum() + EPS))


def cldice(pred: np.ndarray, gt: np.ndarray, fov: np.ndarray) -> float:
    """clDice (Shit et al., 2021): harmonic mean of topology precision and sensitivity."""
    p = np.logical_and(pred.astype(bool), fov > 0)
    g = np.logical_and(gt.astype(bool), fov > 0)
    if g.sum() == 0:
        return float("nan")
    sp = skeletonize(p)
    sg = skeletonize(g)
    tprec = _cl_score(g, sp)
    tsens = _cl_score(p, sg)
    return float(2.0 * tprec * tsens / (tprec + tsens + EPS))


def evaluate_image(prob: np.ndarray, gt: np.ndarray, fov: np.ndarray, threshold: float) -> dict:
    pred = (prob >= threshold).astype(np.uint8)
    return {
        "dice": dice(pred, gt, fov),
        "aupr": aupr(prob, gt, fov),
        "cldice": cldice(pred, gt, fov),
        "sensitivity": sensitivity(pred, gt, fov),
        "specificity": specificity(pred, gt, fov),
        "threshold": float(threshold),
        "vessel_fraction": float(gt[fov > 0].mean()),
    }
