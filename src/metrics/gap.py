"""P2: per-object score gap (Sun et al., ICML 2021).

For each (non-crowd) ground-truth object of class c: among the predictions overlapping it with
IoU > iou_thr, take the scores for class c; gap = top-1 minus top-2. A one-to-one head only avoids
duplicates if this gap stays large. With a single overlapping prediction, top-2 is 0; with none, all NaN.
"""
from __future__ import annotations

import numpy as np

from src.metrics.boxes import box_iou


def score_gaps(pred_boxes, pred_scores, gt_boxes, gt_cls, gt_crowd=None, iou_thr: float = 0.5) -> dict:
    """pred_scores: (N, C) per-class scores (candidates), or (N,) with pred_cls given via a one-hot (N, C).
    Returns per non-crowd GT: top1, top2, gap, n_overlap (number of overlapping predictions)."""
    gt_boxes = np.asarray(gt_boxes, float).reshape(-1, 4)
    gt_cls = np.asarray(gt_cls, int)
    keep = np.ones(len(gt_boxes), bool) if gt_crowd is None else ~np.asarray(gt_crowd, bool)
    gt_boxes, gt_cls = gt_boxes[keep], gt_cls[keep]
    s = np.asarray(pred_scores, float)
    n = len(gt_boxes)
    top1, top2, cnt = np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, int)
    if n == 0 or len(s) == 0:
        return {"top1": top1, "top2": top2, "gap": top1 - top2, "n_overlap": cnt}
    ov = box_iou(np.asarray(pred_boxes, float), gt_boxes) > iou_thr  # (N, G)
    for g in range(n):
        v = np.sort(s[ov[:, g], gt_cls[g]])[::-1]
        cnt[g] = len(v)
        if len(v):
            top1[g] = v[0]
            top2[g] = v[1] if len(v) > 1 else 0.0
    return {"top1": top1, "top2": top2, "gap": top1 - top2, "n_overlap": cnt}


def dets_as_class_scores(scores, cls, n_classes: int = 80) -> np.ndarray:
    """Final detections (score, class) -> (N, C) matrix with the score in its class column, 0 elsewhere,
    so post-NMS / post-top-k gaps use the same function as candidates."""
    m = np.zeros((len(scores), n_classes))
    m[np.arange(len(scores)), np.asarray(cls, int)] = scores
    return m
