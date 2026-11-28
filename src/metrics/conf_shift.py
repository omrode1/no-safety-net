"""Threshold-free confidence shift (P2/P4 follow-up).

For each non-crowd GT of class c, find the reference (FP32) prediction that is its top-1 for class c
among candidates with IoU > iou_thr, and the runner-up (top-2). Then read the quantized logit for
class c at those SAME anchors. Δlogit = quantized − reference. This asks directly whether the primary
prediction loses confidence, with no threshold and no matching of quantized outputs.
"""
from __future__ import annotations

import numpy as np

from src.metrics.boxes import box_iou
from src.metrics.drift import lookup


def gt_anchor_logit_shift(ref_anchor, ref_box, ref_logits, q_anchor, q_logits, gt_boxes, gt_cls, gt_crowd=None,
                          iou_thr: float = 0.5) -> dict:
    """ref_box: reference candidate boxes in the same coordinates as gt_boxes.
    Returns per non-crowd GT: d_top1, d_top2 (NaN when that rank does not exist), ref_top1 (reference logit)."""
    gt_boxes = np.asarray(gt_boxes, float).reshape(-1, 4)
    gt_cls = np.asarray(gt_cls, int)
    keep = np.ones(len(gt_boxes), bool) if gt_crowd is None else ~np.asarray(gt_crowd, bool)
    gt_boxes, gt_cls = gt_boxes[keep], gt_cls[keep]
    n = len(gt_boxes)
    d1, d2, r1 = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    if n == 0 or len(ref_anchor) == 0:
        return {"d_top1": d1, "d_top2": d2, "ref_top1": r1}
    ref_anchor, q_anchor = np.asarray(ref_anchor), np.asarray(q_anchor)
    ref_logits, q_logits = np.asarray(ref_logits, float), np.asarray(q_logits, float)
    ov = box_iou(np.asarray(ref_box, float), gt_boxes) > iou_thr
    for g in range(n):
        idx = np.nonzero(ov[:, g])[0]
        if len(idx) == 0:
            continue
        c = gt_cls[g]
        order = idx[np.argsort(-ref_logits[idx, c], kind="stable")]
        qpos = lookup(q_anchor, ref_anchor[order[:2]])
        r1[g] = ref_logits[order[0], c]
        d1[g] = q_logits[qpos[0], c] - ref_logits[order[0], c]
        if len(order) > 1:
            d2[g] = q_logits[qpos[1], c] - ref_logits[order[1], c]
    return {"d_top1": d1, "d_top2": d2, "ref_top1": r1}
