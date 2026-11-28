"""Greedy detection-to-ground-truth matching, COCO style (one image, class-aware).

Detections are visited in descending score order; each takes the unmatched GT of the same class
with the highest IoU, if that IoU >= iou_thr. Crowd GTs are not matchable targets; a detection whose
best overlap is a crowd region (IoU >= iou_thr) and that matched nothing else is marked `ignored`,
so it counts neither as TP nor FP (as in COCO eval).
"""
from __future__ import annotations

import numpy as np

from src.metrics.boxes import box_iou


def match_image(det_boxes, det_scores, det_cls, gt_boxes, gt_cls, gt_crowd=None, iou_thr: float = 0.5) -> dict:
    """Returns dict with, per detection: gt (matched GT index or -1), iou (IoU with matched GT, else 0),
    ignored (bool); and per GT: matched (bool). Arrays are in the input order of detections / GTs."""
    det_boxes = np.asarray(det_boxes, float).reshape(-1, 4)
    gt_boxes = np.asarray(gt_boxes, float).reshape(-1, 4)
    nd, ng = len(det_boxes), len(gt_boxes)
    det_cls, gt_cls = np.asarray(det_cls), np.asarray(gt_cls)
    crowd = np.zeros(ng, bool) if gt_crowd is None else np.asarray(gt_crowd, bool)
    gt_idx = np.full(nd, -1)
    iou_out = np.zeros(nd)
    ignored = np.zeros(nd, bool)
    gt_used = np.zeros(ng, bool)
    if nd == 0:
        return {"gt": gt_idx, "iou": iou_out, "ignored": ignored, "matched": gt_used & ~crowd}
    ious = box_iou(det_boxes, gt_boxes) if ng else np.zeros((nd, 0))
    for d in np.argsort(-np.asarray(det_scores), kind="stable"):
        same = gt_cls == det_cls[d]
        cand = same & ~crowd & ~gt_used
        if cand.any():
            masked = np.where(cand, ious[d], -1.0)
            g = int(np.argmax(masked))
            if masked[g] >= iou_thr:
                gt_idx[d], iou_out[d], gt_used[g] = g, ious[d, g], True
                continue
        if (same & crowd).any() and ious[d][same & crowd].max() >= iou_thr:
            ignored[d] = True
    return {"gt": gt_idx, "iou": iou_out, "ignored": ignored, "matched": gt_used}
