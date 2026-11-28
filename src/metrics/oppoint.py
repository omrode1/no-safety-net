"""P5: operating-point metrics at a confidence threshold, plus detection flips.

Matching is done ONCE per image on all detections (greedy by score, IoU >= 0.5). Because greedy
matching visits detections in descending score order, removing detections below a threshold never
changes the matches of those above it. So any threshold can be evaluated exactly from one matching:
  TP(t) = matched dets with score >= t;  FP(t) = unmatched, non-ignored dets with score >= t;
  a GT is detected at t iff the det that matched it has score >= t.
LRP (Oksuz et al., TPAMI 2021), tau = 0.5:
  LRP = (sum_TP (1 - IoU) / (1 - tau) + FP + FN) / (TP + FP + FN)   (lower is better; 0 = perfect)
"""
from __future__ import annotations

import numpy as np

from src.metrics.match import match_image

TAU = 0.5


def image_record(det_boxes, det_scores, det_cls, gt_boxes, gt_cls, gt_crowd) -> dict:
    """One-time matching for an image -> everything needed to evaluate any threshold."""
    m = match_image(det_boxes, det_scores, det_cls, gt_boxes, gt_cls, gt_crowd, iou_thr=TAU)
    scores = np.asarray(det_scores, float)
    crowd = np.asarray(gt_crowd, bool) if len(gt_cls) else np.zeros(0, bool)
    # Duplicate: an unmatched det overlapping (IoU >= TAU) a same-class GT that some other det matched.
    dup = np.zeros(len(scores), bool)
    if len(scores) and len(gt_cls):
        from src.metrics.boxes import box_iou

        same = np.asarray(det_cls)[:, None] == np.asarray(gt_cls)[None, :]
        claimed = (box_iou(det_boxes, gt_boxes) >= TAU) & same & m["matched"][None, :]
        dup = (m["gt"] < 0) & ~m["ignored"] & claimed.any(1)
    gt_det_score = np.full(len(gt_cls), -np.inf)
    gt_det_iou = np.zeros(len(gt_cls))
    for d in np.nonzero(m["gt"] >= 0)[0]:
        gt_det_score[m["gt"][d]] = scores[d]
        gt_det_iou[m["gt"][d]] = m["iou"][d]
    return {"score": scores, "tp": m["gt"] >= 0, "ignored": m["ignored"], "iou": m["iou"], "dup": dup,
            "gt_score": gt_det_score[~crowd], "gt_iou": gt_det_iou[~crowd]}


def dupes(rec: dict, t: float) -> int:
    """Duplicate FPs kept at threshold t. The det that claimed the GT always scores higher than its duplicate
    (greedy matching goes by score), so if the duplicate survives t, the claiming det does too."""
    return int((rec["dup"] & (rec["score"] >= t)).sum())


def counts(rec: dict, t: float) -> np.ndarray:
    """[TP, FP, FN, sum_TP(1-IoU)] at threshold t for one image record."""
    keep = rec["score"] >= t
    tp = int((keep & rec["tp"]).sum())
    fp = int((keep & ~rec["tp"] & ~rec["ignored"]).sum())
    det = rec["gt_score"] >= t
    fn = int((~det).sum())
    loc = float((1 - rec["gt_iou"][det]).sum())
    return np.array([tp, fp, fn, loc])


def f1(c: np.ndarray) -> float:
    tp, fp, fn = c[0], c[1], c[2]
    return 2 * tp / (2 * tp + fp + fn) if (tp + fp + fn) else float("nan")


def lrp(c: np.ndarray) -> float:
    tp, fp, fn, loc = c
    n = tp + fp + fn
    return (loc / (1 - TAU) + fp + fn) / n if n else float("nan")


def total_counts(records: list[dict], t: float) -> np.ndarray:
    return np.sum([counts(r, t) for r in records], axis=0) if records else np.zeros(4)


def best_threshold(records: list[dict], grid=None, objective: str = "f1") -> float:
    """Threshold on `grid` maximizing F1 (or minimizing LRP) over the given images."""
    grid = np.round(np.arange(0.05, 0.951, 0.01), 2) if grid is None else grid
    vals = [f1(total_counts(records, t)) if objective == "f1" else -lrp(total_counts(records, t)) for t in grid]
    return float(grid[int(np.nanargmax(vals))])


def flips(ref: dict, q: dict, t_ref: float, t_q: float) -> dict:
    """Per-image GT-level churn: GTs detected by ref at t_ref but missed by q at t_q (lost), and vice versa."""
    a, b = ref["gt_score"] >= t_ref, q["gt_score"] >= t_q
    return {"lost": int((a & ~b).sum()), "gained": int((~a & b).sum()), "n_gt": int(len(a))}
