"""P1: box drift. IoU between the reference (FP32) box and the quantized box at the SAME anchor index.

Only anchors the reference model actually cares about are used (max class score >= min_score);
otherwise thousands of background anchors with meaningless boxes would dominate the average.
"""
from __future__ import annotations

import numpy as np

from src.metrics.boxes import paired_iou


def lookup(anchors_sorted: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Positions of `query` anchors inside sorted `anchors_sorted`. Raises if any is missing:
    the quantized dump must contain every reference anchor (dump.py stores the union)."""
    pos = np.searchsorted(anchors_sorted, query)
    pos = np.clip(pos, 0, max(len(anchors_sorted) - 1, 0))
    if len(query) and (len(anchors_sorted) == 0 or not np.array_equal(anchors_sorted[pos], query)):
        raise KeyError("quantized dump is missing reference anchors")
    return pos


def anchor_drift(ref_anchor, ref_box, ref_maxscore, q_anchor, q_box, min_score: float = 0.1) -> np.ndarray:
    """IoU(ref box, quantized box) for every reference anchor with max score >= min_score."""
    keep = np.asarray(ref_maxscore) >= min_score
    a = np.asarray(ref_anchor)[keep]
    pos = lookup(np.asarray(q_anchor), a)
    return paired_iou(np.asarray(ref_box)[keep], np.asarray(q_box)[pos])
