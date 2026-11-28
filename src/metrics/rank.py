"""P3: rank agreement between reference (FP32) and quantized scores within one image.

Scores are per-anchor max-class scores. Kendall tau-b is computed over the reference's top-k anchors
(where both values are always stored); top-k Jaccard compares each precision's own top-k sets.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import kendalltau

from src.metrics.drift import lookup


def topk(anchor, score, k: int) -> np.ndarray:
    order = np.argsort(-np.asarray(score), kind="stable")[:k]
    return np.asarray(anchor)[order]


def kendall_topk(ref_anchor, ref_score, q_anchor, q_score, k: int = 100) -> float:
    a = topk(ref_anchor, ref_score, k)
    if len(a) < 2:
        return float("nan")
    r = np.asarray(ref_score)[lookup(np.asarray(ref_anchor), a)]
    q = np.asarray(q_score)[lookup(np.asarray(q_anchor), a)]
    t = kendalltau(r, q).statistic
    return float(t)


def topk_jaccard(ref_anchor, ref_score, q_anchor, q_score, k: int = 10) -> float:
    a, b = set(topk(ref_anchor, ref_score, k).tolist()), set(topk(q_anchor, q_score, k).tolist())
    return len(a & b) / len(a | b) if (a | b) else float("nan")
