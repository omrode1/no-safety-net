"""Margin × shift: why does a logit drop cost some models objects and not others?

A FP32 true positive kept at threshold t has margin m = logit(score) - logit(t) >= 0. INT8 shifts its logit by d.
It falls below t when m + d < 0. The share of TPs that cross is the "predicted loss" from score shift alone.
`cross_rate(m, d)` uses the paired values. `swap_rate(m_a, d_b)` combines margins of one model with shifts of another,
assuming independence (every m with every d), to separate "margins are small" from "shifts are large".
"""
from __future__ import annotations

import numpy as np


def logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
    return np.log(p) - np.log1p(-p)


def cross_rate(m, d) -> float:
    """Share of paired (margin, shift) with m + d < 0."""
    m, d = np.asarray(m, float), np.asarray(d, float)
    return float(np.mean(m + d < 0)) if len(m) else float("nan")


def swap_rate(m, d) -> float:
    """P(M + D < 0) for independent M ~ m, D ~ d (all pairs), computed exactly by sorting: O(n log n)."""
    m, d = np.sort(np.asarray(m, float)), np.asarray(d, float)
    if len(m) == 0 or len(d) == 0:
        return float("nan")
    # for each shift d_j, count margins m_i < -d_j
    return float(np.searchsorted(m, -d, side="left").sum() / (len(m) * len(d)))
