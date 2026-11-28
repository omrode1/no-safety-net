"""Paired bootstrap over images (§3.7): resample image indices, recompute the statistic, take percentiles.

"Paired" means FP32 and INT8 values for the same image stay together in every resample, so the CI is
for the *difference*, not for two separate means.
"""
from __future__ import annotations

import numpy as np


def bootstrap_ci(stat, n_items: int, b: int = 1000, seed: int = 0, alpha: float = 0.05) -> dict:
    """stat(idx) -> float, where idx is an int array of resampled item indices (with replacement).
    Returns {"est": stat(all), "lo", "hi"} percentile CI. NaN resamples are dropped."""
    rng = np.random.default_rng(seed)
    est = float(stat(np.arange(n_items)))
    vals = np.array([stat(rng.integers(0, n_items, n_items)) for _ in range(b)], float)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return {"est": est, "lo": float("nan"), "hi": float("nan")}
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"est": est, "lo": float(lo), "hi": float(hi)}


def mean_ci(per_item: np.ndarray, **kw) -> dict:
    """CI of the mean of per-item values (NaN items ignored)."""
    v = np.asarray(per_item, float)
    return bootstrap_ci(lambda i: np.nanmean(v[i]) if np.isfinite(v[i]).any() else np.nan, len(v), **kw)


def grouped_mean_ci(values: np.ndarray, groups: np.ndarray, **kw) -> dict:
    """CI of the mean over individual values (e.g. GT objects) when resampling whole groups (images).
    Objects in one image are not independent, so resampling must happen at the image level."""
    values, groups = np.asarray(values, float), np.asarray(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    sums = np.bincount(inv, weights=np.nan_to_num(values), minlength=len(uniq))
    cnts = np.bincount(inv, weights=np.isfinite(values).astype(float), minlength=len(uniq))

    def stat(i):
        c = cnts[i].sum()
        return sums[i].sum() / c if c else np.nan

    return bootstrap_ci(stat, len(uniq), **kw)
