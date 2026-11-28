"""Isotonic (monotone non-decreasing) regression by pool-adjacent-violators, in NumPy.

Used for label-free score alignment: fit g(INT8 score) ~ FP32 score on paired detections, so the
FP32-tuned threshold can be reused on INT8 outputs. No sklearn dependency (CI stays light).
"""
from __future__ import annotations

import numpy as np


class Isotonic:
    def __init__(self):
        self.x_ = self.y_ = None

    def fit(self, x, y, w=None) -> "Isotonic":
        x, y = np.asarray(x, float), np.asarray(y, float)
        w = np.ones_like(x) if w is None else np.asarray(w, float)
        o = np.argsort(x, kind="stable")
        x, y, w = x[o], y[o], w[o]
        # PAV on blocks: each block keeps (weighted mean, weight, x_lo, x_hi)
        mean, wt, lo, hi = [], [], [], []
        for xi, yi, wi in zip(x, y, w):
            mean.append(yi); wt.append(wi); lo.append(xi); hi.append(xi)
            while len(mean) > 1 and mean[-2] > mean[-1]:
                m2, w2, h2 = mean.pop(), wt.pop(), hi.pop()
                lo.pop()
                tot = wt[-1] + w2
                mean[-1] = (mean[-1] * wt[-1] + m2 * w2) / tot
                wt[-1] = tot
                hi[-1] = h2
        # Represent as a piecewise-linear interpolant through block ends (steps at block boundaries)
        xs, ys = [], []
        for m, a, b in zip(mean, lo, hi):
            xs += [a, b]
            ys += [m, m]
        self.x_, self.y_ = np.array(xs), np.array(ys)
        return self

    def predict(self, x) -> np.ndarray:
        """Inside the fitted range: the isotonic fit. Outside it: continue with slope 1 from the end value,
        g(x) = g(edge) + (x - edge). Clamping instead would flatten every score beyond the fitted range, so even an
        identity fit would change unseen scores (the FP32-vs-itself check caught exactly that)."""
        x = np.asarray(x, float)
        if self.x_ is None or len(self.x_) == 0:
            return x
        y = np.interp(x, self.x_, self.y_)
        lo, hi = self.x_[0], self.x_[-1]
        y = np.where(x < lo, self.y_[0] + (x - lo), y)
        return np.where(x > hi, self.y_[-1] + (x - hi), y)
