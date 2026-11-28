"""P4: detection calibration error, following Kuzucu et al. (ECCV 2024) and Küppers et al. (D-ECE).

ECE with equal-width bins over [0, 1]: sum_b |B_b|/N * |mean(conf_b) - mean(target_b)|, computed per
class and averaged over classes that have detections (class-averaged, as in LaECE).
- D-ECE target: 1 if the detection is a TP at IoU >= 0.5, else 0.
- LaECE_0 target: IoU with the matched GT, where matching accepts any IoU > 0 ("_0"), else 0.
  So a detection's confidence should equal its expected localisation quality.
Both are evaluated only on detections kept at the operating threshold (Kuzucu: model-specific
thresholds), with crowd-ignored detections removed by the caller.
"""
from __future__ import annotations

import numpy as np


def ece(conf, target, n_bins: int = 25) -> float:
    conf, target = np.asarray(conf, float), np.asarray(target, float)
    if len(conf) == 0:
        return float("nan")
    b = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    tot = 0.0
    for k in np.unique(b):
        m = b == k
        tot += m.sum() * abs(conf[m].mean() - target[m].mean())
    return tot / len(conf)


def class_averaged_ece(conf, target, cls, n_bins: int = 25) -> float:
    conf, target, cls = np.asarray(conf, float), np.asarray(target, float), np.asarray(cls)
    vals = [ece(conf[cls == c], target[cls == c], n_bins) for c in np.unique(cls)]
    return float(np.mean(vals)) if vals else float("nan")
