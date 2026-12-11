Values: estimate [95% bootstrap CI over images], seeds averaged per image. `*` = CI excludes 0.
o2m = one-to-many head + NMS; o2o = one-to-one NMS-free head. Δ = INT8 − FP32 (paired).

**FP32 TIDE (dAP):** o2m: Dupe 0.75, Bkg 5.01, Loc 4.50; o2o: Dupe 1.22, Bkg 4.95, Loc 4.35

## int8_minmax_n512_s8_real  (configs: int8_minmax_n512_s8_s0_real, int8_minmax_n512_s8_s1_real, int8_minmax_n512_s8_s2_real)

| | NMS head (o2m) | NMS-free head (o2o) |
|---|---|---|
| ΔAP (mean over seeds) | -2.64 | -2.56 |
| ΔTIDE Dupe (dAP) | -0.50 | -0.69 |
| ΔTIDE Bkg (dAP) | -1.01 | -1.05 |
| ΔTIDE Cls (dAP) | -0.61 | -0.32 |
| ΔTIDE Loc (dAP) | -0.55 | -0.55 |
| ΔTIDE Miss (dAP) | -0.45 | -0.60 |
| ΔTIDE FalsePos (dAP) | +0.99 | +0.81 |
| FP32 threshold (split A) | 0.29 | 0.25 |
| **P1 box drift (FP32 anchors with score >= 0.1)** | | |
| mean IoU(FP32 box, INT8 box) | 0.934 [0.932, 0.937] * | 0.940 [0.937, 0.942] * |
| fraction with IoU < 0.9 | 0.141 [0.130, 0.152] * | 0.130 [0.118, 0.144] * |
| **P2 score gap and duplicates** | | |
| gap before NMS/top-k: FP32 | 0.022 [0.021, 0.024] * | 0.444 [0.428, 0.461] * |
| gap before NMS/top-k: INT8 | 0.032 [0.030, 0.033] * | 0.394 [0.378, 0.410] * |
| Δgap before NMS/top-k | +0.009 [+0.008, +0.010] * | -0.050 [-0.055, -0.046] * |
| Δ top-2 score before NMS/top-k | -0.002 [-0.005, +0.001] | -0.005 [-0.007, -0.003] * |
| Δgap after NMS/top-k (final dets) | -0.002 [-0.006, +0.001] | -0.051 [-0.056, -0.046] * |
| Δ duplicates per image at FP32 threshold | +0.115 [+0.072, +0.156] * | -0.065 [-0.121, -0.016] * |
| **P3 rank agreement** | | |
| Kendall τ, FP32 top-100 | 0.643 [0.633, 0.654] * | 0.421 [0.410, 0.431] * |
| Kendall τ, FP32 anchors with score >= 0.05 (control) | 0.656 [0.639, 0.671] * | 0.565 [0.541, 0.589] * |
| anchors with FP32 score >= 0.05 per image | 92.7 [85.1, 100.0] * | 14.2 [12.8, 15.6] * |
| top-10 Jaccard | 0.653 [0.630, 0.674] * | 0.506 [0.491, 0.522] * |
| top-100 Jaccard | 0.652 [0.639, 0.664] * | 0.478 [0.469, 0.489] * |
| **P4 calibration at FP32 threshold (split B)** | | |
| ΔD-ECE | -0.0018 [-0.0149, +0.0119] | +0.0212 [+0.0069, +0.0377] * |
| ΔLaECE₀ | +0.0039 [-0.0080, +0.0159] | +0.0110 [-0.0027, +0.0251] |
| **P5 operating point (split B)** | | |
| ΔF1 at FP32 threshold | -0.0204 [-0.0282, -0.0124] * | -0.0154 [-0.0250, -0.0071] * |
| ΔLRP at FP32 threshold (lower=better) | +0.0288 [+0.0219, +0.0355] * | +0.0165 [+0.0098, +0.0236] * |
| ΔF1 at INT8's own re-tuned threshold | -0.0187 [-0.0266, -0.0112] * | -0.0117 [-0.0212, -0.0027] * |
| GTs lost (detected by FP32, missed by INT8) | 0.029 [0.022, 0.036] * | 0.057 [0.046, 0.070] * |
| GTs gained | 0.028 [0.023, 0.036] * | 0.021 [0.016, 0.027] * |
