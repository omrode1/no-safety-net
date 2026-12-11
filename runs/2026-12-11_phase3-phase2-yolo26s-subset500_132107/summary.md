Values: estimate [95% bootstrap CI over images], seeds averaged per image. `*` = CI excludes 0.
o2m = one-to-many head + NMS; o2o = one-to-one NMS-free head. Δ = INT8 − FP32 (paired).

**FP32 TIDE (dAP):** o2m: Dupe 0.75, Bkg 5.01, Loc 4.50; o2o: Dupe 1.22, Bkg 4.95, Loc 4.35

## int8_minmax_n512_s8_ncout_real  (configs: int8_minmax_n512_s8_ncout_s0_real, int8_minmax_n512_s8_ncout_s1_real, int8_minmax_n512_s8_ncout_s2_real)

| | NMS head (o2m) | NMS-free head (o2o) |
|---|---|---|
| ΔAP (mean over seeds) | -1.49 | -1.15 |
| ΔTIDE Dupe (dAP) | +0.01 | -0.05 |
| ΔTIDE Bkg (dAP) | +0.11 | -0.47 |
| ΔTIDE Cls (dAP) | +0.00 | +0.15 |
| ΔTIDE Loc (dAP) | -0.25 | -0.14 |
| ΔTIDE Miss (dAP) | +0.05 | +0.04 |
| ΔTIDE FalsePos (dAP) | +1.28 | +1.09 |
| FP32 threshold (split A) | 0.29 | 0.25 |
| **P1 box drift (FP32 anchors with score >= 0.1)** | | |
| mean IoU(FP32 box, INT8 box) | 0.957 [0.955, 0.959] * | 0.963 [0.961, 0.964] * |
| fraction with IoU < 0.9 | 0.059 [0.053, 0.066] * | 0.047 [0.039, 0.055] * |
| **P2 score gap and duplicates** | | |
| gap before NMS/top-k: FP32 | 0.022 [0.021, 0.024] * | 0.442 [0.426, 0.459] * |
| gap before NMS/top-k: INT8 | 0.027 [0.025, 0.028] * | 0.411 [0.396, 0.427] * |
| Δgap before NMS/top-k | +0.004 [+0.003, +0.005] * | -0.032 [-0.035, -0.028] * |
| Δ top-2 score before NMS/top-k | -0.006 [-0.008, -0.004] * | -0.003 [-0.005, -0.001] * |
| Δgap after NMS/top-k (final dets) | -0.005 [-0.008, -0.003] * | -0.032 [-0.036, -0.029] * |
| Δ duplicates per image at FP32 threshold | +0.029 [-0.001, +0.056] | -0.044 [-0.093, -0.001] * |
| **P3 rank agreement** | | |
| Kendall τ, FP32 top-100 | 0.734 [0.726, 0.743] * | 0.555 [0.545, 0.564] * |
| Kendall τ, FP32 anchors with score >= 0.05 (control) | 0.745 [0.732, 0.757] * | 0.661 [0.637, 0.684] * |
| anchors with FP32 score >= 0.05 per image | 92.7 [85.1, 100.0] * | 14.2 [12.8, 15.6] * |
| top-10 Jaccard | 0.753 [0.735, 0.771] * | 0.632 [0.618, 0.648] * |
| top-100 Jaccard | 0.758 [0.748, 0.768] * | 0.619 [0.610, 0.628] * |
| **P4 calibration at FP32 threshold (split B)** | | |
| ΔD-ECE | +0.0008 [-0.0123, +0.0158] | +0.0193 [+0.0064, +0.0325] * |
| ΔLaECE₀ | +0.0020 [-0.0095, +0.0155] | +0.0097 [-0.0033, +0.0207] |
| **P5 operating point (split B)** | | |
| ΔF1 at FP32 threshold | -0.0075 [-0.0144, -0.0001] * | -0.0062 [-0.0149, +0.0009] |
| ΔLRP at FP32 threshold (lower=better) | +0.0124 [+0.0061, +0.0180] * | +0.0045 [-0.0012, +0.0106] |
| ΔF1 at INT8's own re-tuned threshold | -0.0077 [-0.0149, -0.0003] * | -0.0074 [-0.0159, +0.0008] |
| GTs lost (detected by FP32, missed by INT8) | 0.019 [0.014, 0.024] * | 0.038 [0.031, 0.046] * |
| GTs gained | 0.016 [0.012, 0.022] * | 0.016 [0.012, 0.021] * |
