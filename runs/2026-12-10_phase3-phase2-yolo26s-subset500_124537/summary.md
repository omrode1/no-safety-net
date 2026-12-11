Values: estimate [95% bootstrap CI over images], seeds averaged per image. `*` = CI excludes 0.
o2m = one-to-many head + NMS; o2o = one-to-one NMS-free head. Δ = INT8 − FP32 (paired).

**FP32 TIDE (dAP):** o2m: Dupe 0.75, Bkg 5.01, Loc 4.50; o2o: Dupe 1.22, Bkg 4.95, Loc 4.35

## int8_minmax_n512_s8sym_emu  (configs: int8_minmax_n512_s8sym_s0_emu, int8_minmax_n512_s8sym_s1_emu, int8_minmax_n512_s8sym_s2_emu)

| | NMS head (o2m) | NMS-free head (o2o) |
|---|---|---|
| ΔAP (mean over seeds) | -6.83 | -6.57 |
| ΔTIDE Dupe (dAP) | -0.75 | -1.22 |
| ΔTIDE Bkg (dAP) | -1.69 | -1.59 |
| ΔTIDE Cls (dAP) | -0.62 | -0.34 |
| ΔTIDE Loc (dAP) | -0.98 | -1.22 |
| ΔTIDE Miss (dAP) | -0.56 | -0.74 |
| ΔTIDE FalsePos (dAP) | +2.35 | +2.18 |
| FP32 threshold (split A) | 0.29 | 0.25 |
| **P1 box drift (FP32 anchors with score >= 0.1)** | | |
| mean IoU(FP32 box, INT8 box) | 0.898 [0.894, 0.902] * | 0.908 [0.904, 0.911] * |
| fraction with IoU < 0.9 | 0.296 [0.279, 0.313] * | 0.294 [0.275, 0.314] * |
| **P2 score gap and duplicates** | | |
| gap before NMS/top-k: FP32 | 0.022 [0.021, 0.024] * | 0.445 [0.429, 0.463] * |
| gap before NMS/top-k: INT8 | 0.036 [0.034, 0.038] * | 0.320 [0.305, 0.335] * |
| Δgap before NMS/top-k | +0.014 [+0.012, +0.015] * | -0.125 [-0.133, -0.119] * |
| Δ top-2 score before NMS/top-k | -0.094 [-0.101, -0.088] * | -0.016 [-0.018, -0.013] * |
| Δgap after NMS/top-k (final dets) | -0.084 [-0.091, -0.078] * | -0.128 [-0.135, -0.121] * |
| Δ duplicates per image at FP32 threshold | +0.055 [-0.003, +0.113] | -0.160 [-0.227, -0.099] * |
| **P3 rank agreement** | | |
| Kendall τ, FP32 top-100 | 0.526 [0.513, 0.539] * | 0.320 [0.309, 0.330] * |
| Kendall τ, FP32 anchors with score >= 0.05 (control) | 0.546 [0.530, 0.563] * | 0.455 [0.428, 0.482] * |
| anchors with FP32 score >= 0.05 per image | 92.7 [85.1, 100.0] * | 14.2 [12.8, 15.6] * |
| top-10 Jaccard | 0.526 [0.500, 0.549] * | 0.389 [0.374, 0.404] * |
| top-100 Jaccard | 0.547 [0.534, 0.561] * | 0.352 [0.342, 0.363] * |
| **P4 calibration at FP32 threshold (split B)** | | |
| ΔD-ECE | +0.0011 [-0.0078, +0.0295] | +0.0613 [+0.0450, +0.0896] * |
| ΔLaECE₀ | -0.0100 [-0.0214, +0.0152] | +0.0454 [+0.0274, +0.0712] * |
| **P5 operating point (split B)** | | |
| ΔF1 at FP32 threshold | -0.0506 [-0.0646, -0.0386] * | -0.0658 [-0.0817, -0.0524] * |
| ΔLRP at FP32 threshold (lower=better) | +0.0544 [+0.0449, +0.0648] * | +0.0551 [+0.0452, +0.0669] * |
| ΔF1 at INT8's own re-tuned threshold | -0.0460 [-0.0585, -0.0340] * | -0.0536 [-0.0689, -0.0396] * |
| GTs lost (detected by FP32, missed by INT8) | 0.093 [0.079, 0.110] * | 0.136 [0.120, 0.152] * |
| GTs gained | 0.016 [0.011, 0.022] * | 0.012 [0.009, 0.016] * |

## int8_minmax_n512_s8sym_trt  (configs: int8_minmax_n512_s8sym_s0_trt, int8_minmax_n512_s8sym_s1_trt, int8_minmax_n512_s8sym_s2_trt)

| | NMS head (o2m) | NMS-free head (o2o) |
|---|---|---|
| ΔAP (mean over seeds) | -4.78 | -4.59 |
| ΔTIDE Dupe (dAP) | -0.75 | -1.19 |
| ΔTIDE Bkg (dAP) | -1.26 | -1.03 |
| ΔTIDE Cls (dAP) | -0.58 | -0.63 |
| ΔTIDE Loc (dAP) | -1.12 | -1.19 |
| ΔTIDE Miss (dAP) | -1.03 | -0.75 |
| ΔTIDE FalsePos (dAP) | +1.27 | +0.60 |
| FP32 threshold (split A) | 0.29 | 0.25 |
| **P1 box drift (FP32 anchors with score >= 0.1)** | | |
| mean IoU(FP32 box, INT8 box) | 0.916 [0.913, 0.919] * | 0.928 [0.925, 0.930] * |
| fraction with IoU < 0.9 | 0.211 [0.198, 0.225] * | 0.186 [0.171, 0.202] * |
| **P2 score gap and duplicates** | | |
| gap before NMS/top-k: FP32 | 0.022 [0.021, 0.024] * | 0.443 [0.427, 0.461] * |
| gap before NMS/top-k: INT8 | 0.036 [0.034, 0.038] * | 0.335 [0.321, 0.350] * |
| Δgap before NMS/top-k | +0.014 [+0.012, +0.015] * | -0.108 [-0.114, -0.103] * |
| Δ top-2 score before NMS/top-k | -0.078 [-0.083, -0.073] * | -0.016 [-0.019, -0.013] * |
| Δgap after NMS/top-k (final dets) | -0.063 [-0.068, -0.058] * | -0.111 [-0.117, -0.105] * |
| Δ duplicates per image at FP32 threshold | -0.005 [-0.051, +0.041] | -0.159 [-0.231, -0.092] * |
| **P3 rank agreement** | | |
| Kendall τ, FP32 top-100 | 0.583 [0.572, 0.594] * | 0.378 [0.368, 0.389] * |
| Kendall τ, FP32 anchors with score >= 0.05 (control) | 0.599 [0.583, 0.614] * | 0.506 [0.481, 0.531] * |
| anchors with FP32 score >= 0.05 per image | 92.7 [85.1, 100.0] * | 14.2 [12.8, 15.6] * |
| top-10 Jaccard | 0.569 [0.545, 0.591] * | 0.442 [0.426, 0.458] * |
| top-100 Jaccard | 0.600 [0.587, 0.613] * | 0.404 [0.393, 0.416] * |
| **P4 calibration at FP32 threshold (split B)** | | |
| ΔD-ECE | -0.0053 [-0.0138, +0.0236] | +0.0392 [+0.0219, +0.0682] * |
| ΔLaECE₀ | -0.0158 [-0.0256, +0.0072] | +0.0254 [+0.0097, +0.0487] * |
| **P5 operating point (split B)** | | |
| ΔF1 at FP32 threshold | -0.0339 [-0.0457, -0.0233] * | -0.0500 [-0.0633, -0.0370] * |
| ΔLRP at FP32 threshold (lower=better) | +0.0379 [+0.0292, +0.0475] * | +0.0388 [+0.0295, +0.0495] * |
| ΔF1 at INT8's own re-tuned threshold | -0.0290 [-0.0395, -0.0195] * | -0.0365 [-0.0493, -0.0239] * |
| GTs lost (detected by FP32, missed by INT8) | 0.075 [0.061, 0.089] * | 0.116 [0.100, 0.131] * |
| GTs gained | 0.014 [0.010, 0.018] * | 0.009 [0.006, 0.013] * |
