Values: estimate [95% bootstrap CI over images], seeds averaged per image. `*` = CI excludes 0.
o2m = one-to-many head + NMS; o2o = one-to-one NMS-free head. Δ = INT8 − FP32 (paired).

**FP32 TIDE (dAP):** o2m: Dupe 0.90, Bkg 4.41, Loc 4.49; o2o: Dupe 1.26, Bkg 4.10, Loc 4.16

## fp16  (configs: fp16)

| | NMS head (o2m) | NMS-free head (o2o) |
|---|---|---|
| ΔAP (mean over seeds) | -0.01 | +0.04 |
| ΔTIDE Dupe (dAP) | -0.01 | -0.02 |
| ΔTIDE Bkg (dAP) | -0.01 | +0.04 |
| ΔTIDE Cls (dAP) | -0.02 | -0.04 |
| ΔTIDE Loc (dAP) | -0.01 | -0.14 |
| ΔTIDE Miss (dAP) | -0.02 | -0.03 |
| ΔTIDE FalsePos (dAP) | +0.03 | -0.00 |
| FP32 threshold (split A) | 0.28 | 0.20 |
| **P1 box drift (FP32 anchors with score >= 0.1)** | | |
| mean IoU(FP32 box, INT8 box) | 0.999 [0.999, 0.999] * | 0.999 [0.999, 0.999] * |
| fraction with IoU < 0.9 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| **P2 score gap and duplicates** | | |
| gap before NMS/top-k: FP32 | 0.023 [0.022, 0.025] * | 0.342 [0.326, 0.360] * |
| gap before NMS/top-k: INT8 | 0.023 [0.022, 0.025] * | 0.343 [0.326, 0.360] * |
| Δgap before NMS/top-k | +0.000 [-0.000, +0.000] | +0.000 [-0.000, +0.000] |
| Δ top-2 score before NMS/top-k | +0.000 [-0.000, +0.000] | -0.000 [-0.000, +0.000] |
| Δgap after NMS/top-k (final dets) | -0.000 [-0.000, +0.000] | +0.000 [-0.000, +0.000] |
| Δ duplicates per image at FP32 threshold | -0.008 [-0.020, +0.000] | -0.012 [-0.028, +0.000] |
| **P3 rank agreement** | | |
| Kendall τ, FP32 top-100 | 0.997 [0.997, 0.997] * | 0.994 [0.994, 0.994] * |
| Kendall τ, FP32 anchors with score >= 0.05 (control) | 0.997 [0.997, 0.997] * | 0.997 [0.996, 0.998] * |
| anchors with FP32 score >= 0.05 per image | 82.0 [75.0, 88.8] * | 11.8 [10.7, 13.0] * |
| top-10 Jaccard | 0.995 [0.992, 0.997] * | 0.995 [0.992, 0.997] * |
| top-100 Jaccard | 0.996 [0.995, 0.996] * | 0.994 [0.993, 0.995] * |
| **P4 calibration at FP32 threshold (split B)** | | |
| ΔD-ECE | +0.0011 [-0.0006, +0.0027] | +0.0011 [-0.0026, +0.0034] |
| ΔLaECE₀ | +0.0023 [+0.0001, +0.0034] * | -0.0006 [-0.0032, +0.0018] |
| **P5 operating point (split B)** | | |
| ΔF1 at FP32 threshold | +0.0004 [-0.0010, +0.0017] | +0.0007 [-0.0008, +0.0026] |
| ΔLRP at FP32 threshold (lower=better) | -0.0003 [-0.0015, +0.0010] | -0.0003 [-0.0010, +0.0004] |
| ΔF1 at INT8's own re-tuned threshold | +0.0004 [-0.0010, +0.0017] | +0.0007 [-0.0008, +0.0026] |
| GTs lost (detected by FP32, missed by INT8) | 0.001 [0.000, 0.002] | 0.001 [0.000, 0.002] |
| GTs gained | 0.001 [0.000, 0.002] | 0.001 [0.000, 0.002] |

## int8_minmax_n512_s8_emu  (configs: int8_minmax_n512_s8_s0_emu, int8_minmax_n512_s8_s1_emu, int8_minmax_n512_s8_s2_emu)

| | NMS head (o2m) | NMS-free head (o2o) |
|---|---|---|
| ΔAP (mean over seeds) | -1.50 | -1.82 |
| ΔTIDE Dupe (dAP) | -0.41 | -0.62 |
| ΔTIDE Bkg (dAP) | -0.81 | -0.62 |
| ΔTIDE Cls (dAP) | +0.06 | -0.51 |
| ΔTIDE Loc (dAP) | -0.37 | -0.36 |
| ΔTIDE Miss (dAP) | -0.20 | -0.14 |
| ΔTIDE FalsePos (dAP) | +0.23 | +0.71 |
| FP32 threshold (split A) | 0.28 | 0.20 |
| **P1 box drift (FP32 anchors with score >= 0.1)** | | |
| mean IoU(FP32 box, INT8 box) | 0.960 [0.958, 0.962] * | 0.962 [0.960, 0.964] * |
| fraction with IoU < 0.9 | 0.079 [0.071, 0.087] * | 0.065 [0.056, 0.075] * |
| **P2 score gap and duplicates** | | |
| gap before NMS/top-k: FP32 | 0.023 [0.022, 0.025] * | 0.344 [0.328, 0.362] * |
| gap before NMS/top-k: INT8 | 0.025 [0.024, 0.027] * | 0.318 [0.302, 0.335] * |
| Δgap before NMS/top-k | +0.002 [+0.001, +0.003] * | -0.026 [-0.029, -0.023] * |
| Δ top-2 score before NMS/top-k | -0.024 [-0.027, -0.022] * | -0.000 [-0.002, +0.001] |
| Δgap after NMS/top-k (final dets) | -0.020 [-0.023, -0.017] * | -0.027 [-0.030, -0.023] * |
| Δ duplicates per image at FP32 threshold | -0.013 [-0.059, +0.031] | +0.036 [-0.025, +0.099] |
| **P3 rank agreement** | | |
| Kendall τ, FP32 top-100 | 0.684 [0.673, 0.694] * | 0.505 [0.496, 0.515] * |
| Kendall τ, FP32 anchors with score >= 0.05 (control) | 0.704 [0.689, 0.717] * | 0.597 [0.571, 0.624] * |
| anchors with FP32 score >= 0.05 per image | 82.0 [75.0, 88.8] * | 11.8 [10.7, 13.0] * |
| top-10 Jaccard | 0.714 [0.695, 0.731] * | 0.542 [0.528, 0.558] * |
| top-100 Jaccard | 0.680 [0.667, 0.693] * | 0.539 [0.528, 0.550] * |
| **P4 calibration at FP32 threshold (split B)** | | |
| ΔD-ECE | +0.0138 [-0.0068, +0.0267] | -0.0078 [-0.0246, +0.0083] |
| ΔLaECE₀ | +0.0150 [-0.0034, +0.0280] | -0.0010 [-0.0178, +0.0116] |
| **P5 operating point (split B)** | | |
| ΔF1 at FP32 threshold | -0.0154 [-0.0247, -0.0067] * | -0.0164 [-0.0267, -0.0068] * |
| ΔLRP at FP32 threshold (lower=better) | +0.0103 [+0.0042, +0.0168] * | +0.0110 [+0.0042, +0.0185] * |
| ΔF1 at INT8's own re-tuned threshold | -0.0119 [-0.0210, -0.0021] * | -0.0157 [-0.0252, -0.0070] * |
| GTs lost (detected by FP32, missed by INT8) | 0.039 [0.031, 0.049] * | 0.045 [0.037, 0.055] * |
| GTs gained | 0.012 [0.008, 0.015] * | 0.017 [0.012, 0.022] * |

## int8_minmax_n512_s8_real  (configs: int8_minmax_n512_s8_s0_real, int8_minmax_n512_s8_s1_real, int8_minmax_n512_s8_s2_real)

| | NMS head (o2m) | NMS-free head (o2o) |
|---|---|---|
| ΔAP (mean over seeds) | -1.58 | -1.79 |
| ΔTIDE Dupe (dAP) | -0.41 | -0.58 |
| ΔTIDE Bkg (dAP) | -0.70 | -0.78 |
| ΔTIDE Cls (dAP) | -0.01 | -0.77 |
| ΔTIDE Loc (dAP) | -0.52 | -0.46 |
| ΔTIDE Miss (dAP) | -0.33 | -0.04 |
| ΔTIDE FalsePos (dAP) | +0.29 | +0.86 |
| FP32 threshold (split A) | 0.28 | 0.20 |
| **P1 box drift (FP32 anchors with score >= 0.1)** | | |
| mean IoU(FP32 box, INT8 box) | 0.960 [0.957, 0.961] * | 0.962 [0.960, 0.964] * |
| fraction with IoU < 0.9 | 0.079 [0.071, 0.087] * | 0.068 [0.058, 0.078] * |
| **P2 score gap and duplicates** | | |
| gap before NMS/top-k: FP32 | 0.023 [0.022, 0.025] * | 0.344 [0.328, 0.362] * |
| gap before NMS/top-k: INT8 | 0.026 [0.025, 0.028] * | 0.318 [0.301, 0.335] * |
| Δgap before NMS/top-k | +0.003 [+0.002, +0.004] * | -0.026 [-0.030, -0.023] * |
| Δ top-2 score before NMS/top-k | -0.024 [-0.027, -0.021] * | +0.000 [-0.001, +0.002] |
| Δgap after NMS/top-k (final dets) | -0.019 [-0.022, -0.016] * | -0.027 [-0.031, -0.023] * |
| Δ duplicates per image at FP32 threshold | -0.020 [-0.073, +0.029] | +0.035 [-0.024, +0.088] |
| **P3 rank agreement** | | |
| Kendall τ, FP32 top-100 | 0.684 [0.673, 0.694] * | 0.505 [0.496, 0.515] * |
| Kendall τ, FP32 anchors with score >= 0.05 (control) | 0.702 [0.688, 0.715] * | 0.596 [0.570, 0.623] * |
| anchors with FP32 score >= 0.05 per image | 82.0 [75.0, 88.8] * | 11.8 [10.7, 13.0] * |
| top-10 Jaccard | 0.716 [0.698, 0.732] * | 0.543 [0.527, 0.559] * |
| top-100 Jaccard | 0.679 [0.666, 0.692] * | 0.539 [0.527, 0.549] * |
| **P4 calibration at FP32 threshold (split B)** | | |
| ΔD-ECE | +0.0123 [-0.0112, +0.0230] | -0.0035 [-0.0216, +0.0125] |
| ΔLaECE₀ | +0.0119 [-0.0072, +0.0247] | -0.0016 [-0.0170, +0.0131] |
| **P5 operating point (split B)** | | |
| ΔF1 at FP32 threshold | -0.0140 [-0.0233, -0.0053] * | -0.0208 [-0.0312, -0.0116] * |
| ΔLRP at FP32 threshold (lower=better) | +0.0094 [+0.0029, +0.0160] * | +0.0133 [+0.0071, +0.0203] * |
| ΔF1 at INT8's own re-tuned threshold | -0.0093 [-0.0178, -0.0010] * | -0.0208 [-0.0312, -0.0116] * |
| GTs lost (detected by FP32, missed by INT8) | 0.038 [0.030, 0.047] * | 0.047 [0.038, 0.056] * |
| GTs gained | 0.011 [0.008, 0.015] * | 0.014 [0.010, 0.018] * |
