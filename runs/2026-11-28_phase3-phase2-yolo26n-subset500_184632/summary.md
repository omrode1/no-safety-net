Values: estimate [95% bootstrap CI over images], seeds averaged per image. `*` = CI excludes 0.
o2m = one-to-many head + NMS; o2o = one-to-one NMS-free head. Δ = INT8 − FP32 (paired).

**FP32 TIDE (dAP):** o2m: Dupe 0.79, Bkg 4.17, Loc 5.20; o2o: Dupe 1.06, Bkg 4.48, Loc 4.60

## fp16  (configs: fp16)

| | NMS head (o2m) | NMS-free head (o2o) |
|---|---|---|
| ΔAP (mean over seeds) | +0.02 | +0.00 |
| ΔTIDE Dupe (dAP) | -0.01 | -0.03 |
| ΔTIDE Bkg (dAP) | -0.04 | -0.03 |
| ΔTIDE Cls (dAP) | -0.02 | -0.03 |
| ΔTIDE Loc (dAP) | -0.13 | -0.05 |
| ΔTIDE Miss (dAP) | -0.00 | -0.04 |
| ΔTIDE FalsePos (dAP) | +0.13 | +0.01 |
| FP32 threshold (split A) | 0.23 | 0.19 |
| **P1 box drift (FP32 anchors with score >= 0.1)** | | |
| mean IoU(FP32 box, INT8 box) | 0.999 [0.999, 0.999] * | 0.999 [0.999, 0.999] * |
| fraction with IoU < 0.9 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| **P2 score gap and duplicates** | | |
| gap before NMS/top-k: FP32 | 0.021 [0.020, 0.023] * | 0.362 [0.344, 0.378] * |
| gap before NMS/top-k: INT8 | 0.021 [0.020, 0.023] * | 0.362 [0.344, 0.379] * |
| Δgap before NMS/top-k | -0.000 [-0.000, +0.000] | +0.000 [-0.000, +0.001] |
| Δ top-2 score before NMS/top-k | +0.000 [-0.000, +0.000] | -0.000 [-0.000, +0.000] |
| Δgap after NMS/top-k (final dets) | -0.000 [-0.000, +0.000] | +0.000 [-0.000, +0.001] |
| Δ duplicates per image at FP32 threshold | +0.000 [+0.000, +0.000] | +0.004 [-0.008, +0.020] |
| **P3 rank agreement** | | |
| Kendall τ, FP32 top-100 | 0.996 [0.996, 0.996] * | 0.992 [0.991, 0.992] * |
| Kendall τ, FP32 anchors with score >= 0.05 (control) | 0.996 [0.995, 0.996] * | 0.994 [0.990, 0.996] * |
| anchors with FP32 score >= 0.05 per image | 82.4 [75.3, 89.0] * | 12.0 [10.9, 13.2] * |
| top-10 Jaccard | 0.994 [0.991, 0.997] * | 0.993 [0.989, 0.996] * |
| top-100 Jaccard | 0.996 [0.995, 0.997] * | 0.993 [0.992, 0.994] * |
| **P4 calibration at FP32 threshold (split B)** | | |
| ΔD-ECE | +0.0007 [-0.0021, +0.0033] | -0.0008 [-0.0016, +0.0017] |
| ΔLaECE₀ | +0.0013 [-0.0004, +0.0035] | -0.0006 [-0.0017, +0.0013] |
| **P5 operating point (split B)** | | |
| ΔF1 at FP32 threshold | +0.0002 [+0.0000, +0.0006] | -0.0004 [-0.0013, +0.0005] |
| ΔLRP at FP32 threshold (lower=better) | -0.0002 [-0.0005, +0.0000] | +0.0003 [-0.0004, +0.0009] |
| ΔF1 at INT8's own re-tuned threshold | +0.0007 [-0.0025, +0.0036] | -0.0004 [-0.0013, +0.0005] |
| GTs lost (detected by FP32, missed by INT8) | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| GTs gained | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |

## int8_minmax_n512_s8_emu  (configs: int8_minmax_n512_s8_s0_emu, int8_minmax_n512_s8_s1_emu, int8_minmax_n512_s8_s2_emu)

| | NMS head (o2m) | NMS-free head (o2o) |
|---|---|---|
| ΔAP (mean over seeds) | -3.48 | -4.03 |
| ΔTIDE Dupe (dAP) | -0.72 | -0.70 |
| ΔTIDE Bkg (dAP) | -0.77 | -0.86 |
| ΔTIDE Cls (dAP) | -0.34 | -0.70 |
| ΔTIDE Loc (dAP) | -0.85 | -1.06 |
| ΔTIDE Miss (dAP) | -0.56 | -1.05 |
| ΔTIDE FalsePos (dAP) | +2.86 | +1.91 |
| FP32 threshold (split A) | 0.23 | 0.19 |
| **P1 box drift (FP32 anchors with score >= 0.1)** | | |
| mean IoU(FP32 box, INT8 box) | 0.944 [0.942, 0.946] * | 0.948 [0.946, 0.950] * |
| fraction with IoU < 0.9 | 0.105 [0.095, 0.114] * | 0.092 [0.081, 0.104] * |
| **P2 score gap and duplicates** | | |
| gap before NMS/top-k: FP32 | 0.021 [0.020, 0.023] * | 0.364 [0.347, 0.381] * |
| gap before NMS/top-k: INT8 | 0.030 [0.029, 0.032] * | 0.308 [0.293, 0.323] * |
| Δgap before NMS/top-k | +0.009 [+0.008, +0.010] * | -0.056 [-0.062, -0.051] * |
| Δ top-2 score before NMS/top-k | -0.034 [-0.037, -0.031] * | -0.004 [-0.006, -0.002] * |
| Δgap after NMS/top-k (final dets) | -0.026 [-0.029, -0.022] * | -0.058 [-0.064, -0.052] * |
| Δ duplicates per image at FP32 threshold | +0.021 [-0.021, +0.065] | -0.064 [-0.147, +0.009] |
| **P3 rank agreement** | | |
| Kendall τ, FP32 top-100 | 0.645 [0.634, 0.656] * | 0.414 [0.403, 0.425] * |
| Kendall τ, FP32 anchors with score >= 0.05 (control) | 0.646 [0.631, 0.660] * | 0.536 [0.510, 0.561] * |
| anchors with FP32 score >= 0.05 per image | 82.4 [75.3, 89.0] * | 12.0 [10.9, 13.2] * |
| top-10 Jaccard | 0.611 [0.590, 0.633] * | 0.485 [0.470, 0.500] * |
| top-100 Jaccard | 0.675 [0.663, 0.686] * | 0.491 [0.480, 0.501] * |
| **P4 calibration at FP32 threshold (split B)** | | |
| ΔD-ECE | -0.0024 [-0.0112, +0.0149] | -0.0019 [-0.0070, +0.0256] |
| ΔLaECE₀ | +0.0003 [-0.0111, +0.0102] | -0.0005 [-0.0082, +0.0209] |
| **P5 operating point (split B)** | | |
| ΔF1 at FP32 threshold | -0.0059 [-0.0138, +0.0029] | -0.0312 [-0.0438, -0.0193] * |
| ΔLRP at FP32 threshold (lower=better) | +0.0137 [+0.0077, +0.0194] * | +0.0250 [+0.0167, +0.0338] * |
| ΔF1 at INT8's own re-tuned threshold | -0.0063 [-0.0143, +0.0028] | -0.0153 [-0.0236, -0.0062] * |
| GTs lost (detected by FP32, missed by INT8) | 0.029 [0.023, 0.036] * | 0.081 [0.068, 0.095] * |
| GTs gained | 0.021 [0.016, 0.028] * | 0.017 [0.012, 0.022] * |

## int8_minmax_n512_s8_real  (configs: int8_minmax_n512_s8_s0_real, int8_minmax_n512_s8_s1_real, int8_minmax_n512_s8_s2_real)

| | NMS head (o2m) | NMS-free head (o2o) |
|---|---|---|
| ΔAP (mean over seeds) | -3.29 | -4.18 |
| ΔTIDE Dupe (dAP) | -0.72 | -0.79 |
| ΔTIDE Bkg (dAP) | -0.80 | -1.00 |
| ΔTIDE Cls (dAP) | -0.37 | -0.39 |
| ΔTIDE Loc (dAP) | -1.09 | -1.18 |
| ΔTIDE Miss (dAP) | -0.41 | -1.05 |
| ΔTIDE FalsePos (dAP) | +2.06 | +2.10 |
| FP32 threshold (split A) | 0.23 | 0.19 |
| **P1 box drift (FP32 anchors with score >= 0.1)** | | |
| mean IoU(FP32 box, INT8 box) | 0.944 [0.942, 0.945] * | 0.947 [0.945, 0.949] * |
| fraction with IoU < 0.9 | 0.106 [0.096, 0.115] * | 0.096 [0.085, 0.109] * |
| **P2 score gap and duplicates** | | |
| gap before NMS/top-k: FP32 | 0.021 [0.020, 0.023] * | 0.364 [0.347, 0.381] * |
| gap before NMS/top-k: INT8 | 0.030 [0.029, 0.031] * | 0.307 [0.292, 0.322] * |
| Δgap before NMS/top-k | +0.009 [+0.008, +0.010] * | -0.057 [-0.064, -0.051] * |
| Δ top-2 score before NMS/top-k | -0.034 [-0.037, -0.031] * | -0.004 [-0.007, -0.002] * |
| Δgap after NMS/top-k (final dets) | -0.025 [-0.028, -0.021] * | -0.059 [-0.065, -0.052] * |
| Δ duplicates per image at FP32 threshold | +0.041 [-0.001, +0.085] | -0.079 [-0.157, -0.012] * |
| **P3 rank agreement** | | |
| Kendall τ, FP32 top-100 | 0.645 [0.635, 0.655] * | 0.414 [0.403, 0.425] * |
| Kendall τ, FP32 anchors with score >= 0.05 (control) | 0.647 [0.632, 0.660] * | 0.531 [0.505, 0.556] * |
| anchors with FP32 score >= 0.05 per image | 82.4 [75.3, 89.0] * | 12.0 [10.9, 13.2] * |
| top-10 Jaccard | 0.612 [0.590, 0.632] * | 0.485 [0.471, 0.500] * |
| top-100 Jaccard | 0.675 [0.662, 0.686] * | 0.490 [0.480, 0.500] * |
| **P4 calibration at FP32 threshold (split B)** | | |
| ΔD-ECE | -0.0059 [-0.0160, +0.0112] | +0.0005 [-0.0096, +0.0211] |
| ΔLaECE₀ | -0.0051 [-0.0143, +0.0062] | +0.0023 [-0.0097, +0.0217] |
| **P5 operating point (split B)** | | |
| ΔF1 at FP32 threshold | -0.0109 [-0.0192, -0.0023] * | -0.0367 [-0.0485, -0.0253] * |
| ΔLRP at FP32 threshold (lower=better) | +0.0165 [+0.0106, +0.0223] * | +0.0275 [+0.0195, +0.0358] * |
| ΔF1 at INT8's own re-tuned threshold | -0.0141 [-0.0225, -0.0049] * | -0.0175 [-0.0271, -0.0071] * |
| GTs lost (detected by FP32, missed by INT8) | 0.033 [0.026, 0.040] * | 0.087 [0.074, 0.101] * |
| GTs gained | 0.020 [0.015, 0.026] * | 0.018 [0.013, 0.023] * |
