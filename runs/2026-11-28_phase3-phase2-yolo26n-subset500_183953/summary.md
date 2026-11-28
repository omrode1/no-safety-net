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

## int8_minmax_n512_s0_emu  (configs: int8_minmax_n512_s8_s0_emu)

| | NMS head (o2m) | NMS-free head (o2o) |
|---|---|---|
| ΔAP (mean over seeds) | -3.44 | -4.25 |
| ΔTIDE Dupe (dAP) | -0.79 | -0.78 |
| ΔTIDE Bkg (dAP) | -0.58 | -0.71 |
| ΔTIDE Cls (dAP) | -0.75 | -0.54 |
| ΔTIDE Loc (dAP) | -0.97 | -0.93 |
| ΔTIDE Miss (dAP) | -0.67 | -1.04 |
| ΔTIDE FalsePos (dAP) | +2.44 | +1.95 |
| FP32 threshold (split A) | 0.23 | 0.19 |
| **P1 box drift (FP32 anchors with score >= 0.1)** | | |
| mean IoU(FP32 box, INT8 box) | 0.944 [0.942, 0.946] * | 0.948 [0.946, 0.950] * |
| fraction with IoU < 0.9 | 0.103 [0.093, 0.112] * | 0.094 [0.082, 0.107] * |
| **P2 score gap and duplicates** | | |
| gap before NMS/top-k: FP32 | 0.021 [0.020, 0.023] * | 0.369 [0.352, 0.387] * |
| gap before NMS/top-k: INT8 | 0.030 [0.029, 0.032] * | 0.307 [0.291, 0.323] * |
| Δgap before NMS/top-k | +0.009 [+0.007, +0.010] * | -0.063 [-0.069, -0.057] * |
| Δ top-2 score before NMS/top-k | -0.041 [-0.044, -0.037] * | -0.004 [-0.007, -0.002] * |
| Δgap after NMS/top-k (final dets) | -0.031 [-0.035, -0.026] * | -0.064 [-0.071, -0.058] * |
| Δ duplicates per image at FP32 threshold | +0.012 [-0.036, +0.060] | -0.096 [-0.188, -0.024] * |
| **P3 rank agreement** | | |
| Kendall τ, FP32 top-100 | 0.645 [0.635, 0.657] * | 0.419 [0.407, 0.431] * |
| top-10 Jaccard | 0.612 [0.588, 0.634] * | 0.483 [0.467, 0.500] * |
| top-100 Jaccard | 0.659 [0.647, 0.671] * | 0.493 [0.482, 0.504] * |
| **P4 calibration at FP32 threshold (split B)** | | |
| ΔD-ECE | +0.0107 [-0.0043, +0.0279] | +0.0045 [-0.0038, +0.0380] |
| ΔLaECE₀ | +0.0069 [-0.0096, +0.0190] | +0.0015 [-0.0093, +0.0275] |
| **P5 operating point (split B)** | | |
| ΔF1 at FP32 threshold | +0.0017 [-0.0091, +0.0132] | -0.0253 [-0.0398, -0.0119] * |
| ΔLRP at FP32 threshold (lower=better) | +0.0109 [+0.0041, +0.0178] * | +0.0208 [+0.0114, +0.0315] * |
| ΔF1 at INT8's own re-tuned threshold | +0.0017 [-0.0091, +0.0132] | -0.0084 [-0.0198, +0.0026] |
| GTs lost (detected by FP32, missed by INT8) | 0.029 [0.022, 0.038] * | 0.081 [0.067, 0.095] * |
| GTs gained | 0.025 [0.018, 0.034] * | 0.017 [0.011, 0.023] * |

## int8_minmax_n512_s0_real  (configs: int8_minmax_n512_s8_s0_real)

| | NMS head (o2m) | NMS-free head (o2o) |
|---|---|---|
| ΔAP (mean over seeds) | -3.18 | -3.83 |
| ΔTIDE Dupe (dAP) | -0.70 | -0.86 |
| ΔTIDE Bkg (dAP) | -0.84 | -0.82 |
| ΔTIDE Cls (dAP) | -0.55 | -0.60 |
| ΔTIDE Loc (dAP) | -1.05 | -1.14 |
| ΔTIDE Miss (dAP) | -0.47 | -1.29 |
| ΔTIDE FalsePos (dAP) | +2.10 | +1.99 |
| FP32 threshold (split A) | 0.23 | 0.19 |
| **P1 box drift (FP32 anchors with score >= 0.1)** | | |
| mean IoU(FP32 box, INT8 box) | 0.944 [0.942, 0.946] * | 0.948 [0.946, 0.950] * |
| fraction with IoU < 0.9 | 0.104 [0.093, 0.113] * | 0.096 [0.084, 0.109] * |
| **P2 score gap and duplicates** | | |
| gap before NMS/top-k: FP32 | 0.021 [0.020, 0.023] * | 0.369 [0.352, 0.386] * |
| gap before NMS/top-k: INT8 | 0.030 [0.028, 0.031] * | 0.308 [0.292, 0.324] * |
| Δgap before NMS/top-k | +0.008 [+0.007, +0.010] * | -0.061 [-0.068, -0.055] * |
| Δ top-2 score before NMS/top-k | -0.041 [-0.044, -0.037] * | -0.006 [-0.008, -0.003] * |
| Δgap after NMS/top-k (final dets) | -0.031 [-0.036, -0.027] * | -0.063 [-0.069, -0.056] * |
| Δ duplicates per image at FP32 threshold | +0.036 [-0.016, +0.088] | -0.104 [-0.188, -0.032] * |
| **P3 rank agreement** | | |
| Kendall τ, FP32 top-100 | 0.646 [0.635, 0.657] * | 0.420 [0.407, 0.432] * |
| top-10 Jaccard | 0.615 [0.592, 0.638] * | 0.477 [0.462, 0.495] * |
| top-100 Jaccard | 0.658 [0.645, 0.670] * | 0.492 [0.481, 0.502] * |
| **P4 calibration at FP32 threshold (split B)** | | |
| ΔD-ECE | -0.0008 [-0.0160, +0.0177] | +0.0071 [-0.0122, +0.0307] |
| ΔLaECE₀ | -0.0061 [-0.0179, +0.0109] | +0.0069 [-0.0145, +0.0266] |
| **P5 operating point (split B)** | | |
| ΔF1 at FP32 threshold | -0.0094 [-0.0203, +0.0021] | -0.0373 [-0.0526, -0.0239] * |
| ΔLRP at FP32 threshold (lower=better) | +0.0158 [+0.0081, +0.0242] * | +0.0270 [+0.0183, +0.0361] * |
| ΔF1 at INT8's own re-tuned threshold | -0.0094 [-0.0203, +0.0021] | -0.0107 [-0.0235, +0.0012] |
| GTs lost (detected by FP32, missed by INT8) | 0.035 [0.027, 0.045] * | 0.089 [0.075, 0.105] * |
| GTs gained | 0.021 [0.014, 0.029] * | 0.015 [0.010, 0.021] * |

## int8_minmax_n512_s1_emu  (configs: int8_minmax_n512_s8_s1_emu)

| | NMS head (o2m) | NMS-free head (o2o) |
|---|---|---|
| ΔAP (mean over seeds) | -3.44 | -4.20 |
| ΔTIDE Dupe (dAP) | -0.63 | -0.75 |
| ΔTIDE Bkg (dAP) | -0.86 | -0.42 |
| ΔTIDE Cls (dAP) | -0.23 | -0.84 |
| ΔTIDE Loc (dAP) | -0.54 | -1.05 |
| ΔTIDE Miss (dAP) | -0.61 | -1.13 |
| ΔTIDE FalsePos (dAP) | +3.14 | +2.33 |
| FP32 threshold (split A) | 0.23 | 0.19 |
| **P1 box drift (FP32 anchors with score >= 0.1)** | | |
| mean IoU(FP32 box, INT8 box) | 0.944 [0.943, 0.946] * | 0.948 [0.946, 0.950] * |
| fraction with IoU < 0.9 | 0.103 [0.092, 0.113] * | 0.086 [0.073, 0.100] * |
| **P2 score gap and duplicates** | | |
| gap before NMS/top-k: FP32 | 0.021 [0.020, 0.023] * | 0.369 [0.352, 0.385] * |
| gap before NMS/top-k: INT8 | 0.031 [0.029, 0.032] * | 0.316 [0.301, 0.331] * |
| Δgap before NMS/top-k | +0.009 [+0.008, +0.011] * | -0.053 [-0.060, -0.047] * |
| Δ top-2 score before NMS/top-k | -0.031 [-0.034, -0.027] * | -0.004 [-0.007, -0.002] * |
| Δgap after NMS/top-k (final dets) | -0.022 [-0.026, -0.018] * | -0.055 [-0.061, -0.049] * |
| Δ duplicates per image at FP32 threshold | +0.004 [-0.052, +0.060] | -0.084 [-0.176, -0.004] * |
| **P3 rank agreement** | | |
| Kendall τ, FP32 top-100 | 0.645 [0.634, 0.655] * | 0.416 [0.405, 0.427] * |
| top-10 Jaccard | 0.603 [0.581, 0.626] * | 0.492 [0.476, 0.510] * |
| top-100 Jaccard | 0.682 [0.670, 0.693] * | 0.499 [0.489, 0.509] * |
| **P4 calibration at FP32 threshold (split B)** | | |
| ΔD-ECE | -0.0069 [-0.0217, +0.0136] | +0.0150 [+0.0009, +0.0413] * |
| ΔLaECE₀ | -0.0002 [-0.0196, +0.0110] | +0.0124 [-0.0013, +0.0353] |
| **P5 operating point (split B)** | | |
| ΔF1 at FP32 threshold | -0.0110 [-0.0208, -0.0007] * | -0.0241 [-0.0391, -0.0093] * |
| ΔLRP at FP32 threshold (lower=better) | +0.0159 [+0.0083, +0.0231] * | +0.0221 [+0.0122, +0.0325] * |
| ΔF1 at INT8's own re-tuned threshold | -0.0123 [-0.0223, -0.0018] * | -0.0121 [-0.0228, -0.0010] * |
| GTs lost (detected by FP32, missed by INT8) | 0.030 [0.023, 0.038] * | 0.076 [0.062, 0.091] * |
| GTs gained | 0.018 [0.013, 0.025] * | 0.020 [0.015, 0.026] * |

## int8_minmax_n512_s1_real  (configs: int8_minmax_n512_s8_s1_real)

| | NMS head (o2m) | NMS-free head (o2o) |
|---|---|---|
| ΔAP (mean over seeds) | -3.46 | -4.64 |
| ΔTIDE Dupe (dAP) | -0.72 | -0.86 |
| ΔTIDE Bkg (dAP) | -0.79 | -0.97 |
| ΔTIDE Cls (dAP) | -0.34 | -0.66 |
| ΔTIDE Loc (dAP) | -1.19 | -1.45 |
| ΔTIDE Miss (dAP) | -0.54 | -1.01 |
| ΔTIDE FalsePos (dAP) | +1.71 | +2.20 |
| FP32 threshold (split A) | 0.23 | 0.19 |
| **P1 box drift (FP32 anchors with score >= 0.1)** | | |
| mean IoU(FP32 box, INT8 box) | 0.944 [0.942, 0.946] * | 0.947 [0.945, 0.950] * |
| fraction with IoU < 0.9 | 0.105 [0.095, 0.116] * | 0.096 [0.081, 0.110] * |
| **P2 score gap and duplicates** | | |
| gap before NMS/top-k: FP32 | 0.021 [0.020, 0.023] * | 0.369 [0.352, 0.385] * |
| gap before NMS/top-k: INT8 | 0.030 [0.029, 0.032] * | 0.311 [0.296, 0.326] * |
| Δgap before NMS/top-k | +0.009 [+0.007, +0.011] * | -0.058 [-0.066, -0.051] * |
| Δ top-2 score before NMS/top-k | -0.031 [-0.035, -0.028] * | -0.004 [-0.006, -0.001] * |
| Δgap after NMS/top-k (final dets) | -0.022 [-0.025, -0.017] * | -0.059 [-0.066, -0.053] * |
| Δ duplicates per image at FP32 threshold | +0.048 [-0.008, +0.108] | -0.096 [-0.180, -0.024] * |
| **P3 rank agreement** | | |
| Kendall τ, FP32 top-100 | 0.644 [0.634, 0.655] * | 0.416 [0.406, 0.428] * |
| top-10 Jaccard | 0.599 [0.575, 0.622] * | 0.498 [0.482, 0.514] * |
| top-100 Jaccard | 0.684 [0.673, 0.695] * | 0.496 [0.485, 0.506] * |
| **P4 calibration at FP32 threshold (split B)** | | |
| ΔD-ECE | -0.0016 [-0.0154, +0.0167] | +0.0072 [-0.0113, +0.0358] |
| ΔLaECE₀ | -0.0031 [-0.0143, +0.0096] | +0.0138 [-0.0034, +0.0357] |
| **P5 operating point (split B)** | | |
| ΔF1 at FP32 threshold | -0.0135 [-0.0230, -0.0032] * | -0.0320 [-0.0448, -0.0203] * |
| ΔLRP at FP32 threshold (lower=better) | +0.0191 [+0.0116, +0.0261] * | +0.0254 [+0.0166, +0.0345] * |
| ΔF1 at INT8's own re-tuned threshold | -0.0135 [-0.0230, -0.0032] * | -0.0157 [-0.0265, -0.0044] * |
| GTs lost (detected by FP32, missed by INT8) | 0.034 [0.026, 0.042] * | 0.085 [0.072, 0.100] * |
| GTs gained | 0.019 [0.014, 0.026] * | 0.021 [0.015, 0.028] * |

## int8_minmax_n512_s2_emu  (configs: int8_minmax_n512_s8_s2_emu)

| | NMS head (o2m) | NMS-free head (o2o) |
|---|---|---|
| ΔAP (mean over seeds) | -3.57 | -3.62 |
| ΔTIDE Dupe (dAP) | -0.75 | -0.57 |
| ΔTIDE Bkg (dAP) | -0.86 | -1.44 |
| ΔTIDE Cls (dAP) | -0.04 | -0.72 |
| ΔTIDE Loc (dAP) | -1.05 | -1.21 |
| ΔTIDE Miss (dAP) | -0.39 | -0.97 |
| ΔTIDE FalsePos (dAP) | +2.99 | +1.46 |
| FP32 threshold (split A) | 0.23 | 0.19 |
| **P1 box drift (FP32 anchors with score >= 0.1)** | | |
| mean IoU(FP32 box, INT8 box) | 0.943 [0.941, 0.945] * | 0.947 [0.945, 0.949] * |
| fraction with IoU < 0.9 | 0.110 [0.100, 0.120] * | 0.097 [0.083, 0.112] * |
| **P2 score gap and duplicates** | | |
| gap before NMS/top-k: FP32 | 0.021 [0.020, 0.023] * | 0.370 [0.352, 0.386] * |
| gap before NMS/top-k: INT8 | 0.030 [0.028, 0.032] * | 0.314 [0.299, 0.329] * |
| Δgap before NMS/top-k | +0.008 [+0.007, +0.010] * | -0.056 [-0.062, -0.049] * |
| Δ top-2 score before NMS/top-k | -0.031 [-0.034, -0.028] * | -0.003 [-0.006, +0.000] |
| Δgap after NMS/top-k (final dets) | -0.025 [-0.029, -0.021] * | -0.057 [-0.064, -0.050] * |
| Δ duplicates per image at FP32 threshold | +0.048 [-0.004, +0.104] | -0.012 [-0.112, +0.080] |
| **P3 rank agreement** | | |
| Kendall τ, FP32 top-100 | 0.645 [0.633, 0.656] * | 0.406 [0.395, 0.417] * |
| top-10 Jaccard | 0.619 [0.594, 0.642] * | 0.480 [0.465, 0.498] * |
| top-100 Jaccard | 0.683 [0.671, 0.694] * | 0.480 [0.470, 0.491] * |
| **P4 calibration at FP32 threshold (split B)** | | |
| ΔD-ECE | -0.0110 [-0.0215, +0.0127] | -0.0250 [-0.0331, +0.0082] |
| ΔLaECE₀ | -0.0058 [-0.0166, +0.0093] | -0.0153 [-0.0246, +0.0143] |
| **P5 operating point (split B)** | | |
| ΔF1 at FP32 threshold | -0.0084 [-0.0176, +0.0021] | -0.0443 [-0.0568, -0.0312] * |
| ΔLRP at FP32 threshold (lower=better) | +0.0142 [+0.0060, +0.0213] * | +0.0321 [+0.0237, +0.0412] * |
| ΔF1 at INT8's own re-tuned threshold | -0.0084 [-0.0176, +0.0021] | -0.0254 [-0.0358, -0.0142] * |
| GTs lost (detected by FP32, missed by INT8) | 0.029 [0.021, 0.036] * | 0.086 [0.071, 0.101] * |
| GTs gained | 0.020 [0.013, 0.027] * | 0.015 [0.009, 0.021] * |

## int8_minmax_n512_s2_real  (configs: int8_minmax_n512_s8_s2_real)

| | NMS head (o2m) | NMS-free head (o2o) |
|---|---|---|
| ΔAP (mean over seeds) | -3.25 | -4.08 |
| ΔTIDE Dupe (dAP) | -0.76 | -0.64 |
| ΔTIDE Bkg (dAP) | -0.77 | -1.21 |
| ΔTIDE Cls (dAP) | -0.23 | +0.09 |
| ΔTIDE Loc (dAP) | -1.01 | -0.94 |
| ΔTIDE Miss (dAP) | -0.21 | -0.85 |
| ΔTIDE FalsePos (dAP) | +2.37 | +2.13 |
| FP32 threshold (split A) | 0.23 | 0.19 |
| **P1 box drift (FP32 anchors with score >= 0.1)** | | |
| mean IoU(FP32 box, INT8 box) | 0.943 [0.941, 0.945] * | 0.947 [0.944, 0.949] * |
| fraction with IoU < 0.9 | 0.107 [0.097, 0.118] * | 0.097 [0.083, 0.111] * |
| **P2 score gap and duplicates** | | |
| gap before NMS/top-k: FP32 | 0.021 [0.020, 0.023] * | 0.370 [0.353, 0.386] * |
| gap before NMS/top-k: INT8 | 0.030 [0.029, 0.032] * | 0.315 [0.299, 0.331] * |
| Δgap before NMS/top-k | +0.009 [+0.008, +0.011] * | -0.055 [-0.061, -0.048] * |
| Δ top-2 score before NMS/top-k | -0.030 [-0.034, -0.027] * | -0.004 [-0.007, -0.002] * |
| Δgap after NMS/top-k (final dets) | -0.023 [-0.026, -0.019] * | -0.056 [-0.064, -0.050] * |
| Δ duplicates per image at FP32 threshold | +0.040 [-0.008, +0.088] | -0.036 [-0.128, +0.048] |
| **P3 rank agreement** | | |
| Kendall τ, FP32 top-100 | 0.645 [0.634, 0.656] * | 0.407 [0.396, 0.418] * |
| top-10 Jaccard | 0.622 [0.600, 0.643] * | 0.481 [0.466, 0.498] * |
| top-100 Jaccard | 0.682 [0.670, 0.693] * | 0.482 [0.472, 0.493] * |
| **P4 calibration at FP32 threshold (split B)** | | |
| ΔD-ECE | -0.0153 [-0.0231, +0.0072] | -0.0129 [-0.0272, +0.0113] |
| ΔLaECE₀ | -0.0061 [-0.0171, +0.0080] | -0.0139 [-0.0254, +0.0088] |
| **P5 operating point (split B)** | | |
| ΔF1 at FP32 threshold | -0.0096 [-0.0192, +0.0001] | -0.0407 [-0.0549, -0.0269] * |
| ΔLRP at FP32 threshold (lower=better) | +0.0146 [+0.0073, +0.0214] * | +0.0300 [+0.0205, +0.0404] * |
| ΔF1 at INT8's own re-tuned threshold | -0.0194 [-0.0309, -0.0078] * | -0.0263 [-0.0372, -0.0141] * |
| GTs lost (detected by FP32, missed by INT8) | 0.030 [0.022, 0.037] * | 0.088 [0.073, 0.103] * |
| GTs gained | 0.021 [0.014, 0.027] * | 0.017 [0.011, 0.024] * |
