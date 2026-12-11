Values: estimate [95% bootstrap CI over images], seeds averaged per image. `*` = CI excludes 0.
o2m = one-to-many head + NMS; o2o = one-to-one NMS-free head. Δ = INT8 − FP32 (paired).

**FP32 TIDE (dAP):** o2m: Dupe 0.75, Bkg 5.01, Loc 4.50; o2o: Dupe 1.22, Bkg 4.95, Loc 4.35

## int8_minmax_n512_s8_symtrunk_emu  (configs: int8_minmax_n512_s8_symtrunk_s0_emu, int8_minmax_n512_s8_symtrunk_s1_emu, int8_minmax_n512_s8_symtrunk_s2_emu)

| | NMS head (o2m) | NMS-free head (o2o) |
|---|---|---|
| ΔAP (mean over seeds) | -4.94 | -4.72 |
| ΔTIDE Dupe (dAP) | -0.54 | -0.60 |
| ΔTIDE Bkg (dAP) | -0.76 | -0.63 |
| ΔTIDE Cls (dAP) | -0.11 | -0.01 |
| ΔTIDE Loc (dAP) | -0.64 | -0.69 |
| ΔTIDE Miss (dAP) | -0.25 | -0.18 |
| ΔTIDE FalsePos (dAP) | +2.30 | +2.75 |
| FP32 threshold (split A) | 0.29 | 0.25 |
| **P1 box drift (FP32 anchors with score >= 0.1)** | | |
| mean IoU(FP32 box, INT8 box) | 0.913 [0.910, 0.917] * | 0.923 [0.919, 0.926] * |
| fraction with IoU < 0.9 | 0.222 [0.208, 0.238] * | 0.212 [0.194, 0.231] * |
| **P2 score gap and duplicates** | | |
| gap before NMS/top-k: FP32 | 0.022 [0.021, 0.024] * | 0.446 [0.430, 0.464] * |
| gap before NMS/top-k: INT8 | 0.032 [0.030, 0.034] * | 0.371 [0.355, 0.388] * |
| Δgap before NMS/top-k | +0.010 [+0.009, +0.011] * | -0.075 [-0.082, -0.068] * |
| Δ top-2 score before NMS/top-k | -0.025 [-0.032, -0.019] * | -0.004 [-0.006, -0.002] * |
| Δgap after NMS/top-k (final dets) | -0.025 [-0.031, -0.019] * | -0.076 [-0.083, -0.069] * |
| Δ duplicates per image at FP32 threshold | +0.121 [+0.083, +0.159] * | -0.048 [-0.109, +0.012] |
| **P3 rank agreement** | | |
| Kendall τ, FP32 top-100 | 0.553 [0.540, 0.567] * | 0.331 [0.320, 0.342] * |
| Kendall τ, FP32 anchors with score >= 0.05 (control) | 0.569 [0.552, 0.585] * | 0.459 [0.431, 0.486] * |
| anchors with FP32 score >= 0.05 per image | 92.7 [85.1, 100.0] * | 14.2 [12.8, 15.6] * |
| top-10 Jaccard | 0.581 [0.557, 0.604] * | 0.415 [0.399, 0.432] * |
| top-100 Jaccard | 0.566 [0.552, 0.581] * | 0.386 [0.376, 0.398] * |
| **P4 calibration at FP32 threshold (split B)** | | |
| ΔD-ECE | -0.0057 [-0.0229, +0.0151] | +0.0205 [+0.0069, +0.0446] * |
| ΔLaECE₀ | +0.0030 [-0.0122, +0.0226] | +0.0137 [-0.0038, +0.0315] |
| **P5 operating point (split B)** | | |
| ΔF1 at FP32 threshold | -0.0389 [-0.0507, -0.0281] * | -0.0449 [-0.0577, -0.0338] * |
| ΔLRP at FP32 threshold (lower=better) | +0.0459 [+0.0367, +0.0555] * | +0.0416 [+0.0338, +0.0507] * |
| ΔF1 at INT8's own re-tuned threshold | -0.0387 [-0.0505, -0.0274] * | -0.0407 [-0.0527, -0.0294] * |
| GTs lost (detected by FP32, missed by INT8) | 0.053 [0.042, 0.064] * | 0.090 [0.077, 0.106] * |
| GTs gained | 0.035 [0.026, 0.045] * | 0.025 [0.019, 0.032] * |
