Values: estimate [95% bootstrap CI over images], seeds averaged per image. `*` = CI excludes 0.
o2m = one-to-many head + NMS; o2o = one-to-one NMS-free head. Δ = INT8 − FP32 (paired).

**FP32 TIDE (dAP):** o2m: Dupe 0.75, Bkg 5.01, Loc 4.50; o2o: Dupe 1.22, Bkg 4.95, Loc 4.35

## int8_entropy_n512_s8_mo_trt  (configs: int8_entropy_n512_s8_mo_s0_trt, int8_entropy_n512_s8_mo_s1_trt, int8_entropy_n512_s8_mo_s2_trt)

| | NMS head (o2m) | NMS-free head (o2o) |
|---|---|---|
| ΔAP (mean over seeds) | -1.90 | -3.03 |
| ΔTIDE Dupe (dAP) | -0.04 | +0.74 |
| ΔTIDE Bkg (dAP) | -0.11 | -0.35 |
| ΔTIDE Cls (dAP) | +0.01 | +0.33 |
| ΔTIDE Loc (dAP) | -0.14 | -0.34 |
| ΔTIDE Miss (dAP) | -0.32 | +0.17 |
| ΔTIDE FalsePos (dAP) | +1.77 | +1.51 |
| FP32 threshold (split A) | 0.29 | 0.25 |
| **P1 box drift (FP32 anchors with score >= 0.1)** | | |
| mean IoU(FP32 box, INT8 box) | 0.951 [0.949, 0.952] * | 0.955 [0.953, 0.956] * |
| fraction with IoU < 0.9 | 0.085 [0.077, 0.093] * | 0.075 [0.065, 0.085] * |
| **P2 score gap and duplicates** | | |
| gap before NMS/top-k: FP32 | 0.022 [0.021, 0.024] * | 0.442 [0.426, 0.460] * |
| gap before NMS/top-k: INT8 | 0.027 [0.025, 0.028] * | 0.400 [0.385, 0.415] * |
| Δgap before NMS/top-k | +0.004 [+0.003, +0.005] * | -0.043 [-0.048, -0.038] * |
| Δ top-2 score before NMS/top-k | -0.023 [-0.026, -0.019] * | +0.016 [+0.013, +0.019] * |
| Δgap after NMS/top-k (final dets) | -0.020 [-0.023, -0.016] * | -0.043 [-0.049, -0.039] * |
| Δ duplicates per image at FP32 threshold | +0.017 [-0.019, +0.048] | +0.151 [+0.079, +0.229] * |
| **P3 rank agreement** | | |
| Kendall τ, FP32 top-100 | 0.693 [0.683, 0.702] * | 0.505 [0.496, 0.516] * |
| Kendall τ, FP32 anchors with score >= 0.05 (control) | 0.705 [0.688, 0.719] * | 0.620 [0.594, 0.645] * |
| anchors with FP32 score >= 0.05 per image | 92.7 [85.1, 100.0] * | 14.2 [12.8, 15.6] * |
| top-10 Jaccard | 0.729 [0.710, 0.748] * | 0.562 [0.548, 0.578] * |
| top-100 Jaccard | 0.723 [0.712, 0.733] * | 0.565 [0.556, 0.574] * |
| **P4 calibration at FP32 threshold (split B)** | | |
| ΔD-ECE | +0.0101 [-0.0033, +0.0279] | +0.0186 [+0.0046, +0.0399] * |
| ΔLaECE₀ | +0.0057 [-0.0054, +0.0202] | +0.0181 [+0.0041, +0.0345] * |
| **P5 operating point (split B)** | | |
| ΔF1 at FP32 threshold | -0.0142 [-0.0211, -0.0063] * | -0.0254 [-0.0351, -0.0161] * |
| ΔLRP at FP32 threshold (lower=better) | +0.0159 [+0.0091, +0.0222] * | +0.0236 [+0.0158, +0.0323] * |
| ΔF1 at INT8's own re-tuned threshold | -0.0137 [-0.0218, -0.0052] * | -0.0254 [-0.0351, -0.0161] * |
| GTs lost (detected by FP32, missed by INT8) | 0.035 [0.028, 0.042] * | 0.043 [0.034, 0.052] * |
| GTs gained | 0.018 [0.013, 0.024] * | 0.023 [0.017, 0.029] * |
