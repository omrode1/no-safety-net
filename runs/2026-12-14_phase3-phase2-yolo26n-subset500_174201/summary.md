Values: estimate [95% bootstrap CI over images], seeds averaged per image. `*` = CI excludes 0.
o2m = one-to-many head + NMS; o2o = one-to-one NMS-free head. Δ = INT8 − FP32 (paired).

**FP32 TIDE (dAP):** o2m: Dupe 0.79, Bkg 4.17, Loc 5.20; o2o: Dupe 1.06, Bkg 4.48, Loc 4.60

## int8_entropy_n512_s8_kfheadout_mo_trt  (configs: int8_entropy_n512_s8_kfheadout_mo_s0_trt, int8_entropy_n512_s8_kfheadout_mo_s1_trt, int8_entropy_n512_s8_kfheadout_mo_s2_trt)

| | NMS head (o2m) | NMS-free head (o2o) |
|---|---|---|
| ΔAP (mean over seeds) | -1.97 | -2.17 |
| ΔTIDE Dupe (dAP) | -0.01 | +1.18 |
| ΔTIDE Bkg (dAP) | +0.14 | -0.08 |
| ΔTIDE Cls (dAP) | +0.38 | +0.33 |
| ΔTIDE Loc (dAP) | -0.50 | -0.53 |
| ΔTIDE Miss (dAP) | +0.36 | +0.13 |
| ΔTIDE FalsePos (dAP) | +2.25 | +1.24 |
| FP32 threshold (split A) | 0.23 | 0.19 |
| **P1 box drift (FP32 anchors with score >= 0.1)** | | |
| mean IoU(FP32 box, INT8 box) | 0.961 [0.960, 0.963] * | 0.964 [0.963, 0.966] * |
| fraction with IoU < 0.9 | 0.055 [0.049, 0.060] * | 0.040 [0.034, 0.046] * |
| **P2 score gap and duplicates** | | |
| gap before NMS/top-k: FP32 | 0.021 [0.020, 0.023] * | 0.364 [0.346, 0.380] * |
| gap before NMS/top-k: INT8 | 0.024 [0.022, 0.025] * | 0.321 [0.306, 0.335] * |
| Δgap before NMS/top-k | +0.002 [+0.002, +0.003] * | -0.043 [-0.047, -0.039] * |
| Δ top-2 score before NMS/top-k | -0.015 [-0.017, -0.013] * | +0.022 [+0.019, +0.025] * |
| Δgap after NMS/top-k (final dets) | -0.016 [-0.018, -0.013] * | -0.044 [-0.048, -0.040] * |
| Δ duplicates per image at FP32 threshold | +0.021 [-0.023, +0.063] | +0.323 [+0.244, +0.396] * |
| **P3 rank agreement** | | |
| Kendall τ, FP32 top-100 | 0.720 [0.710, 0.729] * | 0.548 [0.538, 0.558] * |
| Kendall τ, FP32 anchors with score >= 0.05 (control) | 0.736 [0.724, 0.747] * | 0.642 [0.620, 0.664] * |
| anchors with FP32 score >= 0.05 per image | 82.4 [75.3, 89.0] * | 12.0 [10.9, 13.2] * |
| top-10 Jaccard | 0.744 [0.726, 0.761] * | 0.579 [0.564, 0.593] * |
| top-100 Jaccard | 0.759 [0.751, 0.768] * | 0.614 [0.606, 0.622] * |
| **P4 calibration at FP32 threshold (split B)** | | |
| ΔD-ECE | -0.0030 [-0.0129, +0.0126] | -0.0011 [-0.0106, +0.0164] |
| ΔLaECE₀ | -0.0035 [-0.0152, +0.0061] | -0.0015 [-0.0100, +0.0124] |
| **P5 operating point (split B)** | | |
| ΔF1 at FP32 threshold | -0.0028 [-0.0100, +0.0050] | -0.0234 [-0.0303, -0.0161] * |
| ΔLRP at FP32 threshold (lower=better) | +0.0041 [-0.0011, +0.0091] | +0.0205 [+0.0153, +0.0257] * |
| ΔF1 at INT8's own re-tuned threshold | -0.0050 [-0.0121, +0.0030] | -0.0223 [-0.0297, -0.0142] * |
| GTs lost (detected by FP32, missed by INT8) | 0.024 [0.018, 0.031] * | 0.033 [0.026, 0.040] * |
| GTs gained | 0.015 [0.010, 0.020] * | 0.014 [0.010, 0.019] * |
