Values: estimate [95% bootstrap CI over images], seeds averaged per image. `*` = CI excludes 0.
o2m = one-to-many head + NMS; o2o = one-to-one NMS-free head. Δ = INT8 − FP32 (paired).

**FP32 TIDE (dAP):** o2m: Dupe 0.79, Bkg 4.17, Loc 5.20; o2o: Dupe 1.06, Bkg 4.48, Loc 4.60

## int8_entropy_n512_s8_kfo2oclsheadout_mo_trt  (configs: int8_entropy_n512_s8_kfo2oclsheadout_mo_s0_trt, int8_entropy_n512_s8_kfo2oclsheadout_mo_s1_trt, int8_entropy_n512_s8_kfo2oclsheadout_mo_s2_trt)

| | NMS head (o2m) | NMS-free head (o2o) |
|---|---|---|
| ΔAP (mean over seeds) | -2.01 | -1.16 |
| ΔTIDE Dupe (dAP) | -0.01 | +0.12 |
| ΔTIDE Bkg (dAP) | +0.10 | +0.13 |
| ΔTIDE Cls (dAP) | +0.44 | +0.43 |
| ΔTIDE Loc (dAP) | -0.48 | -0.30 |
| ΔTIDE Miss (dAP) | +0.34 | +0.16 |
| ΔTIDE FalsePos (dAP) | +2.10 | +0.02 |
| FP32 threshold (split A) | 0.23 | 0.19 |
| **P1 box drift (FP32 anchors with score >= 0.1)** | | |
| mean IoU(FP32 box, INT8 box) | 0.961 [0.960, 0.963] * | 0.964 [0.963, 0.966] * |
| fraction with IoU < 0.9 | 0.054 [0.048, 0.059] * | 0.041 [0.035, 0.048] * |
| **P2 score gap and duplicates** | | |
| gap before NMS/top-k: FP32 | 0.021 [0.020, 0.023] * | 0.363 [0.346, 0.380] * |
| gap before NMS/top-k: INT8 | 0.024 [0.022, 0.025] * | 0.350 [0.334, 0.367] * |
| Δgap before NMS/top-k | +0.002 [+0.002, +0.003] * | -0.013 [-0.016, -0.010] * |
| Δ top-2 score before NMS/top-k | -0.015 [-0.017, -0.013] * | -0.000 [-0.002, +0.001] |
| Δgap after NMS/top-k (final dets) | -0.015 [-0.018, -0.013] * | -0.014 [-0.016, -0.010] * |
| Δ duplicates per image at FP32 threshold | +0.021 [-0.021, +0.061] | +0.036 [-0.023, +0.089] |
| **P3 rank agreement** | | |
| Kendall τ, FP32 top-100 | 0.720 [0.710, 0.730] * | 0.574 [0.564, 0.584] * |
| Kendall τ, FP32 anchors with score >= 0.05 (control) | 0.738 [0.726, 0.749] * | 0.672 [0.649, 0.694] * |
| anchors with FP32 score >= 0.05 per image | 82.4 [75.3, 89.0] * | 12.0 [10.9, 13.2] * |
| top-10 Jaccard | 0.745 [0.727, 0.762] * | 0.646 [0.631, 0.661] * |
| top-100 Jaccard | 0.760 [0.751, 0.768] * | 0.657 [0.648, 0.665] * |
| **P4 calibration at FP32 threshold (split B)** | | |
| ΔD-ECE | +0.0029 [-0.0089, +0.0159] | +0.0010 [-0.0120, +0.0158] |
| ΔLaECE₀ | -0.0002 [-0.0122, +0.0091] | -0.0075 [-0.0184, +0.0039] |
| **P5 operating point (split B)** | | |
| ΔF1 at FP32 threshold | -0.0003 [-0.0069, +0.0066] | -0.0071 [-0.0140, +0.0002] |
| ΔLRP at FP32 threshold (lower=better) | +0.0027 [-0.0023, +0.0072] | +0.0092 [+0.0041, +0.0143] * |
| ΔF1 at INT8's own re-tuned threshold | -0.0007 [-0.0073, +0.0064] | -0.0083 [-0.0152, -0.0012] * |
| GTs lost (detected by FP32, missed by INT8) | 0.023 [0.018, 0.030] * | 0.027 [0.022, 0.034] * |
| GTs gained | 0.016 [0.011, 0.021] * | 0.015 [0.010, 0.020] * |
