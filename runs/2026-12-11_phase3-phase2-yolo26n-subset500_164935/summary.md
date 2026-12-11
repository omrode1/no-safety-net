Values: estimate [95% bootstrap CI over images], seeds averaged per image. `*` = CI excludes 0.
o2m = one-to-many head + NMS; o2o = one-to-one NMS-free head. Δ = INT8 − FP32 (paired).

**FP32 TIDE (dAP):** o2m: Dupe 0.79, Bkg 4.17, Loc 5.20; o2o: Dupe 1.06, Bkg 4.48, Loc 4.60

## int8_minmax_n512_s8_kfheadoutinc_trtcal_trt  (configs: int8_minmax_n512_s8_kfheadoutinc_trtcal_s0_trt, int8_minmax_n512_s8_kfheadoutinc_trtcal_s1_trt, int8_minmax_n512_s8_kfheadoutinc_trtcal_s2_trt)

| | NMS head (o2m) | NMS-free head (o2o) |
|---|---|---|
| ΔAP (mean over seeds) | -2.24 | -3.02 |
| ΔTIDE Dupe (dAP) | -0.06 | +0.06 |
| ΔTIDE Bkg (dAP) | +0.01 | +0.18 |
| ΔTIDE Cls (dAP) | -0.18 | +0.69 |
| ΔTIDE Loc (dAP) | -0.22 | +0.16 |
| ΔTIDE Miss (dAP) | +0.07 | -0.03 |
| ΔTIDE FalsePos (dAP) | +2.41 | +1.38 |
| FP32 threshold (split A) | 0.23 | 0.19 |
| **P1 box drift (FP32 anchors with score >= 0.1)** | | |
| mean IoU(FP32 box, INT8 box) | 0.952 [0.950, 0.954] * | 0.957 [0.955, 0.959] * |
| fraction with IoU < 0.9 | 0.092 [0.083, 0.101] * | 0.081 [0.071, 0.092] * |
| **P2 score gap and duplicates** | | |
| gap before NMS/top-k: FP32 | 0.021 [0.020, 0.023] * | 0.364 [0.347, 0.381] * |
| gap before NMS/top-k: INT8 | 0.031 [0.030, 0.033] * | 0.319 [0.303, 0.334] * |
| Δgap before NMS/top-k | +0.010 [+0.009, +0.011] * | -0.045 [-0.050, -0.040] * |
| Δ top-2 score before NMS/top-k | -0.003 [-0.006, +0.000] | -0.001 [-0.003, +0.001] |
| Δgap after NMS/top-k (final dets) | +0.002 [-0.001, +0.006] | -0.046 [-0.051, -0.040] * |
| Δ duplicates per image at FP32 threshold | +0.025 [-0.012, +0.061] | -0.045 [-0.101, +0.004] |
| **P3 rank agreement** | | |
| Kendall τ, FP32 top-100 | 0.633 [0.622, 0.644] * | 0.438 [0.428, 0.450] * |
| Kendall τ, FP32 anchors with score >= 0.05 (control) | 0.623 [0.606, 0.638] * | 0.538 [0.513, 0.564] * |
| anchors with FP32 score >= 0.05 per image | 82.4 [75.3, 89.0] * | 12.0 [10.9, 13.2] * |
| top-10 Jaccard | 0.627 [0.605, 0.649] * | 0.519 [0.503, 0.535] * |
| top-100 Jaccard | 0.664 [0.652, 0.676] * | 0.514 [0.503, 0.524] * |
| **P4 calibration at FP32 threshold (split B)** | | |
| ΔD-ECE | -0.0119 [-0.0262, +0.0044] | +0.0303 [+0.0178, +0.0490] * |
| ΔLaECE₀ | -0.0038 [-0.0194, +0.0060] | +0.0160 [+0.0028, +0.0296] * |
| **P5 operating point (split B)** | | |
| ΔF1 at FP32 threshold | -0.0090 [-0.0170, -0.0003] * | -0.0175 [-0.0268, -0.0083] * |
| ΔLRP at FP32 threshold (lower=better) | +0.0135 [+0.0077, +0.0193] * | +0.0175 [+0.0110, +0.0240] * |
| ΔF1 at INT8's own re-tuned threshold | -0.0112 [-0.0183, -0.0030] * | -0.0154 [-0.0245, -0.0066] * |
| GTs lost (detected by FP32, missed by INT8) | 0.025 [0.019, 0.032] * | 0.046 [0.038, 0.055] * |
| GTs gained | 0.025 [0.018, 0.031] * | 0.018 [0.014, 0.024] * |
