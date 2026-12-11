Values: estimate [95% bootstrap CI over images], seeds averaged per image. `*` = CI excludes 0.
o2m = one-to-many head + NMS; o2o = one-to-one NMS-free head. Δ = INT8 − FP32 (paired).

**FP32 TIDE (dAP):** o2m: Dupe 0.75, Bkg 5.01, Loc 4.50; o2o: Dupe 1.22, Bkg 4.95, Loc 4.35

## int8_minmax_n512_s8_kfheadoutinc_trtcal_trt  (configs: int8_minmax_n512_s8_kfheadoutinc_trtcal_s0_trt, int8_minmax_n512_s8_kfheadoutinc_trtcal_s1_trt, int8_minmax_n512_s8_kfheadoutinc_trtcal_s2_trt)

| | NMS head (o2m) | NMS-free head (o2o) |
|---|---|---|
| ΔAP (mean over seeds) | -1.88 | -1.62 |
| ΔTIDE Dupe (dAP) | -0.12 | -0.12 |
| ΔTIDE Bkg (dAP) | +0.20 | -0.56 |
| ΔTIDE Cls (dAP) | +0.02 | +0.13 |
| ΔTIDE Loc (dAP) | -0.15 | +0.01 |
| ΔTIDE Miss (dAP) | +0.29 | +0.64 |
| ΔTIDE FalsePos (dAP) | +0.67 | +0.51 |
| FP32 threshold (split A) | 0.29 | 0.25 |
| **P1 box drift (FP32 anchors with score >= 0.1)** | | |
| mean IoU(FP32 box, INT8 box) | 0.954 [0.951, 0.956] * | 0.958 [0.956, 0.960] * |
| fraction with IoU < 0.9 | 0.088 [0.080, 0.097] * | 0.081 [0.072, 0.091] * |
| **P2 score gap and duplicates** | | |
| gap before NMS/top-k: FP32 | 0.022 [0.021, 0.024] * | 0.442 [0.427, 0.459] * |
| gap before NMS/top-k: INT8 | 0.028 [0.026, 0.030] * | 0.432 [0.416, 0.449] * |
| Δgap before NMS/top-k | +0.006 [+0.005, +0.006] * | -0.011 [-0.015, -0.006] * |
| Δ top-2 score before NMS/top-k | -0.029 [-0.032, -0.026] * | +0.001 [-0.001, +0.003] |
| Δgap after NMS/top-k (final dets) | -0.024 [-0.027, -0.020] * | -0.011 [-0.016, -0.006] * |
| Δ duplicates per image at FP32 threshold | +0.028 [-0.009, +0.061] | +0.020 [-0.039, +0.077] |
| **P3 rank agreement** | | |
| Kendall τ, FP32 top-100 | 0.644 [0.634, 0.655] * | 0.418 [0.408, 0.428] * |
| Kendall τ, FP32 anchors with score >= 0.05 (control) | 0.660 [0.645, 0.673] * | 0.554 [0.527, 0.579] * |
| anchors with FP32 score >= 0.05 per image | 92.7 [85.1, 100.0] * | 14.2 [12.8, 15.6] * |
| top-10 Jaccard | 0.676 [0.655, 0.695] * | 0.508 [0.493, 0.524] * |
| top-100 Jaccard | 0.647 [0.635, 0.659] * | 0.474 [0.464, 0.485] * |
| **P4 calibration at FP32 threshold (split B)** | | |
| ΔD-ECE | +0.0155 [-0.0011, +0.0280] | +0.0176 [-0.0003, +0.0304] |
| ΔLaECE₀ | +0.0065 [-0.0081, +0.0198] | +0.0231 [+0.0029, +0.0344] * |
| **P5 operating point (split B)** | | |
| ΔF1 at FP32 threshold | -0.0124 [-0.0211, -0.0046] * | -0.0181 [-0.0279, -0.0083] * |
| ΔLRP at FP32 threshold (lower=better) | +0.0137 [+0.0075, +0.0208] * | +0.0156 [+0.0079, +0.0235] * |
| ΔF1 at INT8's own re-tuned threshold | -0.0130 [-0.0213, -0.0052] * | -0.0230 [-0.0340, -0.0123] * |
| GTs lost (detected by FP32, missed by INT8) | 0.037 [0.030, 0.048] * | 0.042 [0.033, 0.051] * |
| GTs gained | 0.017 [0.012, 0.022] * | 0.028 [0.022, 0.035] * |
