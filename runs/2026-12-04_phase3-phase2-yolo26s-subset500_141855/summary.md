Values: estimate [95% bootstrap CI over images], seeds averaged per image. `*` = CI excludes 0.
o2m = one-to-many head + NMS; o2o = one-to-one NMS-free head. Δ = INT8 − FP32 (paired).

**FP32 TIDE (dAP):** o2m: Dupe 0.75, Bkg 5.01, Loc 4.50; o2o: Dupe 1.22, Bkg 4.95, Loc 4.35

## int8_minmax_n512_s8_trtcal_trt  (configs: int8_minmax_n512_s8_trtcal_s0_trt, int8_minmax_n512_s8_trtcal_s1_trt, int8_minmax_n512_s8_trtcal_s2_trt)

| | NMS head (o2m) | NMS-free head (o2o) |
|---|---|---|
| ΔAP (mean over seeds) | -2.04 | -1.72 |
| ΔTIDE Dupe (dAP) | -0.09 | -0.07 |
| ΔTIDE Bkg (dAP) | +0.34 | -0.33 |
| ΔTIDE Cls (dAP) | -0.00 | +0.20 |
| ΔTIDE Loc (dAP) | -0.03 | +0.19 |
| ΔTIDE Miss (dAP) | +0.30 | +0.56 |
| ΔTIDE FalsePos (dAP) | +0.86 | +0.19 |
| FP32 threshold (split A) | 0.29 | 0.25 |
| **P1 box drift (FP32 anchors with score >= 0.1)** | | |
| mean IoU(FP32 box, INT8 box) | 0.946 [0.944, 0.948] * | 0.953 [0.950, 0.955] * |
| fraction with IoU < 0.9 | 0.106 [0.096, 0.115] * | 0.100 [0.089, 0.113] * |
| **P2 score gap and duplicates** | | |
| gap before NMS/top-k: FP32 | 0.022 [0.021, 0.024] * | 0.443 [0.428, 0.461] * |
| gap before NMS/top-k: INT8 | 0.030 [0.028, 0.031] * | 0.393 [0.377, 0.409] * |
| Δgap before NMS/top-k | +0.007 [+0.007, +0.008] * | -0.051 [-0.056, -0.046] * |
| Δ top-2 score before NMS/top-k | -0.091 [-0.095, -0.087] * | -0.010 [-0.012, -0.008] * |
| Δgap after NMS/top-k (final dets) | -0.071 [-0.075, -0.067] * | -0.052 [-0.057, -0.047] * |
| Δ duplicates per image at FP32 threshold | -0.055 [-0.089, -0.025] * | -0.097 [-0.153, -0.045] * |
| **P3 rank agreement** | | |
| Kendall τ, FP32 top-100 | 0.630 [0.620, 0.640] * | 0.413 [0.402, 0.422] * |
| Kendall τ, FP32 anchors with score >= 0.05 (control) | 0.640 [0.626, 0.654] * | 0.548 [0.523, 0.575] * |
| anchors with FP32 score >= 0.05 per image | 92.7 [85.1, 100.0] * | 14.2 [12.8, 15.6] * |
| top-10 Jaccard | 0.631 [0.609, 0.654] * | 0.502 [0.488, 0.517] * |
| top-100 Jaccard | 0.644 [0.631, 0.656] * | 0.468 [0.458, 0.478] * |
| **P4 calibration at FP32 threshold (split B)** | | |
| ΔD-ECE | +0.0455 [+0.0266, +0.0576] * | +0.0276 [+0.0109, +0.0422] * |
| ΔLaECE₀ | +0.0270 [+0.0106, +0.0398] * | +0.0293 [+0.0125, +0.0408] * |
| **P5 operating point (split B)** | | |
| ΔF1 at FP32 threshold | -0.0206 [-0.0314, -0.0093] * | -0.0208 [-0.0327, -0.0104] * |
| ΔLRP at FP32 threshold (lower=better) | +0.0145 [+0.0063, +0.0229] * | +0.0122 [+0.0053, +0.0207] * |
| ΔF1 at INT8's own re-tuned threshold | -0.0154 [-0.0237, -0.0060] * | -0.0200 [-0.0301, -0.0112] * |
| GTs lost (detected by FP32, missed by INT8) | 0.072 [0.059, 0.087] * | 0.070 [0.058, 0.082] * |
| GTs gained | 0.007 [0.004, 0.009] * | 0.015 [0.011, 0.019] * |
