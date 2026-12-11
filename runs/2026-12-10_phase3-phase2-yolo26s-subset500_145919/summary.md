Values: estimate [95% bootstrap CI over images], seeds averaged per image. `*` = CI excludes 0.
o2m = one-to-many head + NMS; o2o = one-to-one NMS-free head. Δ = INT8 − FP32 (paired).

**FP32 TIDE (dAP):** o2m: Dupe 0.75, Bkg 5.01, Loc 4.50; o2o: Dupe 1.22, Bkg 4.95, Loc 4.35

## int8_minmax_n512_s8_kfo2mcls_trtcal_trt  (configs: int8_minmax_n512_s8_kfo2mcls_trtcal_s0_trt, int8_minmax_n512_s8_kfo2mcls_trtcal_s1_trt, int8_minmax_n512_s8_kfo2mcls_trtcal_s2_trt)

| | NMS head (o2m) | NMS-free head (o2o) |
|---|---|---|
| ΔAP (mean over seeds) | -2.72 | -2.50 |
| ΔTIDE Dupe (dAP) | +0.04 | -0.13 |
| ΔTIDE Bkg (dAP) | -0.32 | -0.51 |
| ΔTIDE Cls (dAP) | +0.05 | +0.24 |
| ΔTIDE Loc (dAP) | -0.18 | +0.10 |
| ΔTIDE Miss (dAP) | +0.19 | +0.72 |
| ΔTIDE FalsePos (dAP) | +1.01 | +0.28 |
| FP32 threshold (split A) | 0.29 | 0.25 |
| **P1 box drift (FP32 anchors with score >= 0.1)** | | |
| mean IoU(FP32 box, INT8 box) | 0.933 [0.931, 0.936] * | 0.941 [0.939, 0.943] * |
| fraction with IoU < 0.9 | 0.145 [0.134, 0.157] * | 0.126 [0.114, 0.139] * |
| **P2 score gap and duplicates** | | |
| gap before NMS/top-k: FP32 | 0.022 [0.021, 0.024] * | 0.443 [0.427, 0.460] * |
| gap before NMS/top-k: INT8 | 0.022 [0.021, 0.024] * | 0.391 [0.376, 0.408] * |
| Δgap before NMS/top-k | +0.000 [-0.001, +0.001] | -0.051 [-0.056, -0.047] * |
| Δ top-2 score before NMS/top-k | -0.018 [-0.021, -0.015] * | -0.009 [-0.011, -0.007] * |
| Δgap after NMS/top-k (final dets) | -0.024 [-0.028, -0.021] * | -0.052 [-0.057, -0.047] * |
| Δ duplicates per image at FP32 threshold | +0.089 [+0.045, +0.133] * | -0.095 [-0.152, -0.041] * |
| **P3 rank agreement** | | |
| Kendall τ, FP32 top-100 | 0.672 [0.661, 0.683] * | 0.412 [0.401, 0.422] * |
| Kendall τ, FP32 anchors with score >= 0.05 (control) | 0.714 [0.700, 0.727] * | 0.551 [0.525, 0.577] * |
| anchors with FP32 score >= 0.05 per image | 92.7 [85.1, 100.0] * | 14.2 [12.8, 15.6] * |
| top-10 Jaccard | 0.747 [0.726, 0.766] * | 0.504 [0.489, 0.520] * |
| top-100 Jaccard | 0.666 [0.654, 0.678] * | 0.470 [0.460, 0.481] * |
| **P4 calibration at FP32 threshold (split B)** | | |
| ΔD-ECE | +0.0108 [-0.0054, +0.0234] | +0.0367 [+0.0160, +0.0482] * |
| ΔLaECE₀ | +0.0035 [-0.0087, +0.0174] | +0.0262 [+0.0058, +0.0393] * |
| **P5 operating point (split B)** | | |
| ΔF1 at FP32 threshold | -0.0169 [-0.0258, -0.0088] * | -0.0190 [-0.0305, -0.0087] * |
| ΔLRP at FP32 threshold (lower=better) | +0.0242 [+0.0177, +0.0313] * | +0.0168 [+0.0094, +0.0251] * |
| ΔF1 at INT8's own re-tuned threshold | -0.0158 [-0.0244, -0.0080] * | -0.0219 [-0.0332, -0.0105] * |
| GTs lost (detected by FP32, missed by INT8) | 0.037 [0.029, 0.047] * | 0.066 [0.054, 0.079] * |
| GTs gained | 0.016 [0.012, 0.021] * | 0.015 [0.011, 0.019] * |
