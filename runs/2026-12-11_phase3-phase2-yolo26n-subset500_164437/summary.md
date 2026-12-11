Values: estimate [95% bootstrap CI over images], seeds averaged per image. `*` = CI excludes 0.
o2m = one-to-many head + NMS; o2o = one-to-one NMS-free head. Δ = INT8 − FP32 (paired).

**FP32 TIDE (dAP):** o2m: Dupe 0.79, Bkg 4.17, Loc 5.20; o2o: Dupe 1.06, Bkg 4.48, Loc 4.60

## int8_minmax_n512_s8_trtcal_trt  (configs: int8_minmax_n512_s8_trtcal_s0_trt, int8_minmax_n512_s8_trtcal_s1_trt, int8_minmax_n512_s8_trtcal_s2_trt)

| | NMS head (o2m) | NMS-free head (o2o) |
|---|---|---|
| ΔAP (mean over seeds) | -2.30 | -4.00 |
| ΔTIDE Dupe (dAP) | -0.10 | +0.06 |
| ΔTIDE Bkg (dAP) | +0.14 | +0.20 |
| ΔTIDE Cls (dAP) | -0.17 | +0.56 |
| ΔTIDE Loc (dAP) | -0.27 | +0.36 |
| ΔTIDE Miss (dAP) | +0.08 | +0.16 |
| ΔTIDE FalsePos (dAP) | +2.01 | +1.89 |
| FP32 threshold (split A) | 0.23 | 0.19 |
| **P1 box drift (FP32 anchors with score >= 0.1)** | | |
| mean IoU(FP32 box, INT8 box) | 0.948 [0.946, 0.950] * | 0.952 [0.950, 0.954] * |
| fraction with IoU < 0.9 | 0.104 [0.095, 0.114] * | 0.101 [0.089, 0.114] * |
| **P2 score gap and duplicates** | | |
| gap before NMS/top-k: FP32 | 0.021 [0.020, 0.023] * | 0.364 [0.347, 0.382] * |
| gap before NMS/top-k: INT8 | 0.035 [0.033, 0.036] * | 0.269 [0.256, 0.283] * |
| Δgap before NMS/top-k | +0.013 [+0.012, +0.014] * | -0.095 [-0.101, -0.089] * |
| Δ top-2 score before NMS/top-k | -0.061 [-0.065, -0.056] * | -0.012 [-0.014, -0.010] * |
| Δgap after NMS/top-k (final dets) | -0.040 [-0.043, -0.036] * | -0.097 [-0.103, -0.091] * |
| Δ duplicates per image at FP32 threshold | -0.080 [-0.128, -0.036] * | -0.167 [-0.243, -0.104] * |
| **P3 rank agreement** | | |
| Kendall τ, FP32 top-100 | 0.606 [0.595, 0.616] * | 0.427 [0.417, 0.438] * |
| Kendall τ, FP32 anchors with score >= 0.05 (control) | 0.593 [0.577, 0.607] * | 0.515 [0.490, 0.542] * |
| anchors with FP32 score >= 0.05 per image | 82.4 [75.3, 89.0] * | 12.0 [10.9, 13.2] * |
| top-10 Jaccard | 0.595 [0.573, 0.616] * | 0.507 [0.491, 0.523] * |
| top-100 Jaccard | 0.650 [0.639, 0.662] * | 0.498 [0.488, 0.509] * |
| **P4 calibration at FP32 threshold (split B)** | | |
| ΔD-ECE | +0.0082 [-0.0062, +0.0254] | +0.0714 [+0.0584, +0.0920] * |
| ΔLaECE₀ | +0.0043 [-0.0110, +0.0141] | +0.0511 [+0.0379, +0.0678] * |
| **P5 operating point (split B)** | | |
| ΔF1 at FP32 threshold | -0.0110 [-0.0207, -0.0012] * | -0.0317 [-0.0428, -0.0196] * |
| ΔLRP at FP32 threshold (lower=better) | +0.0127 [+0.0062, +0.0191] * | +0.0230 [+0.0155, +0.0306] * |
| ΔF1 at INT8's own re-tuned threshold | -0.0087 [-0.0179, +0.0005] | -0.0182 [-0.0272, -0.0085] * |
| GTs lost (detected by FP32, missed by INT8) | 0.047 [0.038, 0.057] * | 0.089 [0.079, 0.100] * |
| GTs gained | 0.016 [0.012, 0.021] * | 0.009 [0.006, 0.014] * |
