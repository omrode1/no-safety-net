Values: estimate [95% bootstrap CI over images], seeds averaged per image. `*` = CI excludes 0.
o2m = one-to-many head + NMS; o2o = one-to-one NMS-free head. Δ = INT8 − FP32 (paired).

**FP32 TIDE (dAP):** o2m: Dupe 0.75, Bkg 5.01, Loc 4.50; o2o: Dupe 1.22, Bkg 4.95, Loc 4.35

## int8_minmax_n512_s8_symo2mbox_emu  (configs: int8_minmax_n512_s8_symo2mbox_s0_emu, int8_minmax_n512_s8_symo2mbox_s1_emu, int8_minmax_n512_s8_symo2mbox_s2_emu)

| | NMS head (o2m) | NMS-free head (o2o) |
|---|---|---|
| ΔAP (mean over seeds) | -3.75 | -2.94 |
| ΔTIDE Dupe (dAP) | -0.42 | -0.69 |
| ΔTIDE Bkg (dAP) | -0.99 | -0.94 |
| ΔTIDE Cls (dAP) | -0.66 | -0.35 |
| ΔTIDE Loc (dAP) | -0.59 | -0.57 |
| ΔTIDE Miss (dAP) | -0.40 | -0.36 |
| ΔTIDE FalsePos (dAP) | +1.27 | +0.86 |
| FP32 threshold (split A) | 0.29 | 0.25 |
| **P1 box drift (FP32 anchors with score >= 0.1)** | | |
| mean IoU(FP32 box, INT8 box) | 0.921 [0.919, 0.924] * | 0.940 [0.937, 0.942] * |
| fraction with IoU < 0.9 | 0.194 [0.181, 0.207] * | 0.132 [0.118, 0.146] * |
| **P2 score gap and duplicates** | | |
| gap before NMS/top-k: FP32 | 0.022 [0.021, 0.024] * | 0.443 [0.427, 0.460] * |
| gap before NMS/top-k: INT8 | 0.032 [0.030, 0.034] * | 0.392 [0.377, 0.408] * |
| Δgap before NMS/top-k | +0.010 [+0.009, +0.011] * | -0.051 [-0.056, -0.047] * |
| Δ top-2 score before NMS/top-k | -0.002 [-0.005, +0.001] | -0.004 [-0.006, -0.002] * |
| Δgap after NMS/top-k (final dets) | -0.007 [-0.011, -0.003] * | -0.052 [-0.057, -0.047] * |
| Δ duplicates per image at FP32 threshold | +0.176 [+0.124, +0.231] * | -0.059 [-0.117, -0.009] * |
| **P3 rank agreement** | | |
| Kendall τ, FP32 top-100 | 0.641 [0.631, 0.652] * | 0.421 [0.411, 0.431] * |
| Kendall τ, FP32 anchors with score >= 0.05 (control) | 0.654 [0.637, 0.669] * | 0.562 [0.539, 0.587] * |
| anchors with FP32 score >= 0.05 per image | 92.7 [85.1, 100.0] * | 14.2 [12.8, 15.6] * |
| top-10 Jaccard | 0.649 [0.625, 0.670] * | 0.506 [0.491, 0.522] * |
| top-100 Jaccard | 0.651 [0.639, 0.663] * | 0.478 [0.469, 0.488] * |
| **P4 calibration at FP32 threshold (split B)** | | |
| ΔD-ECE | -0.0032 [-0.0128, +0.0130] | +0.0153 [+0.0008, +0.0358] * |
| ΔLaECE₀ | +0.0012 [-0.0081, +0.0159] | +0.0073 [-0.0050, +0.0240] |
| **P5 operating point (split B)** | | |
| ΔF1 at FP32 threshold | -0.0259 [-0.0343, -0.0175] * | -0.0172 [-0.0265, -0.0086] * |
| ΔLRP at FP32 threshold (lower=better) | +0.0380 [+0.0301, +0.0455] * | +0.0174 [+0.0109, +0.0246] * |
| ΔF1 at INT8's own re-tuned threshold | -0.0223 [-0.0300, -0.0143] * | -0.0123 [-0.0213, -0.0034] * |
| GTs lost (detected by FP32, missed by INT8) | 0.030 [0.023, 0.037] * | 0.061 [0.049, 0.073] * |
| GTs gained | 0.029 [0.023, 0.035] * | 0.022 [0.017, 0.028] * |
