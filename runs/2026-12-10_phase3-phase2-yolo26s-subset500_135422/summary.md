Values: estimate [95% bootstrap CI over images], seeds averaged per image. `*` = CI excludes 0.
o2m = one-to-many head + NMS; o2o = one-to-one NMS-free head. Δ = INT8 − FP32 (paired).

**FP32 TIDE (dAP):** o2m: Dupe 0.75, Bkg 5.01, Loc 4.50; o2o: Dupe 1.22, Bkg 4.95, Loc 4.35

## int8_minmax_n512_s8_symo2oout_emu  (configs: int8_minmax_n512_s8_symo2oout_s0_emu, int8_minmax_n512_s8_symo2oout_s1_emu, int8_minmax_n512_s8_symo2oout_s2_emu)

| | NMS head (o2m) | NMS-free head (o2o) |
|---|---|---|
| ΔAP (mean over seeds) | -2.75 | -3.52 |
| ΔTIDE Dupe (dAP) | -0.53 | -1.13 |
| ΔTIDE Bkg (dAP) | -0.91 | -1.24 |
| ΔTIDE Cls (dAP) | -0.65 | -0.87 |
| ΔTIDE Loc (dAP) | -0.54 | -1.06 |
| ΔTIDE Miss (dAP) | -0.39 | -1.00 |
| ΔTIDE FalsePos (dAP) | +1.08 | +1.23 |
| FP32 threshold (split A) | 0.29 | 0.25 |
| **P1 box drift (FP32 anchors with score >= 0.1)** | | |
| mean IoU(FP32 box, INT8 box) | 0.934 [0.932, 0.936] * | 0.934 [0.932, 0.937] * |
| fraction with IoU < 0.9 | 0.141 [0.130, 0.152] * | 0.157 [0.142, 0.172] * |
| **P2 score gap and duplicates** | | |
| gap before NMS/top-k: FP32 | 0.022 [0.021, 0.024] * | 0.443 [0.427, 0.460] * |
| gap before NMS/top-k: INT8 | 0.032 [0.030, 0.033] * | 0.391 [0.376, 0.407] * |
| Δgap before NMS/top-k | +0.009 [+0.008, +0.010] * | -0.052 [-0.057, -0.048] * |
| Δ top-2 score before NMS/top-k | -0.002 [-0.005, +0.000] | -0.004 [-0.006, -0.002] * |
| Δgap after NMS/top-k (final dets) | -0.003 [-0.006, +0.001] | -0.053 [-0.058, -0.048] * |
| Δ duplicates per image at FP32 threshold | +0.109 [+0.069, +0.149] * | -0.083 [-0.136, -0.031] * |
| **P3 rank agreement** | | |
| Kendall τ, FP32 top-100 | 0.641 [0.631, 0.652] * | 0.421 [0.410, 0.431] * |
| Kendall τ, FP32 anchors with score >= 0.05 (control) | 0.654 [0.637, 0.669] * | 0.561 [0.537, 0.584] * |
| anchors with FP32 score >= 0.05 per image | 92.7 [85.1, 100.0] * | 14.2 [12.8, 15.6] * |
| top-10 Jaccard | 0.649 [0.625, 0.670] * | 0.500 [0.484, 0.515] * |
| top-100 Jaccard | 0.651 [0.639, 0.663] * | 0.474 [0.465, 0.484] * |
| **P4 calibration at FP32 threshold (split B)** | | |
| ΔD-ECE | -0.0051 [-0.0157, +0.0120] | -0.0180 [-0.0198, +0.0157] |
| ΔLaECE₀ | +0.0008 [-0.0088, +0.0161] | -0.0179 [-0.0239, +0.0086] |
| **P5 operating point (split B)** | | |
| ΔF1 at FP32 threshold | -0.0211 [-0.0293, -0.0127] * | -0.0149 [-0.0248, -0.0059] * |
| ΔLRP at FP32 threshold (lower=better) | +0.0280 [+0.0208, +0.0351] * | +0.0174 [+0.0109, +0.0245] * |
| ΔF1 at INT8's own re-tuned threshold | -0.0180 [-0.0259, -0.0099] * | -0.0156 [-0.0249, -0.0062] * |
| GTs lost (detected by FP32, missed by INT8) | 0.029 [0.023, 0.037] * | 0.061 [0.049, 0.074] * |
| GTs gained | 0.028 [0.022, 0.035] * | 0.018 [0.013, 0.024] * |
