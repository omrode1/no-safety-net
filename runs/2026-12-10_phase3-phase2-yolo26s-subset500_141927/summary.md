Values: estimate [95% bootstrap CI over images], seeds averaged per image. `*` = CI excludes 0.
o2m = one-to-many head + NMS; o2o = one-to-one NMS-free head. Δ = INT8 − FP32 (paired).

**FP32 TIDE (dAP):** o2m: Dupe 0.75, Bkg 5.01, Loc 4.50; o2o: Dupe 1.22, Bkg 4.95, Loc 4.35

## int8_minmax_n512_s8_symo2omul_emu  (configs: int8_minmax_n512_s8_symo2omul_s0_emu, int8_minmax_n512_s8_symo2omul_s1_emu, int8_minmax_n512_s8_symo2omul_s2_emu)

| | NMS head (o2m) | NMS-free head (o2o) |
|---|---|---|
| ΔAP (mean over seeds) | -2.75 | -4.56 |
| ΔTIDE Dupe (dAP) | -0.53 | -0.80 |
| ΔTIDE Bkg (dAP) | -0.91 | -0.79 |
| ΔTIDE Cls (dAP) | -0.65 | -0.09 |
| ΔTIDE Loc (dAP) | -0.54 | -0.41 |
| ΔTIDE Miss (dAP) | -0.39 | +0.10 |
| ΔTIDE FalsePos (dAP) | +1.08 | -0.07 |
| FP32 threshold (split A) | 0.29 | 0.25 |
| **P1 box drift (FP32 anchors with score >= 0.1)** | | |
| mean IoU(FP32 box, INT8 box) | 0.934 [0.932, 0.936] * | 0.930 [0.927, 0.932] * |
| fraction with IoU < 0.9 | 0.141 [0.130, 0.152] * | 0.178 [0.163, 0.194] * |
| **P2 score gap and duplicates** | | |
| gap before NMS/top-k: FP32 | 0.022 [0.021, 0.024] * | 0.443 [0.427, 0.460] * |
| gap before NMS/top-k: INT8 | 0.032 [0.030, 0.033] * | 0.361 [0.346, 0.377] * |
| Δgap before NMS/top-k | +0.009 [+0.008, +0.010] * | -0.082 [-0.088, -0.076] * |
| Δ top-2 score before NMS/top-k | -0.002 [-0.005, +0.000] | -0.015 [-0.017, -0.012] * |
| Δgap after NMS/top-k (final dets) | -0.003 [-0.006, +0.001] | -0.083 [-0.090, -0.077] * |
| Δ duplicates per image at FP32 threshold | +0.109 [+0.069, +0.149] * | -0.143 [-0.203, -0.083] * |
| **P3 rank agreement** | | |
| Kendall τ, FP32 top-100 | 0.641 [0.631, 0.652] * | 0.389 [0.379, 0.398] * |
| Kendall τ, FP32 anchors with score >= 0.05 (control) | 0.654 [0.637, 0.669] * | 0.527 [0.502, 0.552] * |
| anchors with FP32 score >= 0.05 per image | 92.7 [85.1, 100.0] * | 14.2 [12.8, 15.6] * |
| top-10 Jaccard | 0.649 [0.625, 0.670] * | 0.475 [0.460, 0.489] * |
| top-100 Jaccard | 0.651 [0.639, 0.663] * | 0.426 [0.416, 0.436] * |
| **P4 calibration at FP32 threshold (split B)** | | |
| ΔD-ECE | -0.0051 [-0.0157, +0.0120] | +0.0538 [+0.0283, +0.0729] * |
| ΔLaECE₀ | +0.0008 [-0.0088, +0.0161] | +0.0437 [+0.0241, +0.0583] * |
| **P5 operating point (split B)** | | |
| ΔF1 at FP32 threshold | -0.0211 [-0.0293, -0.0127] * | -0.0362 [-0.0480, -0.0248] * |
| ΔLRP at FP32 threshold (lower=better) | +0.0280 [+0.0208, +0.0351] * | +0.0332 [+0.0254, +0.0417] * |
| ΔF1 at INT8's own re-tuned threshold | -0.0180 [-0.0259, -0.0099] * | -0.0299 [-0.0407, -0.0190] * |
| GTs lost (detected by FP32, missed by INT8) | 0.029 [0.023, 0.037] * | 0.089 [0.076, 0.103] * |
| GTs gained | 0.028 [0.022, 0.035] * | 0.013 [0.009, 0.018] * |
