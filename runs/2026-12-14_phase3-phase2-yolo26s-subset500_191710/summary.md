Values: estimate [95% bootstrap CI over images], seeds averaged per image. `*` = CI excludes 0.
o2m = one-to-many head + NMS; o2o = one-to-one NMS-free head. Δ = INT8 − FP32 (paired).

**FP32 TIDE (dAP):** o2m: Dupe 0.75, Bkg 5.01, Loc 4.50; o2o: Dupe 1.22, Bkg 4.95, Loc 4.35

## int8_entropy_n512_s8_kfo2oclsheadout_mo_trt  (configs: int8_entropy_n512_s8_kfo2oclsheadout_mo_s0_trt, int8_entropy_n512_s8_kfo2oclsheadout_mo_s1_trt, int8_entropy_n512_s8_kfo2oclsheadout_mo_s2_trt)

| | NMS head (o2m) | NMS-free head (o2o) |
|---|---|---|
| ΔAP (mean over seeds) | -1.49 | -1.00 |
| ΔTIDE Dupe (dAP) | -0.07 | -0.18 |
| ΔTIDE Bkg (dAP) | -0.16 | -0.21 |
| ΔTIDE Cls (dAP) | -0.00 | +0.33 |
| ΔTIDE Loc (dAP) | -0.25 | -0.22 |
| ΔTIDE Miss (dAP) | -0.35 | +0.03 |
| ΔTIDE FalsePos (dAP) | +1.77 | +0.06 |
| FP32 threshold (split A) | 0.29 | 0.25 |
| **P1 box drift (FP32 anchors with score >= 0.1)** | | |
| mean IoU(FP32 box, INT8 box) | 0.958 [0.956, 0.960] * | 0.964 [0.962, 0.966] * |
| fraction with IoU < 0.9 | 0.066 [0.059, 0.074] * | 0.059 [0.050, 0.068] * |
| **P2 score gap and duplicates** | | |
| gap before NMS/top-k: FP32 | 0.022 [0.021, 0.024] * | 0.442 [0.426, 0.460] * |
| gap before NMS/top-k: INT8 | 0.024 [0.023, 0.026] * | 0.439 [0.423, 0.455] * |
| Δgap before NMS/top-k | +0.002 [+0.001, +0.003] * | -0.004 [-0.007, -0.000] * |
| Δ top-2 score before NMS/top-k | -0.004 [-0.006, -0.001] * | +0.002 [-0.000, +0.003] |
| Δgap after NMS/top-k (final dets) | -0.006 [-0.009, -0.003] * | -0.004 [-0.007, -0.000] * |
| Δ duplicates per image at FP32 threshold | +0.016 [-0.017, +0.045] | -0.025 [-0.081, +0.032] |
| **P3 rank agreement** | | |
| Kendall τ, FP32 top-100 | 0.703 [0.693, 0.713] * | 0.553 [0.542, 0.564] * |
| Kendall τ, FP32 anchors with score >= 0.05 (control) | 0.720 [0.703, 0.734] * | 0.656 [0.628, 0.682] * |
| anchors with FP32 score >= 0.05 per image | 92.7 [85.1, 100.0] * | 14.2 [12.8, 15.6] * |
| top-10 Jaccard | 0.756 [0.737, 0.773] * | 0.624 [0.608, 0.639] * |
| top-100 Jaccard | 0.730 [0.718, 0.740] * | 0.624 [0.615, 0.635] * |
| **P4 calibration at FP32 threshold (split B)** | | |
| ΔD-ECE | +0.0072 [-0.0071, +0.0205] | +0.0067 [-0.0054, +0.0235] |
| ΔLaECE₀ | +0.0064 [-0.0060, +0.0174] | +0.0083 [-0.0063, +0.0220] |
| **P5 operating point (split B)** | | |
| ΔF1 at FP32 threshold | -0.0084 [-0.0159, -0.0009] * | -0.0069 [-0.0147, +0.0009] |
| ΔLRP at FP32 threshold (lower=better) | +0.0109 [+0.0048, +0.0169] * | +0.0074 [+0.0010, +0.0140] * |
| ΔF1 at INT8's own re-tuned threshold | -0.0092 [-0.0168, -0.0016] * | -0.0077 [-0.0166, +0.0008] |
| GTs lost (detected by FP32, missed by INT8) | 0.023 [0.018, 0.029] * | 0.025 [0.019, 0.032] * |
| GTs gained | 0.023 [0.017, 0.029] * | 0.025 [0.019, 0.031] * |
