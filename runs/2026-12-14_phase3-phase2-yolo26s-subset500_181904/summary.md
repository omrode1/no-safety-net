Values: estimate [95% bootstrap CI over images], seeds averaged per image. `*` = CI excludes 0.
o2m = one-to-many head + NMS; o2o = one-to-one NMS-free head. Δ = INT8 − FP32 (paired).

**FP32 TIDE (dAP):** o2m: Dupe 0.75, Bkg 5.01, Loc 4.50; o2o: Dupe 1.22, Bkg 4.95, Loc 4.35

## int8_entropy_n512_s8_kfheadout_mo_trt  (configs: int8_entropy_n512_s8_kfheadout_mo_s0_trt, int8_entropy_n512_s8_kfheadout_mo_s1_trt, int8_entropy_n512_s8_kfheadout_mo_s2_trt)

| | NMS head (o2m) | NMS-free head (o2o) |
|---|---|---|
| ΔAP (mean over seeds) | -1.48 | -2.58 |
| ΔTIDE Dupe (dAP) | -0.07 | +0.77 |
| ΔTIDE Bkg (dAP) | -0.15 | -0.52 |
| ΔTIDE Cls (dAP) | -0.04 | +0.30 |
| ΔTIDE Loc (dAP) | -0.29 | -0.37 |
| ΔTIDE Miss (dAP) | -0.35 | +0.08 |
| ΔTIDE FalsePos (dAP) | +1.82 | +1.64 |
| FP32 threshold (split A) | 0.29 | 0.25 |
| **P1 box drift (FP32 anchors with score >= 0.1)** | | |
| mean IoU(FP32 box, INT8 box) | 0.958 [0.956, 0.960] * | 0.964 [0.962, 0.966] * |
| fraction with IoU < 0.9 | 0.065 [0.058, 0.073] * | 0.059 [0.050, 0.067] * |
| **P2 score gap and duplicates** | | |
| gap before NMS/top-k: FP32 | 0.022 [0.021, 0.024] * | 0.443 [0.426, 0.460] * |
| gap before NMS/top-k: INT8 | 0.024 [0.023, 0.026] * | 0.413 [0.398, 0.430] * |
| Δgap before NMS/top-k | +0.002 [+0.001, +0.003] * | -0.029 [-0.035, -0.024] * |
| Δ top-2 score before NMS/top-k | -0.004 [-0.007, -0.001] * | +0.021 [+0.018, +0.024] * |
| Δgap after NMS/top-k (final dets) | -0.006 [-0.009, -0.003] * | -0.030 [-0.035, -0.025] * |
| Δ duplicates per image at FP32 threshold | +0.017 [-0.012, +0.044] | +0.211 [+0.132, +0.291] * |
| **P3 rank agreement** | | |
| Kendall τ, FP32 top-100 | 0.703 [0.693, 0.713] * | 0.513 [0.503, 0.523] * |
| Kendall τ, FP32 anchors with score >= 0.05 (control) | 0.721 [0.705, 0.735] * | 0.632 [0.604, 0.658] * |
| anchors with FP32 score >= 0.05 per image | 92.7 [85.1, 100.0] * | 14.2 [12.8, 15.6] * |
| top-10 Jaccard | 0.753 [0.734, 0.770] * | 0.564 [0.549, 0.579] * |
| top-100 Jaccard | 0.729 [0.718, 0.740] * | 0.569 [0.560, 0.579] * |
| **P4 calibration at FP32 threshold (split B)** | | |
| ΔD-ECE | +0.0098 [-0.0089, +0.0231] | +0.0133 [-0.0007, +0.0340] |
| ΔLaECE₀ | +0.0086 [-0.0065, +0.0207] | +0.0174 [+0.0038, +0.0346] * |
| **P5 operating point (split B)** | | |
| ΔF1 at FP32 threshold | -0.0106 [-0.0177, -0.0035] * | -0.0273 [-0.0370, -0.0179] * |
| ΔLRP at FP32 threshold (lower=better) | +0.0124 [+0.0065, +0.0185] * | +0.0239 [+0.0162, +0.0324] * |
| ΔF1 at INT8's own re-tuned threshold | -0.0121 [-0.0190, -0.0048] * | -0.0248 [-0.0342, -0.0155] * |
| GTs lost (detected by FP32, missed by INT8) | 0.024 [0.019, 0.030] * | 0.037 [0.029, 0.045] * |
| GTs gained | 0.022 [0.016, 0.028] * | 0.024 [0.018, 0.031] * |
