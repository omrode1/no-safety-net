Values: estimate [95% bootstrap CI over images], seeds averaged per image. `*` = CI excludes 0.
o2m = one-to-many head + NMS; o2o = one-to-one NMS-free head. Δ = INT8 − FP32 (paired).

**FP32 TIDE (dAP):** o2m: Dupe 0.75, Bkg 5.01, Loc 4.50; o2o: Dupe 1.22, Bkg 4.95, Loc 4.35

## int8_minmax_n512_s8_ncout_emu  (configs: int8_minmax_n512_s8_ncout_s0_emu, int8_minmax_n512_s8_ncout_s1_emu, int8_minmax_n512_s8_ncout_s2_emu)

| | NMS head (o2m) | NMS-free head (o2o) |
|---|---|---|
| ΔAP (mean over seeds) | -1.47 | -1.27 |
| ΔTIDE Dupe (dAP) | +0.01 | +0.01 |
| ΔTIDE Bkg (dAP) | +0.07 | -0.25 |
| ΔTIDE Cls (dAP) | +0.04 | +0.13 |
| ΔTIDE Loc (dAP) | -0.19 | -0.18 |
| ΔTIDE Miss (dAP) | +0.05 | -0.05 |
| ΔTIDE FalsePos (dAP) | +1.26 | +1.52 |
| FP32 threshold (split A) | 0.29 | 0.25 |
| **P1 box drift (FP32 anchors with score >= 0.1)** | | |
| mean IoU(FP32 box, INT8 box) | 0.957 [0.955, 0.958] * | 0.963 [0.961, 0.964] * |
| fraction with IoU < 0.9 | 0.059 [0.053, 0.066] * | 0.045 [0.038, 0.054] * |
| **P2 score gap and duplicates** | | |
| gap before NMS/top-k: FP32 | 0.022 [0.021, 0.024] * | 0.442 [0.426, 0.459] * |
| gap before NMS/top-k: INT8 | 0.027 [0.025, 0.029] * | 0.411 [0.396, 0.427] * |
| Δgap before NMS/top-k | +0.005 [+0.004, +0.005] * | -0.031 [-0.035, -0.028] * |
| Δ top-2 score before NMS/top-k | -0.006 [-0.008, -0.004] * | -0.003 [-0.005, -0.002] * |
| Δgap after NMS/top-k (final dets) | -0.005 [-0.008, -0.002] * | -0.032 [-0.036, -0.028] * |
| Δ duplicates per image at FP32 threshold | +0.027 [-0.004, +0.053] | -0.053 [-0.104, -0.009] * |
| **P3 rank agreement** | | |
| Kendall τ, FP32 top-100 | 0.735 [0.726, 0.743] * | 0.554 [0.544, 0.564] * |
| Kendall τ, FP32 anchors with score >= 0.05 (control) | 0.747 [0.733, 0.758] * | 0.663 [0.640, 0.686] * |
| anchors with FP32 score >= 0.05 per image | 92.7 [85.1, 100.0] * | 14.2 [12.8, 15.6] * |
| top-10 Jaccard | 0.754 [0.736, 0.772] * | 0.635 [0.621, 0.651] * |
| top-100 Jaccard | 0.759 [0.749, 0.770] * | 0.619 [0.611, 0.628] * |
| **P4 calibration at FP32 threshold (split B)** | | |
| ΔD-ECE | +0.0049 [-0.0084, +0.0186] | +0.0132 [+0.0011, +0.0280] * |
| ΔLaECE₀ | +0.0039 [-0.0060, +0.0173] | +0.0063 [-0.0055, +0.0191] |
| **P5 operating point (split B)** | | |
| ΔF1 at FP32 threshold | -0.0075 [-0.0145, -0.0001] * | -0.0057 [-0.0139, +0.0011] |
| ΔLRP at FP32 threshold (lower=better) | +0.0122 [+0.0061, +0.0178] * | +0.0047 [-0.0005, +0.0105] |
| ΔF1 at INT8's own re-tuned threshold | -0.0083 [-0.0153, -0.0010] * | -0.0064 [-0.0152, +0.0016] |
| GTs lost (detected by FP32, missed by INT8) | 0.019 [0.014, 0.024] * | 0.038 [0.031, 0.046] * |
| GTs gained | 0.016 [0.011, 0.021] * | 0.016 [0.011, 0.021] * |
