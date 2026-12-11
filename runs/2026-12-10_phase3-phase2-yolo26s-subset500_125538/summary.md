Values: estimate [95% bootstrap CI over images], seeds averaged per image. `*` = CI excludes 0.
o2m = one-to-many head + NMS; o2o = one-to-one NMS-free head. Δ = INT8 − FP32 (paired).

**FP32 TIDE (dAP):** o2m: Dupe 0.75, Bkg 5.01, Loc 4.50; o2o: Dupe 1.22, Bkg 4.95, Loc 4.35

## int8_minmax_n512_s8_symall_emu  (configs: int8_minmax_n512_s8_symall_s0_emu, int8_minmax_n512_s8_symall_s1_emu, int8_minmax_n512_s8_symall_s2_emu)

| | NMS head (o2m) | NMS-free head (o2o) |
|---|---|---|
| ΔAP (mean over seeds) | -6.80 | -6.81 |
| ΔTIDE Dupe (dAP) | -0.72 | -1.21 |
| ΔTIDE Bkg (dAP) | -1.52 | -1.57 |
| ΔTIDE Cls (dAP) | -0.80 | -0.75 |
| ΔTIDE Loc (dAP) | -1.06 | -1.04 |
| ΔTIDE Miss (dAP) | -0.81 | -0.50 |
| ΔTIDE FalsePos (dAP) | +2.55 | +1.63 |
| FP32 threshold (split A) | 0.29 | 0.25 |
| **P1 box drift (FP32 anchors with score >= 0.1)** | | |
| mean IoU(FP32 box, INT8 box) | 0.898 [0.894, 0.901] * | 0.908 [0.904, 0.911] * |
| fraction with IoU < 0.9 | 0.298 [0.281, 0.316] * | 0.292 [0.272, 0.312] * |
| **P2 score gap and duplicates** | | |
| gap before NMS/top-k: FP32 | 0.022 [0.021, 0.024] * | 0.445 [0.430, 0.463] * |
| gap before NMS/top-k: INT8 | 0.036 [0.034, 0.038] * | 0.319 [0.304, 0.334] * |
| Δgap before NMS/top-k | +0.014 [+0.012, +0.015] * | -0.126 [-0.134, -0.120] * |
| Δ top-2 score before NMS/top-k | -0.095 [-0.103, -0.088] * | -0.016 [-0.019, -0.014] * |
| Δgap after NMS/top-k (final dets) | -0.084 [-0.091, -0.078] * | -0.129 [-0.137, -0.122] * |
| Δ duplicates per image at FP32 threshold | +0.043 [-0.012, +0.097] | -0.172 [-0.237, -0.111] * |
| **P3 rank agreement** | | |
| Kendall τ, FP32 top-100 | 0.528 [0.516, 0.541] * | 0.317 [0.307, 0.327] * |
| Kendall τ, FP32 anchors with score >= 0.05 (control) | 0.544 [0.528, 0.561] * | 0.452 [0.425, 0.478] * |
| anchors with FP32 score >= 0.05 per image | 92.7 [85.1, 100.0] * | 14.2 [12.8, 15.6] * |
| top-10 Jaccard | 0.533 [0.506, 0.556] * | 0.387 [0.372, 0.403] * |
| top-100 Jaccard | 0.547 [0.533, 0.560] * | 0.354 [0.343, 0.365] * |
| **P4 calibration at FP32 threshold (split B)** | | |
| ΔD-ECE | +0.0039 [-0.0081, +0.0298] | +0.0557 [+0.0371, +0.0845] * |
| ΔLaECE₀ | -0.0086 [-0.0229, +0.0141] | +0.0422 [+0.0242, +0.0681] * |
| **P5 operating point (split B)** | | |
| ΔF1 at FP32 threshold | -0.0483 [-0.0615, -0.0364] * | -0.0668 [-0.0823, -0.0528] * |
| ΔLRP at FP32 threshold (lower=better) | +0.0542 [+0.0445, +0.0645] * | +0.0542 [+0.0444, +0.0664] * |
| ΔF1 at INT8's own re-tuned threshold | -0.0486 [-0.0613, -0.0369] * | -0.0522 [-0.0672, -0.0389] * |
| GTs lost (detected by FP32, missed by INT8) | 0.093 [0.080, 0.109] * | 0.138 [0.121, 0.156] * |
| GTs gained | 0.019 [0.014, 0.025] * | 0.013 [0.009, 0.017] * |
