Values: estimate [95% bootstrap CI over images], seeds averaged per image. `*` = CI excludes 0.
o2m = one-to-many head + NMS; o2o = one-to-one NMS-free head. Δ = INT8 − FP32 (paired).

**FP32 TIDE (dAP):** o2m: Dupe 0.75, Bkg 5.01, Loc 4.50; o2o: Dupe 1.22, Bkg 4.95, Loc 4.35

## int8_minmax_n512_s8sym_ncout_emu  (configs: int8_minmax_n512_s8sym_ncout_s0_emu, int8_minmax_n512_s8sym_ncout_s1_emu, int8_minmax_n512_s8sym_ncout_s2_emu)

| | NMS head (o2m) | NMS-free head (o2o) |
|---|---|---|
| ΔAP (mean over seeds) | -3.13 | -2.65 |
| ΔTIDE Dupe (dAP) | -0.02 | -0.19 |
| ΔTIDE Bkg (dAP) | +0.14 | -0.62 |
| ΔTIDE Cls (dAP) | +0.24 | +0.34 |
| ΔTIDE Loc (dAP) | -0.13 | -0.02 |
| ΔTIDE Miss (dAP) | +0.12 | +0.27 |
| ΔTIDE FalsePos (dAP) | +0.93 | +0.34 |
| FP32 threshold (split A) | 0.29 | 0.25 |
| **P1 box drift (FP32 anchors with score >= 0.1)** | | |
| mean IoU(FP32 box, INT8 box) | 0.931 [0.929, 0.934] * | 0.939 [0.937, 0.941] * |
| fraction with IoU < 0.9 | 0.152 [0.141, 0.164] * | 0.133 [0.120, 0.146] * |
| **P2 score gap and duplicates** | | |
| gap before NMS/top-k: FP32 | 0.022 [0.021, 0.024] * | 0.443 [0.428, 0.461] * |
| gap before NMS/top-k: INT8 | 0.030 [0.029, 0.032] * | 0.399 [0.384, 0.415] * |
| Δgap before NMS/top-k | +0.008 [+0.007, +0.009] * | -0.044 [-0.049, -0.040] * |
| Δ top-2 score before NMS/top-k | -0.085 [-0.089, -0.080] * | -0.009 [-0.011, -0.007] * |
| Δgap after NMS/top-k (final dets) | -0.069 [-0.073, -0.064] * | -0.045 [-0.050, -0.040] * |
| Δ duplicates per image at FP32 threshold | -0.029 [-0.073, +0.012] | -0.112 [-0.176, -0.049] * |
| **P3 rank agreement** | | |
| Kendall τ, FP32 top-100 | 0.612 [0.601, 0.623] * | 0.399 [0.388, 0.410] * |
| Kendall τ, FP32 anchors with score >= 0.05 (control) | 0.624 [0.608, 0.639] * | 0.543 [0.520, 0.568] * |
| anchors with FP32 score >= 0.05 per image | 92.7 [85.1, 100.0] * | 14.2 [12.8, 15.6] * |
| top-10 Jaccard | 0.618 [0.595, 0.640] * | 0.486 [0.470, 0.502] * |
| top-100 Jaccard | 0.633 [0.620, 0.646] * | 0.460 [0.449, 0.470] * |
| **P4 calibration at FP32 threshold (split B)** | | |
| ΔD-ECE | +0.0494 [+0.0252, +0.0599] * | +0.0229 [+0.0048, +0.0380] * |
| ΔLaECE₀ | +0.0286 [+0.0069, +0.0400] * | +0.0181 [+0.0002, +0.0316] * |
| **P5 operating point (split B)** | | |
| ΔF1 at FP32 threshold | -0.0284 [-0.0392, -0.0178] * | -0.0209 [-0.0324, -0.0096] * |
| ΔLRP at FP32 threshold (lower=better) | +0.0256 [+0.0174, +0.0340] * | +0.0191 [+0.0111, +0.0278] * |
| ΔF1 at INT8's own re-tuned threshold | -0.0207 [-0.0306, -0.0108] * | -0.0236 [-0.0362, -0.0121] * |
| GTs lost (detected by FP32, missed by INT8) | 0.070 [0.057, 0.083] * | 0.065 [0.054, 0.078] * |
| GTs gained | 0.007 [0.004, 0.010] * | 0.020 [0.015, 0.025] * |

## int8_minmax_n512_s8sym_ncout_trt  (configs: int8_minmax_n512_s8sym_ncout_s0_trt, int8_minmax_n512_s8sym_ncout_s1_trt, int8_minmax_n512_s8sym_ncout_s2_trt)

| | NMS head (o2m) | NMS-free head (o2o) |
|---|---|---|
| ΔAP (mean over seeds) | -3.29 | -2.63 |
| ΔTIDE Dupe (dAP) | +0.04 | -0.19 |
| ΔTIDE Bkg (dAP) | -0.33 | -0.12 |
| ΔTIDE Cls (dAP) | +0.10 | +0.44 |
| ΔTIDE Loc (dAP) | -0.04 | -0.14 |
| ΔTIDE Miss (dAP) | -0.03 | +0.40 |
| ΔTIDE FalsePos (dAP) | +1.57 | +0.46 |
| FP32 threshold (split A) | 0.29 | 0.25 |
| **P1 box drift (FP32 anchors with score >= 0.1)** | | |
| mean IoU(FP32 box, INT8 box) | 0.931 [0.929, 0.934] * | 0.939 [0.937, 0.942] * |
| fraction with IoU < 0.9 | 0.153 [0.141, 0.165] * | 0.133 [0.120, 0.147] * |
| **P2 score gap and duplicates** | | |
| gap before NMS/top-k: FP32 | 0.022 [0.021, 0.024] * | 0.442 [0.426, 0.459] * |
| gap before NMS/top-k: INT8 | 0.030 [0.028, 0.031] * | 0.398 [0.382, 0.414] * |
| Δgap before NMS/top-k | +0.007 [+0.006, +0.008] * | -0.044 [-0.049, -0.039] * |
| Δ top-2 score before NMS/top-k | -0.084 [-0.089, -0.080] * | -0.009 [-0.012, -0.007] * |
| Δgap after NMS/top-k (final dets) | -0.069 [-0.074, -0.064] * | -0.045 [-0.051, -0.040] * |
| Δ duplicates per image at FP32 threshold | -0.040 [-0.079, -0.005] * | -0.099 [-0.164, -0.033] * |
| **P3 rank agreement** | | |
| Kendall τ, FP32 top-100 | 0.614 [0.604, 0.625] * | 0.401 [0.391, 0.412] * |
| Kendall τ, FP32 anchors with score >= 0.05 (control) | 0.627 [0.612, 0.640] * | 0.552 [0.528, 0.579] * |
| anchors with FP32 score >= 0.05 per image | 92.7 [85.1, 100.0] * | 14.2 [12.8, 15.6] * |
| top-10 Jaccard | 0.622 [0.599, 0.643] * | 0.488 [0.474, 0.504] * |
| top-100 Jaccard | 0.635 [0.621, 0.647] * | 0.460 [0.449, 0.471] * |
| **P4 calibration at FP32 threshold (split B)** | | |
| ΔD-ECE | +0.0379 [+0.0199, +0.0535] * | +0.0193 [+0.0014, +0.0347] * |
| ΔLaECE₀ | +0.0230 [+0.0018, +0.0348] * | +0.0151 [+0.0002, +0.0286] * |
| **P5 operating point (split B)** | | |
| ΔF1 at FP32 threshold | -0.0260 [-0.0374, -0.0150] * | -0.0322 [-0.0445, -0.0206] * |
| ΔLRP at FP32 threshold (lower=better) | +0.0237 [+0.0151, +0.0323] * | +0.0272 [+0.0191, +0.0358] * |
| ΔF1 at INT8's own re-tuned threshold | -0.0213 [-0.0302, -0.0124] * | -0.0292 [-0.0420, -0.0179] * |
| GTs lost (detected by FP32, missed by INT8) | 0.071 [0.058, 0.084] * | 0.074 [0.061, 0.086] * |
| GTs gained | 0.009 [0.006, 0.012] * | 0.018 [0.014, 0.023] * |
