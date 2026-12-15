Values: estimate [95% bootstrap CI over images], seeds averaged per image. `*` = CI excludes 0.
o2m = one-to-many head + NMS; o2o = one-to-one NMS-free head. Δ = INT8 − FP32 (paired).

**FP32 TIDE (dAP):** o2m: Dupe 0.79, Bkg 4.17, Loc 5.20; o2o: Dupe 1.06, Bkg 4.48, Loc 4.60

## int8_entropy_n512_s8_mo_trt  (configs: int8_entropy_n512_s8_mo_s0_trt, int8_entropy_n512_s8_mo_s1_trt, int8_entropy_n512_s8_mo_s2_trt)

| | NMS head (o2m) | NMS-free head (o2o) |
|---|---|---|
| ΔAP (mean over seeds) | -2.08 | -2.26 |
| ΔTIDE Dupe (dAP) | +0.04 | +1.30 |
| ΔTIDE Bkg (dAP) | +0.15 | -0.57 |
| ΔTIDE Cls (dAP) | +0.43 | +0.62 |
| ΔTIDE Loc (dAP) | -0.51 | -0.54 |
| ΔTIDE Miss (dAP) | +0.38 | +0.14 |
| ΔTIDE FalsePos (dAP) | +2.28 | +0.91 |
| FP32 threshold (split A) | 0.23 | 0.19 |
| **P1 box drift (FP32 anchors with score >= 0.1)** | | |
| mean IoU(FP32 box, INT8 box) | 0.956 [0.954, 0.957] * | 0.958 [0.957, 0.960] * |
| fraction with IoU < 0.9 | 0.067 [0.060, 0.073] * | 0.048 [0.041, 0.055] * |
| **P2 score gap and duplicates** | | |
| gap before NMS/top-k: FP32 | 0.021 [0.020, 0.023] * | 0.363 [0.346, 0.380] * |
| gap before NMS/top-k: INT8 | 0.026 [0.025, 0.027] * | 0.305 [0.291, 0.320] * |
| Δgap before NMS/top-k | +0.004 [+0.004, +0.005] * | -0.058 [-0.062, -0.053] * |
| Δ top-2 score before NMS/top-k | -0.017 [-0.019, -0.015] * | +0.019 [+0.015, +0.023] * |
| Δgap after NMS/top-k (final dets) | -0.017 [-0.020, -0.014] * | -0.059 [-0.064, -0.055] * |
| Δ duplicates per image at FP32 threshold | +0.043 [-0.003, +0.087] | +0.279 [+0.195, +0.355] * |
| **P3 rank agreement** | | |
| Kendall τ, FP32 top-100 | 0.709 [0.700, 0.719] * | 0.531 [0.522, 0.541] * |
| Kendall τ, FP32 anchors with score >= 0.05 (control) | 0.711 [0.698, 0.723] * | 0.625 [0.603, 0.647] * |
| anchors with FP32 score >= 0.05 per image | 82.4 [75.3, 89.0] * | 12.0 [10.9, 13.2] * |
| top-10 Jaccard | 0.716 [0.697, 0.733] * | 0.568 [0.552, 0.581] * |
| top-100 Jaccard | 0.755 [0.746, 0.764] * | 0.600 [0.592, 0.608] * |
| **P4 calibration at FP32 threshold (split B)** | | |
| ΔD-ECE | -0.0032 [-0.0137, +0.0107] | +0.0109 [+0.0029, +0.0286] * |
| ΔLaECE₀ | -0.0018 [-0.0144, +0.0065] | +0.0030 [-0.0080, +0.0179] |
| **P5 operating point (split B)** | | |
| ΔF1 at FP32 threshold | -0.0057 [-0.0130, +0.0024] | -0.0268 [-0.0349, -0.0189] * |
| ΔLRP at FP32 threshold (lower=better) | +0.0087 [+0.0036, +0.0137] * | +0.0232 [+0.0180, +0.0290] * |
| ΔF1 at INT8's own re-tuned threshold | -0.0049 [-0.0123, +0.0032] | -0.0274 [-0.0352, -0.0196] * |
| GTs lost (detected by FP32, missed by INT8) | 0.025 [0.019, 0.031] * | 0.044 [0.037, 0.053] * |
| GTs gained | 0.016 [0.012, 0.021] * | 0.012 [0.008, 0.016] * |
