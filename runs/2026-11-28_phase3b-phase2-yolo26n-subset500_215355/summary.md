# Phase 3b: 2026-11-28_phase2-yolo26n-subset500_210248

`*` = 95% CI excludes 0. Δ = INT8 − FP32. Seeds averaged.

## int8_minmax_n512_s8_pt_emu

| | NMS head | NMS-free head |
|---|---|---|
| Δlogit of FP32 top-1 (per GT) | -0.656 [-0.721, -0.597] * | -2.917 [-3.175, -2.660] * |
| Δlogit of FP32 top-2 (per GT) | -0.646 [-0.707, -0.588] * | -2.263 [-2.459, -2.081] * |
| Kendall τ, FP32 top-10 | +0.327 [+0.304, +0.350] * | +0.429 [+0.407, +0.450] * |
| Kendall τ, FP32 top-20 | +0.452 [+0.429, +0.471] * | +0.395 [+0.380, +0.412] * |
| ΔF1 raw INT8 @ FP32 threshold | -0.017 [-0.027, -0.005] * | -0.060 [-0.075, -0.044] * |
| ΔF1 label-free alignment (class-agnostic) @ FP32 thr. | -0.016 [-0.026, -0.005] * | -0.031 [-0.043, -0.019] * |
| ΔF1 label-free alignment (per class) @ FP32 thr. | -0.019 [-0.028, -0.009] * | -0.038 [-0.050, -0.026] * |
| ΔF1 own threshold re-tuned with labels | -0.017 [-0.027, -0.005] * | -0.033 [-0.045, -0.020] * |
| median Δlogit top-1 / share negative | -0.47 / 0.82 | -1.08 / 0.86 |
