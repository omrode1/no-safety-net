# Phase 3b: 2026-11-28_phase2-yolo26n-subset500_233712

`*` = 95% CI excludes 0. Δ = INT8 − FP32. Seeds averaged.

## int8_minmax_n512_s8_kfo2mcls_emu

| | NMS head | NMS-free head |
|---|---|---|
| Δlogit of FP32 top-1 (per GT) | -0.265 [-0.312, -0.226] * | -1.997 [-2.203, -1.791] * |
| Δlogit of FP32 top-2 (per GT) | -0.260 [-0.309, -0.220] * | -1.637 [-1.815, -1.474] * |
| Kendall τ, FP32 top-10 | +0.607 [+0.584, +0.629] * | +0.485 [+0.467, +0.503] * |
| Kendall τ, FP32 top-20 | +0.666 [+0.648, +0.681] * | +0.450 [+0.435, +0.465] * |
| ΔF1 raw INT8 @ FP32 threshold | -0.007 [-0.015, +0.001] | -0.031 [-0.044, -0.019] * |
| ΔF1 label-free alignment (class-agnostic) @ FP32 thr. | -0.007 [-0.015, +0.001] | -0.015 [-0.024, -0.006] * |
| ΔF1 label-free alignment (per class) @ FP32 thr. | -0.013 [-0.022, -0.004] * | -0.023 [-0.032, -0.013] * |
| ΔF1 own threshold re-tuned with labels | -0.008 [-0.016, +0.001] | -0.015 [-0.024, -0.006] * |
| median Δlogit top-1 / share negative | -0.12 / 0.73 | -0.68 / 0.77 |
