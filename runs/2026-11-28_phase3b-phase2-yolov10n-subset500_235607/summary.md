# Phase 3b: 2026-11-28_phase2-yolov10n-subset500_234633

`*` = 95% CI excludes 0. Δ = INT8 − FP32. Seeds averaged.

## int8_minmax_n512_s8_kfo2ocls_emu

| | NMS head | NMS-free head |
|---|---|---|
| Δlogit of FP32 top-1 (per GT) | -0.298 [-0.329, -0.268] * | -0.976 [-1.098, -0.872] * |
| Δlogit of FP32 top-2 (per GT) | -0.295 [-0.328, -0.263] * | -0.600 [-0.689, -0.513] * |
| Kendall τ, FP32 top-10 | +0.523 [+0.505, +0.544] * | +0.585 [+0.565, +0.605] * |
| Kendall τ, FP32 top-20 | +0.629 [+0.611, +0.646] * | +0.552 [+0.537, +0.567] * |
| ΔF1 raw INT8 @ FP32 threshold | -0.015 [-0.025, -0.007] * | -0.013 [-0.024, -0.004] * |
| ΔF1 label-free alignment (class-agnostic) @ FP32 thr. | -0.015 [-0.025, -0.006] * | -0.012 [-0.022, -0.004] * |
| ΔF1 label-free alignment (per class) @ FP32 thr. | -0.018 [-0.027, -0.009] * | -0.016 [-0.026, -0.008] * |
| ΔF1 own threshold re-tuned with labels | -0.012 [-0.021, -0.002] * | -0.013 [-0.022, -0.004] * |
| median Δlogit top-1 / share negative | -0.18 / 0.79 | -0.19 / 0.75 |
