# Phase 3b: 2026-11-28_phase2-yolov10n-subset500_235632

`*` = 95% CI excludes 0. Δ = INT8 − FP32. Seeds averaged.

## int8_minmax_n512_s8_kfo2mcls_emu

| | NMS head | NMS-free head |
|---|---|---|
| Δlogit of FP32 top-1 (per GT) | -0.260 [-0.290, -0.230] * | -1.045 [-1.162, -0.942] * |
| Δlogit of FP32 top-2 (per GT) | -0.256 [-0.288, -0.224] * | -0.703 [-0.795, -0.613] * |
| Kendall τ, FP32 top-10 | +0.635 [+0.613, +0.657] * | +0.559 [+0.540, +0.577] * |
| Kendall τ, FP32 top-20 | +0.685 [+0.668, +0.703] * | +0.528 [+0.514, +0.542] * |
| ΔF1 raw INT8 @ FP32 threshold | -0.014 [-0.023, -0.006] * | -0.016 [-0.027, -0.007] * |
| ΔF1 label-free alignment (class-agnostic) @ FP32 thr. | -0.012 [-0.021, -0.003] * | -0.017 [-0.027, -0.008] * |
| ΔF1 label-free alignment (per class) @ FP32 thr. | -0.014 [-0.022, -0.005] * | -0.018 [-0.028, -0.009] * |
| ΔF1 own threshold re-tuned with labels | -0.011 [-0.020, -0.003] * | -0.016 [-0.025, -0.007] * |
| median Δlogit top-1 / share negative | -0.13 / 0.75 | -0.31 / 0.76 |
