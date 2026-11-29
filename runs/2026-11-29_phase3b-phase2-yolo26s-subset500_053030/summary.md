# Phase 3b: 2026-11-29_phase2-yolo26s-subset500_051342

`*` = 95% CI excludes 0. Δ = INT8 − FP32. Seeds averaged.

## int8_minmax_n512_s8_kfo2ocls_emu

| | NMS head | NMS-free head |
|---|---|---|
| Δlogit of FP32 top-1 (per GT) | -0.275 [-0.325, -0.232] * | -1.391 [-1.553, -1.245] * |
| Δlogit of FP32 top-2 (per GT) | -0.239 [-0.283, -0.197] * | -1.095 [-1.234, -0.968] * |
| Kendall τ, FP32 top-10 | +0.353 [+0.333, +0.372] * | +0.556 [+0.535, +0.575] * |
| Kendall τ, FP32 top-20 | +0.530 [+0.510, +0.548] * | +0.516 [+0.500, +0.532] * |
| ΔF1 raw INT8 @ FP32 threshold | -0.020 [-0.028, -0.012] * | -0.012 [-0.021, -0.003] * |
| ΔF1 label-free alignment (class-agnostic) @ FP32 thr. | -0.018 [-0.027, -0.010] * | -0.014 [-0.024, -0.005] * |
| ΔF1 label-free alignment (per class) @ FP32 thr. | -0.021 [-0.030, -0.013] * | -0.016 [-0.025, -0.007] * |
| ΔF1 own threshold re-tuned with labels | -0.019 [-0.028, -0.011] * | -0.014 [-0.023, -0.005] * |
| median Δlogit top-1 / share negative | -0.10 / 0.63 | -0.12 / 0.66 |
