# Phase 3b: 2026-11-29_phase2-yolo26s-subset500_003610

`*` = 95% CI excludes 0. Δ = INT8 − FP32. Seeds averaged.

## int8_minmax_n512_s8_emu

| | NMS head | NMS-free head |
|---|---|---|
| Δlogit of FP32 top-1 (per GT) | -0.275 [-0.325, -0.232] * | -1.749 [-1.924, -1.591] * |
| Δlogit of FP32 top-2 (per GT) | -0.239 [-0.283, -0.197] * | -1.395 [-1.547, -1.256] * |
| Kendall τ, FP32 top-10 | +0.353 [+0.333, +0.372] * | +0.513 [+0.494, +0.531] * |
| Kendall τ, FP32 top-20 | +0.530 [+0.510, +0.548] * | +0.478 [+0.463, +0.492] * |
| ΔF1 raw INT8 @ FP32 threshold | -0.020 [-0.028, -0.012] * | -0.023 [-0.034, -0.014] * |
| ΔF1 label-free alignment (class-agnostic) @ FP32 thr. | -0.018 [-0.027, -0.010] * | -0.018 [-0.028, -0.009] * |
| ΔF1 label-free alignment (per class) @ FP32 thr. | -0.021 [-0.030, -0.013] * | -0.027 [-0.037, -0.018] * |
| ΔF1 own threshold re-tuned with labels | -0.019 [-0.028, -0.011] * | -0.021 [-0.031, -0.011] * |
| median Δlogit top-1 / share negative | -0.10 / 0.63 | -0.56 / 0.82 |
