# Phase 3b: 2026-11-29_phase2-yolo26n-subset500_042300

`*` = 95% CI excludes 0. Δ = INT8 − FP32. Seeds averaged.

## int8_minmax_n512_s8_nncf_emu

| | NMS head | NMS-free head |
|---|---|---|
| Δlogit of FP32 top-1 (per GT) | -0.153 [-0.177, -0.130] * | -1.194 [-1.347, -1.046] * |
| Δlogit of FP32 top-2 (per GT) | -0.157 [-0.182, -0.132] * | -1.073 [-1.225, -0.946] * |
| Kendall τ, FP32 top-10 | +0.438 [+0.416, +0.460] * | +0.587 [+0.570, +0.605] * |
| Kendall τ, FP32 top-20 | +0.594 [+0.577, +0.610] * | +0.565 [+0.551, +0.578] * |
| ΔF1 raw INT8 @ FP32 threshold | -0.001 [-0.008, +0.007] | -0.014 [-0.022, -0.005] * |
| ΔF1 label-free alignment (class-agnostic) @ FP32 thr. | -0.000 [-0.007, +0.007] | -0.010 [-0.018, -0.002] * |
| ΔF1 label-free alignment (per class) @ FP32 thr. | -0.002 [-0.010, +0.005] | -0.016 [-0.025, -0.008] * |
| ΔF1 own threshold re-tuned with labels | -0.002 [-0.009, +0.005] | -0.010 [-0.019, -0.003] * |
| median Δlogit top-1 / share negative | -0.10 / 0.66 | -0.42 / 0.78 |
