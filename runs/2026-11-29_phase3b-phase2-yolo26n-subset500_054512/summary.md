# Phase 3b: 2026-11-29_phase2-yolo26n-subset500_053521

`*` = 95% CI excludes 0. Δ = INT8 − FP32. Seeds averaged.

## int8_minmax_n512_s8_fout_emu

| | NMS head | NMS-free head |
|---|---|---|
| Δlogit of FP32 top-1 (per GT) | -0.416 [-0.465, -0.372] * | -1.996 [-2.203, -1.791] * |
| Δlogit of FP32 top-2 (per GT) | -0.412 [-0.463, -0.369] * | -1.637 [-1.813, -1.472] * |
| Kendall τ, FP32 top-10 | +0.344 [+0.322, +0.364] * | +0.480 [+0.461, +0.498] * |
| Kendall τ, FP32 top-20 | +0.489 [+0.470, +0.506] * | +0.446 [+0.431, +0.462] * |
| ΔF1 raw INT8 @ FP32 threshold | -0.007 [-0.014, +0.002] | -0.023 [-0.035, -0.012] * |
| ΔF1 label-free alignment (class-agnostic) @ FP32 thr. | -0.007 [-0.015, +0.002] | -0.020 [-0.030, -0.010] * |
| ΔF1 label-free alignment (per class) @ FP32 thr. | -0.018 [-0.027, -0.008] * | -0.025 [-0.036, -0.015] * |
| ΔF1 own threshold re-tuned with labels | -0.008 [-0.015, +0.001] | -0.020 [-0.029, -0.010] * |
| median Δlogit top-1 / share negative | -0.28 / 0.80 | -0.71 / 0.77 |
