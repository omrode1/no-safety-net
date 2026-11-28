# Phase 3b: 2026-11-29_phase2-yolov10n-subset500_043959

`*` = 95% CI excludes 0. Δ = INT8 − FP32. Seeds averaged.

## int8_minmax_n512_s8_nncf_emu

| | NMS head | NMS-free head |
|---|---|---|
| Δlogit of FP32 top-1 (per GT) | -0.151 [-0.173, -0.131] * | -0.616 [-0.705, -0.524] * |
| Δlogit of FP32 top-2 (per GT) | -0.141 [-0.161, -0.121] * | -0.335 [-0.408, -0.262] * |
| Kendall τ, FP32 top-10 | +0.546 [+0.523, +0.567] * | +0.659 [+0.640, +0.677] * |
| Kendall τ, FP32 top-20 | +0.678 [+0.663, +0.693] * | +0.635 [+0.620, +0.649] * |
| ΔF1 raw INT8 @ FP32 threshold | -0.004 [-0.014, +0.004] | -0.011 [-0.019, -0.003] * |
| ΔF1 label-free alignment (class-agnostic) @ FP32 thr. | -0.005 [-0.014, +0.004] | -0.012 [-0.020, -0.004] * |
| ΔF1 label-free alignment (per class) @ FP32 thr. | -0.007 [-0.015, +0.001] | -0.011 [-0.019, -0.003] * |
| ΔF1 own threshold re-tuned with labels | -0.004 [-0.013, +0.004] | -0.012 [-0.020, -0.004] * |
| median Δlogit top-1 / share negative | -0.08 / 0.66 | -0.18 / 0.74 |
