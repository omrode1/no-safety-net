# Phase 3b: 2026-11-29_phase2-yolov10s-subset500_001357

`*` = 95% CI excludes 0. Δ = INT8 − FP32. Seeds averaged.

## int8_minmax_n512_s8_emu

| | NMS head | NMS-free head |
|---|---|---|
| Δlogit of FP32 top-1 (per GT) | -0.157 [-0.181, -0.136] * | -0.690 [-0.779, -0.614] * |
| Δlogit of FP32 top-2 (per GT) | -0.149 [-0.172, -0.126] * | -0.457 [-0.521, -0.391] * |
| Kendall τ, FP32 top-10 | +0.522 [+0.501, +0.542] * | +0.657 [+0.641, +0.673] * |
| Kendall τ, FP32 top-20 | +0.673 [+0.659, +0.688] * | +0.624 [+0.610, +0.637] * |
| ΔF1 raw INT8 @ FP32 threshold | -0.005 [-0.013, +0.003] | -0.006 [-0.013, +0.001] |
| ΔF1 label-free alignment (class-agnostic) @ FP32 thr. | -0.004 [-0.012, +0.003] | -0.005 [-0.012, +0.001] |
| ΔF1 label-free alignment (per class) @ FP32 thr. | -0.007 [-0.015, +0.001] | -0.005 [-0.013, +0.002] |
| ΔF1 own threshold re-tuned with labels | -0.006 [-0.014, +0.000] | -0.009 [-0.017, -0.002] * |
| median Δlogit top-1 / share negative | -0.08 / 0.66 | -0.22 / 0.79 |
