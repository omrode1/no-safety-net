# Phase 3b: 2026-11-28_phase2-yolo26n-subset500_232530

`*` = 95% CI excludes 0. Δ = INT8 − FP32. Seeds averaged.

## int8_minmax_n512_s8_kfo2ocls_emu

| | NMS head | NMS-free head |
|---|---|---|
| Δlogit of FP32 top-1 (per GT) | -0.417 [-0.466, -0.372] * | -1.691 [-1.903, -1.485] * |
| Δlogit of FP32 top-2 (per GT) | -0.414 [-0.464, -0.370] * | -1.266 [-1.436, -1.104] * |
| Kendall τ, FP32 top-10 | +0.353 [+0.329, +0.374] * | +0.555 [+0.535, +0.575] * |
| Kendall τ, FP32 top-20 | +0.499 [+0.479, +0.517] * | +0.511 [+0.495, +0.528] * |
| ΔF1 raw INT8 @ FP32 threshold | -0.006 [-0.014, +0.003] | -0.006 [-0.014, +0.002] |
| ΔF1 label-free alignment (class-agnostic) @ FP32 thr. | -0.006 [-0.014, +0.003] | -0.008 [-0.016, -0.000] * |
| ΔF1 label-free alignment (per class) @ FP32 thr. | -0.015 [-0.024, -0.006] * | -0.011 [-0.019, -0.002] * |
| ΔF1 own threshold re-tuned with labels | -0.006 [-0.014, +0.003] | -0.008 [-0.015, +0.000] |
| median Δlogit top-1 / share negative | -0.28 / 0.79 | -0.21 / 0.75 |
