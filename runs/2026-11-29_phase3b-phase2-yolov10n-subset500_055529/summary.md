# Phase 3b: 2026-11-29_phase2-yolov10n-subset500_054540

`*` = 95% CI excludes 0. Δ = INT8 − FP32. Seeds averaged.

## int8_minmax_n512_s8_fout_emu

| | NMS head | NMS-free head |
|---|---|---|
| Δlogit of FP32 top-1 (per GT) | -0.299 [-0.330, -0.269] * | -1.045 [-1.162, -0.941] * |
| Δlogit of FP32 top-2 (per GT) | -0.296 [-0.328, -0.264] * | -0.702 [-0.793, -0.612] * |
| Kendall τ, FP32 top-10 | +0.502 [+0.484, +0.522] * | +0.553 [+0.534, +0.570] * |
| Kendall τ, FP32 top-20 | +0.616 [+0.599, +0.633] * | +0.524 [+0.509, +0.538] * |
| ΔF1 raw INT8 @ FP32 threshold | -0.016 [-0.026, -0.008] * | -0.017 [-0.028, -0.007] * |
| ΔF1 label-free alignment (class-agnostic) @ FP32 thr. | -0.013 [-0.021, -0.004] * | -0.017 [-0.027, -0.008] * |
| ΔF1 label-free alignment (per class) @ FP32 thr. | -0.017 [-0.026, -0.008] * | -0.018 [-0.028, -0.009] * |
| ΔF1 own threshold re-tuned with labels | -0.012 [-0.022, -0.002] * | -0.015 [-0.024, -0.006] * |
| median Δlogit top-1 / share negative | -0.18 / 0.79 | -0.31 / 0.77 |
