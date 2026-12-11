# ONNX Runtime: quantize_static Entropy calibration returns MinMax ranges

Filed upstream as microsoft/onnxruntime#34523 (2026-12-11). Tracked here in issue #9 (second finding, 2026-12-02).

- `repro.py`: exit 1 when default Entropy equals MinMax on every tensor (onnxruntime 1.32.0 and main at 3d51a42).
- Cause: Entropy defaults `num_bins = num_quantized_bins = 128` give `get_entropy_threshold` one candidate (the full
  range); `HistogramCalibrater.collect_data` builds the histogram in one `collect()` call, so it never grows past
  128 bins (except with `CalibStridedMinMax`); `quantize_static` cannot forward `num_bins` / `num_quantized_bins`.
- Prior art: #10261 (2022, same loop observation, closed unmerged), #10204 (made bins configurable in
  `create_calibrator` only), #10571 / #11928 (poor Entropy accuracy reports).
- Our pipeline is unaffected: `src/quantize.py` drives the calibrator directly with 2048 bins (PR #32).
