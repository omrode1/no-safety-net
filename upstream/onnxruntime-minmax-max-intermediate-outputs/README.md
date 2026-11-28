# Upstream bug: ONNX Runtime MinMax calibration silently discards data with `CalibMaxIntermediateOutputs`

Found 2026-11-28 while building INT8 models for this study (see NOTES.md, Phase 2 probe).
Tracking issue in this repo: see the `upstream` label.

**Status:** fix, repro and regression test are ready. **Not filed yet:** `github.com/microsoft/onnxruntime`
returned HTTP 404 (web and API) on 2026-11-28, while other Microsoft repos loaded fine. Re-check before filing.

| file | what |
|---|---|
| `repro.py` | Standalone repro on a 1-op model. `python repro.py` exits 1 on 1.32.0; `--patched` exits 0. |
| `fix.patch` | Two small fixes in `onnxruntime/python/tools/quantization/calibrate.py` (see below). |
| `test_snippet.py` | Two regression tests for `onnxruntime/test/python/quantization/test_calibration.py` (per-tensor and per-channel). Fail on 1.32.0, pass patched. |

## Two bugs, one PR
1. **`collect_data` drops data.** On a full buffer it clears without `compute_data()`. Fix: call `compute_data()` first.
2. **`merge_range` crashes on per-channel ranges.** It uses builtin `min()`/`max()` on arrays ("truth value of an array is
   ambiguous"). Until now it was effectively unreachable, because bug 1 cleared the data before any merge happened. Fix 1
   makes it reachable whenever `per_channel=True` and the option are combined. Fix: `np.minimum` / `np.maximum`.

## Why it matters for us
Our `src/quantize.py` never passes this option. On a 7.4 GB laptop it is the obvious knob to try when calibration runs out
of memory, and it would have quietly calibrated on the last few images only. INT8 numbers would still look plausible.

## Steps to file (Om's GitHub account; public)
1. Search upstream issues/PRs for `CalibMaxIntermediateOutputs` / `max_intermediate_outputs` (could not be done: repo 404).
2. If no existing report: fork, branch `fix/minmax-max-intermediate-outputs`, apply `fix.patch`, add the test from
   `test_snippet.py`, run `python -m pytest onnxruntime/test/python/quantization/test_calibration.py`.
3. Open the issue (text below), then the PR referencing it. Follow upstream's CONTRIBUTING (CLA may be required).

---

## Draft issue

**Title:** `MinMaxCalibrater discards calibration data when max_intermediate_outputs (CalibMaxIntermediateOutputs) is set`

**Describe the issue**
In `MinMaxCalibrater.collect_data`, when the buffer reaches `max_intermediate_outputs`, the buffer is cleared
with `clear_collected_data()` without first calling `compute_data()`. Ranges from those samples are never merged into
`calibrate_tensors_range`. The parameter's docstring says it is the "maximum number of intermediate outputs before an
intermediate range is computed", so the intended behaviour is to compute and merge, then clear.

Consequences when using `quantize_static(..., extra_options={"CalibMaxIntermediateOutputs": N})`:
- Only the last `num_samples % N` samples are used for calibration, **silently**. The quantized model is still produced and can look reasonable.
- If `num_samples % N == 0`, `ValueError: No data is collected.` is raised although data was provided.

**To reproduce**
`repro.py` (attached): a 1-op model, 5 samples with the extreme value only in the first one.

```
onnxruntime 1.32.0
max_intermediate_outputs=None  range of X = (0.1, 100.0)   OK
max_intermediate_outputs=2     range of X = (1.0, 1.0)     WRONG  (only the last sample)
max_intermediate_outputs=5     ValueError: No data is collected.
```

**Expected:** the same range as without the option: (0.1, 100.0).

Second, latent issue in the same path: `merge_range` uses builtin `min()`/`max()`, which raise
`ValueError: The truth value of an array with more than one element is ambiguous` for per-channel ranges
(`extra_options={"per_channel": True}`). It is hidden today because the batches are discarded before any merge.

**Urgency:** silent accuracy loss in INT8 models whenever users enable this memory-saving option.

**Platform / version:** Windows 11, Python 3.12, onnxruntime 1.32.0 (CPU). The bug is in pure Python, so it is platform-independent.

---

## Draft PR

**Title:** `Fix MinMaxCalibrater dropping data (and per-channel merge crash) when max_intermediate_outputs is set`

**Description**
`MinMaxCalibrater.collect_data` cleared its buffer of intermediate outputs every `max_intermediate_outputs` samples
without computing ranges from it first, so all but the final partial batch was discarded (and a run with a sample count
divisible by the limit raised "No data is collected."). This change calls `compute_data()`, which already merges with
`calibrate_tensors_range` via `merge_range`, before clearing. That matches the parameter's documented behaviour.

That makes `merge_range` reachable with per-channel ranges, where builtin `min()`/`max()` raise on arrays. It now uses
`np.minimum` / `np.maximum`, which gives the same result for scalars.

`compute_data()` already returns early for an empty buffer, so the final `compute_data()` call in `collect_data` is safe
when the sample count is an exact multiple of the limit.

**Tests:** adds `test_all_batches_contribute` and `test_per_channel_batches_merge`. With `max_intermediate_outputs` in
{1, 2, 3, 5}, ranges must equal the ranges without the option, per-tensor and per-channel. Both fail before the fix and pass after.

Fixes #<issue>.

**Note for reviewers:** with `moving_average=True`, results with and without batching can differ slightly, because
`merge_range` averages per batch. That is pre-existing behaviour of `merge_range` and outside this fix. The test uses the default (`moving_average=False`).
