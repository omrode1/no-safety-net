<!--
DRAFT v2, NOT POSTED. Target: ultralytics/ultralytics, "Bug Report" template (component: Export).
Om decided (2026-12-15): issue first, a PR only if maintainers are interested.
Before posting:
  [ ] replace the 500-image table with full-val numbers (3050 Ti machine)
  [ ] ideally also run Ultralytics' own modelopt_quantize_onnx (with its dataloader) on the stock nms=False ONNX, build strongly
      typed on TRT 10.15 and val it, so the only deviation left is the TensorRT version (maintainers' #27450 lesson: test the
      export as it ships, on full val)
  [ ] actually search the issues (checkbox below) and fill <repo link>
-->

**Title:** TensorRT INT8 (ModelOpt) end-to-end export (`nms=False`): duplicate detections roughly double on YOLO26's one-to-one head; keeping `one2one_cv3` in float stops it

### Search before asking
- [ ] I searched the issues and found no similar bug report.

### Ultralytics YOLO Component
Export

### Bug

Since 8.4.217, `modelopt_quantize_onnx` (`utils/export/engine.py`) quantizes TensorRT 11 INT8 exports with ModelOpt's defaults:
Entropy calibration, FP16 for unquantized nodes, and the head's bare output convs (+ DFL) excluded. On YOLO26 it loses
far fewer objects than TensorRT's own MinMax calibrator. But in **end-to-end exports (`nms=False`)** the one-to-one head
roughly **doubles its duplicate detections**, and there is no NMS to remove them. Default `nms=None` exports are unaffected,
because NMS removes the extras (+0.02 duplicates/img, CI includes 0).

The current head-output exclusion does not prevent it: on YOLO26n, duplicates rise +0.32/img with the exclusion and +0.28/img
without it. Keeping the whole one-to-one class branch (`one2one_cv3.*`, 15 convs) in float stops it on both models and
halves the one-to-one head's AP loss.

COCO val2017, 500-image subset, 3 calibration seeds (512 train2017 images each), FP32 vs INT8 paired on the same images.
ΔAP is in AP points (mAP50-95), averaged over the seeds. A "duplicate" is an unmatched detection overlapping (IoU ≥ 0.5)
a same-class GT that another detection already matched. Duplicates are counted at the FP32 model's F1-optimal confidence
(0.19 for YOLO26n). Brackets give 95% bootstrap CIs over images.

| one-to-one head | ΔAP | GTs lost | duplicates/img (FP32 → INT8) |
|---|---|---|---|
| YOLO26n, current recipe | −2.17 | 3.3% | 0.30 → 0.62 (+0.32 [+0.24, +0.40]) |
| YOLO26n, + `one2one_cv3` in float | −1.16 | 2.7% | 0.30 → 0.34 (+0.04 [−0.02, +0.09]) |
| YOLO26s, current recipe | −2.58 | 3.7% | 0.25 → 0.46 (+0.21 [+0.13, +0.29]) |
| YOLO26s, + `one2one_cv3` in float | −1.00 | 2.5% | 0.25 → 0.22 (−0.03 [−0.08, +0.03]) |

**What we measured:** the one-to-one head avoids duplicates with a learned score margin over its neighbours, not with
box overlap. Under Entropy calibration the runner-up's score rises (YOLO26n Δ top-2 score +0.022 [+0.019, +0.025]), so
some neighbours clear the threshold. With `one2one_cv3` in float that change is gone (−0.000 [−0.002, +0.001]). We suspect
clipping of the class-logit range but haven't measured it. The same thing happens under ONNX Runtime Entropy calibration.

**Cost:** +4% (n) / +7% (s) latency over the current ModelOpt recipe, measured on TensorRT 10.15. TensorRT 11 is not measured.

**Proposed change:** one more `nodes_to_exclude` pattern in `modelopt_quantize_onnx`:

```python
nodes_to_exclude=[rf".*/model\.{head}/((?!.*/conv/).*/Conv(Transpose)?$|dfl/)", rf".*/model\.{head}/one2one_cv3\."]
+ [rf"/model\.{i}/" for i in sorted(transformer)]
+ ([r".*/sc/conv/Conv$"] if sm121 else []),
```

Checked on the stock `YOLO("yolo26n.pt").export(format="onnx", nms=False)` graph (8.4.220): the current pattern matches
6 convs (the one-to-one output convs). The new one matches the 15 `one2one_cv3` convs (39 nodes). Together they cover 18
convs, the same set we tested. Non-end2end exports drop `one2one_*` in `fuse()`, so it matches nothing there. Not tested
on end-to-end Segment/Pose/OBB, or with `calibration_method="max"`.

### Environment

- Ultralytics 8.4.220, nvidia-modelopt 0.49.0, torch 2.14.1+cu126, TensorRT 10.15.1.29, RTX 3050 6GB Laptop GPU, Linux, Python 3.12.
- Engines built **strongly typed** from the ModelOpt Q/DQ ONNX, the TensorRT 11 build mode. We don't have TensorRT 11.

### Minimal Reproducible Example

With TensorRT 11:

```python
from ultralytics import YOLO

for q in (16, 8):
    f = YOLO("yolo26n.pt").export(format="engine", quantize=q, nms=False, data="coco.yaml")
    YOLO(f).val(data="coco.yaml", save_json=True)  # then compare TIDE "Dupe" error on predictions.json, INT8 vs FP16
```

On our runs the TIDE Dupe error on the one-to-one head rises +1.18 dAP (YOLO26n) under the current recipe. On the NMS head
it is −0.01.

Our setup: we reproduced the `modelopt_quantize_onnx` call (same ModelOpt defaults, `calibration_eps=["cpu"]`, 512
letterboxed images /255, same exclusion) on a YOLO26 graph that exposes both heads' raw outputs, so both heads are measured
from one INT8 model. Code, run metadata and the duplicate metric: <repo link> (`src/quantize_modelopt.py`,
`scripts/run_modelopt.sh`, `src/metrics/oppoint.py`, NOTES 2026-12-14).

### Additional

- How we differ from the shipped export: TensorRT 10.15 strongly typed (not 11), our own calibration loader (same count,
  letterbox), and a two-head graph (on the one-to-one head the excluded convs are the same 6 / 18 as above).
- Related: #27450 (float head output convs for ONNX INT8). Disclosure: I wrote that PR and the study these numbers come from.

### Are you willing to submit a PR?
- [x] Yes I'd like to help by submitting a PR!
