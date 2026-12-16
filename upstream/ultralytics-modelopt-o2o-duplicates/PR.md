<!-- Opened 2026-12-16 as DRAFT https://github.com/ultralytics/ultralytics/pull/27775 (latency placeholder replaced by a 'being measured' note). -->
<!--
DRAFT, NOT OPENED. Fork branch: omrode1/ultralytics:modelopt-int8-one2one-cls-float (commit 362a9d0, one line in
ultralytics/utils/export/engine.py). Requested by pderrenger on #27751 (2026-12-15 13:38 UTC).
Before opening:
  [ ] latency table filled on the 3050 machine (.venv-trt11, TensorRT 11.5), see CLAUDE.md "Next"
  [ ] rebase the branch on current ultralytics main (it was 1 commit behind on 2026-12-16), push --force-with-lease to the FORK branch only
  [ ] Om approves this text
Open with: gh pr create --repo ultralytics/ultralytics --head omrode1:modelopt-int8-one2one-cls-float --base main
-->

TITLE: Keep the one-to-one class branch in float for TensorRT 11 INT8 exports

## Summary

Closes #27751.

`modelopt_quantize_onnx` now also excludes the one-to-one class branch (`one2one_cv3`) from INT8 quantization:

```python
nodes_to_exclude=[head_output_pattern(graph).pattern, r".*/one2one_cv3\."]
```

End-to-end exports (`nms=False`) have no NMS, so the one-to-one head has to keep a score margin between each object's
best box and its neighbours. INT8 on this branch narrows that margin, and duplicates get through. The output convs that
`head_output_pattern()` already keeps in float are not enough, because the earlier `one2one_cv3` blocks carry the damage too.

As suggested on the issue, the exclusion sits next to the existing list. `head_output_pattern()` is unchanged, and the
exclusion doesn't depend on the `nms` argument.

## Accuracy (TensorRT 11.5, full COCO val2017)

`YOLO(w).export(format="engine", quantize=16|8, nms=False, data=...)` then `YOLO(engine).val(save_json=True)`. Calibration
uses the exporter's own dataloader (512 train2017 images). Ultralytics 8.4.220, `tensorrt-cu12==11.5.0.63`, nvidia-modelopt
0.49.0, RTX 3050 6GB Laptop GPU, Linux. Duplicates are counted at the FP16 engine's F1-optimal confidence, 95% bootstrap CI.

| | mAP50-95 | Δ vs FP16 | duplicates/img | objects lost vs FP16 |
|---|---|---|---|---|
| YOLO26n FP16 | 40.26 | | 0.32 | |
| YOLO26n INT8, `main` | 38.55 | −1.71 | 0.24 | 7.1% |
| YOLO26n INT8, this PR | 39.02 | **−1.24** | 0.34 | **3.8%** |
| YOLO26s FP16 | 47.71 | | 0.19 | |
| YOLO26s INT8, `main` | 39.79 | −7.92 | 1.96 (+1.77 [+1.72, +1.82]) | 6.7% |
| YOLO26s INT8, this PR | 46.53 | **−1.18** | 0.20 (+0.01 [+0.00, +0.03]) | 4.6% |

On YOLO26s the change removes the duplicate leak. YOLO26n doesn't leak duplicates on TensorRT 11.5; there the branch's
INT8 damage shows up as lost objects instead, and the change roughly halves them.

## Latency (TensorRT 11.5, same setup)

<LATENCY TABLE: stock INT8 vs this PR's INT8 (FP16 for reference), YOLO26n and YOLO26s, batch 1, 640.
 Engine time (interleaved rounds, median) and end-to-end predict time (preprocess + inference + postprocess).>

## Scope

- The pattern matches only end-to-end exports. On stock 8.4.220 ONNX exports it matches 15 convs (39 nodes) for YOLO26n with
  `nms=False`, and nothing with `nms=None` or `nms=True`, where `fuse()` removes the one-to-one head.
- It also matches the end-to-end YOLOv10n and YOLO26n-seg graphs (15 convs each). Their accuracy is not measured here.
- Detection only; Segment/Pose/OBB accuracy is untested.

Related: #27450. Disclosure: I wrote that PR and the study these numbers come from
(https://github.com/omrode1/no-safety-net, NOTES 2026-12-15).
