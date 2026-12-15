<!-- Posted 2026-12-15 as https://github.com/ultralytics/ultralytics/issues/27751#issuecomment-7730575449 (text below, minus this line). -->

Follow-up with **TensorRT 11** and **full val2017**, as the bot asked.

**1. Your export as shipped, on real TensorRT 11.5.** Ultralytics 8.4.220, `tensorrt-cu12==11.5.0.63`, nvidia-modelopt 0.49.0, RTX 3050 6GB Laptop GPU, Linux.
No patches to the exporter. I ran `YOLO(w).export(format="engine", quantize=16|8, nms=False, data=...)` and then `YOLO(engine).val(data=..., save_json=True)` on all 5000 val2017 images. Calibration used your dataloader on 512 train2017 images, not val. The third row adds one `nodes_to_exclude` pattern, `.*/one2one_cv3\.`, to the same call. I injected it by wrapping `modelopt.onnx.quantization.quantize`.

| TensorRT 11.5, full val2017 | mAP50-95 (`val()`) | ΔmAP vs FP16 | duplicates/img at FP16's F1-optimal conf | objects lost vs FP16 | TIDE Dupe (dAP) |
|---|---|---|---|---|---|
| YOLO26n FP16 | 40.26 | — | 0.32 | — | 1.34 |
| YOLO26n INT8, current recipe | 38.55 | −1.71 | 0.24 (−0.08 [−0.10, −0.07]) | 7.1% | 0.77 |
| YOLO26n INT8, + `one2one_cv3` excluded | 39.02 | **−1.24** | 0.34 (+0.03 [+0.01, +0.04]) | **3.8%** | 0.86 |
| YOLO26s FP16 | 47.71 | — | 0.19 | — | 1.20 |
| YOLO26s INT8, current recipe | **39.79** | **−7.92** | **1.96 (+1.77 [+1.72, +1.82])** | 6.7% | **6.66** |
| YOLO26s INT8, + `one2one_cv3` excluded | 46.53 | **−1.18** | 0.20 (+0.01 [+0.00, +0.03]) | 4.6% | 0.76 |

On TensorRT 11 the leak is much worse on **YOLO26s**. Duplicates go up about tenfold, the end-to-end engine loses 7.9 mAP, and the
excluded-branch version loses 1.2. On **YOLO26n** your shipped export does not leak duplicates, which corrects the n claim in my first post. It loses objects instead: 7.1% of the objects FP16 detects
at its operating point. The same exclusion halves that loss to 3.8% and recovers about a quarter of the mAP loss (−1.71 → −1.24). So the one-to-one class branch is where both failures come from,
and keeping it in float fixes both. Reproducing this only needs the snippet in the first post, with TensorRT 11 installed.

**2. Our two-head reproduction (TensorRT 10.15, strongly typed) on full val2017**, 3 calibration seeds. These numbers replace the 500-image table in my first post.

| one-to-one head, full val2017 | ΔAP | duplicates/img (FP32 → INT8) |
|---|---|---|
| YOLO26n, current recipe | −2.21 | 0.32 → 0.61 (+0.29 [+0.27, +0.32]) |
| YOLO26n, + `one2one_cv3` | −1.04 | 0.32 → 0.31 (−0.01 [−0.03, +0.01]) |
| YOLO26s, current recipe | −3.12 | 0.24 → 0.49 (+0.25 [+0.22, +0.27]) |
| YOLO26s, + `one2one_cv3` | −0.91 | 0.24 → 0.25 (+0.01 [−0.01, +0.03]) |

The NMS head in the same INT8 model loses −0.96 (n) and −0.92 (s) AP either way. So with the exclusion, the one-to-one head loses about as much as the NMS head.
The 500-image results replicate on full val, with intervals about 4× tighter. YOLO26n behaves differently here than on TensorRT 11 as shipped: duplicates rise here, objects are lost there.
The likely causes are the different calibration loader and our two-head graph, but I haven't isolated which.

**Proposal (unchanged):** add `rf".*/model\.{head}/one2one_cv3\."` to `nodes_to_exclude` in `modelopt_quantize_onnx`. It only
matches end-to-end exports, because non-end2end exports drop `one2one_*` in `fuse()`. Happy to open the PR if you want it.

Method: duplicate = an unmatched detection at IoU ≥ 0.5 with a same-class GT that another detection already matched. Counted at
the reference model's F1-optimal confidence (TensorRT 11: the FP16 engine, 0.19 for n, 0.27 for s). Brackets are 95% bootstrap CIs over images. Code and run metadata:
https://github.com/omrode1/no-safety-net (`src/ul_shipped_check.py`, `src/ul_shipped_oppoint.py`, NOTES 2026-12-15).
