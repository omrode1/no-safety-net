# Results so far: does INT8 break NMS-free detectors differently?

> **Superseded:** this summary stops at 2026-12-01. The paper ([`paper/draft.md`](paper/draft.md), PDFs in the
> [releases](https://github.com/omrode1/no-safety-net/releases)) is current; it adds TensorRT, calibrators, latency and full-val GPU runs.

Status as of 2026-12-01. Full lab log: [NOTES.md](NOTES.md). Brief: [START_HERE.md](START_HERE.md).
Do not describe any of this as "first" or "novel" (§6). Practitioner prior work on YOLO26 INT8 confidence compression exists
(Ultralytics PR #25020, issue #24668) and must be cited; see the §8 re-check in NOTES.

## Setup in one paragraph
Paired comparison inside one checkpoint: the one-to-one (NMS-free) head vs the one-to-many head + NMS of YOLO26 and YOLOv10
(nano; s-size replication), same backbone, same quantized graph. INT8 = ONNX Runtime static PTQ (QDQ, per-channel S8 weights, S8
activations, MinMax, 512 train2017 calibration images, 3 seeds), executed as simulated INT8 (real ORT kernels agree). All
post-processing in float Python. COCO val2017: 500-image subset for most analyses, full 5000 images for the headline numbers.
Every Δ is INT8 − FP32 of the same head, paired; 95% CIs by bootstrap over images.

![headline](runs/2026-11-30_figures-headline_191102/headline.png)

_Table version of the figure: [headline.md](runs/2026-11-30_figures-headline_191102/headline.md)._

## Headline (full val2017, 5000 images)
| | ΔAP NMS / NMS-free | ΔF1 at FP32-tuned threshold, NMS / NMS-free | objects lost, NMS / NMS-free |
|---|---|---|---|
| YOLO26n | −2.29 / −3.96 | −0.014 / **−0.040** | 3.5% / **8.4%** |
| YOLO26n, one-to-one class branch kept FP32 | −2.29 / −2.02 | −0.014 / −0.010 | 3.5% / 3.4% |
| YOLOv10n | −1.35 / −1.71 | −0.010 / −0.016 | 3.4% / 4.8% |
| YOLO26s | −2.48 / −3.01 | −0.014 / **−0.021** | 2.8% / **6.7%** |
| YOLO26s, one-to-one class branch kept FP32 | −2.48 / −2.07 | −0.014 / −0.008 | 2.8% / 3.5% |
| YOLOv10s | −0.79 / −0.92 | −0.005 / −0.008 | 2.3% / 3.4% |

## Prediction by prediction
| | Prediction (brief §1) | Verdict | Evidence |
|---|---|---|---|
| P1 | Box drift small and equal for both heads | **Supported** (ORT); IoU(FP32, INT8 box) 0.93–0.97, equal within 0.01 | #2 (closed) |
| P2 | Score gap shrinks **and** Dupe error rises | **Half refuted**: duplicates never rise. Revised and supported: the one-to-one head's class logits drop 3.5–6.4× more (nano and s, both models, threshold-free); its top-1 drops while the runner-up stays put | #3 |
| P3 | Rank agreement lower for NMS-free | **Not supported**: an artefact of unequal set sizes; at equal size NMS-free top-10 is *more* stable | #4 (closed) |
| P4 | Calibration error grows more for NMS-free | **Not supported**: detections that survive the threshold stay calibrated | #5 (closed) |
| P5 | Hidden operating-point loss | **Supported on YOLO26** (full val; n: 2.4× objects lost, s: 2.4×), grows with INT8 damage; **small on YOLOv10** (full val: n +1.4 pp, s +1.2 pp, ~⅓ of YOLO26) | #6 |
| §5 | Decision rule (P2 and P3/P4 on both pairs) | **Not met as written** | — |

## What the data support instead
1. **Mechanism (both models):** INT8 lowers the one-to-one head's class confidence far more than the one-to-many head's, without
   extra box damage and without leaking duplicates.
2. **Cause (located):** quantizing the **one-to-one class branch itself**, which also has the coarsest INT8 steps of any head
   branch. The downward bias builds up in the branch's *convolutions*: keeping only the head outputs (final logits) in FP32 leaves the
   shift unchanged and removes only about a quarter of the loss, so keeping Sigmoid/outputs in higher precision is not enough. Keeping only that branch (15 of 126 convs) in FP32 removes YOLO26n's penalty completely and recovers 1.5–1.9 AP;
   on YOLO26s (full val) it cuts the extra object loss from +4.0 to +0.8 pp, and the NMS-free head then beats the NMS head on ΔAP and ΔF1.
3. **Why YOLO26 more than YOLOv10:** not thinner margins (they are equal) but how head-selective the INT8 shift is on confident
   predictions (YOLO26n median −0.66 vs −0.28; YOLOv10n −0.27 vs −0.17).
4. **Cheap fixes:** (a) keep the one-to-one class branch in FP32 (full recovery); (b) keep only the head's output convs in float, as
   Ultralytics already does for TensorRT (3 convs on YOLO26n: objects lost 8.1% → 4.2%, ≈75% of the penalty (all 12 head output convs: ≈79%); no effect on YOLOv10n);
   (c) a label-free isotonic INT8→FP32 score map fitted on unlabeled images recovers about half, as much as re-tuning the threshold with labels.
   Cost (`runs/2026-12-01_latency_010902`): the float convs are 0.8–2.0% of a one-to-one model's MACs (branch: 4.2–6.6%); on this
   laptop CPU (ORT, no VNNI) (a)/(b) change latency by −7% to +3% vs all-INT8, but INT8 itself is slower than FP32 here.
   Fix (b) shipped in Ultralytics' ONNX INT8 export (ultralytics#27450, merged 2026-11-30; their full val: INT8 mAP +0.4 to +1.3
   on YOLO26 n–x; `nms=False` YOLO26n detections above 0.25: 17,950 → 21,595, FP32 22,997).
5. **RF-DETR nano (no paired head):** INT8 costs −3.7 AP and 6.2% of objects, but threshold re-tuning recovers nothing and its
   confidence shift is small (−0.17): accuracy damage, not the YOLO26-style operating-point penalty.
6. **TensorRT on a GPU (GTX 1650 Ti, TensorRT 10.15, nano, 500 images, 3 seeds):** the penalty survives real kernels. With TensorRT's
   own calibration (Ultralytics' TensorRT path) the AP gap almost vanishes (YOLO26n −3.6 / −3.9) but objects lost at the FP32
   threshold are 5.0% / **9.2%** (+4.2 pp, YOLOv10n +2.1 pp). Our 3-conv fix (FP32 in the QDQ graph) works on TensorRT
   (+6.8 → +1.3 pp); Ultralytics' TensorRT head rule (12 convs in FP16) does not (+4.5 pp), because TensorRT still feeds those
   convs INT8 activations. Keeping their inputs in FP16 too halves objects lost on both heads (YOLO26n 2.7% / 5.0%, +2.3 pp);
   FP32 convs do the same. **s models** (TensorRT calibration): YOLOv10s keeps its small penalty (2.4% / 3.6%); on YOLO26s
   the heads tie (7.2% / 7.0%) because TensorRT damages the NMS head more (7.2% vs 2.9% under ORT), while the NMS-free head's
   loss and confidence drop are as under ORT. Paper §3.5, NOTES 2026-12-01 and 2026-12-04.
7. **Other calibrators (ORT Percentile and Entropy, nano, 500 images, 3 seeds):** the penalty is not a MinMax artefact.
   Percentile halves the AP loss and erases YOLO26n's AP gap between heads, but objects lost stay 2.0% / **4.9%** (+2.8 pp;
   YOLOv10n +0.6 pp). Entropy (2048 bins; ORT's default 128 bins make it identical to MinMax) clips hard and both heads lose
   ~8% of objects, but the NMS-free head **leaks duplicates**: +2.05 per image on YOLOv10n (ΔAP −7.7 vs −2.3), +0.51 on YOLO26n.
   Keeping the one-to-one class branch in FP32 stops the leak (+0.51 / +2.05 → −0.00 / +0.04 per image; YOLOv10n NMS-free
   ΔAP −7.7 → −2.1), so both forms of the penalty come from that branch. The s models repeat it: YOLOv10s +1.19 → −0.03
   duplicates, NMS-free ΔAP −5.8 → −1.4; YOLO26s plain Entropy tripped the 10-AP stop rule on seed 0 (NMS-free −12.2 vs NMS
   −5.1, +0.86 duplicates), and with the fix it is −5.9 with no leak. Paper §3.6, NOTES 2026-12-02 and 2026-12-03.

## Limits
Nano and s models only; COCO only; TensorRT checked on nano and s (subset); end-to-end export (Ultralytics' default `nms=None` head did
not show the shift); one main toolchain (second-toolchain check: see below); Percentile calibration on nano only, Entropy on nano and s, both on the 500-image
subset only; RF-DETR nano only, without a paired control.

## Second toolchain (NNCF / OpenVINO), 500-image subset, 512 calibration images, 3 seeds
| | ΔAP NMS / NMS-free | ΔF1 @ FP32 thr. | objects lost | Δlogit FP32 top-1 | median shift, confident TPs |
|---|---|---|---|---|---|
| YOLO26n, NNCF PTQ (ORT simulation) | −2.33 / **−2.11** | −0.001 / **−0.014** | 1.7% / **5.2%** | −0.15 / **−1.19** | −0.10 / −0.48 |
| YOLOv10n, NNCF PTQ (ORT simulation) | −0.53 / −0.68 | −0.004 / −0.011 | 2.3% / 2.8% | −0.15 / −0.62 | −0.08 / −0.16 |
| YOLOv10n, NNCF + OpenVINO runtime | −1.79 / −2.87 | −0.028 / −0.021 | 5.6% / 5.4% | — | — |
| YOLO26n, NNCF + OpenVINO runtime (1 seed; guardrail stop) | **−13.5** / −2.9 | −0.143 / −0.024 | 4.9% / 6.9% | — | — |

- **Robust to the PTQ algorithm:** under NNCF the one-to-one confidence drop is 4–8× the one-to-many drop on both models, and
  YOLO26n's operating-point penalty persists (3× objects lost). Under NNCF the NMS-free head even loses *less* AP than the NMS head,
  so the clearest case of "AP hides it" comes from this toolchain.
- **OpenVINO runtime is not comparable head-to-head:** it damages the one-to-many *box* branch (YOLO26n NMS-head box IoU 0.84,
  −13.5 AP, which tripped the §6 guardrail after seed 0) and degrades YOLOv10n's two heads about equally. That is a toolchain effect on the
  other head, not evidence about NMS-free heads. Running NNCF's QDQ ONNX on OpenVINO's ONNX frontend gave AP ≈ 0 (an incompatibility;
  ORT ran the same file correctly), so the OpenVINO-native IR route was used.
