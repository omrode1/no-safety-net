# NOTES — lab log

## Decisions (2026-11-28, answers to START_HERE §9)
1. **FP16:** PyTorch `.half()` on the GPU (GTX 1650 Ti, 4 GB). Why: it's real FP16 hardware, and ORT CPU FP16 kernels are limited.
2. **Dataset:** COCO val2017 only for now. Why: get the paired pipeline working first. A crowded dataset can come later.
3. **RF-DETR:** appendix only. Why: its backbone confounds INT8 results (§3.3). The main claim rests on the paired YOLO26/YOLOv10 heads.
4. **QAT:** deferred. Revisit after PTQ shows whether the score gap shrinks at all.

## Brief issues found on first read (2026-11-28)
- **RF-DETR query index is not stable across precisions.** Two-stage top-k proposal selection can reorder queries under INT8,
  so "same index" box drift (P1) and rank agreement (P3) are invalid. Plan: Hungarian matching on box IoU for RF-DETR.
  YOLO anchors are fixed grid positions, so index alignment holds there.
- **Absolute score gaps are not comparable across heads.** The one-to-many head is trained to give several high scores per object.
  P2 should compare ΔGap = gap(INT8) − gap(FP32) within each head. For the NMS head, report the gap both before and after NMS.
- **Rank agreement over all 8400 anchors is dominated by near-zero background.** Compute τ/ρ over the union of top-k (FP32 ∪ INT8).
- **Unverified citations.** Several cited sources are dated after the assistant's knowledge (e.g. arXiv 2611.09490, 2609.16085).
  Treat their claims as leads until read. Fold this into the §8 novelty re-check.
- **Calibration images:** fetch only 300–500 train2017 images individually instead of the 18 GB zip (respects the 2 GB guardrail).

## Environment (2026-11-28)
- Windows 11, Python 3.12.10, GTX 1650 Ti 4 GB, D: has 241 GB free. No ML packages installed yet.

## Log

## §8 novelty re-check (2026-11-28, done by a delegated search agent; general web index)
**Verdict:** no work found that compares the same checkpoint's one-to-one head vs one-to-many+NMS (or vs YOLO11)
under INT8 PTQ using ranking / score gap / TIDE Dupe / calibration metrics. Still: do not write "first"/"novel" (§6).

**Closest neighbours (none overlaps substantially):**
- Synaptics YOLO26n card (huggingface.co/Synaptics/yolov26n_od): "int8 confidence saturation produces tied duplicate boxes"
  in the NMS-free head, patched with an IoU dedupe. Closest anecdote to our claim; no measurement, no NMS-head control. Cite as motivation.
- EdgeFirst yolo26-det card (huggingface.co/EdgeFirst/yolo26-det): end-to-end INT8 ≈1% mAP@0.5 vs 48–64% for the NMS head on NXP;
  AP 0 on Qualcomm HTP; requires end2end=False. mAP only, gap unexplained. Collapse this large is probably the §3.1 structural
  failure (mixed coords+scores tensor), which our raw-head export is designed to avoid.
- CucumberVision (arXiv 2611.09490): total failure (zero detections), not subtle ranking damage.
- Is INT8 Portable? (arXiv 2609.16085): DETR −42.9% relative mAP; ~4% cross-backend prediction disagreement. No dupe/calibration, no NMS contrast.
- Bouguerra et al., NeurIPS 2026, "Disentangling the Good From the Bad: Quantization-Induced Flips Are Not Random": flips, not detection.
- Gu et al., ICML 2026 (PACS): low-precision overconfidence, classification only.
- "The Undetected Damage of Quantization on Retrieval" (arXiv 2609.24322): top-1 survives only if score gap > 2× rounding error.
  Retrieval, but a close methodological precedent for our score-gap metric. Cite it.
- Q-DETR / AQ-DETR / Fisher-aware DETR (2407.03442): matching instability, mAP-only.
- Park et al. (2412.01782), Kuzucu et al. (2405.20459): calibration without quantization.
- ultralytics issue #23685: YOLO26-seg end-to-end duplicates (precision not stated), closed stale.
- Boundary-Aware Quantization (arXiv 2607.01478): "changed 5.3% of held-out decisions", CIFAR-10. Candidate for Om's lead (§8), unconfirmed.

**Reviewer risk:** Ultralytics docs and staff already say "use end2end=False for INT8". The contribution must be the
*mechanism and metrics* (why and how it breaks, and whether recalibration fixes it), not "end-to-end INT8 breaks".

**Citation checks:** CucumberVision, Is INT8 Portable?, Gu et al. PMLR v306, NeurIPS flips paper, ultralytics PR #27122,
rf-detr PRs #1595/#1645/#1750, Ultralytics ONNX docs (40.9→38.7; Conv/Gemm/MatMul only), v8.4.143 QAT: all exist and match the brief.
Park et al.: exists, but the arXiv page shows no TPAMI reference, so cite it as arXiv until the venue is confirmed.
Om's lead (§8 TODO): exact phrase not found.

**Not run (redo manually):** Semantic Scholar forward citations of Sun et al. 2012.05780 and Kuzucu et al. 2405.20459 (API returned 429);
Google Scholar; in-repo GitHub issue search for THU-MIG/yolov10 and roboflow/rf-detr. arXiv coverage after ~Oct 2026 may be incomplete.
