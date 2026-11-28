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
