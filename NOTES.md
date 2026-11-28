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

### 2026-11-28 · Phase 0 sanity, YOLO26n (both heads) · PASS
Command: `python -m src.phase0_sanity --weights yolo26n.pt --full` -> `runs/2026-11-28_phase0-sanity_144020/`
- **Decode parity vs Ultralytics' own Detect head (same input):** box ≤ 6e-5 px, score ≤ 7e-8, 0 class mismatches over 300 rows.
  Our NumPy post-processing is a faithful copy of Ultralytics', for both heads.
- **ONNX Runtime FP32 vs PyTorch FP32:** worst raw diff 1.27e-3 (o2o_cls_p4); relative to range ~1e-5 on all 12 outputs;
  decoded scores ≤ 4.2e-5, boxes ≤ 0.008 px.
- **FP32 AP (square 640 letterbox, conf 0.001, max_det 300, NMS IoU 0.7):**

  | Split | one-to-many + NMS | one-to-one (NMS-free) |
  |---|---|---|
  | 500-img subset (`configs/val_subset_500_seed0.txt`) | 41.8 | 40.4 |
  | full val2017 (5000) | 40.9 | 40.3 |

  The published YOLO26n figure is 40.9 (NMS-free, Ultralytics rect val). Our 40.3 is 0.6 lower, as expected from square
  letterboxing (more padding, smaller objects). It is the same for every precision, so paired deltas are unaffected.
- **Timing:** ~0.1 s/image ORT CPU including NMS decode; full val ≈ 8.5 min.

**Surprises / decisions**
1. *First run failed check B* (`runs/2026-11-28_phase0-sanity_143745/`, kept per §6): a pure 1e-3 absolute bound on raw
   outputs. Diagnosis: logits reach about ±150, where float32 spacing plus different conv accumulation order give ~1e-3 abs
   diffs (relative ~1e-5). It happened with ORT graph optimisation both on and off, so it isn't an optimiser rewrite.
   New criterion: `|a-b| ≤ 1e-3 + 1e-4·|a|` on raw outputs, **plus** decoded scores < 1e-4 and boxes < 0.01 px.
2. *One ONNX graph for both heads, not two files.* Both heads read the same neck features in one forward pass, so the shared
   backbone is identical by construction, and INT8 backbone calibration will be literally shared.
3. *Never call Ultralytics `fuse()`* on end2end models: `Detect.fuse()` deletes the unused head. `RawHeads` refuses such models.
4. YOLO26 has `reg_max=1` (no DFL). `RawHeads` raises on reg_max>1, so YOLOv10 (DFL) will need a DFL decode before Phase 1 there.
5. Interesting for later: on FP32 the NMS head is +0.6 AP over the NMS-free head on full val (+1.4 on the subset).
   The baselines aren't equal, which is another reason to compare paired deltas only.
