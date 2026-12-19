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

### 2026-11-28 · Phase 2 probe: how INT8 should be executed (YOLO26n, 200 imgs, 64 calib imgs)
Script: scratch probe (not kept). Results are what shaped `src/quantize.py` defaults:

| variant | NMS head AP | NMS-free AP |
|---|---|---|
| FP32 | 43.9 | 43.5 |
| U8S8 (ORT default), real kernels | 38.3 | 36.5 |
| U8S8, emulated (graph opt off) | 42.9 | 41.1 |
| S8S8, real kernels | 42.5 | 40.6 |
| S8S8, emulated | 42.9 | 41.1 |
| U8S8, head outputs float, emulated | 42.6 | 41.1 |

- **ORT U8S8 real kernels are broken on this CPU** (Ryzen 4600H, no VNNI): −4.5 AP vs the identical model emulated.
  This is ORT's documented U8S8 overflow on non-VNNI x86. Toolchain artifact (§3.2), not science. → Default activations **S8**.
- **Emulated INT8** (QDQ graph with ORT graph optimisation off = float maths on dequantized values) is the **primary**
  measurement: it is the quantization noise itself, independent of any CPU's integer kernels. Real S8S8 kernels = robustness arm.
- Quantizing the head outputs (Q/DQ on every raw output; ORT adds it by default) barely matters at this level.
  Default keeps it (closest to an INT8 accelerator); `--out-float` is the Phase 4 ablation.
- **ORT 1.32.0 calibrator bug:** with `extra_options={"CalibMaxIntermediateOutputs": N}`, MinMaxCalibrater.collect_data
  *clears* the buffer each time it fills, without recording its ranges, so only the last `count % N` images calibrate the
  model, silently (64 imgs with N=16 → "No data is collected"). Never use that option. Worth reporting upstream (ask Om).

### 2026-11-28 · Phase 2: quantize + dump, YOLO26n, 500-image subset · guardrail OK
Commands: `python -m src.phase2 --weights yolo26n.pt` (first attempt, see below), then
`python -m src.phase2 --resume runs/2026-11-28_phase2-yolo26n-subset500_172623` → same run dir.
INT8 = MinMax, 512 calibration images from the train2017 pool, per-channel S8 weights, S8 activations, QDQ, Conv/Gemm/MatMul.

| config | NMS head AP (Δ) | NMS-free AP (Δ) |
|---|---|---|
| FP32 (reference) | 41.82 | 40.35 |
| FP16 (torch CUDA) | 41.84 (+0.02) | 40.35 (+0.00) |
| INT8 seed 0, emu | 38.38 (−3.44) | 36.10 (−4.25) |
| INT8 seed 1, emu | 38.37 (−3.44) | 36.14 (−4.20) |
| INT8 seed 2, emu | 38.25 (−3.57) | 36.73 (−3.62) |
| INT8 seed 0, real | 38.64 (−3.18) | 36.52 (−3.83) |
| INT8 seed 1, real | 38.36 (−3.46) | 35.71 (−4.64) |
| INT8 seed 2, real | 38.57 (−3.25) | 36.27 (−4.08) |

Mean ΔAP over 3 seeds (emu): NMS head −3.48, NMS-free −4.02. In all 6 configs the NMS-free head loses more, by 0.05–1.2 AP.
**Not a finding yet:** no CIs, and 500 images only. Phase 3 needs paired bootstrap over images; ΔAP alone is also not the claim (P2–P5 are).

**Surprises**
1. *512 calibration images hurt more than 64* (probe: −1.0 / −2.4 with 64 imgs; here −3.5 / −4.0). Likely MinMax: more images →
   more extreme activations → wider ranges → coarser INT8 steps for typical values. Ultralytics reports −2.2 for YOLO26n with ORT.
   → Phase 4 must sweep calibrator (Percentile / Entropy) and calibration size (64/256/512); MinMax-512 may be the worst setting.
2. *First attempt killed by Claude Code for low system memory* (7.4 GB laptop, ~1.7 GB free) while loading CUDA for FP16 after
   FP32 had finished. Fix: every step runs in its own subprocess, FP16 runs last, `--resume` continues in the same run dir
   without overwriting existing dumps. FP32 from the first attempt was adopted, not recomputed.
3. Dump size: 954 MB for 8 configs × 500 images (gitignored). Full val would be ~10× that per run.

### 2026-11-28 · ORT calibrator bug: fix prepared for upstream (issue #9)
Repro, two-part fix and regression tests are in `upstream/onnxruntime-minmax-max-intermediate-outputs/`.
Fixing the dropped-data bug exposes a second one: `merge_range` uses builtin `min()`/`max()` and crashes on per-channel
ranges. It was unreachable before only because bug 1 discarded the batches first. The PR fixes both.
Not filed: `github.com/microsoft/onnxruntime` returns 404 (web and API) today. Re-check, then file from Om's account.

### 2026-11-28 · Phase 3: P1–P5 metrics, YOLO26n, 500-image subset (INT8 MinMax-512, 3 seeds)
Command: `python -m src.phase3 --source runs/2026-11-28_phase2-yolo26n-subset500_172623`
→ `runs/2026-11-28_phase3-phase2-yolo26n-subset500_184632/` (`summary.md` = full tables, `python -m src.report_phase3 <dir>`).
Per-image values averaged over 3 seeds, paired bootstrap over images (B=1000; calibration B=200). Thresholds: F1-optimal for
FP32 on split A, evaluated on split B. Emulated INT8 shown; real S8S8 kernels agree within CIs on every row. FP16 = FP32 on everything.

| | NMS head | NMS-free head | verdict (YOLO26n only) |
|---|---|---|---|
| ΔAP | −3.48 | −4.03 | |
| **P1** mean IoU(FP32 box, INT8 box) | 0.944 | 0.948 | **holds**: drift small and similar (NMS-free slightly *less*) |
| **P2** Δgap after NMS/top-k | −0.026 [−0.029, −0.022] | −0.058 [−0.064, −0.052] | gap shrinks ~2× more ✔ |
| **P2** Δtop-2 before NMS/top-k | −0.034 | −0.004 | …because **top-1 drops**, not because top-2 rises |
| **P2** ΔTIDE Dupe (dAP) | −0.72 | −0.70 | **Dupe does NOT rise** ✘ (falls equally) |
| **P2** Δduplicates/img at FP32 thr. | +0.02 [−0.02, +0.07] | −0.06 [−0.15, +0.01] | no rise ✘ |
| **P3** Kendall τ, FP32 top-100 | 0.645 | 0.414 | lower ✔, but see control |
| **P3** τ, FP32 score ≥ 0.05 (control) | 0.646 [0.631, 0.660] | 0.536 [0.510, 0.561] | still lower ✔ (gap halves) |
| **P3** top-10 Jaccard | 0.611 | 0.485 | lower ✔ |
| **P4** ΔD-ECE / ΔLaECE₀ | ≈0, CI ∋ 0 | ≈0, CI ∋ 0 | **not supported** (null) |
| **P5** ΔF1 at FP32 threshold | −0.006 [−0.014, +0.003] | −0.031 [−0.044, −0.019] | **holds** ✔ |
| **P5** ΔF1 at INT8 re-tuned threshold | −0.006 | −0.015 | re-tuning recovers ~half |
| **P5** GTs lost at FP32 threshold | 2.9% | 8.1% | 2.8× churn vs 1.16× ΔAP ✔ |

**Reading.** The damage is real and NMS-free-specific, but the mechanism differs from the brief's. INT8 does not let
suppressed duplicates through. It lowers the confidence of the single primary prediction (top-1 drops, top-2 is unchanged),
so at a deployment threshold tuned on FP32, objects fall below it and disappear (8% vs 3% of GTs). AP hides most of it.
Calibration metrics don't register it: ECE/LaECE are computed on the detections that remain above the threshold, which
stay about as well calibrated as before. The loss is in *which* detections survive, not in how calibrated survivors are.

**Caveats / to do**
1. P3 control: the NMS-free head has ~12 anchors/img with score ≥ 0.05 vs ~82 for the NMS head (one-to-many clusters), so
   τ is computed over very different sets. The difference shrinks from 0.23 to 0.11 under the control but does not vanish.
   A matched-set analysis (same number of top anchors per image) would be cleaner.
2. P4's null may be specific to "ECE above threshold". A threshold-free score-shift measure (mean Δlogit of the matched
   top-1) would test the confidence-drop mechanism directly.
3. **Decision rule (§5) is not met yet**: it needs the same result on YOLOv10 (both heads). YOLOv10 needs a DFL decode.
4. 500 images, MinMax-512 only (Phase 2 surprise: may be the worst calibrator). Phase 4 sweeps calibrators and sizes.

**Bugs / surprises this phase**
- *Seed grouping bug* (first Phase 3 run, `runs/2026-11-28_phase3-phase2-yolo26n-subset500_183953/`, kept): the regex that strips
  the seed (`_s\d+_`) matched the activation tag `_s8_`, so seeds were analysed separately instead of averaged. Per-seed results
  agreed with the averaged ones. Fixed (anchored on the exec suffix) and covered by `tests/test_phase3_grouping.py`.
- *`np.load` NpzFile re-reads arrays from disk on every `z[key]`*: loading inside a per-image loop took 68 s/dump vs 0.4 s once fixed.
- *TIDE* counts every image in the GT file (→ GT restricted to the evaluated images) and caps at 100 dets (→ set to 300, §3.4).
- *Sanity:* FP32 vs itself gives exactly zero on every Δ and perfect τ/Jaccard/IoU.

### 2026-11-28 · YOLOv10n replication (Phases 0, 2, 3) · decision rule
**Phase 0** (`runs/2026-11-28_phase0-sanity_185531/`): new DFL decode (`decode.dfl`, reg_max 16, float Python) matches
Ultralytics to ≤ 2e-4 px / 7e-8 score, both heads; ONNX vs PyTorch raw ≤ 4.5e-4 (passes even the strict 1e-3). Full val2017 FP32:
NMS head 39.4, NMS-free 38.4 (published 38.5).
**Phase 2** (`runs/2026-11-28_phase2-yolov10n-subset500_190724/`), ΔAP per seed s0/s1/s2, emu: NMS −0.91/−2.00/−1.59,
NMS-free −1.62/−2.35/−1.50; FP16 ≈ 0. YOLOv10n loses far less AP than YOLO26n (−1.5/−1.8 vs −3.5/−4.0), and seed spread is
as large as the head difference.
**Phase 3** (`runs/2026-11-28_phase3-phase2-yolov10n-subset500_193045/`). The first attempt
(`…_192318/`, kept) was killed for low memory after FP16 (it parsed the full 450 MB annotation JSON). Fix: read the 500-image GT
file and keep dumps in float32, upcasting per image (same maths).

| emu, mean of 3 seeds | YOLO26n NMS | YOLO26n NMS-free | YOLOv10n NMS | YOLOv10n NMS-free |
|---|---|---|---|---|
| ΔAP | −3.48 | −4.03 | −1.50 | −1.82 |
| P1 IoU(FP32, INT8 box) | 0.944 | 0.948 | 0.960 | 0.962 |
| P2 Δgap before NMS/top-k | +0.009 | −0.056 | +0.002 | −0.026 |
| P2 Δgap final dets | −0.026 | −0.058 | −0.020 [−0.023,−0.017] | −0.027 [−0.030,−0.023] |
| P2 Δtop-2 (pre) | −0.034 | −0.004 | −0.024 | −0.000 |
| P2 ΔTIDE Dupe | −0.72 | −0.70 | −0.41 | −0.62 |
| P3 τ control (FP32 score ≥ 0.05) | 0.646 | 0.536 | 0.704 | 0.597 |
| P3 top-10 Jaccard | 0.611 | 0.485 | 0.714 | 0.542 |
| P4 ΔD-ECE / ΔLaECE₀ | ≈0 | ≈0 | ≈0 | ≈0 |
| P5 ΔF1 at FP32 thr. | −0.006 | −0.031 | −0.015 | −0.016 |
| P5 GTs lost | 2.9% | 8.1% | 3.9% | 4.5% |
Real S8S8 kernels agree with emu on every row for both models.

**Decision rule (§5): NOT met as the claim was written.** It needs P2 + (P3 or P4) on both pairs, with P1 not contradicting.
- P1 ✔ both (drift small, equal; DFL boxes are *not* more fragile, so Reg-PTQ's concern does not show at INT8 here).
- P2 as written ("score gap shrinks **and Dupe rises**") ✘: Dupe never rises (falls in all 4 head×model cells).
  The score-gap half ✔ before NMS/top-k on both (NMS-free shrinks, NMS head does not), but after top-k it is clear on YOLO26n
  and marginal on YOLOv10n (CIs touch).
- P3 ✔ both, including the score ≥ 0.05 control (caveat: unequal set sizes, ~12 vs ~82 anchors/img).
- P4 ✘ both (null).
- P5 ✔ YOLO26n only. On YOLOv10n the operating-point loss is equal for both heads.

**What the data support instead (revised, narrower claim):**
"Under INT8, the one-to-one head's top prediction per object loses confidence (top-1 drops, runner-up unchanged), and its
FP32↔INT8 ranking agreement is lower than the one-to-many head's, on both YOLO26n and YOLOv10n. Duplicates do not leak.
Whether this costs objects at a deployment threshold depends on how much INT8 hurts the model overall: large on YOLO26n
(8.1% vs 2.9% of objects lost), none on YOLOv10n."
→ Next questions: (1) Does YOLOv10n's P5 gap appear with a worse calibrator / smaller calibration set (dose-response)?
(2) Matched-size P3. (3) Threshold-free Δlogit of matched top-1. (4) Full val2017 for the headline numbers.

### 2026-11-28 · Dose-response of P5 (both models, INT8 emu, 500 images)
Commands: `bash scripts/run_dose_ladder.sh <log>` (MinMax 32/128/1024 per-channel + 512 per-tensor, both models), then
`python -m src.dose` → `runs/2026-11-28_dose-response_<time>/` (`dose.md` table, `dose.png` figure, `dose.json`).
MinMax only: ORT's Percentile/Entropy calibrators keep every calibration image's activations in RAM (HistogramCalibrater.collect_data).

| model | setting | ΔAP NMS / NMS-free | ΔF1 NMS | ΔF1 NMS-free | objects lost NMS / NMS-free | lost penalty |
|---|---|---|---|---|---|---|
| YOLOv10n | MinMax-32 | −0.98 / −1.09 | −0.012 | −0.018 | 2.9% / 3.5% | +0.6 pp |
| YOLOv10n | MinMax-128 | −1.24 / −1.56 | −0.018 | −0.015 | 4.0% / 4.1% | +0.2 pp |
| YOLOv10n | MinMax-512 | −1.50 / −1.82 | −0.015 | −0.016 | 3.9% / 4.5% | +0.6 pp |
| YOLOv10n | MinMax-1024 (1 seed) | −1.91 / −1.73 | −0.016 | −0.022 | 4.3% / 4.8% | +0.5 pp |
| YOLOv10n | MinMax-512 per-tensor | −2.09 / −2.00 | −0.015 | −0.014 | 4.2% / 4.6% | +0.4 pp |
| YOLO26n | MinMax-32 | −2.51 / −2.94 | −0.006 | −0.021 | 2.9% / 4.9% | +2.0 pp |
| YOLO26n | MinMax-1024 (1 seed) | −2.84 / −3.83 | −0.016 | −0.029 | 3.4% / 7.5% | +4.1 pp |
| YOLO26n | MinMax-128 | −3.41 / −3.82 | −0.006 | −0.038 | 3.0% / 9.4% | +6.4 pp |
| YOLO26n | MinMax-512 | −3.48 / −4.03 | −0.006 | −0.031 | 2.9% / 8.1% | +5.2 pp |
| YOLO26n | MinMax-512 per-tensor | −5.45 / −6.68 | −0.017 | −0.060 | 5.1% / 11.9% | +6.8 pp |
(CIs in dose.md. On YOLO26n the two heads' CIs never overlap; on YOLOv10n they always overlap.)

**Reading.**
- YOLO26n: the NMS-free penalty grows with INT8 damage (+2.0 → +6.8 pp objects lost; ΔF1 gap −0.014 → −0.043),
  while the NMS head's loss stays nearly flat until the harshest setting. Dose-response holds *within* YOLO26n.
- YOLOv10n: no penalty at any dose (+0.2 to +0.6 pp, CIs overlap). Even per-tensor weights only reach about −2 AP; YOLOv10n is far more INT8-robust.
- **Not conclusive across models:** the damage ranges do not overlap (YOLOv10n −1.0…−2.1, YOLO26n −2.7…−6.1). At the closest
  points (YOLOv10n per-tensor −2.05 vs YOLO26n MinMax-32 −2.7) the penalties are +0.4 vs +2.0 pp. So "YOLOv10n shows no P5 because
  its dose is too low" stays plausible but untested. A harsher YOLOv10n dose (e.g. 4-bit weights, or INT8 inside the DFL/head only)
  would be needed to overlap the ranges.
- Calibration size is not a monotone dose: on YOLO26n, 1024 images hurt *less* than 128/512. That's why the x-axis is measured ΔAP, not the setting.
- Determinism check, for free: two YOLO26n settings (1024, per-tensor) ran twice because of the ladder race; every number matched.

**Ladder incident (logged for the record).** Claude Code stopped the ladder for low memory at 20:43. The ladder script survived and
kept running in parallel with a resume job. (1) YOLO26n MinMax-128 stopped after seed 0; it was later completed with
`--resume` (`runs/2026-11-28_phase2-yolo26n-subset500_204144/`). (2) Phase 3 picked "the newest phase2 dir", which was the other job's
half-finished run, and crashed with KeyError (`runs/…_phase3-…_210128/`, kept). Fixed: the script now reads the run dir that Phase 2 prints;
`dose.py` keeps one row per (model, setting). Duplicate runs `…_204421`/`…_205441` (1024) and `…_205005`/`…_210248` (per-tensor) are kept.

### 2026-11-28 · Phase 3b: threshold-free confidence shift, equal-size P3, label-free recalibration
Command: `python -m src.phase3b --source <phase2 dir> ...` on YOLO26n MinMax-512 (`…_172623`), YOLO26n per-tensor (`…_210248`),
YOLOv10n MinMax-512 (`…_190724`) → `runs/2026-11-28_phase3b-*` (summary.md each). Sanity: FP32 vs itself is exactly 0 everywhere.

| | 26n NMS | 26n NMS-free | 26n per-tensor NMS / NMS-free | v10n NMS | v10n NMS-free |
|---|---|---|---|---|---|
| Δlogit FP32 top-1 (mean) | −0.42 | −2.00 | −0.66 / −2.92 | −0.30 | −1.05 |
| Δlogit FP32 top-1 (median) | −0.28 | −0.68 | −0.47 / −1.08 | −0.18 | −0.31 |
| Δlogit FP32 top-2 (mean) | −0.41 | −1.64 | −0.65 / −2.26 | −0.30 | −0.70 |
| τ FP32 top-10 | 0.35 | 0.49 | 0.33 / 0.43 | 0.52 | 0.56 |
| τ FP32 top-20 | 0.50 | 0.45 | 0.45 / 0.40 | 0.63 | 0.53 |
| ΔF1 raw @ FP32 thr. | −0.006 | −0.031 | −0.017 / −0.060 | −0.015 | −0.016 |
| ΔF1 label-free align (class-agnostic) | −0.006 | −0.015 | −0.016 / −0.031 | −0.015 | −0.017 |
| ΔF1 label-free align (per class) | −0.015 | −0.023 | −0.019 / −0.038 | −0.018 | −0.018 |
| ΔF1 own threshold (labels) | −0.006 | −0.015 | −0.017 / −0.033 | −0.012 | −0.016 |

**Reading.**
1. *Confidence shift, threshold-free:* the NMS-free head's class logits drop 3.5–5× more than the NMS head's, on **both** models
   (all CIs exclude 0 and do not overlap between heads). Top-2 drops too: the one-to-one head's logits shift down broadly. In score space
   the top-2 barely moves because suppressed predictions sit deep in the sigmoid's flat region (Phase 3's "top-2 unchanged").
   Mechanism hypothesis to test: the specialist strategy pushes suppressed logits very negative, which widens the INT8 range of the
   one-to-one cls branch and coarsens its steps. Check per-tensor activation ranges of o2o vs o2m cls convs.
2. *P3 with equal set sizes:* no consistent effect. NMS-free τ is *higher* at top-10 on both models and lower at top-20. The Phase 3
   difference was mostly set size / score distribution. **P3 not supported.**
3. *Recalibration:* a label-free, class-agnostic monotone map (INT8 → FP32 score, fitted on paired detections of unlabeled images)
   recovers about half of YOLO26n's NMS-free F1 loss (−0.031 → −0.015; per-tensor −0.060 → −0.031). That matches re-tuning the threshold
   with labels; the rest is real detection loss. Per-class maps overfit and do worse. A practical takeaway that costs nothing at
   deployment time. (A 60-image smoke test had suggested no recovery: noise.)
- Bug caught by the self-check: isotonic `predict` clamped outside the fitted range, which changed scores even for an identity
  map; now it continues with slope 1. `phase3.load_dump` now also loads detection anchor indices.

### 2026-11-28 · Weight-precision dose (Part B): matched-damage test of P5 · YOLOv10n shows no penalty
Commands: probe (scratch, 100 imgs, seed 0) then `bash scripts/run_weightbits_ladder.sh <log>` → 7- and 6-bit weights (per-channel
symmetric, `src/weightbits.py`) + INT8 activations, MinMax-512, 3 seeds, emu, both models; `python -m src.dose`
→ `runs/2026-11-28_dose-response_225838/`.
Probe ΔAP (NMS / NMS-free): YOLOv10n W6 −3.1/−3.8, W5 −16.0/−17.7, W4 −36.0/−36.1; YOLO26n W6 −5.4/−7.3, W5 −12.9/−14.7,
W4 −39.1/−39.4. W5/W4 collapse both models (beyond the §6 10-AP line, cause known: crude weights), so they were left out of the ladder.

| model | setting | damage (mean ΔAP) | ΔF1 NMS / NMS-free | objects lost NMS / NMS-free | penalty |
|---|---|---|---|---|---|
| YOLOv10n | W7A8 | −1.33 | −0.027 / −0.032 | 6.0% / 7.0% | +1.0 pp |
| YOLOv10n | **W6A8** | **−3.25** | **−0.040 / −0.040** | **7.0% / 7.4%** | **+0.4 pp** |
| YOLO26n | W7A8 | −4.45 | −0.013 / −0.048 | 5.3% / 10.5% | +5.1 pp |
| YOLO26n | W6A8 | −6.57 | −0.032 / −0.066 | 7.7% / 12.5% | +4.7 pp |
| *YOLO26n (for comparison)* | *MinMax-1024 / -512* | *−3.34 / −3.75* | *−0.016/−0.029 ; −0.006/−0.031* | *3.4/7.5 ; 2.9/8.1* | *+4.1 / +5.2 pp* |

**Result (negative for the dose hypothesis).** At matched INT8 damage (YOLOv10n W6A8 −3.25 vs YOLO26n −3.3 to −3.75), YOLOv10n's
two heads lose the same F1 and nearly the same share of objects (+0.4 pp), while YOLO26n's NMS-free head loses 4–5 pp more.
"YOLOv10n shows no P5 only because its dose was too low" is **ruled out**. The operating-point penalty is **specific to YOLO26n**,
not a property of NMS-free heads in general. On YOLO26n the penalty stays at +4.7 to +6.8 pp across all settings from −3.6 to −6.6
(it plateaus rather than growing further).

**Where the claim stands (both paired models, 500 images):**
- Holds on both: P1 (no extra box damage); revised P2 (the one-to-one head's class logits drop 3.5–5× more, threshold-free;
  duplicates do not leak).
- Not supported: P2 as written (Dupe rises), P3 (artifact of set size), P4 (survivors stay calibrated).
- Model-specific: P5 (YOLO26n yes, robust and recoverable by about half with label-free alignment; YOLOv10n no, even at matched damage).
- §5 decision rule: not met. The brief's headline claim does not hold as written. A narrower mechanism claim does.

**Open question:** why does the same kind of logit drop cost YOLO26n objects but not YOLOv10n? Hypothesis to test next on existing
dumps: FP32 score margin of true positives above the operating threshold (YOLO26n TPs closer to the threshold) relative to the size of
the INT8 logit drop.

### 2026-11-28 · Margin × shift: why P5 is YOLO26n-specific · the margin hypothesis is refuted
Command: `python -m src.margin_analysis --source <26n MinMax-512> --source <v10n MinMax-512> --source <v10n W6A8>`
→ `runs/2026-11-28_margin-analysis_231414/` (summary.md; per-TP margins/shifts in margins_shifts.npz, gitignored).
FP32 TPs kept at the FP32 F1-optimal threshold (split A → B). margin = logit(score) − logit(t); shift = INT8 − FP32 logit, same anchor/class.

| setting | head | median margin | share margin < 0.5 | median shift | predicted loss | observed lost |
|---|---|---|---|---|---|---|
| 26n INT8 | NMS | 1.92 | 10.6% | −0.28 | 8.2% | 5.3% |
| 26n INT8 | NMS-free | 2.25 | 9.5% | −0.66 | 24.0% | 11.1% |
| v10n INT8 | NMS | 1.77 | 13.4% | −0.17 | 9.6% | 7.3% |
| v10n INT8 | NMS-free | 2.08 | 10.3% | −0.27 | 18.4% | 9.3% |
| v10n W6A8 | NMS | 1.77 | 13.4% | −0.43 | 17.5% | 12.8% |
| v10n W6A8 | NMS-free | 2.08 | 10.3% | −0.51 | 28.0% | 13.0% |
(observed lost here = share of FP32-detected GTs missed by INT8 on split B, so its denominator differs from Phase 3's "share of all GTs")

Counterfactual swap (NMS-free, predicted loss %): 26n margins × 26n shifts 21.7, × v10n shifts 16.1; v10n margins × 26n shifts 23.2,
× v10n shifts 16.9. **Rows (margins) barely matter; columns (shifts) do.**

**Reading.**
1. Margin hypothesis **refuted**: FP32 TP margins are about equal across models (v10n's are slightly thinner).
2. What differs is how **selective** the shift is between heads. YOLO26n INT8 shifts confident one-to-one predictions much more than
   one-to-many ones (−0.66 vs −0.28). YOLOv10n's shift is nearly head-neutral (−0.27 vs −0.17). At matched overall damage (W6A8),
   v10n's NMS head is hit about as hard as its NMS-free head (−0.43 vs −0.51), so both lose ~13% and there is no extra penalty.
   P5 needs a one-to-one-selective shift, not just more damage.
3. Same-anchor crossing over-predicts observed loss by about 2×: half of the crossing TPs are rescued by another detection. Rankings
   across heads and models agree either way.
Next: why YOLO26n's one-to-one class branch is selectively shifted → activation ranges of the o2o vs o2m cls branches, and
re-quantize with only the o2o cls branch kept FP32.

### 2026-11-28 (night) · §8 novelty re-check for the narrower claim · partial prior overlap found
By a delegated search agent; key sources verified directly with `gh`.
- **ultralytics/ultralytics PR #25020** (merged 2026-07-09, v8.4.91), "Exclude Sigmoid from TensorRT INT8 quantization": *"YOLO26's
  one-to-one detection head produces moderate logits in Sigmoid's steep region, where INT8 quantization error compresses confidence scores
  and degrades F1 calibration."* TensorRT, YOLO26 vs YOLO11; fix = keep Sigmoid out of INT8. **Must be cited.**
- **ultralytics issue #24668** (closed): YOLO26 INT8 F1 peak moves from conf 0.333 (FP16) to 0.091 while mAP stays healthy; YOLO11 does not.
  Maintainers: "confidence compression … use a model-specific threshold for the INT8 engine".
- Synaptics yolov26n_od card: INT8 output saturation → tied duplicates (an output-quantization artifact).
- Kuzucu et al. 2024 (isotonic, with labels); RoyChowdhury et al. 1904.07305 (label-free threshold transfer by histogram matching, domain
  shift); Nagel et al. 1906.04721 (data-free bias correction): relatives of the label-free alignment, none for quantized detectors.
- Semantic Scholar forward citations worked this time: 115 papers cite Sun et al. 2021 and 36 cite Kuzucu et al. 2024. None involves quantization.
**Verdicts:** (a) one-to-one confidence drop under INT8 on YOLO26: *partial overlap* (practitioner PR/issue states it qualitatively;
not found: same-checkpoint head-vs-head comparison, 3.5–5× per-object ratio, no box damage, YOLOv10 contrast). (b) hidden operating-point
loss: *partial overlap* (threshold must be re-tuned for YOLO26 INT8 is known; not found: head-vs-head penalty, dose-response, absent on
YOLOv10 at matched damage, head-selectivity explanation). (c) label-free INT8→FP32 isotonic alignment: *no overlap found*.
Consequence: frame (a)/(b) as a controlled measurement and explanation of a known practitioner symptom, never as a discovery. §6 still applies.

**Memory fix (overnight):** `evalcoco` now caches the 80 category ids in a tiny JSON and evaluates subsets against the cached subset GT file
instead of parsing the full 450 MB annotation JSON in every process. Verified: recomputed AP from saved FP32 dumps equals the recorded
Phase 2 AP exactly (0.418161 / 0.403486).

### 2026-11-29 (night) · Class-branch experiment: the P5 penalty comes from quantizing the one-to-one class branch
Commands: `python -m src.branch_ranges <int8 models>` → `runs/2026-11-29_branch-ranges_*/`; `bash scripts/run_clsbranch.sh <log>`
(phase2 `--keep-float '^/one2one_cv3[.]' --kf-tag o2ocls` and control `'^/cv3[.]' o2mcls`, MinMax-512, 3 seeds, emu, both nano
models) → Phase 3, 3b, margin analysis (`runs/2026-11-29_margin-analysis_000726/`), dose.
1. **INT8 steps** (from QDQ scales): the one-to-one cls branch is the coarsest branch in both models. P4 logit output step
   YOLO26n 0.78 (range ~200) vs one-to-many 0.30; YOLOv10n 0.43 vs 0.19.
2. **Mixed precision (15 of 126 convs in FP32 for YOLO26n):**

| YOLO26n | ΔAP NMS / NMS-free | ΔF1 @FP32 thr. NMS / NMS-free | lost NMS / NMS-free (Phase 3) | median shift of confident TPs (NMS-free) | lost (margin def.) |
|---|---|---|---|---|---|
| plain INT8 | −3.48 / −4.03 | −0.006 / −0.031 | 2.9% / 8.1% | −0.66 | 11.1% |
| **o2o cls in FP32** | −3.48 / **−2.51** | −0.006 / **−0.006** | 2.9% / **3.4%** | **−0.13** | **5.4%** (NMS 5.3%) |
| o2m cls in FP32 (control) | −3.08 / −4.03 | −0.007 / −0.031 | 3.1% / 8.1% | −0.66 | 11.1% |

   YOLOv10n: no penalty before or after; o2o-cls-FP32 lifts NMS-free ΔAP −1.82 → −1.39; confident-TP shift −0.27 → −0.14.
**Reading.** The YOLO26n operating-point penalty is caused by quantizing the **one-to-one class branch itself**. Keeping only that
branch in FP32 removes it completely (NMS-free = NMS head) and recovers 1.5 AP; the control does nothing for the NMS-free head. The
per-GT mean Δlogit stays large (−1.69) because it is dominated by low-confidence objects; for confident TPs the selective shift is gone.
This is a cheap, deployable fix (≈12% of convs in FP32), stronger than label-free alignment (which recovered half).
Relation to prior work: Ultralytics PR #25020 keeps *Sigmoid* out of TensorRT INT8 for YOLO26. Here Sigmoid is never quantized
(post-processing is in float Python, §3.1), yet the penalty remains until the branch's *convolutions* are kept in FP32. The cause is
upstream of the Sigmoid.
**Incident:** the run was stopped for low memory at 00:04 during the last Phase 3; that Phase 3 finished as an orphan, and the
remaining steps (Phase 3b, margin, dose) were resumed. All runs complete; nothing overwritten.

### 2026-11-29 (night) · s-size models: two problems diagnosed before continuing
Command: `bash scripts/run_small_models.sh <log>` (then a manual continuation, see below).
1. **YOLO26s Phase 0 "CHECK FAILED" is float32 accumulation, not an export bug** (`runs/2026-11-29_phase0-sanity_001019/`). Decode parity is exact
   (box ≤ 6e-5 px, score ≤ 8e-8, 0 class mismatches); ONNX vs PyTorch scores ≤ 4.3e-5. The raw-output test missed (worst |Δ| 3.2e-3 on
   `o2o_cls_p4`, logits up to |67|) and boxes differ by 0.018 px vs the 0.01 px limit. Diagnosis (scratch probe, 8 images): relative error
   |Δ|/(|a|+1) ≤ 4.4e-4 on every output, and it persists with ORT graph optimisation off (1.5e-3 abs), so it is accumulation order in a
   wider model. The tolerances were set on nano models. Accepted as an exception; Phase 2 for YOLO26s was run directly (its FP32
   reference reproduces the Phase 0 subset AP).
2. **YOLOv10s FP16 lost 10.5 / 8.3 AP → §6 guardrail stop** (`runs/2026-11-29_phase2-yolov10s-subset500_*`). Diagnosis: in PyTorch
   `.half()` on CUDA, every value of `o2m_box_p3` and `o2o_box_p3` is **NaN** (409600 = 64 DFL channels × 80 × 80) on every test image;
   all backbone/neck layers stay within 1e-2 relative of FP32. So the P3 box branch overflows in FP16. This concerns only the FP16
   reference arm (INT8 runs in ORT float32 maths, and its AP is fine: −1.3 / −0.5). Action: Phase 3 for YOLOv10s skips the fp16 family
   (`phase3 --skip '^fp16$'`, new option); YOLO26s ran without FP16.

### 2026-11-29 (night) · s-size replication (YOLO26s, YOLOv10s), 500 images, INT8 MinMax-512, 3 seeds, emu
Runs: Phase 0 `…_001019` (26s), `…_001218` (v10s); Phase 2 `runs/2026-11-29_phase2-yolo26s-subset500_003610`,
`…yolov10s-subset500_001357`; Phase 3 / 3b; margin `runs/2026-11-29_margin-analysis_005354` (nano + s).
FP32 subset AP: 26s 48.9 / 47.7, v10s 47.3 / 46.4 (NMS / NMS-free).

| | 26s NMS | 26s NMS-free | v10s NMS | v10s NMS-free |
|---|---|---|---|---|
| ΔAP | −2.93 | −3.01 | −1.31 | −0.52 |
| Δlogit FP32 top-1 (per GT mean) | −0.28 | −1.75 | −0.16 | −0.69 |
| median shift, confident TPs | −0.08 | −0.56 | −0.06 | −0.20 |
| objects lost @FP32 thr. (Phase 3) | 2.9% | 6.5% | 2.3% | 3.2% |
| ΔF1 @FP32 thr. | −0.020 | −0.023 | −0.005 | −0.006 |
| τ top-10 | 0.35 | 0.51 | 0.52 | 0.66 |
| ΔF1 label-free alignment | −0.018 | −0.018 | −0.004 | −0.005 |

**Reading (s vs nano):**
- *Generalises:* the one-to-one confidence drop (4.4–6.4× the one-to-many drop, both models) and its head-selectivity on confident TPs,
  much stronger on YOLO26 (−0.56 vs −0.08) than on YOLOv10 (−0.20 vs −0.06). P3 stays unsupported (NMS-free top-10 more stable).
- *Partly generalises:* the P5 operating-point penalty on YOLO26. YOLO26s loses 2.2× more objects with the NMS-free head (6.5% vs 2.9%,
  margin definition 8.2% vs 3.7%), but its F1 loss at the FP32 threshold is now similar for both heads (−0.023 vs −0.020): the NMS head
  also loses F1 at s size. YOLOv10s, like YOLOv10n, shows no meaningful penalty.
- Label-free alignment has little to recover at s size (F1 penalties are small).

### 2026-11-29 (night) · Part C: full val2017 (5000 images), INT8 MinMax-512, 3 seeds, emu · headline numbers
Command: `bash scripts/run_fullval.sh <log>` (01:04–04:07, no interruptions) → Phase 2 `runs/2026-11-29_phase2-{yolov10n,yolo26n}-full_*`,
streamed Phase 3 `runs/2026-11-29_phase3s-phase2-*-full_*`. FP32 references reproduce Phase 0 full-val AP exactly
(YOLO26n 40.90 / 40.27, YOLOv10n 39.44 / 38.39).
Pipeline changes validated first: streamed Phase 3 = reference Phase 3 on the subset (462/462 numbers identical); compact AP rows and the
box-only GT give identical COCO stats (all 12). Memory bug found by measuring RSS per stage (GT cache per-image NpzFile reads: 0.76 GB at
500 images, ~8 GB projected at 5000 → 7 MB). Correction: earlier notes and comments blamed a "450 MB" annotation file; val is 20 MB (450 MB is train).

| full val | ΔAP NMS / NMS-free | ΔF1 @FP32 thr. NMS / NMS-free | objects lost NMS / NMS-free | box IoU | Δdupes/img NMS-free |
|---|---|---|---|---|---|
| YOLO26n | −2.29 / −3.96 | −0.014 [−0.017,−0.011] / −0.040 [−0.044,−0.036] | 3.5% [3.2,3.7] / 8.4% [7.9,8.8] | 0.942 / 0.947 | −0.081 |
| YOLO26n o2o-cls FP32 | −2.29 / −2.02 | −0.014 / −0.010 [−0.012,−0.007] | 3.5% / 3.4% [3.2,3.6] | 0.942 / 0.947 | −0.013 |
| YOLOv10n | −1.35 / −1.71 | −0.010 [−0.012,−0.007] / −0.016 [−0.019,−0.013] | 3.4% [3.1,3.6] / 4.8% [4.5,5.0] | 0.959 / 0.963 | −0.022 |
ΔD-ECE: CIs include 0 for all. Score gap after top-k shrinks more for NMS-free (26n −0.051 vs −0.022; v10n −0.024 vs −0.018);
top-2 before NMS/top-k is unchanged for NMS-free (−0.003 / −0.001).

**Reading.**
1. YOLO26n P5 confirmed at full scale: NMS-free loses 2.9× the F1 and 2.4× the objects at an FP32-tuned threshold, while ΔAP is 1.7×.
2. The fix holds at full scale: with the one-to-one cls branch in FP32, the NMS-free head is *better* than the NMS head on ΔAP, ΔF1 and objects lost.
3. **Correction for YOLOv10n:** with 5000 images it shows a *small but significant* P5 penalty (+1.4 pp objects, ΔF1 −0.016 vs −0.010,
   non-overlapping CIs). The subset (500) could not resolve it. Revised: YOLOv10n's penalty is ~⅓ of YOLO26n's (+1.4 vs +4.9 pp), not zero.
   The matched-damage (W6A8) and margin conclusions stand as *relative* statements (head-selectivity is much weaker on YOLOv10n).
4. P1 (no extra box damage), "duplicates do not leak", and P4 (survivors stay calibrated) all hold at full scale.

### 2026-11-29 (night) · Second toolchain (§3.2): NNCF PTQ (ORT emu) and NNCF + OpenVINO runtime
Commands: `bash scripts/run_toolchains.sh <log>` (+ manual resume). Runs (500-image subset, 512 calib, 3 seeds):
NNCF emu `…yolo26n-subset500_042300`, `…yolov10n-subset500_042118` (identical duplicate `…_043959`); OpenVINO
`…yolov10n-subset500_043958` (identical duplicate `…_045621`), `…yolo26n-subset500_041807` (seed 0 only).
Margin: `runs/2026-11-29_margin-analysis_050907`. Summary table in RESULTS.md.
- **NNCF (a different PTQ algorithm, same execution):** the one-to-one confidence drop holds on both models (Δlogit top-1: 26n −1.19 vs −0.15;
  v10n −0.62 vs −0.15; confident-TP shift 26n −0.48 vs −0.10). YOLO26n's P5 holds (objects lost 5.2% vs 1.7%; ΔF1 −0.014 vs −0.001) although its
  NMS-free head loses *less* AP (−2.11 vs −2.33). YOLOv10n: small penalty (2.8% vs 2.3%).
- **OpenVINO runtime:** (a) NNCF's QDQ ONNX on OpenVINO's ONNX frontend gives AP ≈ 0 (class logits capped near −5; ORT runs the same
  file correctly; OpenVINO runs the FP32 model correctly) → toolchain incompatibility; the IR route (`ov.convert_model` → `nncf.quantize`)
  was used. (b) Via IR, OpenVINO INT8 damages the **one-to-many box branch**: YOLO26n NMS-head ΔAP −13.5, box IoU 0.84 → the §6
  guardrail stopped that run after seed 0. YOLOv10n: both heads degrade about equally (−1.8 / −2.9 AP, objects lost 5.6% / 5.4%). Not usable for the
  head-vs-head question because the other head is broken differently; logged as a toolchain effect.
- **Environment change:** `pip install nncf openvino` downgraded numpy 2.5.4 → 2.4.6. Recorded INT8 AP, drift, ΔF1 and τ reproduce to
  6 decimals under 2.4.6. requirements.lock regenerated.
- **Incidents:** first NNCF step failed with exit 0xC0000142 (STATUS_DLL_INIT_FAILED: Windows could not start the worker during a
  low-memory moment); the run was retried as a new run. The memory stop again left the original script alive, so it ran in parallel with
  the resume job. The duplicates are identical, all are kept (§6), and the analysis uses the first complete run of each.

### 2026-11-29 (night) · The FP32-branch fix generalises to YOLO26s
Run `runs/2026-11-29_phase2-yolo26s-subset500_051342` (`--keep-float '^/one2one_cv3[.]'`), Phase 3/3b, margin `runs/2026-11-29_margin-analysis_05*`.
The first attempt (`…_051112`, empty) was stopped for low memory at start-up. Cause found: every Phase 2 worker imported `src.rawhead` → Ultralytics
→ PyTorch, matplotlib, pandas, even when the ONNX existed; now imported only for an export.

| YOLO26s | ΔAP NMS / NMS-free | ΔF1 @FP32 thr. | objects lost | median shift, confident NMS-free TPs |
|---|---|---|---|---|
| plain INT8 | −2.93 / −3.01 | −0.020 / −0.023 | 2.9% / 6.5% | −0.56 |
| o2o cls in FP32 | −2.93 / −2.07 | −0.020 / −0.012 | 2.9% / 3.6% [2.7, 4.5] | −0.07 (NMS: −0.08) |
Same as nano: the head-selective shift disappears, and the NMS-free head ends up better than the NMS head on ΔAP and ΔF1; the extra object loss goes from +3.6
to +0.7 pp. (The per-GT mean Δlogit stays large, −1.39, driven by low-confidence objects, as on nano.)

### 2026-11-29 05:35 · Headline figure
`python -m src.figures` → `runs/2026-11-29_figures-headline_053349/` (headline.png + headline.md table). Earlier iterations `…_053315`,
`…_053330` kept (layout and caption fixes only). Objects lost at the FP32 threshold per head with 95% CIs, plus the confident-TP logit shift,
for 8 settings (YOLO26n/s, YOLOv10n/s, NNCF, FP32-branch fix). Linked from RESULTS.md.

### 2026-11-29 05:57 · Head outputs in FP32 vs whole branch in FP32: the bias comes from inside the branch
Runs: `runs/2026-11-29_phase2-yolo26n-subset500_0535*`, `…yolov10n-subset500_0545*` (`--out-float`: Q/DQ removed from the 12 raw head outputs only),
Phase 3/3b, margin `runs/2026-11-29_margin-analysis_055643`.

| YOLO26n | ΔF1 @FP32 thr. NMS / NMS-free | objects lost (Phase 3) | median shift, confident NMS-free TPs |
|---|---|---|---|
| plain INT8 | −0.006 / −0.031 | 2.9% / 8.1% | −0.66 |
| head outputs FP32 | −0.007 / −0.023 | 3.0% / 6.6% | −0.67 |
| whole o2o cls branch FP32 | −0.006 / −0.006 | 2.9% / 3.4% | −0.13 |
YOLOv10n with head outputs FP32: ΔAP −1.39 / −1.74, objects lost 3.8% / 4.9%, shift −0.27 (≈ unchanged).
**Reading.** The systematic downward shift of the one-to-one class logits is created **inside the branch's convolutions**, not by rounding
the final logits: removing the output Q/DQ leaves the shift unchanged (−0.67) and only removes some rounding noise (about ¼ of the object loss).
Consequence for practice and for prior work: keeping Sigmoid or the head outputs in higher precision (cf. Ultralytics PR #25020) cannot remove
this; keeping the branch's convs in FP32 does.

### 2026-11-29 06:00 · Overnight index (23:20 → 06:00), for the morning gist
Merged under Om's overnight approval, all with green CI: #17 cls-branch, #18 s-size, #19 full val, #20 second toolchain + RESULTS.md,
#21 fix on YOLO26s, #22 headline figure, #23 head-outputs ablation (tags: cls-branch, small-models, full-val, toolchains, cls-branch-s,
headline-figure, out-float). Issue #6 (P5) closed with cause + fix, then updated with the full-val correction for YOLOv10n.
**Start here:** RESULTS.md (one-page verdict) and runs/2026-11-29_figures-headline_053349/headline.png.
Problems met and handled (details in the entries above): repeated low-memory stops (script survives and duplicates runs; resumed each
time, duplicates identical and kept), a GT-cache memory bug in the new streaming Phase 3 (fixed, measured), a wrong "450 MB" claim (corrected),
YOLO26s Phase 0 tolerance (fp32 accumulation; accepted), YOLOv10s FP16 NaN (guardrail; FP16 arm skipped), OpenVINO toolchain breaking the
one-to-many box branch (guardrail; logged as toolchain-specific), numpy 2.5.4 → 2.4.6 via nncf (results verified unchanged).
Disk: runs/ 29 GB locally (dumps are gitignored), 205 GB free.
Not done: Percentile/Entropy calibrators (need a streaming histogram calibrator), RF-DETR appendix, full-val for the s-size models.

### 2026-11-30 · s-model full val, first attempt · stopped for low memory
Command: `bash scripts/run_fullval_s.sh fullval_s.log`.
- YOLO26s FP32 on all 5000 images finished: AP 48.49 / 47.72 (NMS / NMS-free), 18.6 min
  (`runs/2026-11-30_phase2-yolo26s-full_102249/steps/fp32.json`).
- During INT8 seed 0, Claude Code stopped the background job because the system was critically low on memory
  (free RAM was ~1.7 GB with the run going).
- **My mistake while cleaning up:** I took the two `python.exe` processes (~11 MB, near-zero CPU) for dead orphans and killed
  them. On this machine they are the venv *launchers*; the real interpreter is a child `python3.12.exe`. Killing them ended the
  live seed-0 worker. The bash loop then went on to the next setting (`runs/2026-11-30_phase2-yolo26s-full_105931`, FP32 only
  partly dumped), which I stopped too. Lesson: on Windows venvs, find workers by command line (`Win32_Process`), and kill the
  `python3.12.exe` child only when it is really idle.
- State: `..._102249` has FP32 complete; its `dumps/int8_minmax_n512_s8_s0_emu` is a partial dump (no step record), so
  `--resume` refuses it (§6). To continue: move that folder aside (not delete), then `python -m src.phase2 --resume <dir>`.
  `..._105931` is abandoned (partial FP32 only).

### 2026-11-30 · Ultralytics' head-output rule vs the one-to-one penalty · most of it, from 3 convs
Command: `scripts/queue_detached.sh` part A (phase2 `--keep-float <regex> --kf-tag headout|o2oclsout`, MinMax-512, 3 seeds, emu,
500 images) → Phase 3 (`runs/2026-11-30_phase3-phase2-yolo26n-subset500_130912`, `_131852`; YOLOv10n `_132859`, `_133853`) →
`runs/2026-11-30_margin-analysis_134117`.
Why: Ultralytics' TensorRT export and QAT keep the head's *bare output convs* (`cv2/cv3/one2one_*.x.2`) in float; its ONNX INT8 export
does not. Before proposing a change upstream, test whether that rule fixes the penalty or whether the whole branch must stay float.

| YOLO26n, NMS / NMS-free | ΔAP | ΔF1 @FP32 thr. | objects lost | confident-TP shift (NMS-free) |
|---|---|---|---|---|
| all INT8 (2026-11-28) | −3.48 / −4.03 | −0.006 / −0.031 | 2.9% / 8.1% | −0.66 |
| 12 head output convs float (`headout`) | −3.05 / −3.56 | −0.008 / −0.021 | 3.1% / 4.2% | −0.27 |
| 3 one-to-one cls output convs float (`o2oclsout`) | −3.48 / −3.70 | −0.006 / −0.021 | 2.9% / 4.2% | −0.27 |
| whole one-to-one cls branch, 15 convs (2026-11-29) | −3.48 / −2.51 | −0.006 / −0.006 | 2.9% / 3.4% | −0.13 |

YOLOv10n: all INT8 3.9% / 4.5% lost → `headout` 3.7% / 4.4%, `o2oclsout` 3.9% / 4.4%: no penalty before, no harm after.
**Reading.** Most of the selective downward shift (≈80% of the extra object loss) is created by quantizing the branch's last 1×1 conv;
the inner convs add the rest. Removing only the output Q/DQ (out-float, 2026-11-29) left 6.6% lost, so it is the conv's quantized
weights/inputs, not rounding of the output tensor. Ultralytics' existing rule, applied to ONNX, would capture most of the benefit.

### 2026-11-30 · RF-DETR nano appendix · INT8 hurts accuracy, not the operating point
Command: `python -m src.rfdetr_appendix export --size nano` then `run` (in `.venv-rfdetr`: rfdetr 1.12.1, CPU torch) →
`runs/2026-11-30_rfdetr-nano-subset500_134236`. FP32 AP 49.0 on the subset (sanity: matches the model card's ~48).
INT8 (same ORT recipe): ΔAP −3.7 (seeds −3.3/−4.2/−3.7), ΔF1 at FP32 thr. −0.027, at own thr. −0.025, objects lost 6.2% [5.2, 7.3],
median matched-GT logit shift −0.17. Re-tuning the threshold recovers ~nothing and the optimum stays at 0.37–0.39, so the loss is
not a confidence shift. The YOLO26 penalty is not a property of one-to-one assignment per se. No guardrail trip: the brief's
"DETR INT8 collapse" did not happen with Conv/Gemm/MatMul-only QDQ and float Softmax/LayerNorm.

### 2026-11-30 · s-model full val (5000 images) · P5 holds on YOLO26s, small on YOLOv10s, fix holds
Command: `scripts/queue_detached.sh` part C (phase2 `--split full --exec emu --no-fp16`, MinMax-512, 3 seeds; then `src.phase3_stream`).
Runs: YOLO26s `runs/2026-11-30_phase2-yolo26s-full_102249` (resumed; FP32 from the first attempt, the partial seed-0 dump moved to
`dumps_partial/`) → `runs/2026-11-30_phase3s-phase2-yolo26s-full_152230`; YOLO26s o2o-cls FP32 `_153015` → `_170748`;
YOLOv10s `runs/2026-11-30_phase2-yolov10s-full_171531` → `runs/2026-11-30_phase3s-phase2-yolov10s-full_190254`.
FP32 AP: YOLO26s 48.49 / 47.72, YOLOv10s 46.65 / 46.03 (NMS / NMS-free).

| full val | ΔAP NMS / NMS-free | ΔF1 @FP32 thr. | objects lost | penalty |
|---|---|---|---|---|
| YOLO26s | −2.48 / −3.01 | −0.014 / −0.021 | 2.8% / 6.7% | +4.0 pp |
| YOLO26s, o2o cls branch FP32 | −2.48 / −2.07 | −0.014 / −0.008 | 2.8% / 3.5% | +0.8 pp |
| YOLOv10s | −0.79 / −0.92 | −0.005 / −0.008 | 2.3% / 3.4% | +1.2 pp |

**Reading.** Full val confirms the subset (YOLO26s subset: +3.6 pp, fix +0.7 pp). Every headline row now uses all 5000 images except the
NNCF rows. Headline figure regenerated: `runs/2026-11-30_figures-headline_191102`. Queue timing: ~27 min per INT8 seed for s models,
~8 min per streamed Phase 3; no RAM-guard waits were logged.

### 2026-11-30 (evening) · Upstream PR to Ultralytics opened · plus a venv incident
**PR:** ultralytics/ultralytics#27450, "Keep head output convs in float for ONNX INT8 export" (fork `omrode1/ultralytics`, branch
`onnx-int8-head-output-float`). It applies the rule Ultralytics already uses for TensorRT/QAT (bare head output convs + DFL in float) to
`onnx_int8_quantize`. Checked with Ultralytics' own export (8.4.222, YOLO26n, 640): 96/102 convs INT8, the 6 head output convs float,
inference OK; their slow ONNX INT8 tests pass with a new assertion, and the same check finds 6/6 quantized on unpatched main.
Evidence quoted in the PR: the 2026-11-30 head-output ablation (objects lost 8.1% → 4.2%, YOLOv10n unchanged), with the S8-vs-U8
activation caveat stated. Approved by Om as part of the 2026-11-30 plan ("go").

**Venv incident (fixed, no results affected).** The first upstream test ran Ultralytics' exporter in the project `.venv` with
auto-install on. It tried to install `onnxruntime-gpu` 1.26 (CUDA was available); Windows blocked one DLL, but pip had already
overwritten part of the `onnxruntime` package (metadata 1.32.0, module 1.26.0). Fixed with `pip install --force-reinstall --no-deps
onnxruntime==1.32.0`; verified by reproducing recorded APs exactly (YOLO26n FP32 subset 0.418161 / 0.403486; an INT8 model to 6
decimals). All study runs had finished before the incident. Lesson: run third-party exporters with `YOLO_AUTOINSTALL=False` and
`device="cpu"`, or in a separate venv.

### 2026-12-01 · Latency of the fixes · small, but INT8 is slower than FP32 on this CPU
Why: §4 and upstream PR ultralytics#27450 said the float head convs cost "little INT8 speed" without a number.
`src/latency.py`, run `runs/2026-12-01_latency_010902`: ORT 1.32 CPU, graph optimisations on (real integer kernels), YOLO26n/s,
1 and 4 threads, 7 interleaved rounds × 50 runs on one val image; headline is the per-round ratio to all-INT8 (paired, because
laptop timings drift).

| vs all-INT8 | o2oclsout (3 convs) | headout (12) | o2ocls branch (15) | FP32 |
|---|---|---|---|---|
| n, S8 act, 1 / 4 thr | 0.99 / 0.98 | 1.01 / 0.98 | 0.96 / 0.93 | 0.54 / 0.42 |
| n, U8 act, 1 / 4 thr | 1.01 / 1.01 | 1.01 / 1.03 | 0.97 / 0.97 | 0.69 / 0.59 |
| s, S8 act, 1 / 4 thr | 0.99 / 1.00 | 0.99 / 0.99 | 0.98 / 0.95 | 0.60 / 0.48 |
| s, U8 act, 1 / 4 thr | 1.01 / 1.02 | 1.01 / 1.03 | 0.98 / 0.98 | 0.78 / 0.67 |

- The fixes cost at most ~3% and the whole-branch fix is even *faster* than all-INT8.
- The bigger finding is the baseline: on this Ryzen 5 4600H (no VNNI), INT8 is slower than FP32 in every setting, 1.3–2.4×.
  S8 activations (the study's choice, kept for accuracy, see src/quantize.py) are the slowest; U8 is ORT's fast path on such
  CPUs but is still slower than FP32. So float convs look cheap here partly because INT8 itself buys nothing on this CPU.
- Hardware-independent bound (`macs.json`): share of a one-to-one-only model's conv MACs left in float: 3 convs 2.0% (n) / 0.8% (s);
  12 convs ≤4.1% / ≤1.7%; whole branch 6.6% / 4.2%. On fast-INT8 hardware the cost is about that share plus one Q/DQ boundary per conv.
- Caveat: the raw-heads export keeps both heads, so absolute ms are a little higher than a deployed model's.
Paper §4 and RESULTS fix (b) updated.

### 2026-12-01 · TensorRT on the GPU · the operating-point penalty survives deployment; Ultralytics' TRT head rule doesn't fix it
Why: every result so far executed INT8 simulated on CPU (pderrenger made the same point on ultralytics#27450). Practitioners ship
YOLO through TensorRT. Setup: TensorRT 10.15.1.29 (pip, `--no-deps` into `.venv`, so ORT stayed 1.32.0) on the GTX 1650 Ti (Turing).
`src/trt.py` + `--exec trt` / `--quantizer trt` in Phase 2; queue `scripts/run_trt.sh`. Sanity (`runs/2026-12-01_trtcheck-yolo26n_092757`):
TensorRT FP32 = ORT FP32 AP to 5 decimals (o2o 0.40350 vs 0.40349).

Two ways in:
- **(i) QDQ**: the study's ORT QDQ model run by TensorRT. TensorRT rejected our recipe twice: (1) asymmetric activations
  ("Non-zero zero point is not supported"), (2) ORT's INT32 bias quantization (DequantizeLinear on a constant). New `--act s8sym`
  = symmetric activations + float biases. Each (i) run executes the same model simulated (emu) and on TensorRT, so recipe change
  and kernel change are separated. Symmetric activations cost 1-2 AP more than asymmetric on both heads (post-SiLU activations are
  mostly positive, so symmetric INT8 wastes half its codes).
- **(ii) TensorRT calibration**: TensorRT's MinMax calibrator on the FP32 model, INT8 + FP16 flags, our 512 calibration images,
  as Ultralytics' TensorRT <=10 exporter does; with and without its head rule (12 head output convs constrained to FP16).
  Config names say `s8` but TensorRT activations are symmetric; the tag only reflects the default `--act`.

| (500 imgs, 3 seeds) | ΔAP NMS / NMS-free | ΔF1 @ FP32 thr. | objects lost [95% CI] | runs (phase2 / phase3) |
|---|---|---|---|---|
| YOLO26n (i) emu | −5.02 / −6.69 | −0.025 / −0.062 | 5.9% / 13.2% [11.8, 14.8] | `_095510` / `_101616` |
| YOLO26n (i) TensorRT | −4.41 / −6.27 | −0.024 / −0.050 | 5.2% / 12.0% [10.7, 13.4] | same |
| YOLO26n (i) + o2oclsout, TensorRT | −4.41 / −5.50 | −0.024 / −0.033 | 5.2% / 6.5% [5.6, 7.4] | `_101933` / `_103544` |
| YOLO26n (ii) TRT calibration | −3.56 / −3.93 | −0.011 / −0.030 | 5.0% / 9.2% [8.1, 10.4] | `_103922` / `_110011` |
| YOLO26n (ii) + UL head rule | −3.06 / −3.52 | −0.011 / −0.033 | 4.9% / 9.4% [8.2, 10.6] | `_110201` / `_111116` |
| YOLOv10n (i) emu | −2.66 / −3.92 | −0.036 / −0.030 | 7.2% / 7.8% | `_111305` / `_112932` |
| YOLOv10n (i) TensorRT | −1.67 / −2.67 | −0.026 / −0.021 | 5.7% / 6.4% | same |
| YOLOv10n (i) + o2oclsout, TensorRT | −1.67 / −2.39 | −0.026 / −0.017 | 5.7% / 4.9% | `_113247` / `_114458` |
| YOLOv10n (ii) TRT calibration | −0.81 / −1.37 | −0.009 / −0.017 | 3.8% / 5.9% | `_114824` / `_120526` |
| YOLOv10n (ii) + UL head rule | −0.78 / −1.29 | −0.009 / −0.018 | 3.8% / 5.9% | `_120714` / `_121640` |

Reading:
- Real kernels lose a bit less than simulation, on both heads; the head gap survives them.
- On TensorRT's own calibration the **AP gap nearly vanishes** (YOLO26n 0.4 AP) but the **object-loss gap does not** (+4.2 pp,
  2x YOLOv10n's +2.1 pp). That is the AP-hidden penalty of §3.1, now on the path users actually deploy.
- Our 3-conv fix works on TensorRT (+6.8 -> +1.3 pp). Ultralytics' TensorRT head rule does not (+4.2 -> +4.5 pp), on both models.
  Not isolated yet. Candidates: FP16 instead of FP32 for those layers; TensorRT still quantizing the convs' *input* activations
  under a layer precision constraint; or the calibration itself. A follow-up could build (ii) with those layers in FP32.

Process notes:
- Four aborted runs, metadata only: `_093215` (failed on asymmetric activations), `_093429` (stopped by me mid-FP32),
  `_094609` (s8sym with INT32 biases, failed on TensorRT), `_094956` (stopped by me).
- A TensorRT engine build took ~10 min on this GPU; a shared timing cache (`weights/trt*_timing.cache`) cut later builds to ~1 min.
- The tracked queue was reaped by Claude Code's low-memory stop at seed 1 (free RAM 0.58 GB). Its worker and bash loop survived;
  I stopped them (identified by command line) rather than let an unapproved detached run continue. Om approved "go detached";
  the queue resumed the run (finished steps skipped) and finished at 12:18 with no failures.

### 2026-12-01 · ultralytics#27450 merged · and what the reviewers taught us
Merged by Glenn Jocher on 2026-11-30 22:37 UTC. His full-val measurement (RTX PRO 6000, ORT 1.32, same 512 calibration images):
INT8 mAP50-95 38.7->39.1 (n), 45.5->46.0 (s), 50.3->51.4 (m), 52.5->53.0 (l), 54.7->56.0 (x); latency same or slightly lower
(n 3.19->3.09 ms); helps YOLO11n, segmentation and pose too. With `nms=False`, YOLO26n INT8 detections above 0.25: 17,950 -> 21,595
(FP32 22,997), which confirms our end-to-end finding at full scale.
He changed our branch: one shared `head_output_pattern()` in `utils/export/engine.py` for the ORT and ModelOpt paths (no duplicated
regex, docs import it), handling of graphs without `/model.N/` names (our `if heads:` guard mattered), removed our test, re-measured
the ONNX docs tables.
Lessons (Glenn): (1) test a claim through the export *as it ships*, on the full validation set; (2) the default `nms=None` head did
not show the score shift, so our penalty is about end-to-end (NMS-free) export specifically. pderrenger: our accuracy numbers came
from float (simulated) execution, not ORT INT8 kernels — today's TensorRT run answers that.
Fact check on one point: Glenn wrote that users get a "default U8 recipe"; in ORT 1.32 `quantize_static` defaults to QInt8 (S8)
activations and weights, and Ultralytics passes neither, so the shipped recipe is S8 like ours (pderrenger's reading). Our own
`src/quantize.py` docstring wrongly called U8 ORT's default; corrected.


### 2026-12-01 · Why Ultralytics' TensorRT head rule fails · TensorRT feeds the FP16 convs an INT8 activation
Why: on TensorRT calibration, Ultralytics' rule (12 head output convs constrained to FP16) left YOLO26n's object-loss gap at
+4.5 pp, while our 3-conv FP32 fix in the QDQ graph cut it to +1.3 pp. Two candidate causes, one diagnostic each (YOLO26n,
TensorRT MinMax calibration, INT8 + FP16 flags, 500 imgs, 3 seeds; `scripts/run_trt_headrule.sh`, new `src/trt.py` options):
- `headout32`: the same 12 convs constrained to **FP32** instead of FP16 (`--trt-keep-dtype fp32`).
- `headoutin`: the 12 convs in **FP16** as Ultralytics does, plus the layer feeding each one (its SiLU `Mul`) set to output FP16,
  so the conv's *input* is not INT8 (`--trt-keep-input`). The engine recipe lists the 12 producers it pinned.

| YOLO26n, TRT calibration | ΔAP NMS / NMS-free | ΔF1 @ FP32 thr. | objects lost [95% CI] | gap | runs (phase2 / phase3) |
|---|---|---|---|---|---|
| no head rule | −3.56 / −3.93 | −0.011 / −0.030 | 5.0% / 9.2% [8.1, 10.4] | +4.2 pp | `_103922` / `_110011` |
| UL head rule (convs FP16, input INT8) | −3.06 / −3.52 | −0.011 / −0.033 | 4.9% / 9.4% [8.2, 10.6] | +4.5 pp | `_110201` / `_111116` |
| headout32 (convs FP32) | −3.01 / −3.24 | −0.003 / −0.020 | 2.6% [1.9, 3.3] / 5.0% [4.1, 5.9] | +2.4 pp | `_125110` / `_193027` |
| headoutin (convs FP16, input FP16) | −2.87 / −3.03 | −0.004 / −0.020 | 2.7% [2.0, 3.5] / 5.0% [4.2, 5.9] | +2.3 pp | `_193235` / `_194214` |

Reading:
- **FP16 is not the problem; the INT8 input is.** FP16 convs with an FP16 input do as well as FP32 convs. Under Ultralytics' rule
  TensorRT is free to run the producer in INT8 and hand the FP16 conv an INT8 activation (an INT8-in / FP16-out kernel), so the
  constraint keeps the conv's arithmetic in float but not the quantization error of what goes into it. Our ORT fix excludes the
  node from quantization, which also removes the Q/DQ on its input; that is why it worked.
- Probably the FP32 constraint helped for the same reason: TensorRT has no INT8-in / FP32-out conv, so the input left INT8 too.
  We did not check the chosen kernels, so this is inference, not measured.
- Pinning the input halves objects lost on **both** heads (o2m 4.9 → 2.7%, o2o 9.4 → 5.0%). The NMS-free head's extra loss falls
  from +4.5 to +2.3 pp, about YOLOv10n's level under TRT calibration (+2.1 pp), but it is not zero.
- Not tested: YOLOv10n with these settings (the FP16 rule did nothing there either), larger models, full val.
- Possible upstream follow-up (not done, needs Om's call): Ultralytics' TensorRT exporter could also set the producing layer's
  output type, as `--trt-keep-input` does. 12 extra FP16 activations; latency not measured.

Process notes:
- The first `headout32` attempt was reaped by Claude Code's low-memory stop after its FP32 step; Om approved "go detached" and
  the script resumed the run (`_125110`, FP32 step skipped).
- The detached log `trt_headrule.log` lost everything but its last lines: `tee /dev/stderr` under Git Bash reopens the redirected
  log file and truncates it. No results lost (they live in the run dirs). Fixed in `run_trt.sh` and `run_trt_headrule.sh`
  (capture, then `echo`).

### 2026-12-01 · Porting the input fix into Ultralytics' TensorRT exporter · it does not carry over; no upstream PR
Why: the head-rule diagnosis (entry above) suggested a small upstream fix: in `onnx2engine` (TensorRT <=10 calibration path),
also set the output type of the layer feeding each FP16-constrained head conv. Before proposing it, checked it through
Ultralytics' own exporter.

YOLOv10n first, in our pipeline (`runs/2026-12-01_phase2-yolov10n-subset500_200237` / `_phase3-..._201228`): convs FP16 + inputs
FP16 give objects lost 3.2% [2.5, 3.9] / 5.0% [4.1, 6.0] vs 3.8% / 5.9% under Ultralytics' rule (gap +2.1 -> +1.8 pp; ΔAP −0.70 /
−1.28). Small gain on both heads, no harm.

Then the real export path: YOLO26n, `YOLO.export(format="engine", int8=True)` from Ultralytics
`main` (39e0908) vs `main` + patch, calibrated on 512 of our calibration images (`fraction=0.5`), 1 build each, GTX 1650 Ti,
TensorRT 10.15; predict on the 500-image subset at conf 0.25. "Lost" = FP32 detections with no same-class INT8 detection at IoU >= 0.5.
Scripts in the session scratchpad only (not committed; one-off).

| engine | detections >0.25 | FP32 detections lost | median inference |
|---|---|---|---|
| FP32 | 2,493 | — | 9.4 ms |
| INT8, Ultralytics `main` | 2,646 | 170 (6.8%) | 3.4 ms |
| INT8, `main` + input fix | 2,633 | 187 (7.5%) | 8.1 ms |

Reading:
- **Negative result.** The fix does not reduce objects lost on the real export (7.5% vs 6.8%, one build each, so within noise),
  and it makes the engine 2.4x slower, almost FP32 speed.
- Why it differs from our diagnostic: Ultralytics also pins every Sigmoid in the head to FP32, SiLU Sigmoids included. The first
  patch (input FP16) failed to build: TensorRT fuses SiLU's Sigmoid and Mul and had no kernel for an FP32 Sigmoid feeding an FP16
  output. The working version had to make the input FP32, which probably pushes whole head branches out of INT8 (kernels not
  inspected). Our diagnostic ran on the raw-heads graph without those Sigmoid constraints.
- Also: on this path INT8 makes *more* detections above 0.25 than FP32 (2,646 vs 2,493), unlike Glenn's ONNX INT8 count
  (fewer). A count alone would hide the 6.8% lost; matching against FP32 is needed.
- Decision: no upstream PR. The diagnosis (INT8 inputs under the FP16 rule) stands for our graph; a fix for Ultralytics' graph
  would have to work with its FP32 Sigmoid pins, and would need speed measured. Not pursued now.

### 2026-12-02 · Calibrator sweep: Percentile and Entropy (streaming histograms) · penalty shrinks, survives; Entropy leaks duplicates
Why: every ORT result so far used MinMax. ORT's Percentile/Entropy calibrators hold all calibration activations in RAM
(HistogramCalibrater.collect_data), so they never ran on this laptop. Reviewers would ask whether the penalty is a MinMax
artefact (Phase 2 surprise, 2026-11-28: "MinMax-512 may be the worst setting").

How (`src/quantize.py: streaming_histograms`, `scripts/run_calib_methods.sh`):
- Two passes over the calibration images, one image in RAM: pass 1 records each tensor's global min/max and min/max of |x|;
  pass 2 feeds ORT's own HistogramCollector, seeded with empty histograms over exactly the bins the in-memory path would build.
  Check (`python -m src.quantize`, 8 images, where the in-memory path fits): calibrated ranges identical on all 248 tensors
  (relative difference 0.0) for Percentile, Entropy and Entropy-2048. A first, single-pass version (bins sized on the first
  image, then grown) matched Percentile (median 0.01%) but not Entropy (median 11%, max 63%), hence the second pass.
- **ORT finding:** through `quantize_static`, Entropy is exactly MinMax. Its defaults are 128 histogram bins and 128 quantized
  bins, so the KL search has one candidate (the full range), which ORT then clips to the tensor's [min, max]; quantize_static
  exposes no option to change the bin count. We run Entropy with 2048 bins (TensorRT's setting); on 8 YOLO26n images it then
  keeps a median 47% of each tensor's range. Worth adding to the ORT upstream report (issue #9), Om's call.
- Percentile: ORT defaults (99.999th percentile of |x|, 2048 bins, symmetric). Both histogram methods give symmetric
  activation ranges; MinMax gives asymmetric ones. Same 512 images, 3 seeds, emulated INT8, 500-image subset as the MinMax runs.

| (500 imgs, 3 seeds) | ΔAP NMS / NMS-free | ΔF1 @ FP32 thr. | objects lost [95% CI] | gap | Δ dupes/img NMS-free | runs (phase2 / phase3) |
|---|---|---|---|---|---|---|
| YOLO26n MinMax-512 | −3.48 / −4.03 | −0.006 / −0.031 | 2.9% / 8.1% | +5.2 pp | −0.06 | `_184632` (phase3) |
| YOLO26n Percentile | −1.88 / −1.83 | −0.007 / −0.013 | 2.0% [1.5, 2.7] / 4.9% [4.0, 5.8] | +2.9 pp | −0.04 | `_110115` / `_112441` |
| YOLO26n Entropy-2048 | −3.60 / −5.03 | −0.034 / −0.054 | 8.0% [6.8, 9.4] / 7.8% [6.6, 9.0] | −0.2 pp | **+0.51** (ref 0.30) | `_112638` / `_115720` |
| YOLOv10n MinMax-512 | −1.50 / −1.82 | −0.015 / −0.016 | 3.9% / 4.5% | +0.6 pp | +0.04 | `_193045` (phase3) |
| YOLOv10n Percentile | −0.95 / −0.96 | −0.007 / −0.009 | 2.7% [2.1, 3.5] / 3.3% [2.6, 4.2] | +0.6 pp | +0.02 | `_115907` / `_122203` |
| YOLOv10n Entropy-2048 | −2.25 / **−7.71** | −0.042 / **−0.121** | 8.0% [6.7, 9.2] / 7.9% [6.8, 9.1] | −0.1 pp | **+2.05** (ref 0.27) | `_122350` / `_125511` |

Reading:
- **Percentile is the better calibrator** (about half MinMax's AP loss on both models). On YOLO26n it erases the AP gap
  between heads (−1.88 / −1.83) but not the object-loss gap (+2.9 pp, CIs apart): the AP-hidden penalty again, as on
  TensorRT calibration. YOLOv10n stays small (+0.6 pp, CIs overlap), as under MinMax.
- **Entropy (KL, 2048 bins) clips hard** (median 53% of each range cut) and damages both heads: the NMS head loses 8% of
  objects too, so the object-loss gap vanishes. But the NMS-free head breaks in a different way: **duplicates leak**.
  Duplicates per image at the operating threshold rise by +2.05 on YOLOv10n (from 0.27) and +0.51 on YOLO26n (from 0.30);
  TIDE's Dupe error +6.7 / +2.3; the NMS head's duplicates do not rise (NMS removes them). The one-to-one head's
  top-vs-runner-up score gap shrinks from 0.35 to 0.18 (YOLOv10n) and the runner-up's score *rises* (+0.09; under MinMax
  it barely moved, −0.003). So P2 as written (duplicates rise for NMS-free), refuted under MinMax, holds under Entropy
  calibration, most strongly on YOLOv10n.
- Likely mechanism (inferred, not traced): clipping the one-to-one class branch's activations caps the top prediction's
  logit, so neighbours that FP32 kept below it reach similar scores, and without NMS both survive. This matches the
  Synaptics model card's "tied duplicate boxes from saturated INT8 outputs".
- So the NMS-free penalty is not a MinMax artefact, but its form depends on the calibrator: lost objects at moderate
  damage (MinMax, Percentile, TensorRT), duplicates under range clipping (Entropy).
- Not done: Entropy at other bin counts; full val; s models; the keep-FP32 fixes under Entropy.

Process: one queue run, 11:01–12:57, no failures; Claude Code's memory reaper was off (CLAUDE_CODE_DISABLE_BG_SHELL_PRESSURE_REAP=1).

### 2026-12-02 · Entropy + one-to-one class branch FP32: the duplicate leak stops
Question: under 2048-bin Entropy calibration the NMS-free head leaks duplicates (entry above). Is that the same class-branch
damage as the MinMax confidence drop, or something else (box branch, backbone)? Test: Entropy as above, but keep the one-to-one
class branch (`^/one2one_cv3[.]`, tag `o2ocls`) in FP32. Script `scripts/run_entropy_clsbranch.sh`; 512 images, 3 seeds,
emulated INT8, 500-image subset. The NMS head's numbers are identical to plain Entropy (its graph is unchanged), a sanity check.

| (500 imgs, 3 seeds), NMS-free head | ΔAP | ΔF1 @ FP32 thr. | objects lost [95% CI] | Δ dupes/img [95% CI] | Δ runner-up score | runs (phase2 / phase3) |
|---|---|---|---|---|---|---|
| YOLO26n Entropy | −5.03 | −0.054 | 7.8% [6.6, 9.0] | +0.51 [+0.40, +0.63] | +0.037 | `_112638` / `_115720` |
| YOLO26n Entropy + o2ocls FP32 | −3.02 | −0.027 | 7.3% [6.1, 8.4] | −0.00 [−0.07, +0.06] | −0.002 | `_160049` / `_163248` |
| YOLOv10n Entropy | −7.71 | −0.121 | 7.9% [6.8, 9.1] | +2.05 [+1.74, +2.37] | +0.089 | `_122350` / `_125511` |
| YOLOv10n Entropy + o2ocls FP32 | −2.12 | −0.034 | 6.8% [5.7, 8.1] | +0.04 [−0.01, +0.10] | −0.001 | `_163440` / `_170524` |
NMS head under Entropy (both rows per model): YOLO26n ΔAP −3.60, 8.0% lost; YOLOv10n −2.25, 8.0% lost.

Reading:
- **The leak comes from the one-to-one class branch.** Keeping its 15 convs in FP32 removes the extra duplicates on both
  models (CIs include 0) and the runner-up's score stops rising. YOLOv10n's NMS-free ΔAP goes from −7.7 to −2.1, level with
  the NMS head (−2.25); YOLO26n's NMS-free head now loses less AP than its NMS head (−3.0 vs −3.6).
- So both forms of the NMS-free penalty (lost objects under MinMax/Percentile/TensorRT, duplicates under Entropy) have one
  source, and one fix covers both. This supports the mechanism guessed in the entry above (clipped class logits let neighbours
  tie with the top prediction), though the trace through individual anchors was not done.
- **What the fix does not cover:** objects lost stay ~7% on the NMS-free head and 8% on the NMS head. Entropy's clipping in
  the shared backbone and the box branches costs both heads alike; that is calibrator damage, not head-specific.
- Not done: same test on the s models or full val; Entropy at other bin counts.

Process: tracked background run, 16:00–17:07, no failures.

### 2026-12-03 · Entropy + class branch on the s models: replicates; YOLO26s plain Entropy trips the 10-AP stop
Same test as 2026-12-02 on YOLO26s and YOLOv10s. The s models had no Entropy baseline, so plain Entropy ran too.
`bash scripts/run_entropy_clsbranch.sh <log> "yolo26s.pt yolov10s.pt" "plain o2ocls"` (script now takes models and
variants). 512 images, 3 seeds, emulated INT8, 500-image subset. Tracked background run 10:04–13:15.

**§6 stop.** YOLO26s plain Entropy, seed 0: NMS-free head −12.22 AP (NMS head −5.13), so phase2 stopped before seeds 1–2.
Diagnosis (no new INT8 run): Phase 3 on the seed-0 dumps (`_100459` → `_131544`). Box drift is equal for both heads
(IoU 0.93 vs 0.91); the NMS-free head's duplicates rise +0.86 per image [+0.71, +1.04]. So the drop is the Entropy duplicate
leak, larger on this model, not a pipeline fault. The fixed run on the same seed loses 5.64 AP. Seeds 1–2 of plain Entropy
were not run; doing so means running past the stop rule, Om's call.

| (500 imgs) NMS / NMS-free | seeds | ΔAP | ΔF1 @ FP32 thr. | objects lost | dupes/img FP32 → INT8, NMS-free [Δ 95% CI] | runs (phase2 / phase3) |
|---|---|---|---|---|---|---|
| YOLO26s Entropy | 1 | −5.13 / **−12.22** | −0.070 / −0.137 | 14.4% / 16.7% | 0.25 → **1.10** [+0.71, +1.04] | `_100459` / `_131544` |
| YOLO26s Entropy + o2ocls FP32 | 3 | −5.27 / −5.92 | −0.065 / −0.080 | 13.8% / 15.6% | 0.25 → 0.11 [−0.20, −0.07] | `_102635` / `_112318` |
| YOLOv10s Entropy | 3 | −2.56 / **−5.81** | −0.030 / −0.095 | 8.3% / 8.5% | 0.19 → **1.38** [+1.02, +1.36] | `_112508` / `_121824` |
| YOLOv10s Entropy + o2ocls FP32 | 3 | −2.56 / −1.44 | −0.030 / −0.032 | 8.3% / 7.4% | 0.19 → 0.17 [−0.08, +0.02] | `_122013` / `_131337` |

Reading:
- **Replicates on s.** Plain Entropy leaks NMS-free duplicates on both s models; keeping the one-to-one class branch in
  FP32 removes the leak and the runner-up's score stops rising (YOLOv10s Δ top-2 +0.092 → −0.003; YOLO26s +0.062 → −0.010).
  With the fix the NMS-free head loses less AP than the NMS head on YOLOv10s (−1.4 vs −2.6) and about as much on YOLO26s.
- **YOLO26s is the worst case for Entropy overall:** both heads lose 14–16% of objects even with the fix. That part is
  Entropy clipping in shared layers, as on nano, but stronger.
- Open: YOLO26s plain Entropy seeds 1–2 (needs a guardrail override); full val.

### 2026-12-04 · TensorRT on the s models · YOLOv10s keeps its small penalty; on YOLO26s TensorRT damages the NMS head and the gap closes
Why: "TensorRT checked on nano only" was a stated limit, and TensorRT is the path practitioners deploy. Setting (ii) of the
2026-12-01 entry (TensorRT's own MinMax calibration, INT8 + FP16 flags, 512 images, 3 seeds, 500-image subset), three variants per
model: no head rule, Ultralytics' head rule (12 head output convs FP16), and the input fix (those convs and their inputs FP16).
Script `scripts/run_trt_s.sh`; tracked background run 12:22–16:26. The first run took 2 h (engine builds), the others ~15 min.

| (500 imgs, 3 seeds) NMS / NMS-free | ΔAP | ΔF1 @ FP32 thr. | objects lost [95% CI] | Δ gap (top − runner-up) | Δ runner-up | runs (phase2 / phase3) |
|---|---|---|---|---|---|---|
| YOLO26s ORT MinMax emu (ref.) | −2.93 / −3.01 | | 2.9% / 6.5% | +0.010 / −0.052 | −0.002 / −0.004 | 2026-11-29 `_005113` |
| YOLO26s TRT cal | −2.04 / −1.72 | −0.021 / −0.021 | 7.2% [5.9, 8.7] / 7.0% [5.8, 8.2] | +0.007 / −0.051 | **−0.091** / −0.010 | `_122236` / `_141855` |
| YOLO26s + UL head rule | −2.38 / −1.79 | −0.019 / −0.021 | 4.9% [3.9, 6.0] / 5.2% [4.2, 6.3] | +0.006 / −0.017 | −0.039 / −0.002 | `_142058` / `_143601` |
| YOLO26s + input fix | −1.59 / −1.52 | −0.015 / −0.020 | 4.1% [3.2, 5.1] / 4.5% [3.7, 5.5] | +0.006 / −0.010 | −0.032 / +0.001 | `_143804` / `_145325` |
| YOLOv10s ORT MinMax emu (ref.) | −1.31 / −0.52 | | 2.3% / 3.2% | +0.003 / −0.020 | | 2026-11-29 `_003359` |
| YOLOv10s TRT cal | −1.91 / −1.27 | −0.002 / −0.007 | 2.4% [1.8, 3.1] / 3.6% [3.0, 4.3] | +0.005 / −0.027 | −0.009 / −0.004 | `_145536` / `_155120` |
| YOLOv10s + UL head rule | −1.85 / −1.25 | −0.004 / −0.005 | 2.4% [1.8, 3.2] / 3.1% [2.5, 3.7] | +0.004 / −0.016 | −0.006 / −0.002 | `_155318` / `_160817` |
| YOLOv10s + input fix | −1.82 / −1.28 | −0.002 / −0.005 | 2.1% [1.6, 2.8] / 2.9% [2.3, 3.5] | +0.004 / −0.014 | −0.005 / −0.001 | `_161015` / `_162500` |

Reading:
- **YOLOv10s:** the small penalty of the other toolchains holds on TensorRT (+1.2 pp; ORT subset +0.9, full val +1.1). Both head
  rules shave it a little (+0.7 / +0.8 pp).
- **YOLO26s: the heads tie (7.2% / 7.0%), a negative result for "the penalty survives TensorRT" at this size.** The NMS-free head
  is not spared: its loss (7.0% vs 6.5%) and its confidence drop (Δ gap −0.051 vs −0.052) match ORT. The NMS head is what
  changes: 7.2% lost instead of 2.9%, with its candidates' runner-up scores falling (−0.091). TensorRT's calibration damages the
  one-to-many head's class scores on this model; the paired control gets worse and hides the NMS-free penalty. Same pattern as
  OpenVINO's runtime on YOLO26n (box branch there), milder. On nano, TensorRT also raised the NMS head's loss (5.0% vs 2.9%) but
  not enough to close the gap.
- Both head rules mostly repair the NMS head here (7.2% → 4.9% → 4.1%) and move the NMS-free head less (7.0% → 5.2% → 4.5%).
- Not traced: which one-to-many layers TensorRT's calibration damages on YOLO26s. Not run: (i) QDQ-on-TensorRT for s.

### 2026-12-04 · Submission pass on the paper: reframed abstract, number audit, related-work re-check
- Abstract rewritten around the paired control, the AP-hidden loss, the located cause and the fix; Entropy and TensorRT
  results as conditions. §1 gains a contributions list. Header: author placeholder, v1.0-rc.
- Number audit of the whole draft against run dirs (~350 numbers, 338 matched). Fixed: "about 80%" → three quarters (75% for
  the 3 convs, 79% for all 12; the 80% came from rounding 8.1 → 4.2 against 2.9); box IoU range 0.93–0.97 over four models;
  symmetric activations cost 1.2–2.7 AP (not 1–2); TensorRT FP32 = ORT FP32 to 4 decimals (not 5); U8S8 is not ORT's default
  (S8 is) and its overflow is −4.6 AP; RF-DETR comparison range −0.06 to −0.28; rounding (2.33, +2.8 pp, −0.13); dumps 59 GB.
  The YOLOv10n input-fix TensorRT run (`2026-12-01_..._201228`, 3.2% / 5.0%) was missing from the §3.5 table; added.
- Related work (re-check 2026-12-04): Ultralytics 8.4.217 switched TensorRT 11 INT8 to ModelOpt entropy calibration
  (PR #27340), the calibrator family under which we see duplicates leak; ModelOpt itself untested. Added Ultralytics' Hailo
  guide (scores shift ~0.05), end-to-end guide (fallback to the one-to-many head), PR #27520 (different duplicate mechanism),
  four confirmed venues, Park et al.'s current title, and a disclosure that ultralytics#27450 is by the paper's author.

### 2026-12-10 · YOLO26s TensorRT trace · symmetric ranges damage the one-to-many class branch; Conv+SiLU fusion spares the one-to-one head
Why: the 2026-12-04 entry left "which one-to-many layers TensorRT's calibration damages on YOLO26s" untraced. On TensorRT
calibration the NMS head lost 7.2% of objects (ORT MinMax: 2.9%) with its runner-up scores falling ~0.09, and the heads tied.

**Machine change.** Work moved to Linux (Ubuntu, Python 3.12.3) with an RTX 3050 6 GB Laptop GPU (Ampere). Same pinned stack:
torch 2.14.1+cu126, TensorRT 10.15.1.29, ORT 1.32.0, Ultralytics 8.4.220. Checks:
- Phase 0 YOLO26s (`2026-12-05_phase0-sanity_154252`): same accepted ONNX-parity exception as 2026-11-29 (max |Δ| 3.3e-3 vs
  3.2e-3); FP32 subset AP equal to the old machine to 6 decimals (0.489240 / 0.476520).
- **TF32.** TensorRT FP32 vs ORT FP32 first differed in the 4th decimal (−0.03 / −0.014 AP; `trtcheck-yolo26s_154346`). On
  Ampere TensorRT runs "FP32" layers in TF32 by default; the GTX 1650 Ti (Turing) has none. `src/trt.py` now clears the TF32
  flag (recipe field `tf32: false`); after that TensorRT = ORT to 7 decimals (`_154630`). `_154346` is the only TF32 engine.
- `src/trt.py` also saves, per calibrated engine, TensorRT's calibration cache (`.calib`, per-tensor scales) and the engine
  inspector's layer report (`.layers.json`, DETAILED profiling: per-layer precision and fusion).

**Reproduction on the RTX 3050** (TensorRT MinMax calibration, INT8 + FP16, 512 calib imgs, 3 seeds, 500 imgs;
phase2 `2026-12-05_..._154825`, phase3 `2026-12-10_..._115819`): objects lost 7.2% [5.8, 8.6] / 6.6% [5.4, 7.9] (old GPU
7.2 / 7.0), runner-up −0.090 / −0.009 (old −0.091 / −0.010), Δgap +0.007 / −0.051 (same). Reproduces. One difference: ΔAP is
~1 point larger on both heads (−2.99 / −2.50 vs −2.04 / −1.72) while objects lost and score shifts are unchanged; not chased
(probably kernel / tactic choice).
- Process: the first resume of this run lost its log when the scratchpad was cleared (session restart); seed 2 was resumed
  with `--resume` (finished steps skipped). `2026-12-10_phase3-..._115752` is an aborted Phase 3 (TIDE bug below).
- **TIDE bug (fresh machines only).** `subset_gt()` built the subset GT from the box-only annotation copy; tidecv's COCO
  loader needs `segmentation` on every annotation (KeyError). Windows never hit it: its subset file predated the box-only copy.
  Fix: build from the full annotations; the cache name gained `_seg` so stale box-only subsets are never reused.

**Static evidence (no GPU).** Layer report: every conv of both heads (box and class, 3 scales) runs INT8-in / INT8-weights;
only each branch's last conv outputs float, and each Conv is fused with its SiLU (`Conv + PWN(Sigmoid, Mul)`), so the
pre-activation tensor is never quantized. Calibration ranges: TensorRT's amax equals ORT's symmetric MinMax amax on every head
tensor (ratio 0.99608 = 127/127.5, the scale convention). So neither layer placement nor ranges single out the NMS head.

**Symmetric vs asymmetric.** TensorRT calibration is symmetric (zero point 0); the paper's ORT recipe is asymmetric. ORT
QDQ with symmetric activations (`--act s8sym`; phase2 `_123439`, phase3 `_124537`):

| YOLO26s, 3 seeds, 500 imgs (NMS / NMS-free) | objects lost | Δ runner-up (o2m) | Δgap (o2o) | ΔAP |
|---|---|---|---|---|
| ORT asym MinMax emu (paper ref., 2026-11-29 `_005113`) | 2.9% / 6.5% | −0.002 | −0.052 | −2.93 / −3.01 |
| ORT s8sym emu | 9.3% / 13.6% | −0.094 | −0.125 | −6.83 / −6.57 |
| ORT s8sym, same QDQ model on TensorRT | 7.5% / 11.6% | −0.078 | −0.108 | −4.78 / −4.59 |
| TensorRT calibration (RTX 3050) | 7.2% / 6.6% | −0.090 | −0.051 | −2.99 / −2.50 |

The NMS-head signature appears in CPU emulation, without TensorRT: it comes from the symmetric range.

**Bisection** (`scripts/run_sym_bisect.sh`, new `--sym-tensors REGEX --sym-tag T`: asymmetric recipe, symmetric only on the
activation tensors matching REGEX, via ORT TensorQuantOverrides; CPU emu, 3 seeds, 500 imgs):

| symmetric only on | objects lost | Δ runner-up (o2m) | Δgap (o2o) | phase2 / phase3 |
|---|---|---|---|---|
| all | 9.3% / 13.8% | −0.095 | −0.126 | `_124815` / `_125538` |
| trunk (backbone + neck) | 5.3% / 9.0% | −0.025 | −0.075 | `_125621` / `_130400` |
| o2m head (hidden + outputs) | 6.7% / 6.1% | −0.071 | −0.051 | `_130451` / `_131221` |
| o2o head (hidden + outputs) | 2.9% / 10.8% | −0.002 | −0.106 | `_131307` / `_132036` |
| o2m outputs | 3.7% / 6.1% | −0.003 | −0.051 | `_132149` / `_132918` |
| o2m hidden box (`cv2`) | 3.0% / 6.1% | −0.002 | −0.051 | `_133006` / `_133740` |
| o2m hidden class (`cv3`) | 5.3% / 6.1% | −0.071 | −0.051 | `_133829` / `_134603` |
| o2o outputs | 2.9% / 6.1% | −0.002 | −0.052 | `_134652` / `_135422` |
| o2m class, post-SiLU (`Mul`) | 6.6% / 6.1% | **−0.096** | −0.051 | `_135545` / `_140251` |
| o2m class, pre-activation (`Conv`) | 3.3% / 6.1% | −0.017 | −0.051 | `_140340` / `_141111` |
| o2o, post-SiLU | 2.9% / 8.9% | −0.002 | −0.082 | `_141200` / `_141927` |
| o2o, pre-activation | 2.9% / 5.7% | −0.002 | −0.033 | `_142015` / `_142741` |

Reading:
- **The NMS-head damage is the 12 post-SiLU activations of the one-to-many class branch, quantized symmetrically.** Alone
  they reproduce TensorRT's runner-up drop (−0.096 vs −0.090) and most of its loss (6.6% vs 7.2%); the rest of the o2m head
  and its box branch add nothing. Those are exactly the tensors TensorRT quantizes there.
- The one-to-one head is hurt by symmetric post-SiLU activations in ORT (8.9%), yet not under TensorRT. Ranges are identical,
  so the difference is which tensors are quantized: ORT's QDQ recipe also quantizes every Conv's pre-activation output; TensorRT's
  fused Conv+SiLU never does.

**Fusion test.** New `--no-conv-out` (ORT `OpTypesToExcludeOutputQuantization=['Conv']`: Conv outputs float, Conv inputs
quantized, head outputs float, as in TensorRT's fused kernels). phase2 `_142930` / phase3 `_143818`, and control `_143947` /
`_144645`:

| (NMS / NMS-free) | objects lost | Δ runner-up (o2m) | Δgap (o2o) | ΔAP |
|---|---|---|---|---|
| s8sym + no conv-out quant, emu | 7.0% / 6.5% | −0.085 | −0.044 | −3.13 / −2.65 |
| same QDQ model on TensorRT | 7.1% / 7.4% | −0.084 | −0.044 | −3.29 / −2.63 |
| TensorRT calibration | 7.2% / 6.6% | −0.090 | −0.051 | −2.99 / −2.50 |
| control: s8 (asym) + no conv-out quant, emu | 1.9% / 3.8% | −0.006 | −0.031 | −1.47 / −1.27 |

- **Trace closed.** Symmetric ranges + no quantization of Conv outputs reproduces TensorRT's calibration on both heads, in CPU
  emulation. On YOLO26s, TensorRT's symmetric calibration damages the one-to-many class branch's post-SiLU activations, and
  its Conv+SiLU fusion spares the one-to-one head the damage that quantized pre-activation outputs would add. Together they
  tie the heads and hide the NMS-free penalty.
- **Side finding (lead, not a result).** The control keeps the paper's asymmetric recipe but leaves Conv outputs float:
  objects lost 1.9% / 3.8% (paper recipe 2.9% / 6.5%), ΔAP about half. The NMS-free penalty persists (+1.9 pp vs +3.6 pp).
  Emulation only: ORT's real INT8 kernels fuse QDQ chains differently, and latency is unmeasured. Worth a check before any claim.
- **Confirmed on TensorRT.** TensorRT calibration with the one-to-many class branch constrained to FP16 (`--keep-float
  '^/cv3[.]' --kf-tag o2mcls`, 39 layers; phase2 `_145252` / phase3 `_145919`): objects lost 3.7% [2.9, 4.7] / 6.6% [5.4, 7.9],
  runner-up −0.018 (was −0.090), Δgap o2o −0.051 (unchanged), ΔAP −2.72 / −2.50. The NMS head recovers to about ORT's level
  and the NMS-free penalty reappears on TensorRT at this size: +2.9 pp (YOLO26n TensorRT: +4.2 pp). The 2026-12-04 tie was
  the NMS control being damaged, not the NMS-free head being spared. The whole class branch was pinned (not only its SiLU
  outputs) because a float output alone can be re-quantized at the next conv's input (2026-12-01 head-rule lesson).

Code review (2026-12-10): an external agent (`agy`) reviewed the branch diff read-only; findings checked by hand. Fixed: the
TIDE cache name (above); `--sym-tensors` / `--no-conv-out` are refused unless `--quantizer ort` (they were silently ignored
for trt/nncf while still naming the run `_sym…`); initializers can never get a symmetric override; the recipe field
`n_tensors_symmetric` is now `n_tensors_sym_matched` (it counts regex matches; ORT quantizes a subset; runs before the rename
carry the old name); the bisection script takes several arguments and judges Phase 3 by exit code. Not a bug: TF32 off is
intended. Wrong claim rejected: `hash()` of a tuple of ints is not salted by PYTHONHASHSEED (tested).
Second review round (`agy`, the `--no-conv-out` code and the fixes): one real bug, introduced by my own fix: a new comment
swallowed the recipe field `conv_outputs_quantized` on the same line (fixed; the two `--no-conv-out` runs predate the edit and
record `"conv_outputs_quantized": false`). Also fixed: `--sym-tensors` with `--act` other than s8 and `--no-conv-out` with
`--out-float` are refused up front; with `--no-conv-out`, Conv outputs no longer count as symmetric-override matches; the
script's exit status reflects failed arms. `agy` also checked all 17 groups of numbers above against the run dirs and the
run configs against their labels: all match. It confirmed in ORT 1.32's source that `OpTypesToExcludeOutputQuantization=['Conv']`
keeps Conv inputs (79 post-SiLU tensors) quantized and the 12 head outputs float.

Docs check (`agy` web search, 2026-12-10; spot-checked where marked):
- TensorRT implicit INT8 is symmetric (zero point 0, amax/127) for both MinMax and Entropy calibrators (NVIDIA docs, "Working
  with Quantized Types"); matches our cache (amax = scale x 127).
- TensorRT pointwise fusion merges Sigmoid + Mul into the conv (`Conv + PWN(PWN(Sigmoid), Mul)`); fused intermediates get no
  INT8 scale. Seen directly in our layer reports. Caveat from the search (unverified): some builds fall back unfused.
- ORT `quantize_static` QDQ quantizes Conv outputs by default; `OpTypesToExcludeOutputQuantization` turns that off.
- Ultralytics 8.4.220 ONNX INT8 (`utils/export/onnx.py`, read locally): `quantize_static(..., nodes_to_exclude, per_channel)`,
  i.e. ORT defaults: S8 activations, Conv outputs quantized, as in our paper recipe. (The search claimed QUInt8: wrong for
  this version.) So the side finding above would bear on Ultralytics' ORT path, if it holds on real kernels.
- Prior work: Q-YOLO (arXiv 2307.04816) on SiLU's asymmetric range wasting symmetric INT8 codes (general, not head-specific).
  No source found isolating symmetric post-SiLU activations in the one-to-many class branch, or quantized pre-activation
  outputs, as the cause of a head-specific loss. Unverified leads from the search, to read before citing: arXiv 2606.03748
  (YOLO26 INT8 numbers), YOLOv10 issues on one-to-one head PTQ sensitivity.
Process: pytest on this machine needs `env -u PYTHONPATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` (a ROS plugin under /opt/ros
crashes collection); 73 tests pass. Log of all runs: `trace_26s.log` (not committed).

## 2026-12-11 · Side finding on ORT "real" kernels: not testable on ORT's CPU runtime

Question (from 2026-12-10): does the paper recipe with Conv outputs left in float (`--no-conv-out`) still halve the loss when
ORT runs real INT8 kernels instead of emulation? YOLO26s, 500 images, 3 seeds, `--exec real`:

| (NMS / NMS-free) | objects lost | Δgap (o2o) | ΔAP |
|---|---|---|---|
| paper recipe (s8), emu (paper §3.5 table) | 2.9% / 6.5% | −0.052 | — |
| paper recipe (s8), real: phase2 `_130635` / phase3 `_131348` | 2.9% / 5.7% | −0.050 | −2.64 / −2.56 |
| s8 + no conv-out quant, emu (2026-12-10 `_144645`) | 1.9% / 3.8% | −0.031 | −1.47 / −1.27 |
| s8 + no conv-out quant, real: phase2 `_131436` / phase3 `_132107` | 1.9% / 3.8% | −0.032 | −1.49 / −1.15 |

- **The "real" run is not a real INT8 test, so this does not confirm the lead.** ORT's optimized graph (session with
  `optimized_model_filepath`, seed 0) shows why. Paper recipe: 18 `QLinearConv` and 108 float `Conv` fed by
  DequantizeLinear. With `--no-conv-out`: 0 integer convs, 120 `Conv` + 6 `FusedConv`, all float. ORT's CPU runtime only
  fuses a Conv into an integer kernel when the Conv's output is quantized (QLinearConv needs an output scale), so leaving
  Conv outputs float turns every conv back into float arithmetic on dequantized inputs, which is emulation. That is why
  real matches emu to the reported precision.
- **Where the lead could be tested.** The combination is asymmetric activations with Conv+SiLU fused and no pre-activation
  quantization. TensorRT fuses but is symmetric-only (that run is the 2026-12-10 trace: 7.1% / 7.4%). ORT CPU is asymmetric
  but does not fuse SiLU into an INT8 conv. A runtime that does both (an NPU toolchain, or OpenVINO, which already
  mis-handled the box branch here) would be needed. Until then it stays a lead, and the paper does not mention it.
- **Side note on the paper recipe.** ORT "real" runs only 18 of 126 convs as integer kernels on this CPU. The paper's
  "simulated on CPU" wording is right; "real" ORT is not a stronger test for these models.
- The `Mean of empty slice` warning in phase3 also appeared in the 2026-12-10 runs (3 times in `trace_26s.log`); harmless.

## 2026-12-11 · TensorRT latency of the fixes · INT8 is 1.4–1.8× faster than FP16; the head fixes cost 4–9% of that

Why: the only latency numbers (2026-12-01) came from a CPU without VNNI, where INT8 is slower than FP32, so "the fix costs
little" partly reflected INT8 buying nothing there. The RTX 3050 has INT8 tensor cores, and FP16 is the realistic alternative.

`src/latency_trt.py`, run `runs/2026-12-11_latency-trt_161151`: TensorRT 10.15, RTX 3050 Laptop, batch 1, 640×640, engine
time with GPU-resident input/outputs (CUDA events per run), 9 interleaved rounds × 200 runs; headline is the per-round ratio to
all-INT8 (paired, as on CPU). All engines built in this run from the same ONNX, seed-0 calibration (512 images), TF32 off.

| ms (vs all-INT8) | FP32 | FP16 | all-INT8 | + 12 head convs FP16 (Ultralytics rule) | + their inputs FP16 * | + 12 convs FP32 |
|---|---|---|---|---|---|---|
| YOLO26n | 5.11 | 2.18 (1.37) | 1.59 | 1.66 (1.04) | 1.69 (1.06) | 1.76 (1.11) |
| YOLO26s | 12.25 | 4.21 (1.78) | 2.36 | 2.50 (1.06) | 2.57 (1.09) | 2.68 (1.13) |

- **INT8 pays off here.** All-INT8 is 1.37× (n) / 1.78× (s) faster than FP16. Every fix keeps INT8 well ahead of FP16: the
  fix that removes most of the penalty on TensorRT (\*) still runs 1.29× / 1.64× faster than FP16.
- **The fixes cost 4–13%, more than their arithmetic.** The 12 convs are ≤4.1% (n) / ≤1.7% (s) of a one-to-one model's conv
  MACs (2026-12-01 `macs.json`), but each float island adds INT8↔FP16 conversions: reformatting layers in the engine go from
  23 → 51 (n) and 5 → 29 (s) with the Ultralytics rule (`*.engine.layers.json`). On a GPU the boundary, not the float math,
  is the cost. FP32 constraints cost about twice the FP16 ones.
- **\* Caveat: the "inputs FP16" engine is not exactly the accuracy-tested one.** TensorRT 10.15 on the RTX 3050 has no
  kernel for a fused Conv+SiLU with INT8 input and forced FP16 output (YOLO26n `/cv3.2/cv3.2.1/cv3.2.1.1`, YOLO26s
  `/cv2.2/cv2.2.1`; a larger workspace did not help). The GTX 1650 Ti (§3.5) built it. New `keep_input="compute"` in
  `src/trt.py` also runs those producing convs in FP16, which keeps more in float than the §3.5 engine, so its cost is an
  upper bound; its accuracy is not measured (expected no worse, since only more stays float).
- Clock drift: the first round ran FP32/FP16 at a higher boost clock (n FP32 3.9 vs 5.1 ms later), which the per-round
  ratios absorb (their min); INT8 engines were stable to ±1% across rounds. `gpu_start`'s power reading (749 W) is an
  nvidia-smi glitch at startup.
- Aborted run `runs/2026-12-11_latency-trt_155757`: stopped at the YOLO26n "inputs FP16" build failure that led to the fallback.
  No timings.
- YOLO26n weights were downloaded and exported on this machine for this run (Ultralytics' current release asset); only the
  architecture matters for latency.
- Caveat as on CPU: the raw-heads export keeps both heads, so absolute ms are a little above a deployed model's.

## 2026-12-11 · Accuracy of the RTX 3050 "inputs FP16" engine · at least as good as §3.5's, so the GPU latency is a measured trade-off

Why: the latency entry above timed `keep_input="compute"` engines (the producing Conv+SiLU also FP16), because the §3.5
engine cannot be built on this GPU. Their accuracy was unmeasured. `scripts/run_trt_keepinc.sh` (new `phase2
--trt-keep-input compute`), 500 images, 3 seeds, TensorRT calibration (setting ii):

| objects lost, NMS / NMS-free (penalty) | ΔAP NMS / NMS-free | YOLO26n | YOLO26s |
|---|---|---|---|
| all-INT8, RTX 3050 | n −2.30 / −4.00; s −2.99 / −2.50 | 4.7% [3.8, 5.7] / 8.9% [7.9, 10.0] (+4.2 pp) | 7.2% / 6.6% (−0.6 pp) |
| 12 head convs + their producers FP16, RTX 3050 | n −2.24 / −3.02; s −1.88 / −1.62 | 2.5% [1.9, 3.2] / 4.6% [3.8, 5.5] (+2.1 pp) | 3.7% [3.0, 4.8] / 4.2% [3.3, 5.1] (+0.5 pp) |
| §3.5 engine (convs + inputs FP16), GTX 1650 Ti | | 2.7% / 5.0% (+2.3 pp) | 4.1% / 4.5% |

Runs: n all-INT8 phase2 `_164016` / phase3 `_164437`; n fallback `_164525` / `_164935`; s fallback `_165024` / `_165645`;
s all-INT8 from 2026-12-10 (`_154825` / `_115819`).
- **The fallback engine is at least as accurate as the §3.5 one** on both models (n +2.1 vs +2.3 pp; s 3.7/4.2% vs
  4.1/4.5%), as expected from keeping more in float. So the latency entry's * column (n 1.06×, s 1.09× all-INT8; 1.29× /
  1.64× faster than FP16) is a measured cost/accuracy pair, not only an upper bound.
- **YOLO26n's all-INT8 baseline reproduces across GPUs**: +4.2 pp on the RTX 3050 as on the GTX 1650 Ti (5.0% / 9.2%).
- **On YOLO26s it also repairs the NMS head** (7.2% → 3.7%, runner-up −0.090 → −0.029): the producers of the six
  one-to-many class output convs are the post-SiLU class-branch activations that symmetric calibration damages (2026-12-10
  trace), so running them in FP16 does what pinning the whole class branch did (3.7%, `_145919`).
- YOLO26n weights re-downloaded on this machine are the paper's: FP32 AP identical (NMS 0.41816 to all digits; NMS-free
  0.40350 vs 0.40349).

## 2026-12-14 · Submission prep: leads checked, BibTeX for the LaTeX version

Why: the two "unverified leads" from 2026-12-10 had to be read before citing, and the LaTeX version had a hand-typed
reference list that a venue template cannot use.

- **arXiv 2606.03748 is the official YOLO26 paper** (Jocher et al., "Ultralytics YOLO26: Unified Real-Time End-to-End
  Vision Models"). It has **no INT8 results** (T4 TensorRT **FP16** latency only), so the search's "YOLO26 INT8 numbers" claim
  was wrong. It is now the primary YOLO26 citation in §6 (was "Ultralytics 2025"). Useful context it gives: it reports both heads
  and has the one-to-one head 0.6–0.8 AP behind the NMS head across scales (our FP32 full val: 0.6 on YOLO26n), and it presents
  the NMS-free path as the default deployment.
- **YOLOv10 issues: no source on one-to-one head PTQ sensitivity.** THU-MIG/yolov10 issues on INT8/quantization are how-to
  questions (#131, #176, #374), apart from #403: a pure-INT8 TensorRT 8.6 engine detects nothing, while FP16+INT8 works
  (same report as NVIDIA/TensorRT#4074; the only reply suggests QAT, with no diagnosis). Anecdotal and undiagnosed, so not cited.
- **All 23 arXiv IDs in the references resolve** with matching titles (arXiv API, 2026-12-14). Non-arXiv entries checked
  against the publisher: Reg-PTQ (CVF, pp. 16174–16184), AQ-DETR (AAAI 38, pp. 15598–15606), Gu et al. (PMLR v306,
  pp. 37158–37194), Bouguerra et al. (NeurIPS 2026 poster page, 4 authors).
- `paper/latex/refs.bib` (30 entries; author lists from the arXiv API, not typed by hand) + `md2tex.py` CITES map: bracket
  citations become `\citep`/`\citet` (natbib, plainnat). The converter fails if a mapped citation is missing from the
  draft or a bracket citation is unmapped, so the two cannot drift. The HTML build keeps the hand-written list.


## 2026-12-14 · TensorRT on full val2017 (YOLO26n/s, RTX 3050) · the subset results hold to within 0.5 pp

Why: every GPU number in §3.5 and §4 used the 500-image subset; the CPU headline is on full val. `scripts/run_trt_fullval.sh`:
phase2 `--split full --no-fp16 --exec trt --quantizer trt`, 3 seeds, then `src.phase3_stream`. Four arms per the §4 fix row.

| full val, objects lost NMS / NMS-free [95% CI] (penalty) | ΔAP NMS / NMS-free | YOLO26n | YOLO26s |
|---|---|---|---|
| (ii) TensorRT calibration | n −2.06 / −3.49; s −2.65 / −3.25 | 4.9% [4.6, 5.2] / 8.6% [8.2, 9.0] (+3.7 pp) | 6.8% [6.5, 7.2] / 7.1% [6.8, 7.5] (+0.3 pp) |
| + 12 head convs and their producers FP16 (`--trt-keep-input compute`) | n −1.81 / −2.76; s −1.54 / −2.27 | 2.7% [2.5, 2.9] / 4.6% [4.3, 4.9] (+1.9 pp) | 3.6% [3.4, 3.9] / 4.4% [4.1, 4.6] (+0.8 pp) |
| subset, same GPU (2026-12-11), for comparison | | 4.7 / 8.9 (+4.2); fix 2.5 / 4.6 (+2.1) | 7.2 / 6.6 (−0.6); fix 3.7 / 4.2 (+0.5) |

Runs: n `runs/2026-12-14_phase2-yolo26n-full_144721` / `phase3s-…_151103`; n fix `_151416` / `_152720`;
s `phase2-yolo26s-full_153038` / `_154759`; s fix `_155112` / `_160841`.
- FP32 references reproduce the paper's full-val AP (n 0.4090 / 0.4027; s 0.4849 / 0.4772).
- **YOLO26n**: +3.7 pp under TensorRT's own calibration (CPU-simulated ORT MinMax: +4.9 pp). The fix halves both heads' losses.
- **YOLO26s**: the tie is real on full val (intervals overlap); the NMS head is damaged as traced on 2026-12-10 (runner-up
  Δtop-2 −0.088, as on the subset). With the fix a small penalty remains, now with non-overlapping intervals (+0.8 pp).
- Paper §3.5 gets a full-val table; §4's cost/accuracy sentence now cites full val; §5 limitation updated. Draft v1.0-rc4.

**Incident (no results affected).** While disk space was being freed (17 GB → 108 GB free), the project `.venv` and `~/.cache` were
removed mid-run. The n all-INT8 seed-2 step died on `import torchvision`; its half-written dump was moved to
`<run>/dumps_partial/` (not deleted, §6) and the run resumed with `RESUME_n_int8=...` (new in the script; phase2 `--resume`
kept fp32/s0/s1). The other three arms failed at start (no interpreter) and were rerun from scratch. `.venv` was rebuilt with
uv from `requirements.lock` + `tensorrt-cu12{,-libs,-bindings}==10.15.1.29 --no-deps`: same versions (torch 2.14.1+cu126, ORT
1.32.0, Ultralytics 8.4.220, numpy 2.4.6); 73 tests pass. The resumed seed-2 ΔAP (−2.07 / −3.44) is in line with seeds 0–1.
Log of the first attempt: `trt_fullval_1.log` (not committed).

## 2026-12-14 · Ultralytics' current TensorRT INT8 recipe (ModelOpt Entropy) · far fewer objects lost, but duplicates double on the NMS-free head; the class-branch fix stops it

Why: since 8.4.217 Ultralytics' TensorRT 11 INT8 export quantizes the ONNX with NVIDIA ModelOpt (paper §3.6 called it
untested). Read from the installed 8.4.220 (`utils/export/engine.py::modelopt_quantize_onnx`): ModelOpt defaults, i.e.
**Entropy** calibration and FP16 for every unquantized node, calibration on CPU over ~500 images, and
`nodes_to_exclude` = the head's bare output convs (+ DFL, absent in YOLO26). On our raw-heads graph that exclusion is exactly
the 12 HEADOUT convs (both heads), i.e. **Ultralytics already ships our §4 fix in this path**. New `src/quantize_modelopt.py`
reproduces the call on our graph (in `.venv-modelopt`: nvidia-modelopt 0.49.0, same torch; ModelOpt pins its own onnx and
onnxruntime-gpu, so it stays out of `.venv`). Engines are built **strongly typed** on TensorRT 10.15 (new `src/trt.py`
mode 'strong'), which is how TensorRT 11 builds them. `scripts/run_modelopt.sh`, 500 images, 3 seeds, RTX 3050.

| | objects lost NMS / NMS-free [95% CI] | dupes/img NMS-free, FP32 → INT8 | ΔAP NMS / NMS-free |
|---|---|---|---|
| YOLO26n, shipped recipe (12 head convs FP16) | 2.4% / 3.3% [2.6, 4.0] | 0.30 → 0.62 (+0.32 [+0.24, +0.40]) | −1.97 / −2.17 |
| YOLO26n, no exclusion | 2.5% / 4.4% | 0.30 → 0.58 (+0.28) | −2.08 / −2.26 |
| YOLO26n, + one-to-one class branch FP16 (24 convs) | 2.3% / 2.7% [2.2, 3.4] | 0.30 → 0.34 (+0.04 [−0.02, +0.09]) | −2.01 / **−1.16** |
| YOLO26n, TensorRT's own MinMax calibration (2026-12-11) | 4.7% / 8.9% | — | −2.30 / −4.00 |
| YOLO26s, shipped recipe | 2.4% / 3.7% [2.9, 4.5] | 0.25 → 0.46 (+0.21 [+0.13, +0.29]) | −1.48 / −2.58 |
| YOLO26s, no exclusion | 3.5% / 4.3% | 0.25 → 0.40 (+0.15) | −1.90 / −3.03 |
| YOLO26s, + one-to-one class branch FP16 | 2.3% / 2.5% [1.9, 3.2] | 0.25 → 0.22 (−0.03 [−0.08, +0.03]) | −1.49 / **−1.00** |

Runs (phase2 / phase3): n shipped `2026-12-14_phase2-yolo26n-subset500_172911` / `phase3-…_174201`; n no-excl `_174252` /
`_175556`; n o2ocls `_184319` / `_185540`; s shipped `phase2-yolo26s-subset500_175647` / `_181904`; s no-excl `_181954` /
`_184145`; s o2ocls `_185630` / `_191710`.
- **ModelOpt Entropy loses far fewer objects** than TensorRT's own MinMax calibration (n NMS-free 3.3% vs 8.9%); the
  one-to-one confidence drop of the paper is mostly absent (Δgap −0.04 vs the paper's large drops).
- **But it fails the way §3.6 found Entropy fails in ORT: duplicates leak through the NMS-free head** (n +0.32/img,
  doubling; s +0.21), with the runner-up's score rising (Δtop-2 +0.02), while the NMS head is untouched (+0.02, NMS removes
  them). This is the recipe Ultralytics ships for end-to-end (NMS-free) TensorRT deployment, where nothing removes them.
- **The shipped 12-conv exclusion does not stop the leak** (+0.32 with vs +0.28 without); it lowers objects lost (s: NMS
  head 3.5% → 2.4%).
- **Also excluding the one-to-one class branch (15 convs) stops it on both models** (CIs include 0), as in ORT (§3.6),
  cuts objects lost further, and halves the NMS-free ΔAP (n −2.17 → −1.16, s −2.58 → −1.00).

**Latency** (`runs/2026-12-14_latency-trt_191856`, new `latency_trt --settings/--extra` times the phase2 seed-0 engines; TensorRT 10.15
strongly typed, RTX 3050, ms, ratio to TensorRT-calibrated all-INT8):

| | FP16 | all-INT8 (TRT cal) | ModelOpt shipped | ModelOpt no excl. | ModelOpt + o2o class branch |
|---|---|---|---|---|---|
| YOLO26n | 1.74 (1.30) | 1.34 | 1.75 (1.31) | 1.76 (1.32) | 1.83 (1.36) |
| YOLO26s | 4.13 (1.75) | 2.36 | 3.04 (1.29) | 2.89 (1.22) | 3.26 (1.38) |

- The class-branch fix costs +4% (n) / +7% (s) over the shipped recipe.
- **Caveat, bigger than the fix:** on TensorRT 10.15 the ModelOpt Q/DQ graphs run ~30% slower than TensorRT's implicit
  INT8, and YOLO26n is no faster than FP16. ModelOpt quantizes more op types (242 Q/DQ pairs, incl. Add/Concat/MatMul inputs)
  and inserts FP16 Casts, and TensorRT 10 fuses explicit graphs less well. TensorRT 11 (what Ultralytics targets) may differ;
  not measured here. So the absolute ModelOpt latencies are a TensorRT 10 measurement, not Ultralytics' shipped speed.
  (Absolute ms differ from 2026-12-11's run; clocks vary between sessions, the per-round ratios are the comparison.)
- TensorRT logs "Could not infer output types ... dequantize" and skips some tactics while building these graphs; the
  builds succeed and AP is sane (ΔAP −1 to −3).

Caveats: TensorRT 10.15 strongly typed, not 11; our raw-heads graph has both heads, whereas Ultralytics' end-to-end export
has only the one-to-one head (the exclusion regex matches the same convs); our calibration loader (same seeded 512 images,
letterbox) instead of Ultralytics' dataloader. Subset only. Next: full val for the shipped recipe and the class-branch fix,
and a report to Ultralytics with the proposed exclusion (`one2one_cv3` branch) for the end-to-end TensorRT path.

## 2026-12-15 · ModelOpt duplicate leak reported upstream (ultralytics#27751) · issue first, full val next
Why: PR #47 (merged today) showed Ultralytics' shipped TensorRT 11 INT8 recipe doubles duplicates on YOLO26's one-to-one
head in `nms=False` exports, and that keeping `one2one_cv3` in float stops it. Om: report as an issue first, PR only if
maintainers want one; full val on the 3050 machine only.
- The draft went through one independent review before posting. Fixes: the quick-check snippet originally exported with the
  default `nms=None`, which gives the one-to-many head + NMS and doesn't show the leak (the #27450 lesson again). It now uses
  `nms=False` and `quantize=8/16` (`half`/`int8` are deprecated). "Entropy clips the class-logit range" was softened to
  what we measured (the runner-up score rises, Δtop-2 +0.022). The scope is stated: end-to-end Detect only.
- Regex verified on the stock `YOLO("yolo26n.pt").export(format="onnx", nms=False)` graph (8.4.220, CPU): Ultralytics'
  head-output pattern matches 6 convs (one-to-one output convs); `.*/model\.23/one2one_cv3\.` matches 15 convs (39 nodes);
  union 18 = the set our o2ocls arm keeps float on the one-to-one head. A real end-to-end graph has no one-to-many head,
  so our "shipped recipe" arm (12 convs, both heads) only approximates it on the one-to-one side.
- Ultralytics main (8.4.239) still uses the same recipe for `nms=False` (ModelOpt defaults, FP16, `head_output_pattern()`);
  the posted proposal is written against it. No similar issue found (searched modelopt / one2one / int8 duplicate terms).
- Posted with the 500-image table; the full-val numbers will follow as a comment.
- Correction: the main machine is an RTX 3050 6GB Laptop GPU on Linux (from run metadata), not "3050 Ti on Windows".


## 2026-12-15 · ModelOpt on full val2017 · the duplicate leak holds (CIs ~4× tighter), the `one2one_cv3` fix removes it
Why: #47 / ultralytics#27751 rested on the 500-image subset; the maintainers' #27450 lesson is full val. `scripts/run_modelopt.sh`
gained `SPLIT=full` (phase2 `--split full` + `src.phase3_stream`); arms `n/s-mo-headout` (shipped recipe) and `n/s-mo-o2ocls`
(+ one-to-one class branch kept FP16), 3 seeds, RTX 3050, TensorRT 10.15 strongly typed. 12:27 → 14:31 (~30 min per arm;
most of it is ModelOpt's CPU calibration, as Ultralytics ships it: `calibration_eps=["cpu"]`, GPU idle meanwhile).

| full val | ΔAP NMS / NMS-free | objects lost NMS / NMS-free [CI] | Δdupes/img NMS-free [CI] (FP32 → INT8) | Δdupes NMS | Δtop-2 NMS-free |
|---|---|---|---|---|---|
| YOLO26n shipped | −0.96 / −2.21 | 2.4% / 2.9% [2.7, 3.1] | +0.290 [+0.265, +0.315] (0.32 → 0.61) | +0.030 | +0.023 |
| YOLO26n + o2o cls | −0.98 / −1.04 | 2.4% / 2.4% [2.2, 2.6] | −0.012 [−0.031, +0.005] | +0.027 | −0.000 |
| YOLO26s shipped | −0.92 / −3.12 | 2.1% / 3.4% [3.2, 3.7] | +0.246 [+0.221, +0.268] (0.24 → 0.49) | +0.013 | +0.022 |
| YOLO26s + o2o cls | −0.93 / −0.91 | 2.1% / 2.5% [2.3, 2.7] | +0.010 [−0.008, +0.027] | +0.011 | +0.001 |

Runs (phase2 / phase3s): n shipped `2026-12-15_phase2-yolo26n-full_122736` / `phase3s-…_124956`; n fix `_133019` / `_135142`;
s shipped `phase2-yolo26s-full_125325` / `_132648`; s fix `_135501` / `_142758`.
- Subset results replicate: n NMS-free ΔAP −2.21 (subset −2.17), dupes +0.29 (subset +0.32); s dupes +0.25 (subset +0.21).
- The NMS head's ΔAP is about half the subset's (−0.96 vs −1.97 on n): the 500 images were harder on it. So on full val the
  head gap is larger: shipped NMS-free loses 2.3× (n) / 3.4× (s) the NMS head's AP; with the fix the heads are level.
- The NMS head now shows a small, resolvable duplicate rise (+0.01 to +0.03) that NMS mostly absorbs; the fix does not touch it.
- Paper §3.6 table now full val (no-exclusion arm stays subset-only, cited in text). Next: TensorRT 11.5 check of Ultralytics'
  own export + val (`src/ul_shipped_check.py`, `.venv-trt11` with tensorrt-cu12 11.5.0.63, running), then the #27751 comment.
- Side setup: `.venv-trt11` (6.3 GB TensorRT libs; Om approved the download), `data/coco_yolo/` (YOLO-format val labels and
  calib/val yamls for Ultralytics' `val()`, gitignored).

## 2026-12-15 · Ultralytics' own TensorRT 11 export (real TensorRT 11.5) · YOLO26s −7.9 mAP with +1.8 dupes/img; fix → −1.2. YOLO26n loses objects instead
Why: the #27751 bot asked for TensorRT 11, and the #27450 lesson is to test the export as it ships. `.venv-trt11`
(tensorrt-cu12 11.5.0.63, ultralytics 8.4.220, modelopt 0.49.0; driver 590 / CUDA 13.1 runtime OK on the 3050). `src/ul_shipped_check.py`:
unpatched `YOLO(w).export(format="engine", quantize=16|8, nms=False, data=coco_calib.yaml)` → `YOLO(engine).val(save_json=True)`
on full val2017; the fix arm wraps `modelopt.onnx.quantization.quantize` to append `.*/one2one_cv3\.` to the exporter's own
`nodes_to_exclude`. `src/ul_shipped_oppoint.py`: duplicates / objects lost at the FP16 engine's F1-optimal conf (n 0.19, s 0.27).

| TensorRT 11.5, full val | val() mAP (Δ vs FP16) | dupes/img FP16 → INT8 (Δ [CI]) | objects lost vs FP16 | TIDE Dupe |
|---|---|---|---|---|
| YOLO26n FP16 | 40.26 | 0.32 | — | 1.34 |
| YOLO26n INT8 shipped | 38.55 (−1.71) | 0.24 (−0.08 [−0.10, −0.07]) | 7.1% | 0.77 |
| YOLO26n INT8 + o2o cls | 39.02 (−1.24) | 0.34 (+0.03 [+0.01, +0.04]) | 3.8% | 0.86 |
| YOLO26s FP16 | 47.71 | 0.19 | — | 1.20 |
| YOLO26s INT8 shipped | 39.79 (−7.92) | 1.96 (+1.77 [+1.72, +1.82]) | 6.7% | 6.66 |
| YOLO26s INT8 + o2o cls | 46.53 (−1.18) | 0.20 (+0.01 [+0.00, +0.03]) | 4.6% | 0.76 |

Runs: `runs/2026-12-15_ul-shipped-trt11-yolo26n_144754` (engines reused from `_143139`), `…-yolo26s_145133`.
- YOLO26s: the leak is ~7× worse than in our TensorRT 10.15 two-head reproduction (+0.25). The fix removes it.
- YOLO26n: no leak in the shipped export (contradicts the n claim in the first #27751 post; corrected in the follow-up).
  It fails as lost objects instead; the fix halves that. Not isolated: calibration loader vs one-head graph vs TensorRT 10/11.
- `val()` mAP equals pycocotools on predictions.json to 4 decimals; FP16 n 0.4026 = our FP32 one-to-one AP 0.4027.
- Mistake on the first pass (14:31): the val yaml pointed at a symlinked image *directory*, which Ultralytics resolves away
  from the labels (val() saw none, mAP 0), and without `val2017.txt` it's not treated as COCO (class ids 1–80, so pycocotools
  scored AP 0.064). Fixed by laying `data/coco_yolo/` out like Ultralytics' coco.yaml (per-file symlinks, `val2017.txt`,
  `annotations/`) plus an id remap backstop. Engines were fine and reused. Ultralytics auto-installed `faster-coco-eval`
  into `.venv-trt11` during val.
- Posted as the follow-up comment on #27751 (Om approved the draft): issuecomment-7730575449; text in
  `upstream/ultralytics-modelopt-o2o-duplicates/COMMENT_fullval_trt11.md`. Paper §3.6 gets the TensorRT 11 table.

## 2026-12-16 · Upstream PR for #27751 prepared (not opened) · waiting on the TensorRT 11.5 latency table
Why: pderrenger (Ultralytics) replied on #27751: open a PR, put the `one2one_cv3` exclusion next to the existing ModelOpt
`nodes_to_exclude` list (not in the shared `head_output_pattern()`, not gated on `nms`, which means embedded NMS), and
include end-to-end latency for the stock and modified INT8 engines on TensorRT 11.5.
- Fork branch `omrode1/ultralytics:modelopt-int8-one2one-cls-float`, commit 362a9d0 on ultralytics main 8.4.240: one line,
  `nodes_to_exclude=[head_output_pattern(graph).pattern, r".*/one2one_cv3\."]` plus a two-line comment. The pattern is
  the exact one `src/ul_shipped_check.py` injected for the TRT 11.5 numbers. Local clone: `D:\projects\ultralytics-fork` (Windows laptop).
- Scope check, stock 8.4.220 ONNX exports on CPU: YOLO26n `nms=False` matches 15 convs / 39 nodes (Conv, Sigmoid, Mul);
  `nms=None` and `nms=True` match nothing (fuse() drops one2one_*). It also matches end-to-end YOLOv10n and YOLO26n-seg
  (15 convs each): accuracy there not measured, stated in the PR.
- PR text: `upstream/ultralytics-modelopt-o2o-duplicates/PR.md` (accuracy table from NOTES 2026-12-15, latency TBD).
  Latency needs `.venv-trt11`, so it runs on the 3050 machine; spec in CLAUDE.md "Next".
- Slip: commit 73624ef's message says it updates CLAUDE.md and NOTES, but the script that edits them failed, so only PR.md
  went in; this follow-up commit adds them.
- Om approved; opened as a **draft** (ultralytics#27775) because the requested latency isn't measured yet. Branch rebased on
  ultralytics main first (head 4b26e33). Ready-for-review after the TRT 11.5 latency table goes in.

## 2026-12-17 · TensorRT 11.5 latency for ultralytics#27775 · the fix costs 5–7% end to end; INT8 stays faster than FP16
Why: pderrenger asked on #27751 for end-to-end latency of the stock vs modified INT8 engines on the same TensorRT 11.5 setup.
`src/latency_ul_trt11.py` (`.venv-trt11`) times the six engines the accuracy numbers came from
(`runs/2026-12-15_ul-shipped-trt11-yolo26{n_143139,s_145133}`), batch 1, 640, interleaved rounds, ratio to stock INT8:
(a) engine time (`src/latency_trt.Engine`, now takes the byte offset of Ultralytics' metadata header, read by Ultralytics'
own `BaseBackend.engine_header`, and non-float I/O dtypes); (b) `YOLO(engine).predict()` on the first 200 val2017 images,
Ultralytics' `speed` (pre + inference + post). Run: `runs/2026-12-17_latency-ul-trt11_104927`; SM clock 1905–1972 MHz.

| | engine ms (× stock INT8) | end-to-end ms (× stock INT8) |
|---|---|---|
| YOLO26n FP16 | 1.57 (1.11) | 2.03 (1.10) |
| YOLO26n INT8 stock | 1.41 | 1.85 |
| YOLO26n INT8 + one2one_cv3 | 1.50 (1.06) | 1.94 (1.05) |
| YOLO26s FP16 | 2.84 (1.47) | 3.29 (1.36) |
| YOLO26s INT8 stock | 1.94 | 2.43 |
| YOLO26s INT8 + one2one_cv3 | 2.11 (1.09) | 2.60 (1.07) |

- On TensorRT 11.5 ModelOpt's Q/DQ engines are faster than FP16 (n 1.11×, s 1.47× engine time); on TensorRT 10.15 the n one
  was not (NOTES 2026-12-14). So the paper's "TensorRT 10 is slow on these graphs" caveat is confirmed as a TensorRT 10 effect.
- Table edited into #27775's description (only the Latency section; bot summary kept) and the PR marked ready for review,
  Om approved.

## 2026-12-18 · ultralytics#27775 merged; Ultralytics' Blackwell reproduction added to paper §3.6
- glenn-jocher merged #27775 on 2026-12-17 (c1fa895, together with a benchmark table in docs/en/integrations/tensorrt.md,
  "YOLO26s INT8 accuracy on TensorRT 11.5"). His run: TensorRT 11.5.0.63, RTX PRO 6000 Blackwell, 512 calibration images,
  imgsz 640, batch 1, nms=False, val() on all 5000 images: YOLO26s INT8 mAP50-95 44.33 → 46.13, mAP50 59.60 → 62.51.
- So the fix helps there too, but less: +1.8 mAP vs +6.7 on our RTX 3050 (39.79 → 46.53); after the fix both ≈ 46.
  The stock regression depends on the GPU; cause not measured (per-GPU kernel choice is one candidate). Paper §3.6 states
  it that way, without comparing his INT8 to our FP16 (different GPUs); §4 fix 1 and the references cite #27775.
- arXiv endorsement: no reply from Glenn by 2026-12-18 (asked 2026-12-14); a follow-up email draft was given to Om.

## 2026-12-18 · Purged non-paper runs and all raw prediction dumps (disk space)
- Why: the root disk was 95% full (28 GB free) and `runs/` was 54 GB, almost all of it `dumps/*.npz` (uncompressed raw
  predictions; compression would only have saved ~16%). Om asked to keep only the runs the paper needs and purge the rest.
- Kept (59 dirs): every run cited in `paper/draft.md`, the runs those depend on (found by following run ids in their
  `config.json`/`*.md`/`*.txt`, e.g. the headline figure's phase3 sources), and `2026-12-17_latency-ul-trt11_104927`
  (the #27775 latency table). Their metrics, configs, figures, step logs, ONNX and engines stay; their `dumps/` are gone.
- Deleted: the other 220 run dirs (subset500 sweeps, superseded full-val attempts, failed runs) and `dumps/` everywhere.
  Git-tracked metadata of those runs (configs, metrics, small figures) was restored from git, so NOTES citations still resolve.
- Result: `runs/` 54 GB → 2.1 GB, disk 79 GB free (84%).
- Consequence: no raw predictions exist on this machine any more. A new metric on an old run means re-running that run's
  script (same config, same seed). START_HERE §6 and CLAUDE.md updated to say so.

## 2026-12-19 · Release writeup-v1.0-rc5 and Zenodo DOI
- Release `writeup-v1.0-rc5` (tag on a6c7356; assets draft.pdf, draft-latex.pdf) adds the §3.6 ModelOpt/TensorRT 11 results and
  Ultralytics' Blackwell reproduction.
- Om switched the repo on in Zenodo's GitHub integration; `.zenodo.json` (#54) sets the record's metadata. Zenodo archived the
  release: version DOI 10.5281/zenodo.25417093, concept DOI (all versions) 10.5281/zenodo.25417092,
  https://zenodo.org/records/25417093.
- README and CITATION.cff cite the concept DOI, so they stay valid when later releases add versions. Every published
  GitHub release from now on gets its own Zenodo version automatically; a draft release does not.
- Why: the paper is citable now, while arXiv waits on a cs.CV endorsement. Once on arXiv, cite both.

## 2026-12-19 · Paper posted as a Zenodo preprint (for Google Scholar)
- Why: the code record (10.5281/zenodo.25417092) is type "software" with only a repo zip, which Google Scholar usually skips.
  Om uploaded the LaTeX PDF (rc5 content; PDF Title/Author metadata set) as Publication → Preprint, CC BY 4.0:
  https://zenodo.org/records/25417220, version DOI 10.5281/zenodo.25417220, concept DOI 10.5281/zenodo.25417219.
  Related works: "is supplemented by" the code DOI and the GitHub repo.
- README and CITATION.cff now cite the preprint as the paper (concept DOI) and the code DOI separately; `.zenodo.json`
  links future code releases back to the preprint ("is supplement to").
- Om also adds the preprint to their Google Scholar profile by hand. Scholar indexing of the Zenodo record itself is not
  guaranteed (typically weeks). When the arXiv version is posted, add it as a new related work and cite both.
- `paper/md2tex.py` does not set PDF Title/Author yet; the upload copy was patched by hand.
