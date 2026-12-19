# START HERE: Does INT8 break NMS-free detectors differently?

> Agent brief and literature map. Read this whole file before writing code.
> Owner: Om. Created 2026-11-28. Literature checked up to that date. Re-check novelty before writing any claims (see §8).
> Tip: keep this file as the full brief, and put a 5-line `CLAUDE.md` / `AGENTS.md` in the repo root that says "Read START_HERE.md first; follow §6 guardrails."

---

## 1. The claim under test

**Informal claim.** NMS-based detectors (YOLO11, or YOLO26/YOLOv10 run through their one-to-many head) have a safety net: Non-Maximum Suppression removes duplicate boxes and some low-quality boxes after quantization noise. One-to-one, NMS-free heads (YOLO26 `nms=False`, YOLOv10 `nms=False`, RF-DETR) have no such net. Each object depends on **one** primary prediction staying on top of its suppressed neighbours. So INT8 may mainly damage **score ranking and confidence calibration**, not box geometry. That damage could stay partly hidden if you only look at mAP.

**Why the mechanism is plausible (already established, not ours):**

- End-to-end detectors work only if there is a large enough **score gap** between the highest-scoring prediction for an object and the second highest. Without that gap, non-maximum predictions become false positives ([Sun et al., ICML 2021](https://arxiv.org/pdf/2012.05780)).
- DETR-style models learn a **"specialist strategy"**. One prediction per object is trained to be well calibrated. The others are pushed to near-zero foreground confidence, even when their boxes are accurate ([Park, Sobolewski, Azizan, arXiv 2412.01782 / TPAMI 2026](https://arxiv.org/abs/2412.01782v3)).
- So duplicate suppression in one-to-one heads is a **learned score margin**. Quantization noise acts directly on scores. NMS, by contrast, suppresses by box overlap, which tolerates score noise.

**Falsifiable predictions.** Compare each model's INT8 output with its own FP32 output, as a paired comparison.

| ID | Prediction if the claim holds | What would refute it |
|---|---|---|
| P1 | Box drift is small and similar across both families. Measure it as the IoU between the FP32 and INT8 box at the same anchor or query index. | NMS-free box drift is clearly larger, so the damage is geometric. |
| P2 | In NMS-free heads, the per-object score gap shrinks under INT8, and TIDE **Dupe** error rises. NMS-based Dupe error stays flat because NMS absorbs it. | Dupe error is unchanged for NMS-free heads. |
| P3 | Rank agreement between FP32 and INT8 is lower for NMS-free heads. Measure it with Kendall τ / Spearman over matched predictions and top-k overlap. | Rank agreement is equal or higher. |
| P4 | Calibration error (LaECE₀, D-ECE, OCE) grows more for NMS-free heads, even when ΔAP is similar. | Calibration change tracks ΔAP equally in both families. |
| P5 | At a confidence threshold tuned on the FP32 model, which is how deployments work, NMS-free INT8 loses more F1 / LRP than ΔAP suggests. | Operating-point loss is proportional to ΔAP. |

**A competing hypothesis to take seriously.** [Reg-PTQ (CVPR 2024)](https://openaccess.thecvf.com/content/CVPR2024/html/Ding_Reg-PTQ_Regression-specialized_Post-training_Quantization_for_Fully_Quantized_Object_Detector_CVPR_2024_paper.html) argues that the **regression branch** is the hard part to quantize, because of its distance-based (L1/L2) objective. That work is mostly about low-bit (4-bit) full quantization, but it predicts that box quality is not safe. Measure P1. Do not assume it.

**Null hypothesis H0.** INT8 damages both families the same way: proportional ΔAP, the same TIDE error mix, and the same calibration shift.

---

## 2. The cleanest experimental lever (use this first)

**YOLO26 and YOLOv10 checkpoints contain both heads.** In Ultralytics, `nms=None/True` runs the **one-to-many head + NMS**, and `nms=False` runs the **NMS-free one-to-one head** ([Ultralytics cfg docs](https://docs.ultralytics.com/usage/cfg)). Export sets the output layout the same way:

- `nms=None` gives raw `(1, 84, 8400)` output for external NMS.
- `nms=True` embeds NMS in the graph.
- `nms=False` gives the one-to-one head, `(1, 300, 6)`.

([Ultralytics ONNX docs](https://docs.ultralytics.com/integrations/onnx))

→ **Same weights, same backbone, same quantizer. Only the head and the post-processing differ.** This is the paired comparison that isolates the claim. Cross-family comparisons (RF-DETR vs YOLO11) are confounded by architecture. Treat them as secondary evidence only.

---

## 3. Pitfalls you MUST control (otherwise you test an export bug, not the hypothesis)

1. **Structural score wipe-out in NMS-free heads.** YOLO26n's NMS-free head emits one tensor that mixes pixel coordinates (0–640) with confidences (0–1). Per-tensor INT8 on that tensor sets the step size from the coordinates (≈7.7), so every confidence rounds to **zero**. In that setup, whole-graph INT8 returned no detections, and the authors argue that no calibration method can fix it ([CucumberVision, arXiv 2611.09490](https://arxiv.org/html/2611.09490v1)). Ultralytics' own INT8 ONNX export avoids this: it quantizes only `Conv`/`Gemm`/`MatMul` and keeps the ops that assemble `output0` in float ([docs](https://docs.ultralytics.com/integrations/onnx)).
   → Rule: **quantize the network, not the output-assembly ops.** Export raw head tensors (logits and box regressions, before top-k, sigmoid, and concat) and do all post-processing in float Python. Apply this to **every** model.
2. **Toolchain bugs that look like science.** TensorRT 11.3/11.4 broke RT-DETR INT8 engines; the fix was to keep the transformer out of INT8 ([ultralytics PR #27122](https://github.com/ultralytics/ultralytics/pull/27122)). One report has TensorRT 10.14 silently producing wrong D-FINE scores on sm_120 ([NVIDIA forum](https://forums.developer.nvidia.com/t/tensorrt-10-14-silently-produces-wrong-detection-scores-for-d-fine-detr-style-models-on-rtx-5090-sm-120-default-build-drops-12-detections-to-0/380512)). In an RF-DETR PR, an INT8 GEMM → GELU → FP16 chain returned NaN on TensorRT 10.16 and 11.3 ([rf-detr PR #1595](https://github.com/roboflow/rf-detr/pull/1595)).
   → On a laptop, use **one CPU toolchain for everything**: ONNX Runtime `quantize_static` with QDQ ([ORT docs](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)). OpenVINO/NNCF can be a second toolchain later to check robustness.
3. **Transformer-specific INT8 sensitivity is a confound for RF-DETR.** RF-DETR's own PRs show losses concentrated in the **backbone** (LayerNorm outlier channels, MLP bias shift), not the head ([PR #1645](https://github.com/roboflow/rf-detr/pull/1645): −0.60 to −0.94 AP with TensorRT INT8). Static ONNX INT8 lost 3.8 AP on 2XLarge ([PR #1750](https://github.com/roboflow/rf-detr/pull/1750)), and PE-backbone variants lost 7–9 AP ([rf-detr_plus PR #88](https://github.com/roboflow/rf-detr_plus/pull/88)). Severe DETR INT8 collapses are also documented ([Is INT8 Portable?, arXiv 2609.16085](https://arxiv.org/pdf/2609.16085): −42.9%). → For RF-DETR, also run a **head-only-FP32** and a **backbone-only-INT8** ablation, so backbone damage is not credited to the head design.
4. **Evaluation settings must be identical.** Use COCO-style AP with `conf=0.001`, `max_det=300` for every model. NMS-based runs use IoU 0.7 (the Ultralytics val default). Keep the score threshold out of the AP pass. Apply thresholds only in the operating-point analysis (P5).
5. **Calibration data ≠ evaluation data.** Calibrate INT8 on a slice of COCO `train2017` (for example 300–500 images; Ultralytics warns below 300). Evaluate on `val2017`. Fit post-hoc calibrators on one half of val and test them on the other half ([Kuzucu et al., ECCV 2024](https://www.arxiv.org/pdf/2405.20459) explain why).
6. **Vendor numbers conflict, so do not quote them as ground truth.** A review reports YOLO26-N INT8 at −0.008 mAP against −0.031 for YOLO11-N, and itself tags the YOLO11 figure "Tier 3, unverified" ([ResearchGate review](https://www.researchgate.net/publication/413871481_YOLO26_A_Comprehensive_Architectural_Review_of_the_State-of-the-Art_NMS-Free_Real-Time_Object_Detector_for_Edge_Vision_AI)). Ultralytics' ONNX docs show YOLO26n at **40.9 → 38.7** with ORT INT8, and 2.2–3.0 mAP losses across sizes. Your own FP32 → INT8 numbers are the only ones that count.
7. **Run-to-run noise.** INT8 results depend on which calibration subset you draw. Use **3 calibration seeds** per model and bootstrap 95% CIs over images. Report paired differences, not two separate means.

---

## 4. Metrics (what to compute, with which library)

All metrics are computed on dumped raw predictions (§5, Phase 2), so nothing needs re-running.

| Metric | Answers | Library / source |
|---|---|---|
| AP, AP50, AP75, APs/m/l | Headline accuracy | `faster-coco-eval` or `pycocotools` |
| TIDE errors: Cls, Loc, Both, **Dupe**, Bkg, Miss (dAP) | *Where* the AP went (P2) | [`tidecv`](https://www.github.com/dbolya/tide) ([paper](https://arxiv.org/pdf/2008.08115)) |
| LRP / optimal LRP | Joint loc+cls quality at a threshold | `uq-detr` or `fiveai/detection_calibration` |
| **Box drift**: IoU(FP32 box, INT8 box) at the same index | P1 | custom (needs index-aligned raw outputs) |
| **Score gap** per GT: top-1 minus top-2 score among predictions with IoU > 0.5 to that GT | P2, the core mechanism | custom (definition from [Sun et al.](https://arxiv.org/pdf/2012.05780)) |
| **Rank agreement**: per-image Kendall τ / Spearman ρ of FP32 vs INT8 scores; top-k Jaccard (k = 10, 100) | P3 | `scipy.stats` |
| **Detection flips**: TP→FP/FN and FN→TP at the FP32-chosen threshold | Hidden churn under stable AP | custom (idea from [Dutta et al., NeurIPS 2024](https://arxiv.org/pdf/2407.09141)) |
| D-ECE | Calibration (legacy metric, for comparability) | [`netcal`](https://pypi.org/project/netcal/) |
| **LaECE₀ + LRP at a model-specific threshold** | Calibration done properly (preferred) | [`fiveai/detection_calibration`](https://github.com/fiveai/detection_calibration) |
| OCE (object-level calibration error) | Calibration suited to one-to-one / DETR outputs | [`uq-detr`](https://pypi.org/project/uq-detr/0.1.0/) ([paper](https://arxiv.org/abs/2412.01782v3)) |
| F1 / LRP at a threshold tuned on FP32, applied unchanged to INT8 | Deployment reality (P5) | custom |
| Post-hoc isotonic / Platt on INT8 scores | Can cheap recalibration recover the loss? | `fiveai/detection_calibration` |

**Useful observation:** AP is a ranking metric, so a monotonic per-class rescaling of scores does not change it. If INT8 mostly damages calibration rather than rank order, then (a) ΔAP will look small, (b) calibration error will look large, and (c) isotonic recalibration will fix the operating-point loss at almost no cost. That would be a practical, publishable takeaway either way.

---

## 5. Experiment plan (laptop-sized)

**Models (smallest sizes first):**

| Model | Family | Role |
|---|---|---|
| YOLO26n/s, `nms=False` | CNN, one-to-one | **Primary** NMS-free |
| YOLO26n/s, `nms=True/None` | CNN, one-to-many + NMS | **Primary paired control** |
| YOLOv10n/s, both heads | CNN, dual assignment | Replicates the pair on a second model |
| YOLO11n/s | CNN, NMS only | Classic NMS baseline |
| RF-DETR Nano/Small | DETR, one-to-one | Transformer NMS-free (with ablations, §3.3) |
| *(optional)* RT-DETR-R18, D-FINE-N, DEIM | DETR | Only if time permits |

**Precisions:** FP32 (reference), FP16, INT8 (static PTQ, per-channel weights, MinMax / Entropy / Percentile calibrators). Optional: YOLO26 QAT INT8 (`quantize=8` at train time, available since [Ultralytics v8.4.143](https://community.ultralytics.com/t/new-release-ultralytics-v8-4-143/2208)), to test whether QAT restores the score gap.

**Phases:**

0. **Environment + sanity.** Pin versions in `requirements.lock`. Reproduce FP32 AP for each model on a 500-image val subset. Check that ONNX FP32 matches PyTorch, with max abs diff < 1e-3 on raw outputs.
1. **Export.** Export raw head outputs only, with no NMS and no top-k in the graph, for both YOLO26/YOLOv10 heads (two ONNX files each). Assert that the backbone weights are bit-identical between the two files.
2. **Quantize + dump.** Quantize every model with ORT `quantize_static` using the same settings. Exclude output-assembly ops. Run FP32/FP16/INT8 and dump **all** candidates per image (index, raw logits, boxes) to `.npz`/parquet. Everything downstream reads these dumps.
3. **Metrics.** Compute §4 on the 500-image subset, then on full val2017 (5k images; roughly minutes per model on CPU for the nano sizes).
4. **Ablations.** Head in FP32 vs INT8; per-tensor vs per-channel; calibrator type; calibration-set size (64/256/512); post-hoc recalibration.
5. **Write-up.** Answer P1–P5 with paired CIs, using one figure per prediction.

**Decision rule.** The claim is *supported* only if P2 and at least one of P3/P4 hold on **both** paired models (YOLO26 and YOLOv10) and P1 does not contradict them. A difference seen only in RF-DETR vs YOLO11 counts as suggestive, not as support.

**Suggested repo layout:**

```
int8-nmsfree/
  START_HERE.md        # this file
  CLAUDE.md            # 5-line pointer to this file
  configs/             # one YAML per (model, head, precision, calib)
  src/export.py        # raw-head ONNX export
  src/quantize.py      # ORT quantize_static wrapper
  src/dump.py          # run + save raw predictions
  src/metrics/         # ap.py, tide.py, calib.py, rank.py, gap.py, drift.py
  runs/<date>_<id>/    # dumps + metrics.json + env.txt (never overwrite)
  notebooks/           # analysis only, reading runs/
  NOTES.md             # running lab log: what ran, what broke, what you learned
```

---

## 6. Guardrails for the agent

- Ask Om before downloading anything over about 2 GB, and before training (QAT).
- Never overwrite `runs/`. Every run writes a new directory with config, versions, git hash and seed. Don't delete runs
  without Om's say-so (Om purged the non-paper ones on 2026-12-18 for disk space; NOTES 2026-12-18).
- Keep raw predictions while a run's analysis is open. Metrics must be recomputable from dumps without re-running models;
  once the numbers are in `metrics.json` and the paper, dumps may be dropped (re-create them by re-running the run's script).
- If INT8 AP drops by more than 10 points, or a model returns zero detections, **stop and diagnose**. It is almost certainly §3.1 or §3.2, not a finding.
- Log every surprise in `NOTES.md` with the command that produced it.
- Om is learning while building. Explain *why* in commit messages and NOTES, not just *what*.
- Do not write "first" or "novel" anywhere until §8 is redone.

---

## 7. Literature map

### A. NMS-free detection and why it depends on score margins

| Work | Why it matters here | Link / code |
|---|---|---|
| Sun et al., *What Makes for End-to-End Object Detection?* (ICML 2021) | Defines the **score gap**. One-to-one assignment alone still leaves redundant predictions; classification cost is what widens the gap. This is the mechanism your claim relies on. | [arXiv 2012.05780](https://arxiv.org/pdf/2012.05780) · [OneNet code](https://www.github.com/PeizeSun/OneNet) |
| Wang et al., DeFCN / POTO (CVPR 2021) | One-to-one assignment for fully convolutional detectors; shows duplicate scores get suppressed | [CVPR paper](https://openaccess.thecvf.com/content/CVPR2021/papers/Wang_End-to-End_Object_Detection_With_Fully_Convolutional_Network_CVPR_2021_paper.pdf) |
| Zhou et al., *Eliminating Heuristic NMS* (FCOS-PSS) | Another NMS-free CNN with score-map evidence | [arXiv 2101.11782](https://arxiv.org/pdf/2101.11782v1) |
| Wang et al., **YOLOv10** (NeurIPS 2024) | Consistent dual assignments: trains one-to-many and one-to-one heads, ships the one-to-one head | [arXiv 2405.14458](https://arxiv.org/abs/2405.14458) · [THU-MIG/yolov10](https://github.com/THU-MIG/yolov10) |
| Sapkota et al., **YOLO26** review | Describes DFL removal and the NMS-free path, and claims INT8 robustness (verify it yourself) | [arXiv 2509.25164](https://arxiv.org/html/2509.25164v4) |
| Ultralytics YOLO evolution overview | Context: YOLO26 vs YOLO11 vs YOLOv8 export/quantization story | [arXiv 2510.09653](https://arxiv.org/html/2510.09653v4) |
| Robinson et al., **RF-DETR** (ICLR 2026) | NAS-based real-time DETR on a DINOv2 backbone; the NMS-free transformer to test | [arXiv 2511.09554](https://arxiv.org/abs/2511.09554v1) · [roboflow/rf-detr](https://github.com/roboflow/rf-detr) |
| Park, Sobolewski, Azizan, *UQ in Detection Transformers* (TPAMI 2026) | **Specialist strategy**: one calibrated prediction per object, the rest suppressed to ~0. Proposes OCE and argues AP/ECE are inadequate for DETRs | [arXiv 2412.01782](https://arxiv.org/abs/2412.01782v3) · `pip install uq-detr` |

### B. Quantization of detectors (accuracy-focused, the "existing work")

| Work | Key point | Link |
|---|---|---|
| Ding et al., **Reg-PTQ** (CVPR 2024) | Argues regression branches are the hard part of full quantization. **Counter-hypothesis to P1.** | [CVF](https://openaccess.thecvf.com/content/CVPR2024/html/Ding_Reg-PTQ_Regression-specialized_Post-training_Quantization_for_Fully_Quantized_Object_Detector_CVPR_2024_paper.html) |
| **Q-DETR** (2023) | Low-bit DETR loss comes from query information distortion; decoder MHA is most sensitive | [arXiv 2304.00253](https://arxiv.org/pdf/2304.00253) |
| **AQ-DETR** (AAAI 2024) | 4-bit DETR QAT; adds auxiliary queries because quantized encoders match fewer positives | [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/29487/30803) |
| Fisher-aware Quantization for DETR (WANT@ICML 2024) | Quantization hurts **some categories** disproportionately even when mAP looks fine | [arXiv 2407.03442](https://arxiv.org/html/2407.03442v1) |
| Niu et al., task-loss-guided Lp PTQ for detection | PTQ calibration objective tailored to detection | [arXiv 2304.09785](https://arxiv.org/pdf/2304.09785v2) |
| Q-PETR (3D DETR) | INT8 collapse traced to positional-encoding magnitude and cross-attention imbalance | [arXiv 2502.15488](https://arxiv.org/pdf/2502.15488v1) |
| *Quantization Robustness to Input Degradations* (YOLO, TensorRT) | Static INT8 costs about 3–7 mAP; calibration-data choice had minimal effect | [arXiv 2508.19600](https://arxiv.org/html/2508.19600v3) |
| *Is INT8 Portable?* (2026) | Cross-platform INT8 study; DETR INT8 collapse of about −43% | [arXiv 2609.16085](https://arxiv.org/pdf/2609.16085) |
| **CucumberVision** (2026) | The structural failure mode for NMS-free YOLO26 heads (§3.1) | [arXiv 2611.09490](https://arxiv.org/html/2611.09490v1) |
| Efficient Integer Quantization for Compressed DETR (Entropy 2025) | Integer approximations for Softmax/LayerNorm/GELU | [PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12025429/) |

### C. Quantization changes *decisions and confidence*, not just accuracy (the closest conceptual prior art)

| Work | Key point | Link |
|---|---|---|
| Xia et al., *Dilemma between Confidence and Calibration in Quantized NNs* | Low-confidence predictions flip most easily after PTQ; overconfidence can make accuracy *look* robust. **Direct classification analogue of your claim.** | [arXiv 2111.08163](https://arxiv.org/pdf/2111.08163) |
| *On Calibration of Modern Quantized Efficient NNs* | Calibration error tracks quantization quality | [arXiv 2309.13866](https://ar5iv.labs.arxiv.org/html/2309.13866) |
| Gu et al., *Precision-Induced Miscalibration* (ICML 2026) | Softmax amplifies small logit errors; quantized models become overconfident; PACS correction | [PMLR](https://proceedings.mlr.press/v306/gu26j.html) |
| Proskurina et al., *When Quantization Affects Confidence of LLMs?* | Confidence and calibration shift after quantization | [arXiv 2405.00632](https://arxiv.org/pdf/2405.00632) |
| *Less Precise Can Be More Reliable* (VLMs) | About 40% of quantized runs *improve* ECE. Calibration can move either way, so don't assume a direction. | [arXiv 2509.21173](https://arxiv.org/pdf/2509.21173) |
| Dutta et al., **Accuracy is Not All You Need** (NeurIPS 2024) | **Flips**: accuracy unchanged while many answers change. Template for "AP hides churn". | [arXiv 2407.09141](https://arxiv.org/pdf/2407.09141) |
| *Quantization-Induced Flips Are Not Random* (NeurIPS 2026) | Flips are systematic, not rounding noise | [NeurIPS](https://neurips.cc/virtual/2026/poster/151104) |
| Hooker et al., *What Do Compressed DNNs Forget?* and *Characterising Bias in Compressed Models* | Top-line metrics hide disproportionate damage on a subset (CIEs) | [1911.05248](https://arxiv.org/abs/1911.05248v3) · [2010.03058](https://arxiv.org/abs/2010.03058v2) |

### D. Calibration and error analysis for detectors (your measurement toolkit)

| Work | Use | Link / code |
|---|---|---|
| Küppers et al., *Multivariate Confidence Calibration for Object Detection* | D-ECE definition; `netcal` library | [arXiv 2004.13546](https://arxiv.org/html/2004.13546.pdf) · [netcal](https://pypi.org/project/netcal/) |
| **Kuzucu, Oksuz et al., *On Calibration of Object Detectors: Pitfalls, Evaluation and Baselines*** (ECCV 2024 oral) | **Read first.** D-ECE + AP evaluation is flawed; use model-specific thresholds, LaECE₀ + LRP, and post-hoc Platt/isotonic as baselines | [arXiv 2405.20459](https://www.arxiv.org/pdf/2405.20459) · [fiveai/detection_calibration](https://github.com/fiveai/detection_calibration) |
| Oksuz et al., *Self-Aware Object Detectors* (CVPR 2023) | Introduces LaECE and studies top-k survival effects on calibration | [arXiv 2307.00934](https://arxiv.org/abs/2307.00934v1) · [fiveai/saod](https://github.com/fiveai/saod) |
| Munir et al., **Cal-DETR** (NeurIPS 2023) | DETR calibration baseline (note that Kuzucu et al. show isotonic beats it) | [arXiv 2311.03570](https://arxiv.org/abs/2311.03570) · [akhtarvision/cal-detr](https://github.com/akhtarvision/cal-detr) |
| Pathiraja et al., multiclass confidence + localization calibration (CVPR 2023) | Detectors are miscalibrated in- and out-of-domain | [CVF](https://openaccess.thecvf.com/content/CVPR2023/papers/Pathiraja_Multiclass_Confidence_and_Localization_Calibration_for_Object_Detection_CVPR_2023_paper.pdf) |
| Bolya et al., **TIDE** (ECCV 2020) | Error decomposition, including **Dupe** | [arXiv 2008.08115](https://arxiv.org/pdf/2008.08115) · `pip install tidecv` |

### E. Tooling and practitioner evidence

| Resource | Note |
|---|---|
| [Ultralytics cfg docs](https://docs.ultralytics.com/usage/cfg) | `nms` (head selection), `quantize`, `agnostic_nms` behaviour for NMS-free models, val defaults |
| [Ultralytics ONNX integration](https://docs.ultralytics.com/integrations/onnx) | INT8 export = ORT static quant, Conv/Gemm/MatMul only, per-channel; YOLO26 INT8 numbers |
| [Ultralytics v8.4.143 release](https://community.ultralytics.com/t/new-release-ultralytics-v8-4-143/2208) | YOLO26 INT8 QAT (`quantize=8` at train) |
| [olibartfast/model-optimizations, YOLO26 QAT log](https://github.com/olibartfast/model-optimizations/blob/master/yolo_quantization/qat/README.md) | Community QAT on YOLO26-s; trains with the one2one loss |
| [ONNX Runtime quantization docs](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html) | `quantize_static`, QDQ, MinMax/Entropy/Percentile, `nodes_to_exclude`, `per_channel` |
| [RF-DETR export docs](https://rfdetr.roboflow.com/develop/learn/export/) | ONNX FP32 export; TFLite INT8 is dynamic-range only, so do INT8 with ORT yourself |
| [rf-detr issue #1024](https://github.com/roboflow/rf-detr/issues/1024), PRs [#1595](https://github.com/roboflow/rf-detr/pull/1595), [#1645](https://github.com/roboflow/rf-detr/pull/1645), [#1732](https://github.com/roboflow/rf-detr/pull/1732), [#1750](https://github.com/roboflow/rf-detr/pull/1750) | Upstream INT8 work on RF-DETR: where accuracy goes and which layers are kept in float |
| [embedl/rf-detr-base INT8](https://huggingface.co/embedl/rf-detr-base) | Mixed INT8/FP16 RF-DETR within about 1.2 pp of FP32; a reference point |
| [NVIDIA TAO ModelOpt ONNX PTQ](https://docs.nvidia.com/tao/tao-toolkit/latest/text/tao_quant/backends_modelopt_onnx.html) | Recommends skipping `/head/*`, `/encoder/*`, `/decoder/*` for RT-DETR. Notice that practitioners already keep heads in float. |

---

## 8. Novelty status (as of 2026-11-28; redo before writing)

**Not found:** any study comparing **NMS-free vs NMS-based** detectors under INT8 using **rank-order, score-gap, duplicate-error or calibration** metrics.

**Closest neighbours:**

- CucumberVision: structural failure of the NMS-free head, not calibration.
- Kuzucu et al. and Park et al.: detector calibration, not quantization.
- Xia et al. and Dutta et al.: quantization changing confidence and decisions, but in classification and LLMs.
- Fisher-aware DETR: per-category damage, not ranking or calibration.

**Before claiming anything, the agent should redo the search:**

- arXiv and Semantic Scholar queries: "quantization" + {"NMS-free", "end-to-end detector", "one-to-one"} + {"calibration", "ranking", "score gap", "duplicate"}.
- GitHub issues in `ultralytics/ultralytics`, `THU-MIG/yolov10`, `roboflow/rf-detr`: "int8 duplicate", "int8 confidence".
- Papers citing Sun et al. 2021 and Kuzucu et al. 2024.

Record the search date and queries in `NOTES.md`.

**Om's lead:** one source noted that quantization changed some detection decisions. *Add the link here when found:* `TODO`.

---

## 9. Open decisions for Om (agent: ask, don't guess)

1. **FP16 on a laptop CPU.** ONNX Runtime CPU has limited FP16 kernels. Options: (a) PyTorch `.half()` on a GPU or Apple MPS if available; (b) "fake FP16" by round-tripping activations through float16; (c) drop FP16 and use FP32 as the only reference. Recommended: (a) if any GPU/MPS exists, else (c).
2. **Dataset.** Use COCO val2017 only, or also one in-domain dataset? An industrial dataset with crowded or repetitive objects is where duplicate suppression matters most.
3. **Scope of RF-DETR.** Include RF-DETR in the main result, or keep it as an appendix because of its backbone confound (§3.3)?
4. **QAT arm.** Include YOLO26 QAT? It needs training compute; a short fine-tune on a COCO subset may be enough to show the direction.
