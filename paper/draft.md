# INT8 Quantization Hits the One-to-One Head: A Paired Study of NMS-Free Detectors

**Om Rode** · Independent Researcher

*December 2026. Code, run metadata and the source of every number: github.com/omrode1/no-safety-net.*

<!-- Authors: do not describe this work as "first" or "novel" (see START_HERE §6 and the §8 re-check in NOTES.md). -->
<!-- Version: v1.0 (git tags writeup-v1.0-rc*). PDFs: python paper/build_pdf.py (HTML -> PDF, Chrome/Edge); python paper/md2tex.py --build (LaTeX) / --arxiv (arXiv upload). -->

## Abstract

End-to-end detectors such as YOLOv10 and YOLO26 replace non-maximum suppression (NMS) with a one-to-one head that must keep
each object's top prediction above its neighbours. Their checkpoints also carry the one-to-many head used in training, which
gives a paired control: one backbone, quantized once, feeding both heads. We use it to measure how INT8 post-training
quantization (PTQ) affects the NMS-free head, on COCO val2017, for YOLO26 and YOLOv10 at nano and small size, with three
calibration seeds. INT8 lowers the one-to-one head's class logits 3.5–8× more than the one-to-many head's, under two PTQ
algorithms (ONNX Runtime MinMax, NNCF), while box geometry is damaged equally. AP largely hides the cost: at a confidence
threshold tuned on FP32, YOLO26n's NMS-free head loses 8.4% of the objects FP32 found, against 3.5% for the NMS head, for an
AP loss only 1.7× larger (YOLO26s: 6.7% vs 2.8%; YOLOv10 about a third as much). The bias builds up in the one-to-one class
branch's convolutions, upstream of the Sigmoid; keeping those 15 of 126 convolutions in FP32 removes it. Under Entropy
calibration the same branch fails differently, letting duplicate detections through (up to +2 per image), and the same fix
stops that on all four models; Ultralytics' current TensorRT INT8 export (ModelOpt Entropy) leaks duplicates on YOLO26's
NMS-free head (YOLO26s on TensorRT 11: −7.9 mAP), and the fix stops that too (−1.2). On a GPU with TensorRT the penalty persists for YOLO26n and YOLOv10 but not as a gap between
heads on YOLO26s, where TensorRT's symmetric calibration damages the NMS head's class branch; keeping that branch in FP16
restores the penalty there too. On an RTX 3050 the head fix that works under TensorRT costs 6–9% of INT8 latency and
keeps INT8 1.3–1.6× faster than FP16.

## 1. Motivation

A one-to-one head suppresses duplicates by a learned score margin rather than by box overlap: one prediction per object is
trained to be confident and calibrated, its neighbours are pushed towards zero [Sun et al. 2021; Park et al. 2024]. Quantization
noise acts directly on scores. An NMS-based head can absorb some score noise because NMS removes overlapping boxes regardless of
their exact scores. A one-to-one head has no such fallback. Practitioners have reported INT8 "confidence compression" on YOLO26
(Ultralytics issue #24668: the INT8 F1 peak moves from confidence 0.33 to 0.09 while mAP stays healthy) and have mitigated it
by keeping the final Sigmoid out of INT8 (Ultralytics PR #25020). We measure the effect in a controlled, paired way, ask what
it costs at deployment, locate where in the network it arises, and test it on real INT8 kernels (TensorRT, §3.5).

**Contributions.**
1. A paired protocol: one quantized graph that emits both heads of the same checkpoint, so the one-to-many head with NMS is a
   control that shares every quantized backbone tensor with the NMS-free head (§2).
2. A measurement of the cost that AP hides: objects lost at an FP32-tuned threshold, with paired bootstrap CIs, on full
   val2017 for four models (§3.1).
3. The location of the damage and a fix: the one-to-one class branch's convolutions; keeping them in FP32 removes the
   penalty, and keeping only the head's output convolutions in float removes about three quarters of it, a change now in Ultralytics'
   ONNX INT8 export (§3.4, §4).
4. Where the effect holds and where it does not: three calibrators, two PTQ algorithms, TensorRT and OpenVINO runtimes, and
   one detector without a paired head (§3.5, §3.6, §5, Appendix A).
5. Pre-stated predictions with their outcomes, including the refuted ones: duplicates do not rise under MinMax, rank
   agreement and calibration of surviving detections do not separate the heads (§3.2).

**Predictions tested** (fixed before the experiments, START_HERE §1). P1: box drift is small and similar for both heads.
P2: the per-object score gap shrinks and duplicate errors rise for the NMS-free head. P3: FP32↔INT8 rank agreement is lower for
NMS-free. P4: calibration error grows more for NMS-free. P5: at an FP32-tuned threshold, NMS-free INT8 loses more than ΔAP
suggests.

## 2. Setup

**Paired heads.** YOLO26 and YOLOv10 checkpoints contain both a one-to-many head (used with NMS) and a one-to-one head
(NMS-free). We export one ONNX graph that emits the raw per-level convolution outputs of both heads, so the backbone is identical
by construction and INT8 calibration of the backbone is shared. All post-processing (DFL for YOLOv10, box decoding, Sigmoid,
one-to-one top-k, multi-label NMS at IoU 0.7) runs in float NumPy outside the graph. It reproduces Ultralytics' own outputs to
≤ 2·10⁻⁴ px and ≤ 8·10⁻⁸ in score. FP32 AP on full val2017 is 40.90 / 40.27 (YOLO26n, NMS / NMS-free) and 39.44 / 38.39 (YOLOv10n),
with a square 640 letterbox for every precision.

**Quantization.** ONNX Runtime 1.32 static PTQ: QDQ format, per-channel symmetric INT8 weights, INT8 activations, Conv/Gemm/MatMul,
MinMax calibration on 512 train2017 images, three calibration seeds. We execute the quantized graph in float on dequantized
values (simulated INT8), so results do not depend on one CPU's integer kernels; ORT's real S8S8 kernels agree within the CIs. ORT's
U8S8 kernels (unsigned activations) overflow on this non-VNNI CPU (−4.6 AP beyond the simulation) and were not used. A second toolchain applies NNCF's
default PTQ to the same graph.

**Metrics.** COCO AP (conf 0.001, max 300 detections); IoU between FP32 and INT8 boxes at the same anchor (P1); per-object score
gap and the INT8−FP32 logit change of FP32's top-1 and top-2 prediction for each ground-truth object (P2); Kendall τ over FP32's
top-k anchors (P3); D-ECE and LaECE₀ of detections above the operating threshold (P4); and, at a threshold that is F1-optimal for
FP32 on one half of the images and applied unchanged to INT8 on the other half, ΔF1 and the share of objects detected by FP32 but
missed by INT8 (P5). Values are averaged over seeds per image; 95% CIs come from a paired bootstrap over images (1000 resamples).
Headline numbers use all 5000 val images; mechanism analyses use a fixed 500-image subset.

## 3. Results

![Objects lost per head and the head-selective confidence shift across settings](../runs/2026-11-30_figures-headline_191102/headline.png)

*Figure 1. Left: objects detected by FP32 but missed by INT8 at the FP32-tuned threshold, per head (95% CI). Right: median INT8
logit shift of confident FP32 true positives. Table version: `runs/2026-11-30_figures-headline_191102/headline.md`.*

### 3.1 Headline: a deployment loss that AP hides (full val2017)

<!-- caption: Headline on full val2017 (5000 images, 3 seeds, 95% bootstrap CIs): AP loss, F1 change at the FP32-tuned threshold, and objects lost, per head. -->
| | ΔAP NMS / NMS-free | ΔF1 @ FP32 threshold, NMS / NMS-free | objects lost, NMS / NMS-free |
|---|---|---|---|
| YOLO26n | −2.29 / −3.96 | −0.014 [−0.017, −0.011] / −0.040 [−0.044, −0.036] | 3.5% [3.2, 3.7] / 8.4% [7.9, 8.8] |
| YOLOv10n | −1.35 / −1.71 | −0.010 [−0.012, −0.007] / −0.016 [−0.019, −0.013] | 3.4% [3.1, 3.6] / 4.8% [4.5, 5.0] |
| YOLO26s | −2.48 / −3.01 | −0.014 [−0.016, −0.011] / −0.021 [−0.024, −0.017] | 2.8% [2.6, 3.0] / 6.7% [6.4, 7.1] |
| YOLOv10s | −0.79 / −0.92 | −0.005 [−0.007, −0.003] / −0.008 [−0.010, −0.005] | 2.3% [2.1, 2.4] / 3.4% [3.2, 3.6] |

On YOLO26n the NMS-free head loses 2.4× the objects and 2.9× the F1 of the NMS head, while its AP loss is 1.7× larger. Under NNCF the
gap in AP disappears entirely (ΔAP −2.33 / −2.11, NMS-free *better*), yet the NMS-free head still loses 3× the objects (1.7% vs 5.2%,
500 images). YOLO26s repeats the pattern (2.4× the objects lost for a 1.2× larger AP loss, +4.0 pp). YOLOv10 shows the same direction at
about a third of the size (n: +1.4 pp, s: +1.2 pp).

### 3.2 What changes, and what does not

- **Confidence (P2, revised).** The INT8−FP32 logit change of FP32's top-1 prediction per object is −0.42 vs **−2.00** (YOLO26n,
  NMS vs NMS-free), −0.30 vs **−1.05** (YOLOv10n), −0.28 vs **−1.75** (YOLO26s), −0.16 vs **−0.69** (YOLOv10s), and −0.15 vs **−1.19** /
  −0.15 vs **−0.62** under NNCF (YOLO26n / YOLOv10n). All CIs exclude zero and do not overlap between heads.
- **Boxes (P1, supported).** IoU between FP32 and INT8 boxes at the same anchor is 0.93–0.97 across the four models and within 0.01 between the two heads of each model.
- **Duplicates (P2 as written, refuted).** TIDE's duplicate error and the number of duplicate detections at the operating threshold
  do not rise for the NMS-free head; they fall (−0.08 duplicates/image on YOLO26n, full val). The score gap shrinks because the top
  prediction loses confidence, while the runner-up's score barely moves (Δ top-2 score ≈ −0.003). This holds for MinMax and
  Percentile calibration; Entropy calibration does make duplicates leak (§3.6).
- **Ranking (P3, not supported).** A lower Kendall τ for NMS-free over each head's top-100 was an artefact of very different numbers
  of relevant anchors (~12 vs ~82 per image). With equal set sizes, NMS-free top-10 rankings are *more* stable (τ 0.49 vs 0.35 on YOLO26n).
- **Calibration of survivors (P4, not supported).** ΔD-ECE and ΔLaECE₀ CIs include zero for both heads: detections that stay above
  the threshold remain calibrated. The damage is in *which* detections survive.

### 3.3 Why YOLO26 more than YOLOv10

**Damage level is not the explanation.** We varied INT8 damage (calibration size 32–1024, per-tensor weights, and 7/6-bit weights). On
YOLO26n the extra loss grows from +2.0 pp at −2.7 AP to +6.8 pp at −6.1 AP. At *matched* damage (YOLOv10n with 6-bit weights,
−3.25 AP, vs YOLO26n at −3.3 to −3.75 AP), YOLOv10n's two heads lose the same F1 (−0.040 / −0.040, 500 images), while YOLO26n's
NMS-free head loses 4–5 pp more objects.

**Neither are thinner margins.** FP32 true positives sit equally far above the threshold in both models (median logit margin 2.25 vs
2.08 for the NMS-free heads). In a counterfactual swap, exchanging margins between models barely changes the predicted loss, while
exchanging INT8 shifts does.

**Head-selectivity is.** For confident true positives, INT8 shifts YOLO26n's one-to-one logits much more than its one-to-many logits
(median −0.66 vs −0.28; YOLO26s −0.56 vs −0.08). YOLOv10's shift is nearly head-neutral (−0.27 vs −0.17; −0.20 vs −0.06).

### 3.4 Where the bias comes from

The one-to-one class branch has the coarsest INT8 steps of any head branch in both models (logit step at feature level P4: 0.78 vs 0.30 on YOLO26n,
0.43 vs 0.19 on YOLOv10n). Re-quantizing YOLO26n with selected parts kept in FP32 (500 images, 3 seeds):

<!-- caption: Where the bias comes from: YOLO26n re-quantized with selected parts kept in FP32 (500 images, 3 seeds). Confident-TP shift: median INT8 logit shift of confident FP32 true positives, NMS-free head. -->
| YOLO26n | ΔF1 NMS / NMS-free | objects lost NMS / NMS-free | confident-TP shift, NMS-free |
|---|---|---|---|
| all INT8 | −0.006 / −0.031 | 2.9% / 8.1% | −0.66 |
| head outputs (final logits) in FP32 | −0.007 / −0.023 | 3.0% / 6.6% | −0.67 |
| one-to-one class branch's last conv in float (3 convs) | −0.006 / −0.021 | 2.9% / 4.2% | −0.27 |
| all 12 head output convs in float (Ultralytics' TensorRT rule) | −0.008 / −0.021 | 3.1% / 4.2% | −0.27 |
| one-to-many class branch in FP32 (control) | −0.007 / −0.031 | 3.1% / 8.1% | −0.66 |
| **one-to-one class branch in FP32** | −0.006 / **−0.006** | 2.9% / **3.4%** | **−0.13** |

The systematic downward shift is created inside the branch's convolutions. Removing quantization from the final logits leaves it
unchanged and removes only some rounding noise. Keeping just the branch's last (1×1) convolution in float, three convolutions in all,
removes about three quarters of the extra object loss (75%; 8.1% → 4.2%) and cuts the confident-TP shift from −0.66 to −0.27; the inner convolutions
account for the rest. Keeping all twelve head output convolutions in float, the rule Ultralytics already applies to TensorRT and QAT
exports, gives the same result, and on YOLOv10n it changes nothing (objects lost 3.9% / 4.5% → 3.7% / 4.4%). Because Sigmoid is never
quantized in our pipeline, keeping Sigmoid in higher precision (as in Ultralytics PR #25020) would not remove this bias.

### 3.5 On a GPU with TensorRT

Everything above executes INT8 simulated on CPU. We repeated the core comparison with TensorRT 10.15 on a GTX 1650 Ti (YOLO26n
and YOLOv10n, 500-image subset, 3 seeds; TensorRT FP32 reproduces ORT FP32 AP to 4 decimals). Two ways in:
(i) the study's QDQ model executed by TensorRT. TensorRT accepts only symmetric INT8 and float biases, so this recipe has
symmetric activations (it loses 1.2–2.7 AP more than the asymmetric one, on both heads); (ii) TensorRT's own MinMax calibration with
FP16 fallback, as Ultralytics' TensorRT ≤10 exporter does, with and without its rule that keeps the 12 head output convolutions
in FP16.

<!-- caption: TensorRT 10.15 on a GTX 1650 Ti, nano models (500 images, 3 seeds): objects lost per head with (i) the study's QDQ model and (ii) TensorRT's own MinMax calibration with FP16 fallback. -->
| objects lost, NMS / NMS-free head | YOLO26n | YOLOv10n |
|---|---|---|
| (i) QDQ, simulated | 5.9% / **13.2%** | 7.2% / 7.8% |
| (i) QDQ, TensorRT | 5.2% / **12.0%** | 5.7% / 6.4% |
| (i) QDQ, TensorRT, 3 class output convs in float | 5.2% / 6.5% | 5.7% / 4.9% |
| (ii) TensorRT calibration | 5.0% / **9.2%** [8.1, 10.4] | 3.8% / 5.9% |
| (ii) + Ultralytics' head rule (12 convs in FP16) | 4.9% / **9.4%** [8.2, 10.6] | 3.8% / 5.9% |
| (ii) + 12 convs in FP32 | 2.6% / 5.0% [4.1, 5.9] | — |
| (ii) + 12 convs in FP16, their inputs in FP16 | 2.7% / 5.0% [4.2, 5.9] | 3.2% / 5.0% [4.1, 6.0] |

Real kernels lose a little less than simulation, and the head gap survives them. On TensorRT's own calibration the AP gap almost
disappears (YOLO26n ΔAP −3.6 vs −3.9), yet the NMS-free head still loses 4.2 pp more objects at the FP32 threshold, twice
YOLOv10n's +2.1 pp: the AP-hidden operating-point penalty of §3.1 is what survives deployment. The three-convolution fix carries
over to TensorRT (+6.8 → +1.3 pp), but Ultralytics' FP16 head rule does not change the penalty (+4.2 → +4.5 pp). The reason
is the input, not FP16: the precision constraint keeps each conv's arithmetic in FP16, but TensorRT still feeds it an INT8
activation. Keeping those inputs in FP16 as well (or constraining the convs to FP32) halves YOLO26n's objects lost on both heads and
cuts the NMS-free head's extra loss to +2.3 pp, about YOLOv10n's level, though not to zero; on YOLOv10n it moves the extra loss only from +2.1 to +1.8 pp.

The s models, with TensorRT's calibration (setting ii), give a different picture for YOLO26s:

<!-- caption: TensorRT calibration (setting ii) on the s models (500 images, 3 seeds). The last row was run on an RTX 3050; the others on the GTX 1650 Ti. -->
| objects lost, NMS / NMS-free [95% CI] | YOLO26s | YOLOv10s |
|---|---|---|
| ORT MinMax, simulated (for reference) | 2.9% / **6.5%** | 2.3% / 3.2% |
| (ii) TensorRT calibration | 7.2% [5.9, 8.7] / 7.0% [5.8, 8.2] | 2.4% [1.8, 3.1] / 3.6% [3.0, 4.3] |
| (ii) + Ultralytics' head rule | 4.9% / 5.2% | 2.4% / 3.1% |
| (ii) + 12 convs in FP16, their inputs in FP16 | 4.1% / 4.5% | 2.1% / 2.9% |
| (ii) + NMS head's class branch in FP16 (39 layers) | 3.7% [2.9, 4.7] / **6.6%** [5.4, 7.9] | — |

On YOLOv10s the small penalty of the other toolchains holds (+1.2 pp). On YOLO26s the two heads lose the same share of objects,
but not because TensorRT spares the NMS-free head: it loses as much as under ORT (7.0% vs 6.5%; change in its top-vs-runner-up score gap
−0.051 vs −0.052, the same confidence drop). What changes is the NMS head, which loses 7.2% instead of 2.9%, with its runner-up
scores falling (−0.09). So on YOLO26s TensorRT adds damage to the control head that hides the NMS-free penalty, as OpenVINO's
runtime did on a larger scale (§5). Ultralytics' rule and the input fix lower both heads' losses alike (to 4.9% / 5.2% and
4.1% / 4.5%).

We traced the NMS-head damage on a second GPU (RTX 3050, TF32 disabled so TensorRT FP32 matches ORT FP32; setting (ii) gives
7.2% / 6.6%, within the intervals above, though ΔAP is about 1 point larger on both heads; the last table row is from this
GPU). TensorRT's calibrated ranges equal ORT's MinMax ranges made symmetric, and two differences from the ORT recipe explain
the picture. First, symmetric ranges: forcing only the 12 post-SiLU activations of the one-to-many class branch to symmetric in
ORT reproduces the NMS head's loss (6.6%, runner-up −0.096). SiLU outputs are nearly one-sided, so a symmetric range leaves the
negative half of the INT8 grid almost unused. Second, fusion: TensorRT fuses each Conv with its SiLU, so the pre-activation
outputs that ORT's QDQ recipe quantizes are never quantized. Symmetric ranges plus unquantized Conv outputs reproduce
TensorRT's calibration on both heads, in simulation (7.0% / 6.5%) and as a QDQ model on TensorRT (7.1% / 7.4%). Keeping the
one-to-many class branch in FP16 under TensorRT's own calibration confirms it (last row): the NMS head recovers to 3.7%
(runner-up −0.018), the NMS-free head is unchanged, and the penalty reappears at +2.9 pp (YOLO26n: +4.2 pp). The tie on YOLO26s
was the control head being damaged, not the NMS-free head being spared.

On full val2017 (RTX 3050, setting ii, 3 seeds), YOLO26 repeats the subset results to within 0.5 pp everywhere:

<!-- caption: TensorRT calibration (setting ii) on full val2017 (5000 images, 3 seeds, RTX 3050): objects lost per head [95% CI], with the NMS-free penalty. The fix row keeps the 12 head output convolutions and the convolutions that produce their inputs in FP16 (§4). -->
| full val, objects lost NMS / NMS-free (penalty) | YOLO26n | YOLO26s |
|---|---|---|
| ORT MinMax, simulated (§3.1, for reference) | 3.5% / 8.4% (+4.9 pp) | 2.8% / 6.7% (+4.0 pp) |
| (ii) TensorRT calibration | 4.9% [4.6, 5.2] / **8.6%** [8.2, 9.0] (+3.7 pp) | 6.8% [6.5, 7.2] / 7.1% [6.8, 7.5] (+0.3 pp) |
| (ii) + 12 head convs and their inputs' producers in FP16 | 2.7% [2.5, 2.9] / 4.6% [4.3, 4.9] (+1.9 pp) | 3.6% [3.4, 3.9] / 4.4% [4.1, 4.6] (+0.8 pp) |

On YOLO26n the NMS-free head loses 3.7 pp more objects than the NMS head under TensorRT's own calibration (ΔAP −2.06 vs
−3.49), and the head fix halves both heads' losses, leaving +1.9 pp. On YOLO26s the tie holds on full val, with the NMS head
damaged as on the subset (6.8% vs 2.8% under ORT); the fix lowers both heads and leaves a small penalty whose intervals no
longer overlap (+0.8 pp). Runs: `runs/2026-12-14_phase3s-phase2-yolo26n-full_151103`, `_152720`; `…yolo26s-full_154759`,
`_160841`.

### 3.6 Other calibrators

All ORT results above use MinMax ranges. We repeated the 500-image comparison with ORT's Percentile (99.999th percentile of
|x|) and Entropy (KL divergence) calibrators, 512 images and 3 seeds each. ORT holds every calibration image's activations in
memory for these, so we stream them through ORT's own histogram code in two passes (one image in memory; calibrated ranges
identical to the in-memory path on all 248 tensors of a test set). Through `quantize_static`, ORT's Entropy defaults (128
histogram bins for 128 quantized bins) leave its search a single candidate, the full range, so it equals MinMax; we use
TensorRT's 2048 bins instead.

<!-- caption: Calibrators compared (500 images, 3 seeds unless noted): MinMax, Percentile and Entropy, and Entropy with the one-to-one class branch in FP32. -->
| | ΔAP NMS / NMS-free | objects lost, NMS / NMS-free | duplicates per image, NMS-free (FP32 → INT8) |
|---|---|---|---|
| YOLO26n MinMax | −3.48 / −4.03 | 2.9% / **8.1%** | 0.30 → 0.23 |
| YOLO26n Percentile | −1.88 / −1.83 | 2.0% / **4.9%** [4.0, 5.8] | 0.30 → 0.25 |
| YOLO26n Entropy | −3.60 / −5.03 | 8.0% / 7.8% | 0.30 → **0.81** |
| YOLOv10n MinMax | −1.50 / −1.82 | 3.9% / 4.5% | 0.27 → 0.31 |
| YOLOv10n Percentile | −0.95 / −0.96 | 2.7% / 3.3% | 0.27 → 0.30 |
| YOLOv10n Entropy | −2.25 / **−7.71** | 8.0% / 7.9% | 0.27 → **2.33** |
| YOLO26n Entropy, one-to-one class branch FP32 | −3.60 / −3.02 | 8.0% / 7.3% | 0.30 → 0.29 |
| YOLOv10n Entropy, one-to-one class branch FP32 | −2.25 / −2.12 | 8.0% / 6.8% | 0.27 → 0.32 |
| YOLO26s Entropy (seed 0 only, see text) | −5.13 / **−12.22** | 14.4% / 16.7% | 0.25 → **1.10** |
| YOLO26s Entropy, one-to-one class branch FP32 | −5.27 / −5.92 | 13.8% / 15.6% | 0.25 → 0.11 |
| YOLOv10s Entropy | −2.56 / **−5.81** | 8.3% / 8.5% | 0.19 → **1.38** |
| YOLOv10s Entropy, one-to-one class branch FP32 | −2.56 / −1.44 | 8.3% / 7.4% | 0.19 → 0.17 |

Percentile is the better calibrator, at about half of MinMax's AP loss. On YOLO26n it removes the AP gap between the heads
but not the object-loss gap (+2.8 pp, CIs apart): the AP-hidden penalty again. Entropy clips about half of each activation's
range and damages both heads alike in objects lost, but the NMS-free head fails differently: duplicates leak, most on
YOLOv10n, where its AP falls 7.7 points against 2.3 for the NMS head. The runner-up's score rises (+0.09 on YOLOv10n; ≈ 0
under MinMax), consistent with clipping capping the top logit so that neighbours reach it; without NMS, both survive. The
NMS-free penalty is therefore not a MinMax artefact, but its form depends on the calibrator: lost objects at moderate
damage, duplicates under range clipping.

Both forms have the same source. Keeping the one-to-one class branch in FP32 (the 15-conv fix of §4) under Entropy
calibration stops the leak on both models (Δ duplicates/image −0.00 [−0.07, +0.06] on YOLO26n and +0.04 [−0.01, +0.10] on
YOLOv10n, from +0.51 and +2.05), the runner-up's score no longer rises (Δ ≈ 0), and YOLOv10n's NMS-free ΔAP returns from −7.7
to −2.1, level with the NMS head. Objects lost stay at 7–8% for both heads (NMS-free 7.3% / 6.8%, NMS 8.0%): Entropy's clipping elsewhere in the network
costs both heads alike, and the class-branch fix does not address it.

The s models repeat this. On YOLOv10s, Entropy leaks +1.19 duplicates per image [+1.02, +1.36] and costs the NMS-free head
5.8 AP against 2.6 for the NMS head; with the class branch in FP32 the leak is gone (−0.03 [−0.08, +0.02]) and the NMS-free
head loses less AP than the NMS head (−1.4). On YOLO26s, plain Entropy hit our 10-AP stop rule after the first seed: the
NMS-free head lost 12.2 AP, against 5.1 for the NMS head, with +0.86 duplicates per image [+0.71, +1.04] and equal box drift
(IoU 0.93 vs 0.91). We did not run seeds 1–2 past the stop rule. With the class branch in FP32 (3 seeds) the NMS-free loss is
5.9 AP (seed 0: 5.6), duplicates fall (−0.13), and the two heads are level; the rest is Entropy damage to both heads, which
is larger on YOLO26s (14–16% of objects lost) than on any other model.

**Ultralytics' TensorRT 11 recipe.** Since version 8.4.217 (2026-11-23), Ultralytics' TensorRT 11 INT8 export quantizes
with NVIDIA ModelOpt's Entropy calibration instead of max, for higher AP (Ultralytics PR #27340). The recipe (8.4.220,
unchanged in 8.4.239) is ModelOpt's defaults: Entropy ranges, FP16 for every unquantized node, about 500 calibration images,
and the head's bare output convolutions excluded from quantization. On our two-head graph that exclusion is exactly the
12 head output convolutions of §4, so Ultralytics already ships fix 2 on this path. We reproduced the call (ModelOpt 0.49.0,
same arguments, our 512 calibration images) and built the Q/DQ models strongly typed on TensorRT 10.15, the way TensorRT 11
builds them, on the RTX 3050 (full val2017, 3 seeds).

<!-- caption: Ultralytics' TensorRT 11 INT8 recipe (ModelOpt Entropy, FP16 fallback) reproduced on TensorRT 10.15, strongly typed (full val2017, 3 seeds, RTX 3050): as shipped, and with the one-to-one class branch also excluded. TensorRT's own MinMax calibration (§3.5 setting ii) for reference. -->
| full val | ΔAP NMS / NMS-free | objects lost, NMS / NMS-free [95% CI] | duplicates per image, NMS-free (FP32 → INT8) |
|---|---|---|---|
| YOLO26n TensorRT MinMax (§3.5, for reference) | −2.06 / −3.49 | 4.9% / 8.6% | — |
| YOLO26n ModelOpt, as shipped (12 head convs in FP16) | −0.96 / **−2.21** | 2.4% / 2.9% [2.7, 3.1] | 0.32 → **0.61** |
| YOLO26n ModelOpt, + one-to-one class branch in FP16 | −0.98 / −1.04 | 2.4% / 2.4% [2.2, 2.6] | 0.32 → 0.31 |
| YOLO26s TensorRT MinMax (§3.5, for reference) | −2.65 / −3.25 | 6.8% / 7.1% | — |
| YOLO26s ModelOpt, as shipped | −0.92 / **−3.12** | 2.1% / 3.4% [3.2, 3.7] | 0.24 → **0.49** |
| YOLO26s ModelOpt, + one-to-one class branch in FP16 | −0.93 / −0.91 | 2.1% / 2.5% [2.3, 2.7] | 0.24 → 0.25 |

ModelOpt's Entropy is a much better calibrator than TensorRT's MinMax: it halves the NMS head's AP loss, YOLO26n's NMS-free
head loses 2.9% of objects instead of 8.6%, and the confidence drop of §3.1 is mostly gone. But on the NMS-free head it fails
the way Entropy fails in ORT. Duplicates double (+0.29 per image [+0.27, +0.32] on YOLO26n, +0.25 [+0.22, +0.27] on YOLO26s)
as the runner-up's score rises (+0.023 [+0.022, +0.025] and +0.022 [+0.021, +0.024]), and the NMS-free head loses 2.3× (n)
and 3.4× (s) the NMS head's AP. The NMS head gains few duplicates (+0.03 and +0.01), because NMS removes the extras. On the
500-image subset the shipped head exclusion lowered objects lost but not the leak (+0.32 with it, +0.28 without; NOTES
2026-12-14). Also excluding the one-to-one class branch (15 convolutions, `one2one_cv3`) stops the leak on both models
(−0.01 [−0.03, +0.01] and +0.01 [−0.01, +0.03]), removes the runner-up's rise (≈ 0), and brings the NMS-free head's AP loss
level with the NMS head's (YOLO26n −2.21 → −1.04 vs −0.98; YOLO26s −3.12 → −0.91 vs −0.93), with the NMS head unchanged.
This is the recipe for end-to-end TensorRT deployment, where nothing removes duplicates, so we reported it with the proposed
exclusion (ultralytics#27751). The extra exclusion costs 4% (n) and 7% (s) of latency over the shipped recipe on TensorRT
10.15; there, ModelOpt's Q/DQ graphs run about 30% slower than TensorRT's own INT8, so these are not Ultralytics' TensorRT 11
speeds (`runs/2026-12-14_latency-trt_191856`). Runs (phase2 / phase3): n shipped `runs/2026-12-15_phase2-yolo26n-full_122736`
/ `phase3s-…_124956`, n fix `_133019` / `_135142`; s shipped `phase2-yolo26s-full_125325` / `_132648`, s fix `_135501` /
`_142758`.

Finally, we ran Ultralytics' export itself on TensorRT 11.5, unmodified: `export(format="engine", quantize=8, nms=False)`
with its own calibration loader (512 train2017 images), then `val()` on full val2017. The fix row adds the one `nodes_to_exclude`
pattern. This engine has only the one-to-one head, so the reference is its FP16 export, and duplicates are counted at the FP16
engine's F1-optimal confidence.

<!-- caption: Ultralytics 8.4.220's own TensorRT INT8 export (nms=False) on TensorRT 11.5, full val2017, RTX 3050, one calibration: mAP from val(), against the FP16 export. -->
| TensorRT 11.5, as shipped | mAP (ΔmAP vs FP16) | duplicates per image (FP16 → INT8) | objects lost vs FP16 |
|---|---|---|---|
| YOLO26n INT8 | 38.55 (−1.71) | 0.32 → 0.24 | 7.1% |
| YOLO26n INT8, + one-to-one class branch excluded | 39.02 (**−1.24**) | 0.32 → 0.34 | **3.8%** |
| YOLO26s INT8 | 39.79 (**−7.92**) | 0.19 → **1.96** | 6.7% |
| YOLO26s INT8, + one-to-one class branch excluded | 46.53 (**−1.18**) | 0.19 → 0.20 | 4.6% |

On TensorRT 11 the shipped YOLO26s engine leaks ten times the FP16 duplicates (+1.77 per image [+1.72, +1.82]) and loses
7.9 mAP; with the one-to-one class branch excluded it loses 1.2 (+0.01 duplicates). YOLO26n fails in the other form: no
duplicates leak (−0.08), but it loses 7.1% of the objects the FP16 engine detects, and the exclusion halves that (3.8%) and
recovers a quarter of the mAP loss. Which form appears differs between this export and our two-head reproduction for
YOLO26n (duplicates there); we have not isolated whether the calibration loader, the graph or TensorRT 10 vs 11 decides it.
As with ORT's calibrators above, the form depends on the calibration; the source and the fix do not. Runs:
`runs/2026-12-15_ul-shipped-trt11-yolo26n_144754`, `…-yolo26s_145133` (`src/ul_shipped_check.py`, `src/ul_shipped_oppoint.py`).

Ultralytics merged the exclusion into its TensorRT 11 INT8 export (ultralytics#27775 by this paper's author, merged
2026-12-17). Ultralytics reproduced the YOLO26s result on different hardware: on an RTX PRO 6000 Blackwell with the same
settings (TensorRT 11.5.0.63, 512 calibration images, `nms=False`, `val()` on all 5000 images), its INT8 mAP50-95 went
from 44.33 to 46.13 with the exclusion (mAP50 59.60 → 62.51), and the result went into Ultralytics' TensorRT guide. The
exclusion helps on both GPUs, but by different amounts: +1.8 mAP there against +6.7 on the RTX 3050 (39.79 → 46.53), with
similar mAP after the fix (46.1 vs 46.5). The stock engine's regression therefore depends on the GPU. We have not
measured why; TensorRT builds different kernels per GPU, which is one candidate. The regression should be measured on
the target GPU, and the fix helps on both.

## 4. Three cheap fixes

1. **Mixed precision for one branch.** Keeping the one-to-one class branch (15 of 126 convolutions in YOLO26n) in FP32 removes the
   penalty on full val (objects lost 3.4% vs 3.5% for the NMS head; ΔAP −2.02, now better than the NMS head's −2.29) and on YOLO26s
   full val (extra loss +4.0 → +0.8 pp; ΔAP −2.07 vs the NMS head's −2.48). Under Entropy calibration it also stops the
   duplicate leak on all four models, and under Ultralytics' ModelOpt TensorRT recipe on YOLO26n/s (§3.6), where Ultralytics
   now ships it (ultralytics#27775).
2. **Keep the head's output convolutions in float.** Three convolutions on YOLO26n (or all twelve, matching Ultralytics' TensorRT
   rule) remove about three quarters of the extra object loss (75–79%, §3.4). They are 2.0% of a one-to-one YOLO26n's multiply-accumulates and 0.8%
   of YOLO26s's, so the speed cost is bounded by compute share plus a Q/DQ boundary per conv. Ultralytics' ONNX INT8 export
   now keeps them in float (ultralytics#27450 by this paper's author, merged 2026-11-30). Ultralytics' own full-val measurement of that change: INT8
   mAP50-95 +0.4 to +1.3 across YOLO26 n–x, and with the end-to-end head (`nms=False`), YOLO26n INT8 detections above 0.25 rise
   from 17,950 to 21,595 (FP32: 22,997). On TensorRT the fix works in FP32 inside the QDQ graph, but not as Ultralytics' FP16
   layer constraint, because TensorRT still feeds those convs INT8 inputs; pinning the inputs to FP16 makes it work (§3.5).

3. **Label-free score alignment.** Run FP32 and INT8 on unlabeled images, pair their detections by anchor and class, and fit a monotone
   (isotonic) map from INT8 to FP32 scores; then reuse the FP32 threshold. This recovers about half of YOLO26n's F1 loss (−0.031 →
   −0.015; per-tensor −0.060 → −0.031), as much as re-tuning the threshold with labels. Per-class maps overfit.

**Cost on a GPU.** Fixes 1 and 2 only make sense if INT8 is worth keeping, so we timed them where it is: TensorRT 10.15 on an
RTX 3050 Laptop GPU (INT8 tensor cores), batch 1, 640×640, inputs and outputs resident on the GPU, CUDA-event timing over 9
interleaved rounds of 200 runs. Each fix is reported as the per-round ratio to all-INT8, paired as on CPU; all engines come from
the same ONNX model and seed-0 calibration (`runs/2026-12-11_latency-trt_161151`).

<!-- caption: TensorRT 10.15 latency on an RTX 3050 Laptop GPU (batch 1, 640×640, median ms; in parentheses, the ratio to all-INT8). Head-fix rows follow §3.5 setting (ii). -->
| ms (× all-INT8) | YOLO26n | YOLO26s |
|---|---|---|
| FP32 | 5.11 (3.22×) | 12.25 (5.16×) |
| FP16 | 2.18 (1.37×) | 4.21 (1.78×) |
| all-INT8 | 1.59 | 2.36 |
| + 12 head output convs in FP16 (Ultralytics' rule) | 1.66 (1.04×) | 2.50 (1.06×) |
| + 12 head output convs and their inputs in FP16 † | 1.69 (1.06×) | 2.57 (1.09×) |
| + 12 head output convs in FP32 | 1.76 (1.11×) | 2.68 (1.13×) |

INT8 is 1.37× (n) and 1.78× (s) faster than FP16 here, and every fix keeps most of that: the variant that works on TensorRT
(†) costs 6–9% over all-INT8 and still runs 1.29× / 1.64× faster than FP16. The fixes cost more than their arithmetic (the 12
convs are at most 4.1% of the MACs): each float island adds INT8↔FP16 conversions, and the engine's reformatting layers go from 23
to 51 (n) and from 5 to 29 (s) under Ultralytics' rule. On a GPU the precision boundary, not the float math, is the cost; FP32
islands cost about twice FP16 ones. † On this GPU TensorRT has no kernel for a fused Conv+SiLU with INT8 input and forced FP16
output, so the convolutions producing those inputs also run in FP16. That keeps more in float than the §3.5 engine, and it is
at least as accurate. On full val2017 (3 seeds) it loses 2.7% / 4.6% of objects on YOLO26n (penalty +1.9 pp; all-INT8
+3.7 pp) and 3.6% / 4.4% on YOLO26s (all-INT8 6.8% / 7.1%), so the row is a measured cost/accuracy pair (§3.5, last table).

**Cost on CPU.** On our laptop CPU (Ryzen 5 4600H, ORT 1.32, real integer kernels, 1 and 4 threads), fixes 1 and 2 change latency
by −7% to +3% relative to all-INT8 (three float convs: −2.5% to +2.3%; whole branch in FP32: −7% to −2%, faster because INT8 is slow
here). This CPU has no VNNI, and INT8 is slower than FP32 on it everywhere (S8 activations, as in the study: 1.7–2.4× slower;
U8 activations, ORT's fast path: 1.3–1.7×), so it bounds the cost of the fixes only weakly; the GPU numbers above are the
relevant ones.

## 5. Limitations

- Two model families, nano and small sizes, COCO only. RF-DETR nano is reported separately (Appendix A) because it has no NMS head
  to pair with.
- Percentile and Entropy calibration (§3.6) were run on the 500-image subset only (Percentile on nano only; YOLO26s Entropy
  without the fix on one seed), and the fixes of §4 were tested under MinMax only, except the class-branch fix, also tested
  under Entropy. Ultralytics' ModelOpt recipe (§3.6) was reproduced with our calibration loader on a two-head graph, built on
  TensorRT 10.15 strongly typed; its no-exclusion arm was run on the 500-image subset only. Ultralytics' own export on
  TensorRT 11.5 was run with one calibration (no seeds) on one GPU.
- Mechanism analyses use a 500-image subset; the subset under-resolved YOLOv10n's small penalty, which full val revealed.
- OpenVINO's INT8 runtime damaged the one-to-many *box* branch (YOLO26n NMS head −13.5 AP), so it could not be used for the head
  comparison. Its ONNX frontend also mis-executed NNCF's QDQ model (AP ≈ 0). Both are recorded as toolchain effects.
- INT8 is simulated on CPU except §3.5 (TensorRT, two consumer GPUs, nano and s models, 500 images; YOLO26 also on full
  val2017 on one GPU). NPUs untested.
  Latency was measured at batch 1 on one consumer GPU (RTX 3050, TensorRT) and one non-VNNI laptop CPU; the raw-heads export
  keeps both heads, so absolute times are slightly above a deployed model's.
- Our end-to-end export uses the one-to-one head directly. Ultralytics' default export (`nms=None`) did not show the score shift
  in their measurement, so the penalty concerns end-to-end (NMS-free) deployment specifically.

## 6. Related work

**End-to-end detection relies on a score margin.** Sun et al. [2021] show that one-to-one label assignment alone does not remove
duplicates; it is the classification cost in the matching that pushes a neighbour's score below the chosen prediction's, the
*score gap*. DeFCN/POTO [Wang et al. 2021] and FCOS-PSS [Zhou et al. 2021] bring the same idea to fully convolutional detectors.
YOLOv10 [Wang et al. 2024] trains a one-to-many and a one-to-one head with consistent dual assignments and ships the one-to-one
head; YOLO26 [Jocher et al. 2026; reviewed by Sapkota et al. 2025] keeps this design, drops DFL and advertises easier INT8
deployment. Park et al. [2024] describe DETR outputs as a *specialist* strategy (one calibrated prediction per object, the rest
near zero) and argue AP and ECE miss what matters for such detectors. Our study takes these margins as the thing quantization
might break and measures them directly, inside checkpoints that also carry a one-to-many head as a control.

**Quantizing detectors.** Most work on detector PTQ and QAT optimises AP. Reg-PTQ [Ding et al. 2024] argues regression branches
are the hard part of a fully quantized detector; we find the opposite ordering for these heads, with box geometry barely affected
and the one-to-one *class* branch carrying the damage. Q-DETR [Xu et al. 2023] and AQ-DETR [2024] trace low-bit DETR loss to query
distortion and unstable matching; Fisher-aware DETR quantization [2024] shows some categories lose far more than mAP suggests.
Robustness studies of INT8 YOLO under TensorRT [2025] and across backends (*Is INT8 Portable?*, 2026) report AP and prediction
disagreement, not per-head confidence. CucumberVision [2026] documents a structural failure of NMS-free YOLO26 heads when boxes and
scores share one quantized tensor; our raw-head export avoids it by design (§2).

**Quantization changes decisions, not only accuracy.** In classification, low-confidence predictions are the first to flip after
PTQ and overconfidence can make accuracy look robust [Xia et al. 2021]; accuracy can stay level while many individual answers
change [Dutta et al. 2024], and these flips are systematic rather than random [Bouguerra et al. 2026]. Reduced precision also shifts
calibration [Gu et al. 2026]. Top-line metrics can hide damage concentrated in a subset [Hooker et al. 2019, 2020]. For retrieval,
a top-1 result survives quantization only when its score gap exceeds the rounding error [2026]. Our operating-point analysis (P5)
is the detection analogue: AP changes little while objects drop below a fixed threshold.

**Detector calibration.** We follow Kuzucu et al. [2024] in measuring calibration at a model-specific operating threshold with
LaECE₀ and LRP, rather than D-ECE over all detections [Küppers et al. 2020], and use their finding that post-hoc isotonic
regression is a strong baseline. Our label-free alignment differs in fitting the map from INT8 to FP32 scores on unlabeled images,
a relative of histogram-matching threshold transfer [RoyChowdhury et al. 2019] and of data-free bias correction [Nagel et al. 2019].
TIDE [Bolya et al. 2020] supplies the duplicate-error measure used for P2.

**Practitioner reports on YOLO26 INT8.** The closest prior evidence is not a paper. Ultralytics issue #24668 reports that YOLO26's
INT8 F1 peak moves from confidence 0.33 to 0.09 while mAP stays healthy, and maintainers attribute it to "confidence
compression". Ultralytics PR #25020 keeps the final Sigmoid out of TensorRT INT8 for this reason. Model cards from Synaptics
(tied duplicate boxes from saturated INT8 outputs) and EdgeFirst (end-to-end INT8 collapse on some NPUs) describe related
symptoms without a controlled comparison. Ultralytics' Hailo guide notes that quantization shifts YOLO26 scores down by about
0.05 and advises lowering the threshold, and its end-to-end guide lists formats that silently fall back to the one-to-many head.
Ultralytics PR #27520 removes duplicates that reduced-precision exports with embedded NMS produce through a different mechanism
(precision loss in the per-class box offset), not the one studied here. Our contribution relative to these reports is a paired measurement against the
same checkpoint's NMS head, a contrast with YOLOv10, and the finding that the shift builds up in the one-to-one class branch's
convolutions upstream of the Sigmoid, so excluding the Sigmoid alone does not remove it (§3.4). The ONNX fix in §4 was
contributed to Ultralytics by this paper's author (ultralytics#27450).

## 7. Reproducibility

Code and run metadata: this repository. Every number cites a `runs/` directory; milestone tags pin the code (`full-val`, `cls-branch`,
`margin-analysis`, `toolchains`, `cls-branch-s`, `out-float`, `headline-figure`, `latency-fixes`, `tensorrt`, `trt-headrule`, `calib-methods`, `entropy-clsbranch`, `entropy-clsbranch-s`, `trt-s`, `trt-trace-26s`, `trt-latency`, `trt-fullval`, `modelopt-fullval`, `modelopt-trt11`). Prediction dumps are kept locally (59 GB) and can be
regenerated with `src/phase2.py`; all metrics are recomputable from them with `src/phase3.py` / `src/phase3_stream.py`.

## Appendix A. RF-DETR nano

RF-DETR [Robinson et al. 2026] is NMS-free by design (one-to-one matching in a DETR decoder), but its checkpoint has no NMS head, so
there is no paired control. Same INT8 recipe (ORT MinMax-512, S8/S8 per-channel, Conv/Gemm/MatMul, 3 seeds, simulated), RF-DETR's own
preprocessing (plain resize to 384, ImageNet normalisation) and post-processing (sigmoid, top-300 over query × class), 500-image subset
(`runs/2026-11-30_rfdetr-nano-subset500_134236`, `src/rfdetr_appendix.py`).

<!-- caption: RF-DETR nano under the same INT8 recipe (500 images, 3 seeds). -->
| RF-DETR nano | value |
|---|---|
| AP FP32 → INT8 | 49.0 → 45.3 (ΔAP −3.7) |
| ΔF1 at the FP32 threshold (0.39) | −0.027 [−0.037, −0.016] |
| ΔF1 at INT8's own threshold (0.37–0.39) | −0.025 |
| objects lost at the FP32 threshold | 6.2% [5.2, 7.3] |
| median logit shift of the detection matched to each confident GT | −0.17 |

INT8 costs RF-DETR accuracy, but not through a confidence shift: re-tuning the threshold recovers almost nothing, the optimal threshold
barely moves, and the matched detections' confidence drops about as little as the YOLO NMS heads' (−0.06 to −0.28). The
YOLO26 penalty is therefore not a property of one-to-one assignment as such. (The shift here is measured per matched GT, since DETR
queries cannot be paired by anchor; it is comparable to, not identical with, the anchor-based shift in §3.3.)

## References

Links as checked in NOTES.md (§8 re-checks, 2026-11-28; re-checked 2026-12-04). Venues marked "arXiv" are not yet confirmed.

- Bolya et al. 2020, TIDE (ECCV). arXiv 2008.08115
- Bouguerra et al. 2026, Quantization-Induced Flips Are Not Random (NeurIPS). neurips.cc/virtual/2026/poster/151104
- CucumberVision 2026. arXiv 2611.09490
- Ding et al. 2024, Reg-PTQ (CVPR).
- Dutta et al. 2024, Accuracy is Not All You Need (NeurIPS). arXiv 2407.09141
- EdgeFirst yolo26-det model card. huggingface.co/EdgeFirst/yolo26-det
- Fisher-aware Quantization for DETR 2024 (WANT@ICML). arXiv 2407.03442
- Gu et al. 2026, Precision-Induced Miscalibration (ICML, PMLR v306).
- Hooker et al. 2019, What Do Compressed DNNs Forget? arXiv 1911.05248; 2020, Characterising Bias in Compressed Models. arXiv 2010.03058
- Jocher et al. 2026, Ultralytics YOLO26: Unified Real-Time End-to-End Vision Models. arXiv 2606.03748
- *Is INT8 Portable?* 2026. arXiv 2609.16085
- Küppers et al. 2020, Multivariate Confidence Calibration for Object Detection (CVPR Workshops, SAIAD). arXiv 2004.13546
- Kuzucu, Oksuz et al. 2024, On Calibration of Object Detectors (ECCV). arXiv 2405.20459
- Nagel et al. 2019, Data-Free Quantization (ICCV). arXiv 1906.04721
- Park, Sobolewski, Azizan 2024, Uncertainty Quantification in Detection Transformers: Object-Level Calibration and Image-Level Reliability. arXiv 2412.01782
- Q-DETR 2023. arXiv 2304.00253 · AQ-DETR 2024 (AAAI).
- Quantization Robustness to Input Degradations (YOLO, TensorRT) 2025. arXiv 2508.19600
- RoyChowdhury et al. 2019, threshold transfer by histogram matching (CVPR). arXiv 1904.07305
- Sapkota et al. 2025, YOLO26 review. arXiv 2509.25164
- Sun et al. 2021, What Makes for End-to-End Object Detection? (ICML). arXiv 2012.05780
- Synaptics yolov26n_od model card. huggingface.co/Synaptics/yolov26n_od
- The Undetected Damage of Quantization on Retrieval 2026. arXiv 2609.24322
- Ultralytics issues #24668, #27751; PRs #25020, #27340, #27450, #27520, #27775; Hailo and end-to-end detection guides (docs.ultralytics.com). github.com/ultralytics/ultralytics
- Wang et al. 2021, DeFCN/POTO (CVPR).
- Wang et al. 2024, YOLOv10 (NeurIPS). arXiv 2405.14458
- Xia et al. 2021, Dilemma between Confidence and Calibration in Quantized NNs (NeurIPS Workshop, ICBINB). arXiv 2111.08163
- Robinson et al. 2026, RF-DETR (ICLR). arXiv 2511.09554
- Zhou et al. 2021, FCOS-PSS. arXiv 2101.11782
