# INT8 Quantization Hits the One-to-One Head

**A paired study of NMS-free detectors (YOLO26, YOLOv10) under INT8 post-training quantization.**

📄 **Paper:** [preprint on Zenodo](https://doi.org/10.5281/zenodo.25417219) · [latest PDF](https://github.com/omrode1/no-safety-net/releases/latest) ·
source [`paper/draft.md`](paper/draft.md) · LaTeX [`paper/latex/`](paper/latex/)

Paper [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25417219.svg)](https://doi.org/10.5281/zenodo.25417219) ·
Code [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25417092.svg)](https://doi.org/10.5281/zenodo.25417092)

End-to-end detectors replace non-maximum suppression (NMS) with a *one-to-one* head, which must keep each object's top
prediction above its neighbours. Their checkpoints also carry the *one-to-many* head used in training. That head gives a
built-in control: one backbone, quantized once, feeding both heads. This repository uses that pairing to measure what INT8
does to the NMS-free head that AP does not show.

![Objects lost per head at the FP32-tuned threshold, per setting](runs/2026-11-30_figures-headline_191102/headline.png)

## Findings

- **INT8 shifts the NMS-free head's confidence, not its boxes.** INT8 lowers the one-to-one head's class logits 3.5–8× more
  than the one-to-many head's, under two PTQ algorithms (ONNX Runtime MinMax, NNCF). Box geometry is damaged equally.
- **AP hides it.** At a confidence threshold tuned on FP32, YOLO26n's NMS-free head loses **8.4%** of the objects FP32
  found, against 3.5% for the NMS head. Its AP loss is only 1.7× larger.
- **Where it comes from, and a fix.** The bias builds up in the one-to-one class branch's convolutions, upstream of the
  Sigmoid. Keeping those 15 of 126 convolutions in FP32 removes it. Keeping only the head's output convolutions in float
  removes about three quarters of it. That change is now in Ultralytics' ONNX INT8 export
  ([ultralytics#27450](https://github.com/ultralytics/ultralytics/pull/27450)).
- **It survives real kernels.** On TensorRT (full val2017, RTX 3050), YOLO26n's NMS-free head still loses
  3.7 pp more objects than the NMS head. The head fix halves both heads' losses. On an RTX 3050 it costs 6–9% of INT8
  latency, and INT8 stays 1.3–1.6× faster than FP16.

Full val2017 (5000 images), 3 calibration seeds, ONNX Runtime MinMax INT8:

| objects lost at the FP32 threshold | NMS head | NMS-free head | ΔAP NMS / NMS-free |
|---|---|---|---|
| YOLO26n | 3.5% | **8.4%** | −2.29 / −3.96 |
| YOLO26n, one-to-one class branch in FP32 | 3.5% | 3.4% | −2.29 / −2.02 |
| YOLO26s | 2.8% | **6.7%** | −2.48 / −3.01 |
| YOLOv10n | 3.4% | 4.8% | −1.35 / −1.71 |
| YOLOv10s | 2.3% | 3.4% | −0.79 / −0.92 |

The paper covers the rest: the Entropy and Percentile calibrators (under Entropy the same branch lets duplicates through),
the TensorRT trace, CPU and GPU latency, label-free score alignment, an RF-DETR appendix, and the limits of all of these.

## Every number has a source

- Each experiment writes a new, never-overwritten `runs/<date>_<name>_<time>/` directory. It holds the config, the exact
  package versions and git hash, the per-step records and `metrics.json`. The paper cites these directories.
- Raw predictions stay local (gitignored; tens of GB). Every metric can be recomputed from them without running a model.
- Milestone tags (`full-val`, `cls-branch`, `tensorrt`, `trt-fullval`, `writeup-v1.0-rc4`, …) pin the code behind each result.
- [`NOTES.md`](NOTES.md) is the lab log: every decision, surprise and dead end, with the command that produced it.
- The predictions were written down before the experiments ([`START_HERE.md`](START_HERE.md) §1). Refuted ones are
  reported as refuted (paper §3.2).
- The metrics in [`src/metrics/`](src/metrics/) have hand-checkable known-answer tests in [`tests/`](tests/), run by CI.

## Reproduce

Python 3.12, CUDA 12.6 wheels; any CUDA GPU for TensorRT. Results were produced on a Windows laptop (GTX 1650 Ti) and a
Linux laptop (RTX 3050).

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.lock --extra-index-url https://download.pytorch.org/whl/cu126
pip install --no-deps tensorrt-cu12==10.15.1.29 tensorrt-cu12-libs==10.15.1.29 tensorrt-cu12-bindings==10.15.1.29

python src/fetch_data.py                                   # COCO val2017 + a fixed 1024-image calibration pool
python -m src.phase0_sanity --weights yolo26n.pt           # decode/ONNX parity and FP32 AP of both heads
python -m src.phase2 --weights yolo26n.pt --split full --exec emu --no-fp16   # quantize (3 seeds) and dump predictions
python -m src.phase3_stream --source runs/<phase2 run dir> # P1–P5 metrics with paired bootstrap CIs
python -m src.figures                                      # the headline figure
```

TensorRT runs: `python -m src.phase2 ... --exec trt --quantizer trt` (see [`scripts/run_trt_fullval.sh`](scripts/run_trt_fullval.sh)).
GPU latency: `python -m src.latency_trt`. Each script in [`scripts/`](scripts/) is the exact queue behind one result.
Tests: `pip install -r requirements-test.txt && pytest tests`.

## Layout

| | |
|---|---|
| [`src/`](src/) | export with both heads' raw outputs (`rawhead.py`), quantization (`quantize.py`, `quantize_nncf.py`, `trt.py`), prediction dumps (`dump.py`), decode (`decode.py`), metrics (`metrics/`, `phase3*.py`) |
| [`scripts/`](scripts/) | the run queues, one per experiment |
| [`runs/`](runs/) | run metadata and metrics (no predictions or weights) |
| [`paper/`](paper/) | the paper: markdown source, HTML→PDF and LaTeX/arXiv builds |
| [`upstream/`](upstream/) | minimal repros of two ONNX Runtime calibration bugs found along the way ([microsoft/onnxruntime#34523](https://github.com/microsoft/onnxruntime/issues/34523); the MinMax one is fixed by open PR [#32577](https://github.com/microsoft/onnxruntime/pull/32577)) |
| [`RESULTS.md`](RESULTS.md) | the prediction-by-prediction summary as of 2026-12-01 (the paper is current) |

## Citation

Please cite the paper (preprint on Zenodo; the arXiv version will be added when it is posted):

```bibtex
@misc{rode2026int8oneone,
  author       = {Rode, Om},
  title        = {{INT8} Quantization Hits the One-to-One Head: A Paired Study of {NMS}-Free Detectors},
  year         = {2026},
  howpublished = {Preprint, Zenodo},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25417219},
  url          = {https://doi.org/10.5281/zenodo.25417219}
}
```

To cite the code itself (each `writeup-v*` release is archived on Zenodo; this DOI points to the latest):

```bibtex
@software{rode2026nosafetynet,
  author    = {Rode, Om},
  title     = {no-safety-net: code and run metadata for "{INT8} Quantization Hits the One-to-One Head"},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25417092},
  url       = {https://github.com/omrode1/no-safety-net}
}
```

## License

Code: [MIT](LICENSE). The paper (Zenodo preprint) is [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
