# arXiv submission: form fields

Source upload: `paper/arxiv.tar.gz`, from `python paper/md2tex.py --arxiv` (main.tex + main.bbl + figures; arXiv compiles
it with pdfLaTeX; the archive was checked to compile on its own, without BibTeX). Paste the fields below into the form.

**Title**
INT8 Quantization Hits the One-to-One Head: A Paired Study of NMS-Free Detectors

**Authors**
Om Rode

**Primary category:** cs.CV (Computer Vision and Pattern Recognition)
**Cross-list:** cs.LG (Machine Learning)

**Comments**
9 pages, 1 figure, 7 tables. Code, run metadata and every number's source: https://github.com/omrode1/no-safety-net

**License:** your choice on the form. CC BY 4.0 lets others reuse the paper with attribution; the arXiv default
licence only lets arXiv distribute it.

**Abstract** (plain text, 1797 of 1920 characters; arXiv metadata takes ASCII most reliably)

End-to-end detectors such as YOLOv10 and YOLO26 replace non-maximum suppression (NMS) with a one-to-one head that must keep each object's top prediction above its neighbours. Their checkpoints also carry the one-to-many head used in training, which gives a paired control: one backbone, quantized once, feeding both heads. We use it to measure how INT8 post-training quantization (PTQ) affects the NMS-free head, on COCO val2017, for YOLO26 and YOLOv10 at nano and small size, with three calibration seeds. INT8 lowers the one-to-one head's class logits 3.5-8x more than the one-to-many head's, under two PTQ algorithms (ONNX Runtime MinMax, NNCF), while box geometry is damaged equally. AP largely hides the cost: at a confidence threshold tuned on FP32, YOLO26n's NMS-free head loses 8.4% of the objects FP32 found, against 3.5% for the NMS head, for an AP loss only 1.7x larger (YOLO26s: 6.7% vs 2.8%; YOLOv10 about a third as much). The bias builds up in the one-to-one class branch's convolutions, upstream of the Sigmoid; keeping those 15 of 126 convolutions in FP32 removes it. Under Entropy calibration the same branch fails differently, letting duplicate detections through (up to +2 per image), and the same fix stops that on all four models; Ultralytics' current TensorRT INT8 export (ModelOpt Entropy) leaks duplicates on YOLO26's NMS-free head (YOLO26s on TensorRT 11: -7.9 mAP), and the fix stops that too (-1.2). On a GPU with TensorRT the penalty persists for YOLO26n and YOLOv10 but not as a gap between heads on YOLO26s, where TensorRT's symmetric calibration damages the NMS head's class branch; keeping that branch in FP16 restores the penalty there too. On an RTX 3050 the head fix that works under TensorRT costs 6-9% of INT8 latency and keeps INT8 1.3-1.6x faster than FP16.

**Before submitting**
- First arXiv submission in cs.CV may need an endorsement from an existing cs.CV author (arXiv tells you on the form).
- The paper's date line still reads "Draft v1.0-rc4"; change it in `paper/draft.md` and re-run `--arxiv` if the posted
  version should not say draft.
