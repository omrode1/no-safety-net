# Headline: objects lost at the FP32 threshold, per head

![headline](headline.png)

| setting | seeds | ΔAP NMS / NMS-free | objects lost NMS | objects lost NMS-free | penalty | confident-TP shift NMS / NMS-free |
|---|---|---|---|---|---|---|
| YOLO26n · full val | 3 | -2.29 / -3.96 | 3.5% [3.2, 3.7] | 8.4% [7.9, 8.8] | +4.9 pp | -0.28 / -0.66 |
| YOLO26n · full val · o2o-cls FP32 | 3 | -2.29 / -2.02 | 3.5% [3.2, 3.7] | 3.4% [3.2, 3.6] | -0.1 pp | -0.28 / -0.13 |
| YOLO26n · NNCF | 3 | -2.33 / -2.11 | 1.7% [1.2, 2.2] | 5.2% [4.3, 6.2] | +3.5 pp | -0.10 / -0.48 |
| YOLO26s · full val | 3 | -2.48 / -3.01 | 2.8% [2.6, 3.0] | 6.7% [6.4, 7.1] | +4.0 pp | -0.08 / -0.56 |
| YOLO26s · full val · o2o-cls FP32 | 3 | -2.48 / -2.07 | 2.8% [2.6, 3.0] | 3.5% [3.3, 3.8] | +0.8 pp | -0.08 / -0.07 |
| YOLOv10n · full val | 3 | -1.35 / -1.71 | 3.4% [3.1, 3.6] | 4.8% [4.5, 5.0] | +1.4 pp | -0.17 / -0.27 |
| YOLOv10n · NNCF | 3 | -0.53 / -0.68 | 2.3% [1.6, 3.2] | 2.8% [2.1, 3.7] | +0.5 pp | -0.08 / -0.16 |
| YOLOv10s · full val | 3 | -0.79 / -0.92 | 2.3% [2.1, 2.4] | 3.4% [3.2, 3.6] | +1.2 pp | -0.06 / -0.20 |
