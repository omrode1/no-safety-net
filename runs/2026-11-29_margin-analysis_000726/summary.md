# Margin × shift: why is the P5 penalty YOLO26n-specific?

FP32 true positives kept at the FP32 F1-optimal threshold (split A → split B). margin = logit(score) − logit(t); shift = INT8 − FP32 logit at the same anchor/class (3 seeds). Predicted loss = share with margin + shift < 0.

| setting | head | t | TPs | median margin | share margin < 0.5 | median shift | predicted loss | observed objects lost |
|---|---|---|---|---|---|---|---|---|
| yolo26n MinMax-512 | NMS | 0.23 | 983 | 1.92 | 10.6 [8.5, 12.8]% | -0.28 | 8.2 [6.8, 9.9]% | 5.3% |
| yolo26n MinMax-512 | NMS-free | 0.19 | 992 | 2.25 | 9.5 [7.6, 11.3]% | -0.66 | 24.0 [21.3, 26.8]% | 11.1% |
| yolov10n MinMax-512 | NMS | 0.28 | 910 | 1.77 | 13.4 [11.1, 15.3]% | -0.17 | 9.6 [7.7, 11.4]% | 7.3% |
| yolov10n MinMax-512 | NMS-free | 0.20 | 925 | 2.08 | 10.3 [8.0, 12.6]% | -0.27 | 18.4 [16.0, 20.9]% | 9.3% |
| yolo26n MinMax-512 keep-FP32 o2ocls | NMS | 0.23 | 983 | 1.92 | 10.6 [8.5, 12.8]% | -0.28 | 8.2 [6.8, 9.9]% | 5.3% |
| yolo26n MinMax-512 keep-FP32 o2ocls | NMS-free | 0.19 | 992 | 2.25 | 9.5 [7.6, 11.3]% | -0.13 | 15.3 [13.5, 17.3]% | 5.4% |
| yolo26n MinMax-512 keep-FP32 o2mcls | NMS | 0.23 | 983 | 1.92 | 10.6 [8.5, 12.8]% | -0.10 | 7.0 [5.6, 8.6]% | 5.3% |
| yolo26n MinMax-512 keep-FP32 o2mcls | NMS-free | 0.19 | 992 | 2.25 | 9.5 [7.6, 11.3]% | -0.66 | 24.0 [21.3, 26.8]% | 11.1% |
| yolov10n MinMax-512 keep-FP32 o2ocls | NMS | 0.28 | 910 | 1.77 | 13.4 [11.1, 15.3]% | -0.17 | 9.6 [7.7, 11.4]% | 7.3% |
| yolov10n MinMax-512 keep-FP32 o2ocls | NMS-free | 0.20 | 925 | 2.08 | 10.3 [8.0, 12.6]% | -0.14 | 17.2 [14.9, 19.7]% | 8.3% |
| yolov10n MinMax-512 keep-FP32 o2mcls | NMS | 0.28 | 910 | 1.77 | 13.4 [11.1, 15.3]% | -0.11 | 8.6 [6.7, 10.4]% | 7.0% |
| yolov10n MinMax-512 keep-FP32 o2mcls | NMS-free | 0.20 | 925 | 2.08 | 10.3 [8.0, 12.6]% | -0.27 | 18.4 [16.0, 20.9]% | 9.3% |

## Counterfactual swap, NMS-free head: predicted loss (%) with margins of row × shifts of column

| margins \ shifts | yolo26n MinMax-512 | yolov10n MinMax-512 | yolo26n MinMax-512 keep-FP32 o2ocls | yolo26n MinMax-512 keep-FP32 o2mcls | yolov10n MinMax-512 keep-FP32 o2ocls | yolov10n MinMax-512 keep-FP32 o2mcls |
|---|---|---|---|---|---|---|
| yolo26n MinMax-512 | 21.7 | 16.1 | 13.5 | 21.7 | 14.3 | 16.1 |
| yolov10n MinMax-512 | 23.2 | 16.9 | 14.0 | 23.2 | 14.9 | 16.9 |
| yolo26n MinMax-512 keep-FP32 o2ocls | 21.7 | 16.1 | 13.5 | 21.7 | 14.3 | 16.1 |
| yolo26n MinMax-512 keep-FP32 o2mcls | 21.7 | 16.1 | 13.5 | 21.7 | 14.3 | 16.1 |
| yolov10n MinMax-512 keep-FP32 o2ocls | 23.2 | 16.9 | 14.0 | 23.2 | 14.9 | 16.9 |
| yolov10n MinMax-512 keep-FP32 o2mcls | 23.2 | 16.9 | 14.0 | 23.2 | 14.9 | 16.9 |

## Counterfactual swap, NMS head: predicted loss (%) with margins of row × shifts of column

| margins \ shifts | yolo26n MinMax-512 | yolov10n MinMax-512 | yolo26n MinMax-512 keep-FP32 o2ocls | yolo26n MinMax-512 keep-FP32 o2mcls | yolov10n MinMax-512 keep-FP32 o2ocls | yolov10n MinMax-512 keep-FP32 o2mcls |
|---|---|---|---|---|---|---|
| yolo26n MinMax-512 | 9.5 | 6.7 | 9.5 | 5.1 | 6.7 | 5.6 |
| yolov10n MinMax-512 | 11.3 | 8.1 | 11.3 | 6.3 | 8.1 | 6.7 |
| yolo26n MinMax-512 keep-FP32 o2ocls | 9.5 | 6.7 | 9.5 | 5.1 | 6.7 | 5.6 |
| yolo26n MinMax-512 keep-FP32 o2mcls | 9.5 | 6.7 | 9.5 | 5.1 | 6.7 | 5.6 |
| yolov10n MinMax-512 keep-FP32 o2ocls | 11.3 | 8.1 | 11.3 | 6.3 | 8.1 | 6.7 |
| yolov10n MinMax-512 keep-FP32 o2mcls | 11.3 | 8.1 | 11.3 | 6.3 | 8.1 | 6.7 |
