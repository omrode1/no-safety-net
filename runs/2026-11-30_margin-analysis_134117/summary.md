# Margin × shift: why is the P5 penalty YOLO26n-specific?

FP32 true positives kept at the FP32 F1-optimal threshold (split A → split B). margin = logit(score) − logit(t); shift = INT8 − FP32 logit at the same anchor/class (3 seeds). Predicted loss = share with margin + shift < 0.

| setting | head | t | TPs | median margin | share margin < 0.5 | median shift | predicted loss | observed objects lost |
|---|---|---|---|---|---|---|---|---|
| yolo26n MinMax-512 keep-FP32 headout | NMS | 0.23 | 983 | 1.92 | 10.6 [8.5, 12.8]% | -0.15 | 7.7 [6.2, 9.3]% | 5.2% |
| yolo26n MinMax-512 keep-FP32 headout | NMS-free | 0.19 | 992 | 2.25 | 9.5 [7.6, 11.3]% | -0.27 | 16.7 [14.7, 18.8]% | 5.9% |
| yolo26n MinMax-512 keep-FP32 o2oclsout | NMS | 0.23 | 983 | 1.92 | 10.6 [8.5, 12.8]% | -0.28 | 8.2 [6.8, 9.9]% | 5.3% |
| yolo26n MinMax-512 keep-FP32 o2oclsout | NMS-free | 0.19 | 992 | 2.25 | 9.5 [7.6, 11.3]% | -0.27 | 16.7 [14.7, 18.8]% | 5.8% |
| yolov10n MinMax-512 keep-FP32 headout | NMS | 0.28 | 910 | 1.77 | 13.4 [11.1, 15.3]% | -0.16 | 9.2 [7.3, 11.0]% | 7.1% |
| yolov10n MinMax-512 keep-FP32 headout | NMS-free | 0.20 | 925 | 2.08 | 10.3 [8.0, 12.6]% | -0.21 | 18.0 [15.8, 20.5]% | 9.2% |
| yolov10n MinMax-512 keep-FP32 o2oclsout | NMS | 0.28 | 910 | 1.77 | 13.4 [11.1, 15.3]% | -0.17 | 9.6 [7.7, 11.4]% | 7.3% |
| yolov10n MinMax-512 keep-FP32 o2oclsout | NMS-free | 0.20 | 925 | 2.08 | 10.3 [8.0, 12.6]% | -0.21 | 18.0 [15.8, 20.5]% | 9.2% |

## Counterfactual swap, NMS-free head: predicted loss (%) with margins of row × shifts of column

| margins \ shifts | yolo26n MinMax-512 keep-FP32 headout | yolo26n MinMax-512 keep-FP32 o2oclsout | yolov10n MinMax-512 keep-FP32 headout | yolov10n MinMax-512 keep-FP32 o2oclsout |
|---|---|---|---|---|
| yolo26n MinMax-512 keep-FP32 headout | 15.7 | 15.7 | 15.3 | 15.3 |
| yolo26n MinMax-512 keep-FP32 o2oclsout | 15.7 | 15.7 | 15.3 | 15.3 |
| yolov10n MinMax-512 keep-FP32 headout | 16.6 | 16.6 | 16.0 | 16.0 |
| yolov10n MinMax-512 keep-FP32 o2oclsout | 16.6 | 16.6 | 16.0 | 16.0 |

## Counterfactual swap, NMS head: predicted loss (%) with margins of row × shifts of column

| margins \ shifts | yolo26n MinMax-512 keep-FP32 headout | yolo26n MinMax-512 keep-FP32 o2oclsout | yolov10n MinMax-512 keep-FP32 headout | yolov10n MinMax-512 keep-FP32 o2oclsout |
|---|---|---|---|---|
| yolo26n MinMax-512 keep-FP32 headout | 6.3 | 9.5 | 6.5 | 6.7 |
| yolo26n MinMax-512 keep-FP32 o2oclsout | 6.3 | 9.5 | 6.5 | 6.7 |
| yolov10n MinMax-512 keep-FP32 headout | 7.7 | 11.3 | 7.9 | 8.1 |
| yolov10n MinMax-512 keep-FP32 o2oclsout | 7.7 | 11.3 | 7.9 | 8.1 |
