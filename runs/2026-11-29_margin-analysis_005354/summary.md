# Margin × shift: why is the P5 penalty YOLO26n-specific?

FP32 true positives kept at the FP32 F1-optimal threshold (split A → split B). margin = logit(score) − logit(t); shift = INT8 − FP32 logit at the same anchor/class (3 seeds). Predicted loss = share with margin + shift < 0.

| setting | head | t | TPs | median margin | share margin < 0.5 | median shift | predicted loss | observed objects lost |
|---|---|---|---|---|---|---|---|---|
| yolo26n MinMax-512 | NMS | 0.23 | 983 | 1.92 | 10.6 [8.5, 12.8]% | -0.28 | 8.2 [6.8, 9.9]% | 5.3% |
| yolo26n MinMax-512 | NMS-free | 0.19 | 992 | 2.25 | 9.5 [7.6, 11.3]% | -0.66 | 24.0 [21.3, 26.8]% | 11.1% |
| yolov10n MinMax-512 | NMS | 0.28 | 910 | 1.77 | 13.4 [11.1, 15.3]% | -0.17 | 9.6 [7.7, 11.4]% | 7.3% |
| yolov10n MinMax-512 | NMS-free | 0.20 | 925 | 2.08 | 10.3 [8.0, 12.6]% | -0.27 | 18.4 [16.0, 20.9]% | 9.3% |
| yolov10s MinMax-512 | NMS | 0.28 | 1086 | 2.18 | 9.4 [7.4, 11.4]% | -0.06 | 4.5 [3.4, 5.9]% | 3.7% |
| yolov10s MinMax-512 | NMS-free | 0.26 | 1044 | 2.41 | 9.0 [7.0, 11.0]% | -0.20 | 10.9 [9.5, 12.3]% | 5.2% |
| yolo26s MinMax-512 | NMS | 0.29 | 1135 | 2.07 | 10.1 [8.2, 12.2]% | -0.08 | 7.7 [6.3, 9.3]% | 3.7% |
| yolo26s MinMax-512 | NMS-free | 0.25 | 1117 | 2.32 | 9.9 [7.9, 12.1]% | -0.56 | 18.4 [16.4, 20.6]% | 8.2% |

## Counterfactual swap, NMS-free head: predicted loss (%) with margins of row × shifts of column

| margins \ shifts | yolo26n MinMax-512 | yolov10n MinMax-512 | yolov10s MinMax-512 | yolo26s MinMax-512 |
|---|---|---|---|---|
| yolo26n MinMax-512 | 21.7 | 16.1 | 10.1 | 19.8 |
| yolov10n MinMax-512 | 23.2 | 16.9 | 10.8 | 21.2 |
| yolov10s MinMax-512 | 20.6 | 15.5 | 9.7 | 18.9 |
| yolo26s MinMax-512 | 21.4 | 16.0 | 10.1 | 19.7 |

## Counterfactual swap, NMS head: predicted loss (%) with margins of row × shifts of column

| margins \ shifts | yolo26n MinMax-512 | yolov10n MinMax-512 | yolov10s MinMax-512 | yolo26s MinMax-512 |
|---|---|---|---|---|
| yolo26n MinMax-512 | 9.5 | 6.7 | 3.6 | 6.3 |
| yolov10n MinMax-512 | 11.3 | 8.1 | 4.6 | 7.5 |
| yolov10s MinMax-512 | 8.5 | 6.2 | 3.5 | 5.8 |
| yolo26s MinMax-512 | 9.4 | 6.7 | 3.8 | 6.3 |
