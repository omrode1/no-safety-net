# Margin × shift: why is the P5 penalty YOLO26n-specific?

FP32 true positives kept at the FP32 F1-optimal threshold (split A → split B). margin = logit(score) − logit(t); shift = INT8 − FP32 logit at the same anchor/class (3 seeds). Predicted loss = share with margin + shift < 0.

| setting | head | t | TPs | median margin | share margin < 0.5 | median shift | predicted loss | observed objects lost |
|---|---|---|---|---|---|---|---|---|
| yolo26s MinMax-512 | NMS | 0.29 | 1135 | 2.07 | 10.1 [8.2, 12.2]% | -0.08 | 7.7 [6.3, 9.3]% | 3.7% |
| yolo26s MinMax-512 | NMS-free | 0.25 | 1117 | 2.32 | 9.9 [7.9, 12.1]% | -0.56 | 18.4 [16.4, 20.6]% | 8.2% |
| yolo26s MinMax-512 keep-FP32 o2ocls | NMS | 0.29 | 1135 | 2.07 | 10.1 [8.2, 12.2]% | -0.08 | 7.7 [6.3, 9.3]% | 3.7% |
| yolo26s MinMax-512 keep-FP32 o2ocls | NMS-free | 0.25 | 1117 | 2.32 | 9.9 [7.9, 12.1]% | -0.07 | 14.9 [13.0, 16.8]% | 4.8% |

## Counterfactual swap, NMS-free head: predicted loss (%) with margins of row × shifts of column

| margins \ shifts | yolo26s MinMax-512 | yolo26s MinMax-512 keep-FP32 o2ocls |
|---|---|---|
| yolo26s MinMax-512 | 19.7 | 13.2 |
| yolo26s MinMax-512 keep-FP32 o2ocls | 19.7 | 13.2 |

## Counterfactual swap, NMS head: predicted loss (%) with margins of row × shifts of column

| margins \ shifts | yolo26s MinMax-512 | yolo26s MinMax-512 keep-FP32 o2ocls |
|---|---|---|
| yolo26s MinMax-512 | 6.3 | 6.3 |
| yolo26s MinMax-512 keep-FP32 o2ocls | 6.3 | 6.3 |
