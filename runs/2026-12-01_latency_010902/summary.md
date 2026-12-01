# CPU latency of the mixed-precision fixes

ORT 1.32.0 CPU, graph optimisations on, 7 interleaved rounds x 50 runs.
ms = median over rounds of each round's median; 'vs INT8' = median per-round ratio [min, max].

## YOLO26n, S8 activations, 1 thread(s)

| model | float convs | ms | vs all-INT8 |
|---|---|---|---|
| fp32 | 126 | 88.8 | 0.535 [0.532, 0.536] |
| int8 | 0 | 166.1 | 1.000 [1.000, 1.000] |
| o2oclsout | 3 | 165.1 | 0.994 [0.992, 0.995] |
| headout | 12 | 167.9 | 1.012 [1.008, 1.012] |
| o2ocls | 15 | 159.0 | 0.958 [0.950, 0.966] |

## YOLO26n, S8 activations, 4 thread(s)

| model | float convs | ms | vs all-INT8 |
|---|---|---|---|
| fp32 | 126 | 41.9 | 0.419 [0.410, 0.429] |
| int8 | 0 | 99.9 | 1.000 [1.000, 1.000] |
| o2oclsout | 3 | 97.6 | 0.975 [0.964, 1.002] |
| headout | 12 | 97.4 | 0.977 [0.963, 1.006] |
| o2ocls | 15 | 93.5 | 0.933 [0.922, 0.951] |

## YOLO26n, U8 activations, 1 thread(s)

| model | float convs | ms | vs all-INT8 |
|---|---|---|---|
| fp32 | 126 | 88.1 | 0.688 [0.686, 0.689] |
| int8 | 0 | 128.0 | 1.000 [1.000, 1.000] |
| o2oclsout | 3 | 129.8 | 1.013 [1.010, 1.018] |
| headout | 12 | 129.2 | 1.009 [1.001, 1.016] |
| o2ocls | 15 | 124.5 | 0.972 [0.969, 0.977] |

## YOLO26n, U8 activations, 4 thread(s)

| model | float convs | ms | vs all-INT8 |
|---|---|---|---|
| fp32 | 126 | 41.2 | 0.585 [0.582, 0.591] |
| int8 | 0 | 70.2 | 1.000 [1.000, 1.000] |
| o2oclsout | 3 | 70.9 | 1.009 [1.002, 1.014] |
| headout | 12 | 72.7 | 1.030 [1.025, 1.042] |
| o2ocls | 15 | 68.3 | 0.972 [0.960, 0.978] |

## YOLO26s, S8 activations, 1 thread(s)

| model | float convs | ms | vs all-INT8 |
|---|---|---|---|
| fp32 | 126 | 263.6 | 0.596 [0.595, 0.598] |
| int8 | 0 | 442.5 | 1.000 [1.000, 1.000] |
| o2oclsout | 3 | 438.5 | 0.991 [0.990, 0.995] |
| headout | 12 | 438.6 | 0.993 [0.991, 0.994] |
| o2ocls | 15 | 432.3 | 0.978 [0.964, 0.981] |

## YOLO26s, S8 activations, 4 thread(s)

| model | float convs | ms | vs all-INT8 |
|---|---|---|---|
| fp32 | 126 | 111.0 | 0.475 [0.461, 0.478] |
| int8 | 0 | 235.5 | 1.000 [1.000, 1.000] |
| o2oclsout | 3 | 235.0 | 1.003 [0.983, 1.013] |
| headout | 12 | 233.6 | 0.994 [0.983, 1.003] |
| o2ocls | 15 | 224.6 | 0.953 [0.946, 0.971] |

## YOLO26s, U8 activations, 1 thread(s)

| model | float convs | ms | vs all-INT8 |
|---|---|---|---|
| fp32 | 126 | 263.2 | 0.777 [0.775, 0.780] |
| int8 | 0 | 338.6 | 1.000 [1.000, 1.000] |
| o2oclsout | 3 | 340.2 | 1.005 [1.001, 1.007] |
| headout | 12 | 341.6 | 1.009 [1.006, 1.018] |
| o2ocls | 15 | 330.9 | 0.977 [0.974, 0.981] |

## YOLO26s, U8 activations, 4 thread(s)

| model | float convs | ms | vs all-INT8 |
|---|---|---|---|
| fp32 | 126 | 111.2 | 0.666 [0.659, 0.689] |
| int8 | 0 | 166.4 | 1.000 [1.000, 1.000] |
| o2oclsout | 3 | 170.2 | 1.023 [1.012, 1.041] |
| headout | 12 | 170.9 | 1.027 [1.012, 1.041] |
| o2ocls | 15 | 162.2 | 0.980 [0.960, 0.993] |
