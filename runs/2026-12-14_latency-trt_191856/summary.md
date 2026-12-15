# TensorRT GPU latency of the fixes

TensorRT 10.15.1.29, NVIDIA GeForce RTX 3050 6GB Laptop GPU, batch 1, engine time (GPU-resident I/O).
9 interleaved rounds x 200 runs; ms = median over rounds of each round's median; 'vs INT8' = median per-round ratio [min, max].

## YOLO26n

| engine | ms | vs all-INT8 |
|---|---|---|
| fp16 | 1.743 | 1.301 [1.300, 1.303] |
| int8 | 1.339 | 1.000 [1.000, 1.000] |
| mo_shipped | 1.751 | 1.307 [1.306, 1.307] |
| mo_noexcl | 1.762 | 1.316 [1.315, 1.316] |
| mo_o2ocls | 1.826 | 1.363 [1.362, 1.365] |

## YOLO26s

| engine | ms | vs all-INT8 |
|---|---|---|
| fp16 | 4.125 | 1.748 [1.651, 1.759] |
| int8 | 2.357 | 1.000 [1.000, 1.000] |
| mo_shipped | 3.040 | 1.293 [1.286, 1.324] |
| mo_noexcl | 2.889 | 1.224 [1.002, 1.236] |
| mo_o2ocls | 3.261 | 1.380 [1.121, 1.384] |
