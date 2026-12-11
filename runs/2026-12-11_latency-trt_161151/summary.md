# TensorRT GPU latency of the fixes

TensorRT 10.15.1.29, NVIDIA GeForce RTX 3050 6GB Laptop GPU, batch 1, engine time (GPU-resident I/O).
9 interleaved rounds x 200 runs; ms = median over rounds of each round's median; 'vs INT8' = median per-round ratio [min, max].

## YOLO26n

| engine | ms | vs all-INT8 |
|---|---|---|
| fp32 | 5.114 | 3.218 [2.445, 3.232] |
| fp16 | 2.176 | 1.374 [1.110, 1.387] |
| int8 | 1.589 | 1.000 [1.000, 1.000] |
| headrule | 1.656 | 1.041 [1.041, 1.046] |
| headrule_in * | 1.686 | 1.061 [1.051, 1.067] |
| headrule32 | 1.755 | 1.106 [1.093, 1.117] |

## YOLO26s

| engine | ms | vs all-INT8 |
|---|---|---|
| fp32 | 12.252 | 5.157 [3.806, 5.187] |
| fp16 | 4.210 | 1.778 [1.763, 1.787] |
| int8 | 2.363 | 1.000 [1.000, 1.000] |
| headrule | 2.499 | 1.057 [1.040, 1.065] |
| headrule_in * | 2.570 | 1.087 [1.074, 1.089] |
| headrule32 | 2.680 | 1.130 [1.124, 1.134] |

\* built with keep_input='compute' (the producing Conv+SiLU also runs in FP16): the plain engine had no TensorRT kernel on this GPU. More float than the accuracy-tested engine, so an upper bound on cost.
