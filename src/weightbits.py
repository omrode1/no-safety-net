"""Low-bit weight dose: round Conv/Gemm weights to b bits (fake quantization) before the INT8 pipeline.

Why: on YOLOv10n, INT8 (even per-tensor) only reaches about −2 AP, so its damage range never overlaps YOLO26n's and the P5
dose-response can't be compared across models (NOTES, dose-response). Rounding weights to 6/5/4 bits raises the
dose on both models in a controlled, deterministic way.

Scheme: symmetric, per output channel, levels k * s with k in [-(2^(b-1)-1), 2^(b-1)-1], s = max|w_c| / (2^(b-1)-1).
Weights stay float32 on that grid; ORT then quantizes weights to INT8 per channel and activations to INT8 as usual.
The b-bit grid is not exactly on the INT8 grid, so the INT8 step adds rounding error up to s8/2 (s8 = max|w_c|/127),
negligible next to the b-bit step. Biases are untouched. Only initializers that are a Conv/Gemm weight input are changed.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def fake_quant_weights(w: np.ndarray, bits: int) -> np.ndarray:
    """Per-output-channel (axis 0) symmetric rounding to `bits` bits, returned in float32."""
    if bits >= 32:
        return w
    qmax = 2 ** (bits - 1) - 1
    flat = w.reshape(w.shape[0], -1).astype(np.float64)
    s = np.abs(flat).max(1, keepdims=True) / qmax
    s[s == 0] = 1.0  # all-zero channel stays zero
    q = np.clip(np.round(flat / s), -qmax, qmax) * s
    return q.reshape(w.shape).astype(np.float32)


def apply(src: Path, dst: Path, bits: int) -> dict:
    import onnx
    from onnx import numpy_helper

    m = onnx.load(str(src))
    inits = {i.name: i for i in m.graph.initializer}
    done, err = 0, 0.0
    for n in m.graph.node:
        if n.op_type in ("Conv", "Gemm") and len(n.input) > 1 and n.input[1] in inits:
            init = inits[n.input[1]]
            w = numpy_helper.to_array(init)
            q = fake_quant_weights(w, bits)
            err = max(err, float(np.abs(q - w).max()))
            init.CopyFrom(numpy_helper.from_array(q, init.name))
            done += 1
    onnx.save(m, str(dst))
    return {"weight_bits": bits, "tensors_rounded": done, "max_abs_change": err}
