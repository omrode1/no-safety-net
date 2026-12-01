"""INT8 post-training quantization with ONNX Runtime quantize_static (QDQ), one toolchain for all models.

Defaults and why (details and evidence in NOTES.md, 2026-11-28 Phase 2 probe):
- QDQ format, per-channel symmetric INT8 weights, ops Conv/Gemm/MatMul only (same op set as Ultralytics' INT8 export).
- Activations **S8** (QInt8), which is also quantize_static's default in ORT 1.32 (and what Ultralytics' ONNX INT8
  export uses, since it passes no activation type). U8 is avoided on purpose: on CPUs without VNNI (this Ryzen 4600H),
  ORT's U8S8 integer kernels can overflow. Real U8S8 kernels lost ~4.5 AP more than the identical model emulated in float. S8S8 and
  U8S8 emulate identically, so S8 changes nothing about the quantization itself and removes the artifact.
- Calibration images: a seeded sample of the fixed train2017 pool (§3.5: never val images).
- Never pass CalibMaxIntermediateOutputs: in ORT 1.32.0 MinMaxCalibrater.collect_data clears the buffer without
  recording its ranges, so all but the last partial batch is silently discarded.
- out_float=True removes the Q/DQ pair on each graph output (head logits/boxes stay float), for the ablation.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

from src.common import CALIB_IMAGES, COCO, load_image

METHODS = {"minmax": "MinMax", "entropy": "Entropy", "percentile": "Percentile"}


def calib_names(seed: int, n: int) -> list[str]:
    """Seeded sample of the 1024-image calibration pool (data/coco/calib_pool.txt)."""
    pool = sorted((COCO / "calib_pool.txt").read_text().split())
    if n > len(pool):
        raise ValueError(f"asked for {n} calibration images, pool has {len(pool)}")
    return sorted(random.Random(seed).sample(pool, n))


def preprocess(fp32_onnx: Path) -> Path:
    """ORT's recommended pre-quantization pass (shape inference + graph cleanup). Cached next to the input."""
    from onnxruntime.quantization.shape_inference import quant_pre_process

    out = fp32_onnx.with_name(fp32_onnx.stem + "_pre.onnx")
    if not out.exists():
        quant_pre_process(str(fp32_onnx), str(out))
    return out


def float_outputs(src: Path, dst: Path) -> None:
    """Remove the QuantizeLinear->DequantizeLinear pair feeding each graph output."""
    import onnx

    m = onnx.load(str(src))
    prod = {o: n for n in m.graph.node for o in n.output}
    drop = []
    for go in m.graph.output:
        dq = prod[go.name]
        q = prod.get(dq.input[0])
        if dq.op_type != "DequantizeLinear" or q is None or q.op_type != "QuantizeLinear":
            raise ValueError(f"output {go.name} is not fed by a Q->DQ pair ({dq.op_type})")
        real = q.input[0]
        outs = list(prod[real].output)
        prod[real].output[outs.index(real)] = go.name
        drop += [dq, q]
    for n in drop:
        m.graph.node.remove(n)
    onnx.save(m, str(dst))


def quantize(fp32_onnx: Path, out: Path, seed: int = 0, n_calib: int = 512, method: str = "minmax",
             per_channel: bool = True, act: str = "s8", out_float: bool = False, keep_float: str | None = None) -> dict:
    """Build an INT8 QDQ model. Writes `out` and `out`.json (the full recipe). Returns the recipe.

    keep_float: regex on node names; matching nodes are excluded from quantization (mixed precision), e.g.
    r"^/one2one_cv3[.]" keeps the one-to-one class branch in FP32 (cls-branch experiment, NOTES 2026-11-28).
    """
    from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                          quantize_static)

    names = calib_names(seed, n_calib)

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter(names)

        def get_next(self):
            n = next(self.it, None)
            return None if n is None else {"images": load_image(CALIB_IMAGES / n)[0]}

    pre = preprocess(fp32_onnx)
    exclude: list[str] = []
    if keep_float:
        import re

        import onnx

        rx = re.compile(keep_float)
        exclude = [n.name for n in onnx.load(str(pre)).graph.node if rx.search(n.name)]
        if not exclude:
            raise ValueError(f"keep_float {keep_float!r} matched no node in {pre.name}")
    target = out.with_name(out.stem + "_qout.onnx") if out_float else out
    quantize_static(str(pre), str(target), Reader(), quant_format=QuantFormat.QDQ, per_channel=per_channel,
                    nodes_to_exclude=exclude,
                    activation_type={"s8": QuantType.QInt8, "s8sym": QuantType.QInt8, "u8": QuantType.QUInt8}[act],
                    weight_type=QuantType.QInt8, op_types_to_quantize=["Conv", "Gemm", "MatMul"],
                    calibrate_method=getattr(CalibrationMethod, METHODS[method]),
                    # s8sym is the TensorRT-compatible recipe (NOTES 2026-12-01). TensorRT rejects (1) asymmetric
                    # activations ("Non-zero zero point is not supported") and (2) ORT's INT32-quantized biases
                    # (a DequantizeLinear on a constant). So: zero point 0 on activations, biases left in float.
                    extra_options={"ActivationSymmetric": act == "s8sym", "QuantizeBias": act != "s8sym"})
    if out_float:
        float_outputs(target, out)
        target.unlink()
    recipe = {"source": fp32_onnx.name, "seed": seed, "n_calib": n_calib, "method": method,
              "per_channel": per_channel, "activations": act, "weights": "s8", "format": "QDQ",
              "activation_symmetric": act == "s8sym", "bias_quantized": act != "s8sym",
              "ops": ["Conv", "Gemm", "MatMul"], "out_float": out_float,
              "keep_float": keep_float, "n_nodes_kept_float": len(exclude),
              "calib_sha1": hashlib.sha1("\n".join(names).encode()).hexdigest()}
    Path(str(out) + ".json").write_text(json.dumps(recipe, indent=2))
    return recipe
