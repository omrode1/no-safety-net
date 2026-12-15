"""Ultralytics' current TensorRT INT8 recipe: NVIDIA ModelOpt ONNX PTQ (explicit Q/DQ), as in Ultralytics 8.4.220.

Why: since 8.4.217, Ultralytics' TensorRT 11 export no longer calibrates inside TensorRT. TensorRT 11 is strongly typed
and dropped the INT8 calibrator, so `utils/export/engine.py::modelopt_quantize_onnx` bakes INT8 into the ONNX graph with
ModelOpt and builds a strongly typed engine. Its call (read from the installed 8.4.220):
    modelopt.onnx.quantization.quantize(onnx, quantize_mode="int8", calibration_data=<~500 images, letterboxed, /255>,
                                        calibration_eps=["cpu"], nodes_to_exclude=[<head output convs, DFL>], ...)
so ModelOpt's own defaults apply: Entropy calibration, and every node left unquantized is converted to FP16
(high_precision_dtype). The excluded nodes are the head's bare output convolutions, `/model.{head}/` convs not inside a
`Conv` block, which in our raw-heads graph are exactly the 12 convs matched by the HEADOUT regex (both heads). That is
the fix from paper §4, shipped in a second form.

Paper §3.6 found Entropy calibration lets duplicates through the NMS-free head (ORT, emulated), and called ModelOpt
untested. This module reproduces the shipped recipe on our raw-heads graph so the paired metrics apply unchanged.
The engine is then built strongly typed on TensorRT 10.15 (src/trt.py mode 'strong'), the way TensorRT 11 builds it.

Runs in .venv-modelopt (ModelOpt pins its own onnx / onnxruntime-gpu, which must not touch the study's pinned .venv):
  .venv-modelopt/bin/python -m src.quantize_modelopt FP32_ONNX OUT_ONNX --seed 0 --n-calib 512 --method entropy \
      [--exclude REGEX]
Calibration: the same seeded train2017 images as every other recipe (quantize.calib_names), same letterbox.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.common import CALIB_IMAGES, load_image
from src.quantize import calib_names


def quantize_modelopt(fp32_onnx: Path, out: Path, seed: int, n_calib: int, method: str, exclude: str | None) -> dict:
    import modelopt
    import onnx
    from modelopt.onnx.quantization import quantize

    names = calib_names(seed, n_calib)
    calib = np.concatenate([load_image(CALIB_IMAGES / n)[0] for n in names])  # (n,3,640,640) float32 in [0,1]
    inp = onnx.load(str(fp32_onnx), load_external_data=False).graph.input[0].name
    quantize(str(fp32_onnx), quantize_mode="int8", calibration_method=method, calibration_data={inp: calib},
             calibration_eps=["cpu"], nodes_to_exclude=[exclude] if exclude else None, output_path=str(out))
    m = onnx.load(str(out))
    ops = {}
    for n in m.graph.node:
        ops[n.op_type] = ops.get(n.op_type, 0) + 1
    excluded = sorted(n.name for n in onnx.load(str(fp32_onnx)).graph.node
                      if exclude and n.op_type == "Conv" and __import__("re").search(exclude, n.name))
    recipe = {"source": fp32_onnx.name, "toolchain": f"nvidia-modelopt {modelopt.__version__}", "seed": seed,
              "n_calib": n_calib, "calibration_method": method, "calibration_eps": ["cpu"],
              "nodes_to_exclude": exclude, "excluded_convs": excluded, "high_precision_dtype": "fp16 (ModelOpt default)",
              "recipe": "Ultralytics 8.4.220 utils/export/engine.py::modelopt_quantize_onnx, on the raw-heads graph",
              "op_counts": ops}
    Path(str(out) + ".json").write_text(json.dumps(recipe, indent=2))
    return recipe


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("fp32", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-calib", type=int, default=512)
    ap.add_argument("--method", default="entropy", choices=["entropy", "max"])
    ap.add_argument("--exclude", default=None)
    a = ap.parse_args()
    r = quantize_modelopt(a.fp32, a.out, a.seed, a.n_calib, a.method, a.exclude)
    print(json.dumps({k: r[k] for k in ("toolchain", "calibration_method", "op_counts")}))
    print("excluded convs:", len(r["excluded_convs"]))


if __name__ == "__main__":
    main()
