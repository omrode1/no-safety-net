"""Second PTQ toolchain (START_HERE §3.2): NNCF's default post-training quantization of the same FP32 graph.

Why: every result so far came from ONNX Runtime's quantize_static (MinMax). NNCF uses a different recipe (its own range
estimation plus fast bias correction, its own choice of quantized ops). If the one-to-one-selective confidence drop and
the YOLO26n operating-point penalty survive here, they are not an ORT artefact. The output is a QDQ ONNX model, so it
runs through the identical dump/metrics pipeline (exec 'emu' in ORT) and also on OpenVINO's real INT8 CPU kernels
(exec 'ov', src/dump.OvRunner). Calibration: the same seeded train2017 images as the ORT runs (quantize.calib_names).
"""
from __future__ import annotations

import json
from pathlib import Path

from src.common import CALIB_IMAGES, load_image
from src.quantize import calib_names


def quantize_nncf(fp32_onnx: Path, out: Path, seed: int = 0, n_calib: int = 512) -> dict:
    import nncf
    import onnx

    names = calib_names(seed, n_calib)
    ds = nncf.Dataset(names, lambda n: {"images": load_image(CALIB_IMAGES / n)[0]})
    q = nncf.quantize(onnx.load(str(fp32_onnx)), ds, subset_size=n_calib)
    onnx.save(q, str(out))
    recipe = {"source": fp32_onnx.name, "toolchain": f"nncf {nncf.__version__}", "seed": seed, "n_calib": n_calib,
              "recipe": "nncf.quantize defaults (preset PERFORMANCE, fast bias correction), ONNX backend"}
    Path(str(out) + ".json").write_text(json.dumps(recipe, indent=2))
    return recipe


def quantize_nncf_ov(fp32_onnx: Path, out_xml: Path, seed: int = 0, n_calib: int = 512) -> dict:
    """OpenVINO-native route: ONNX -> OpenVINO IR -> nncf.quantize -> IR with FakeQuantize, run on OpenVINO CPU INT8.

    Why not the ONNX QDQ model on OpenVINO: OpenVINO's ONNX frontend ran NNCF's QDQ ONNX with wrong numbers (class logits
    capped near -5, AP 0.0003) while ORT ran the same file correctly (NOTES 2026-11-29). The IR route is the supported one.
    """
    import nncf
    import openvino as ov

    names = calib_names(seed, n_calib)
    ds = nncf.Dataset(names, lambda n: {"images": load_image(CALIB_IMAGES / n)[0]})
    q = nncf.quantize(ov.convert_model(str(fp32_onnx)), ds, subset_size=n_calib)
    ov.save_model(q, str(out_xml))
    recipe = {"source": fp32_onnx.name, "toolchain": f"nncf {nncf.__version__} + openvino {ov.__version__} (IR)",
              "seed": seed, "n_calib": n_calib, "recipe": "nncf.quantize defaults on the OpenVINO IR"}
    Path(str(out_xml) + ".json").write_text(json.dumps(recipe, indent=2))
    return recipe
