"""TensorRT INT8: real accelerator kernels on the laptop GPU (GTX 1650 Ti, Turing, TensorRT 10.15).

Why: every other result runs INT8 simulated on CPU (ORT 'emu'). A practitioner ships YOLO through TensorRT. Two ways in:

1. Explicit ('qdq'): build an engine from the study's own QDQ ONNX models. TensorRT reads the Q/DQ scales, so the
   quantization is identical to the ORT models and only the kernels, fusions and rounding inside them change.
   No FP16 flag, so every layer left unquantized runs in FP32, as in the ORT models.
2. Implicit ('cal'): TensorRT calibrates the FP32 ONNX itself, the way Ultralytics' TensorRT <=10 exporter does
   (ultralytics/utils/export/engine.py): MinMax calibrator, INT8 + FP16 flags (unquantized layers may run FP16),
   our 512 calibration images (same seeded sample as the ORT recipe). Optionally, layers matching `keep_float`
   are constrained to FP16 with OBEY_PRECISION_CONSTRAINTS, which is Ultralytics' head rule. Diagnostics (NOTES
   2026-12-01): keep_dtype='fp32' constrains them to FP32 instead; keep_input=True also sets the output type of the
   layer feeding each kept layer to that float type, so its input activation is not INT8.

Engines are cached next to the ONNX (`<model>.engine`, never committed). The runner feeds numpy in and returns the
raw head outputs in OUTPUT_NAMES order, like OrtRunner, so src/dump.py is unchanged.

Usage (sanity: TensorRT FP32 vs ORT FP32 AP on the 500-image subset):
  python -m src.trt check --weights yolo26n.pt
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

WORKSPACE = 1 << 30  # 1 GiB: the GTX 1650 Ti had 4 GB; kept on the RTX 3050 (6 GB) so builds stay comparable


def _logger():
    import tensorrt as trt

    return trt.Logger(trt.Logger.WARNING)


def build_engine(onnx_path: Path, engine_path: Path, mode: str, seed: int = 0, n_calib: int = 512,
                 keep_float: str | None = None, keep_dtype: str = "fp16", keep_input: bool | str = False) -> dict:
    """mode: 'fp32' | 'fp16' (FP16 flag only: the usual GPU deployment baseline, used by src/latency_trt.py)
    | 'qdq' (explicit, from a QDQ model) | 'cal' (implicit MinMax calibration)
    | 'strong' (strongly typed network from a QDQ model whose float parts carry their own types, e.g. ModelOpt's FP16
      islands: every tensor keeps the type the ONNX gives it and no precision flag is set, which is how TensorRT 11
      builds Ultralytics' INT8 export; src/quantize_modelopt.py). Returns a recipe."""
    import tensorrt as trt
    import torch

    from src.common import CALIB_IMAGES, WEIGHTS, load_image
    from src.quantize import calib_names

    log = _logger()
    builder = trt.Builder(log)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED) if mode == "strong" else 0)
    parser = trt.OnnxParser(network, log)
    if not parser.parse_from_file(str(onnx_path)):
        raise RuntimeError("; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, WORKSPACE)
    # Shared timing cache: a build on this GPU took ~10 min, mostly timing kernels for the same layer shapes again.
    # The cache stores those measurements; TensorRT still picks the fastest tactic per layer, just without re-timing.
    cache_file = WEIGHTS / f"trt{trt.__version__}_timing.cache"
    cache = config.create_timing_cache(cache_file.read_bytes() if cache_file.exists() else b"")
    config.set_timing_cache(cache, ignore_mismatch=False)
    # No TF32: on Ampere and newer, TensorRT runs "FP32" layers in TF32 (10-bit mantissa) by default. The GTX 1650 Ti
    # (Turing) has no TF32, so the paper's engines ran true FP32. Clearing the flag keeps engines comparable across GPUs.
    config.clear_flag(trt.BuilderFlag.TF32)
    recipe = {"runtime": f"tensorrt {trt.__version__}", "mode": mode, "source": onnx_path.name,
              "gpu": torch.cuda.get_device_name(0), "tf32": False}
    if mode == "fp16":
        config.set_flag(trt.BuilderFlag.FP16)
        recipe["flags"] = ["FP16"]
    elif mode == "qdq":
        config.set_flag(trt.BuilderFlag.INT8)  # explicit Q/DQ; harmless if TensorRT infers it
    elif mode == "strong":
        recipe["flags"] = ["STRONGLY_TYPED"]
    elif mode == "cal":
        names = calib_names(seed, n_calib)

        class Calib(trt.IInt8MinMaxCalibrator):  # MinMax, as Ultralytics uses when not targeting DLA
            def __init__(self):
                trt.IInt8MinMaxCalibrator.__init__(self)
                self.it, self.buf = iter(names), None

            def get_batch_size(self):
                return 1

            def get_batch(self, _names):
                n = next(self.it, None)
                if n is None:
                    return None
                self.buf = torch.from_numpy(load_image(CALIB_IMAGES / n)[0]).cuda()
                return [int(self.buf.data_ptr())]

            def read_calibration_cache(self):
                return None

            def write_calibration_cache(self, cache):
                # Keep TensorRT's per-tensor scales (text: "<tensor>: <hex float32 scale>"). They let us compare its
                # ranges with ORT's MinMax ranges tensor by tensor (NOTES 2026-12-05, YOLO26s trace).
                Path(str(engine_path) + ".calib").write_bytes(bytes(cache))

        config.set_flag(trt.BuilderFlag.INT8)
        config.set_flag(trt.BuilderFlag.FP16)
        config.int8_calibrator = Calib()
        kept, fed = [], []
        dtype = {"fp16": trt.float16, "fp32": trt.float32}[keep_dtype]
        if keep_float:
            rx = re.compile(keep_float)
            producer = {network.get_layer(i).get_output(j).name: network.get_layer(i)
                        for i in range(network.num_layers) for j in range(network.get_layer(i).num_outputs)}
            for i in range(network.num_layers):
                layer = network.get_layer(i)
                if rx.search(layer.name):
                    layer.precision = dtype
                    for j in range(layer.num_outputs):
                        layer.set_output_type(j, dtype)
                    kept.append(layer.name)
                    if keep_input:  # also keep the activation feeding this layer out of INT8
                        src = producer.get(layer.get_input(0).name)
                        if src is not None:
                            src.set_output_type(0, dtype)
                            fed.append(src.name)
                        # keep_input="compute": also run the producing Conv+SiLU in float, not just write float output.
                        # On the RTX 3050, TensorRT 10.15 has no kernel for one fused INT8-in/FP16-out Conv+SiLU
                        # (YOLO26n /cv3.2/cv3.2.1/cv3.2.1.1), so the plain keep_input engine cannot be built there
                        # (NOTES 2026-12-11). Walks back through the SiLU's Sigmoid/Mul to the Conv.
                        hops = 0
                        while keep_input == "compute" and src is not None and hops < 4:
                            src.precision = dtype
                            for j in range(src.num_outputs):
                                src.set_output_type(j, dtype)
                            if src.type == trt.LayerType.CONVOLUTION:
                                break
                            src, hops = producer.get(src.get_input(0).name), hops + 1
            if not kept:
                raise ValueError(f"keep_float {keep_float!r} matched no TensorRT layer")
            config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
        recipe |= {"calibrator": "MinMax", "seed": seed, "n_calib": n_calib, "flags": ["INT8", "FP16"],
                   "keep_float": keep_float, "keep_dtype": keep_dtype, "keep_input": keep_input,
                   "kept_layers": kept, "input_producers_kept": fed}
    elif mode != "fp32":
        raise ValueError(mode)
    # DETAILED profiling keeps layer names, fusions and per-tensor precisions in the engine, so the inspector can
    # report which layers TensorRT actually ran in INT8. It changes no tactic choice.
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    blob = builder.build_serialized_network(network, config)
    if blob is None:
        raise RuntimeError(f"TensorRT engine build failed for {onnx_path}")
    cache_file.write_bytes(bytes(config.get_timing_cache().serialize()))
    engine_path.write_bytes(bytes(blob))
    engine = trt.Runtime(log).deserialize_cuda_engine(bytes(blob))
    info = engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)
    Path(str(engine_path) + ".layers.json").write_text(info)
    Path(str(engine_path) + ".json").write_text(json.dumps(recipe, indent=2))
    return recipe


class TrtRunner:
    """Run a serialized engine. Input/outputs are torch CUDA tensors bound by name; returns numpy float32."""

    def __init__(self, engine_path: Path):
        import tensorrt as trt
        import torch

        from src.heads import OUTPUT_NAMES

        self.torch = torch
        self.engine = trt.Runtime(_logger()).deserialize_cuda_engine(engine_path.read_bytes())
        self.ctx = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream()
        self.out = {}
        for n in OUTPUT_NAMES:
            shape = tuple(self.engine.get_tensor_shape(n))
            dt = {trt.float32: torch.float32, trt.float16: torch.float16}[self.engine.get_tensor_dtype(n)]
            self.out[n] = torch.empty(shape, dtype=dt, device="cuda")
            self.ctx.set_tensor_address(n, self.out[n].data_ptr())
        self.x = torch.empty((1, 3, 640, 640), dtype=torch.float32, device="cuda")
        self.ctx.set_tensor_address("images", self.x.data_ptr())
        self.order = OUTPUT_NAMES

    def __call__(self, x: np.ndarray):
        with self.torch.cuda.stream(self.stream):
            self.x.copy_(self.torch.from_numpy(x))
            if not self.ctx.execute_async_v3(self.stream.cuda_stream):
                raise RuntimeError("TensorRT execution failed")
        self.stream.synchronize()
        return [self.out[n].float().cpu().numpy() for n in self.order]


def main() -> None:
    import argparse

    from src.common import WEIGHTS, new_run_dir, val_subset, write_env
    from src.dump import OrtRunner, dump
    from src.heads import HEADS

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check"])
    ap.add_argument("--weights", default="yolo26n.pt")
    a = ap.parse_args()
    stem = a.weights.replace(".pt", "")
    onnx = WEIGHTS / f"{stem}_rawheads_fp32.onnx"
    run = new_run_dir(f"trtcheck-{stem}")
    write_env(run, {"phase": "trt-check", **vars(a)})
    eng = run / "models" / "fp32.engine"
    eng.parent.mkdir()
    build_engine(onnx, eng, "fp32")
    ids = val_subset(500)
    res = {"trt_fp32": dump(TrtRunner(eng), ids, run / "dumps" / "trt_fp32"),
           "ort_fp32": dump(OrtRunner(onnx, "real"), ids, run / "dumps" / "ort_fp32")}
    out = {k: {h: v[h]["AP"] for h in HEADS} for k, v in res.items()}
    (run / "metrics.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
