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

import contextlib
import hashlib
import json
import random
from pathlib import Path

from src.common import CALIB_IMAGES, COCO, load_image

METHODS = {"minmax": "MinMax", "entropy": "Entropy", "percentile": "Percentile"}
ENTROPY_BINS = 2048  # TensorRT's entropy calibrator: 2048 histogram bins searched for 128 quantized bins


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


@contextlib.contextmanager
def streaming_histograms(num_bins: int | None = None):
    """Make ORT's Percentile/Entropy calibration stream: one image in RAM at a time instead of all of them.

    Why: HistogramCalibrater.collect_data (ORT 1.32) keeps every calibration image's activations for every calibrated
    tensor, then builds the histograms in one pass. For YOLO at 640 px and 512 images that is far beyond this laptop's
    7.4 GB. How: two passes over the calibration images (the reader needs a rewind() method).
      1. Per tensor, the global min, max and the min/max of |x|: what the in-memory path derives from all data at once.
      2. ORT's HistogramCollector, seeded with empty histograms over exactly the bins the in-memory path would build
         from those statistics; each image is then added with the collector's own merge code, which keeps the bins
         because no value falls outside them.
    The result equals the in-memory histograms (up to float rounding at bin edges); check_streaming() measures it.
    A single pass is not enough: the collector would size its bins on the first image and grow them, and with ORT's
    default 128-bin Entropy that changed calibrated ranges by a median 11% (Percentile: 0.01%).

    num_bins overrides the calibrator's histogram size, which quantize_static cannot set. It matters for Entropy:
    ORT's defaults (128 bins, 128 quantized bins) leave the KL search one candidate, the full range, which ORT then
    clips to the tensor's [min, max]: 'Entropy' through quantize_static is exactly MinMax. ENTROPY_BINS gives it
    TensorRT's 2048 bins (on 8 YOLO26n images it then keeps a median 47% of each tensor's range).
    """
    import io

    import numpy as np
    from onnxruntime.quantization import calibrate as C

    original = C.HistogramCalibrater.collect_data

    def collect_data(self, data_reader):
        names = [o.name for o in self.infer_session.get_outputs()]
        keep = [i for i, n in enumerate(names) if n in self.tensors_to_calibrate]
        stats: dict[str, list] = {}  # name -> [min, max, min|x|, max|x|]
        while inputs := data_reader.get_next():
            outputs = self.infer_session.run(None, inputs)
            for i in keep:
                a = outputs[i]
                if a.size == 0:
                    continue
                ab = np.abs(a)
                new = [np.nanmin(a), np.nanmax(a), np.nanmin(ab), np.nanmax(ab)]
                old = stats.get(names[i])
                stats[names[i]] = new if old is None else [min(old[0], new[0]), max(old[1], new[1]),
                                                           min(old[2], new[2]), max(old[3], new[3])]
        if not stats:
            raise ValueError("No data is collected.")
        data_reader.rewind()

        col = self.collector = C.HistogramCollector(method=self.method, symmetric=self.symmetric,
                                                    num_bins=num_bins or self.num_bins,
                                                    num_quantized_bins=self.num_quantized_bins,
                                                    percentile=self.percentile, scenario=self.scenario)
        absolute = col.method == "percentile" and col.symmetric  # collect_absolute_value, else collect_value
        empty = np.zeros(0, dtype=np.float32)
        for name, (mn, mx, amn, amx) in stats.items():
            if absolute:  # in memory: np.histogram(|x|, bins=num_bins) -> range [min|x|, max|x|]
                hist, edges = np.histogram(np.array([amn, amx], dtype=np.float32), bins=col.num_bins)
                col.histogram_dict[name] = (np.zeros_like(hist), edges.astype(np.float32), mn, mx)
            else:  # in memory: threshold = max(|min|, |max|), np.histogram(x, num_bins, range=(-t, t))
                t = np.array(max(abs(mn), abs(mx)), dtype=np.float32)
                hist, edges = np.histogram(empty, col.num_bins, range=(-t, t))
                col.histogram_dict[name] = (hist, edges, mn, mx, t)
        while inputs := data_reader.get_next():
            outputs = self.infer_session.run(None, inputs)
            with contextlib.redirect_stdout(io.StringIO()):  # collect() prints a line per call
                col.collect({names[i]: [outputs[i]] for i in keep if names[i] in stats})

    C.HistogramCalibrater.collect_data = collect_data
    try:
        yield
    finally:
        C.HistogramCalibrater.collect_data = original


def quantize(fp32_onnx: Path, out: Path, seed: int = 0, n_calib: int = 512, method: str = "minmax",
             per_channel: bool = True, act: str = "s8", out_float: bool = False, keep_float: str | None = None,
             sym_tensors: str | None = None, no_conv_out: bool = False) -> dict:
    """Build an INT8 QDQ model. Writes `out` and `out`.json (the full recipe). Returns the recipe.

    keep_float: regex on node names; matching nodes are excluded from quantization (mixed precision), e.g.
    r"^/one2one_cv3[.]" keeps the one-to-one class branch in FP32 (cls-branch experiment, NOTES 2026-11-28).
    sym_tensors: regex on activation tensor names (node outputs and the graph input); with act='s8', matching tensors
    get a symmetric range (zero point 0) and every other activation stays asymmetric. Used to bisect which tensors'
    symmetric quantization, the only kind TensorRT calibration makes, damages the one-to-many head (NOTES 2026-12-10).
    no_conv_out: do not quantize Conv outputs (ORT OpTypesToExcludeOutputQuantization=['Conv']). Conv inputs (the
    post-SiLU activations) stay quantized and head outputs stay float, which is what TensorRT does when it fuses
    Conv + SiLU into one INT8 kernel (engine layer report, NOTES 2026-12-10).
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

        def rewind(self):  # streaming_histograms() reads the images twice
            self.it = iter(names)

    pre = preprocess(fp32_onnx)
    exclude: list[str] = []
    if keep_float:
        import re

        import onnx

        rx = re.compile(keep_float)
        exclude = [n.name for n in onnx.load(str(pre)).graph.node if rx.search(n.name)]
        if not exclude:
            raise ValueError(f"keep_float {keep_float!r} matched no node in {pre.name}")
    overrides: dict[str, list[dict]] = {}
    if sym_tensors:
        import re

        import onnx

        if act != "s8":
            raise ValueError("sym_tensors needs act='s8' (an asymmetric base recipe)")
        g = onnx.load(str(pre)).graph
        rx = re.compile(sym_tensors)
        weights = {i.name for i in g.initializer}  # older IR versions list initializers among the graph inputs
        tensors = [i.name for i in g.input if i.name not in weights] + [
            o for n in g.node if not (no_conv_out and n.op_type == "Conv") for o in n.output]  # unquantized there
        overrides = {t: [{"symmetric": True}] for t in tensors if rx.search(t)}
        if not overrides:
            raise ValueError(f"sym_tensors {sym_tensors!r} matched no tensor in {pre.name}")
    target = out.with_name(out.stem + "_qout.onnx") if out_float else out
    bins = ENTROPY_BINS if method == "entropy" else None
    stream = streaming_histograms(bins) if method in ("entropy", "percentile") else contextlib.nullcontext()
    with stream:
        quantize_static(str(pre), str(target), Reader(), quant_format=QuantFormat.QDQ, per_channel=per_channel,
                        nodes_to_exclude=exclude,
                        activation_type={"s8": QuantType.QInt8, "s8sym": QuantType.QInt8,
                                         "u8": QuantType.QUInt8}[act],
                        weight_type=QuantType.QInt8, op_types_to_quantize=["Conv", "Gemm", "MatMul"],
                        calibrate_method=getattr(CalibrationMethod, METHODS[method]),
                        # s8sym is the TensorRT-compatible recipe (NOTES 2026-12-01). TensorRT rejects (1) asymmetric
                        # activations ("Non-zero zero point is not supported") and (2) ORT's INT32-quantized biases
                        # (a DequantizeLinear on a constant). So: zero point 0 on activations, biases left in float.
                        extra_options={"ActivationSymmetric": act == "s8sym", "QuantizeBias": act != "s8sym",
                                       **({"TensorQuantOverrides": overrides} if overrides else {}),
                                       **({"OpTypesToExcludeOutputQuantization": ["Conv"]} if no_conv_out else {})})
    if out_float:
        float_outputs(target, out)
        target.unlink()
    recipe = {"source": fp32_onnx.name, "seed": seed, "n_calib": n_calib, "method": method,
              "per_channel": per_channel, "activations": act, "weights": "s8", "format": "QDQ",
              "activation_symmetric": act == "s8sym", "bias_quantized": act != "s8sym",
              "ops": ["Conv", "Gemm", "MatMul"], "out_float": out_float,
              "keep_float": keep_float, "n_nodes_kept_float": len(exclude),
              # n_tensors_sym_matched: tensors the regex matched; ORT quantizes a subset of them
              "sym_tensors": sym_tensors, "n_tensors_sym_matched": len(overrides), "conv_outputs_quantized": not no_conv_out,
              "histograms": "streaming, 2 passes (src.quantize.streaming_histograms)" if method != "minmax" else None,
              "hist_bins": {"entropy": ENTROPY_BINS, "percentile": 2048}.get(method),
              "percentile": 99.999 if method == "percentile" else None,
              "calib_sha1": hashlib.sha1("\n".join(names).encode()).hexdigest()}
    Path(str(out) + ".json").write_text(json.dumps(recipe, indent=2))
    return recipe


def check_streaming(weights: str = "yolo26n.pt", n: int = 8) -> dict:
    """Compare the calibrated ranges of the in-memory and the streaming histogram paths on n images (few enough for
    the in-memory path to fit in RAM). Returns, per method, the median and max relative difference of the range
    width over all calibrated tensors."""
    import numpy as np
    from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod
    from onnxruntime.quantization.calibrate import create_calibrator

    from src.common import WEIGHTS

    pre = preprocess(WEIGHTS / f"{weights.replace('.pt', '')}_rawheads_fp32.onnx")
    names = calib_names(0, n)

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter(names)

        def get_next(self):
            k = next(self.it, None)
            return None if k is None else {"images": load_image(CALIB_IMAGES / k)[0]}

        def rewind(self):
            self.it = iter(names)

    def ranges(method: str, stream: bool, bins: int | None = None) -> dict:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp, (streaming_histograms(bins) if stream else contextlib.nullcontext()):
            cal = create_calibrator(str(pre), ["Conv", "Gemm", "MatMul"],
                                    augmented_model_path=str(Path(tmp) / "aug.onnx"),
                                    calibrate_method=getattr(CalibrationMethod, METHODS[method]),
                                    extra_options={"num_bins": bins} if bins else {})
            cal.collect_data(Reader())
            data = cal.compute_data()
            out = {}
            for k in data:
                lo, hi = data[k].range_value
                out[k] = (float(np.asarray(lo).ravel()[0]), float(np.asarray(hi).ravel()[0]))
            del cal
            return out

    res = {}
    for method, bins in (("percentile", None), ("entropy", None), ("entropy", ENTROPY_BINS)):
        a, b = ranges(method, False, bins), ranges(method, True, bins)
        rel = np.array([abs((b[k][1] - b[k][0]) - (a[k][1] - a[k][0])) / max(a[k][1] - a[k][0], 1e-12) for k in a])
        res[f"{method}{bins or ''}"] = {"tensors": len(rel), "median_rel_diff": float(np.median(rel)), "p95_rel_diff":
                       float(np.percentile(rel, 95)), "max_rel_diff": float(rel.max())}
        if method == "entropy":  # how much of each tensor's full range (max |x|) the KL search keeps
            amax = {k: max(abs(v[0]), abs(v[1])) for k, v in ranges("minmax", False).items()}
            kept = np.array([(a[k][1] - a[k][0]) / max(2 * amax[k], 1e-12) for k in a])
            res[f"{method}{bins or ''}"]["kept_of_full_range_median"] = float(np.median(kept))
    return res


if __name__ == "__main__":
    import sys

    print(json.dumps(check_streaming(*(sys.argv[1:2] or ["yolo26n.pt"])), indent=2))
