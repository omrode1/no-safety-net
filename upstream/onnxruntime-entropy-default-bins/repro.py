"""Entropy calibration through quantize_static returns exactly the MinMax range (onnxruntime 1.32.0).

create_calibrator's Entropy defaults are num_bins=128, num_quantized_bins=128. With equal values,
HistogramCollector.get_entropy_threshold's candidate loop
    for i in range(num_half_quantized_bin, zero_bin_index + 1, num_half_quantized_bin)
runs once (64..64), so the only candidate is the full histogram range, which is then clipped to [min, max]:
the MinMax range. quantize_static cannot change the bin counts: its extra_options forward only
CalibTensorRangeSymmetric, CalibMovingAverage(Constant), CalibMaxIntermediateOutputs and CalibPercentile.

Run: python repro.py   -> exit 1 if default Entropy == MinMax on every tensor (the bug), 0 otherwise.
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
from onnx import TensorProto, helper
from onnxruntime.quantization.calibrate import CalibrationDataReader, CalibrationMethod, create_calibrator


def tiny_model(path: Path) -> None:
    """Y = Relu(X * 1): two calibrated tensors, heavy-tailed input so a KL search should clip."""
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 256])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 256])
    one = helper.make_tensor("one", TensorProto.FLOAT, [1], [1.0])
    g = helper.make_graph([helper.make_node("Mul", ["X", "one"], ["T"]), helper.make_node("Relu", ["T"], ["Y"])],
                          "g", [x], [y], [one])
    onnx.save(helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)]), path)


class Reader(CalibrationDataReader):
    def __init__(self):
        rng = np.random.default_rng(0)
        # Laplace-like data with rare large outliers: the case Entropy calibration exists for.
        self.it = iter({"X": (rng.laplace(0, 1, (1, 256)) * (1 + 20 * (rng.random((1, 256)) < 0.002))).astype(np.float32)}
                       for _ in range(32))

    def get_next(self):
        return next(self.it, None)


def ranges(method, **extra):
    with tempfile.TemporaryDirectory() as d:
        m = Path(d) / "m.onnx"
        tiny_model(m)
        cal = create_calibrator(m, calibrate_method=method, augmented_model_path=str(Path(d) / "aug.onnx"),
                                extra_options=extra)
        cal.collect_data(Reader())
        return {k: tuple(float(np.asarray(x).reshape(-1)[0]) for x in v.range_value) for k, v in cal.compute_data().data.items()}


print(f"onnxruntime {onnxruntime.__version__}")
mm = ranges(CalibrationMethod.MinMax)
ent = ranges(CalibrationMethod.Entropy)                       # what quantize_static(calibrate_method=Entropy) uses
ent2k = ranges(CalibrationMethod.Entropy, num_bins=2048)       # only reachable via create_calibrator directly
for t in sorted(mm):
    print(f"{t:>3}  MinMax {mm[t][0]:+.4f} {mm[t][1]:+.4f}   Entropy default {ent[t][0]:+.4f} {ent[t][1]:+.4f}"
          f"   Entropy num_bins=2048 {ent2k[t][0]:+.4f} {ent2k[t][1]:+.4f}")
same = all(np.allclose(mm[t], ent[t]) for t in mm)
print("default Entropy == MinMax on every tensor:", same)
sys.exit(1 if same else 0)
