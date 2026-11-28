"""Minimal reproduction: MinMaxCalibrater silently discards data when max_intermediate_outputs is set.

ONNX Runtime 1.32.0, onnxruntime/quantization/calibrate.py, MinMaxCalibrater.collect_data:
when the buffer reaches `max_intermediate_outputs`, it calls clear_collected_data() WITHOUT first
calling compute_data(), so those samples never reach calibrate_tensors_range. The docstring says the
option is the "maximum number of intermediate outputs before an intermediate range is computed".

Effect via quantize_static(extra_options={"CalibMaxIntermediateOutputs": N}): only the last
(count % N) calibration samples are used, with no warning; if count % N == 0 it raises
"No data is collected." even though data was provided.

Run:  python repro.py            -> shows the bug on the installed onnxruntime
      python repro.py --patched  -> applies the one-line fix in-process and shows correct ranges
Exit code 0 means the installed calibrator behaves correctly.
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper
from onnxruntime.quantization.calibrate import CalibrationDataReader, MinMaxCalibrater, create_calibrator


def tiny_model(path: Path) -> None:
    """Y = Relu(X + 0): two calibrated tensors with a known range."""
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 4])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 4])
    zero = helper.make_tensor("zero", TensorProto.FLOAT, [1, 4], [0.0] * 4)
    g = helper.make_graph([helper.make_node("Add", ["X", "zero"], ["T"]), helper.make_node("Relu", ["T"], ["Y"])],
                          "g", [x], [y], [zero])
    onnx.save(helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)]), path)


class Reader(CalibrationDataReader):
    """5 samples. The extreme value 100 is in sample 0; later samples stay within [0, 1]."""

    def __init__(self):
        data = [np.full((1, 4), 100.0, np.float32)] + [np.full((1, 4), v, np.float32) for v in (0.1, 0.2, 0.3, 1.0)]
        self.it = iter({"X": d} for d in data)

    def get_next(self):
        return next(self.it, None)


def fixed_collect_data(self, data_reader):
    """Upstream code with the fix: compute (and merge) ranges before clearing the buffer."""
    while True:
        inputs = data_reader.get_next()
        if not inputs:
            break
        self.intermediate_outputs.append(
            [value if sess_o.name not in self.model_original_outputs else None
             for sess_o, value in zip(self.infer_session.get_outputs(), self.infer_session.run(None, inputs), strict=False)]
        )
        if self.max_intermediate_outputs is not None and len(self.intermediate_outputs) == self.max_intermediate_outputs:
            self.compute_data()  # the fix
            self.clear_collected_data()
    if len(self.intermediate_outputs) == 0 and self.calibrate_tensors_range is None:
        raise ValueError("No data is collected.")
    self.compute_data()
    self.clear_collected_data()


def fixed_merge_range(self, old_range, new_range):
    """Upstream merge_range with builtin min()/max() replaced by np.minimum/np.maximum (the second fix).
    Builtin min()/max() raise on per-channel ranges (arrays with more than one element)."""
    from onnxruntime.quantization.calibrate import TensorData

    if not old_range:
        return new_range
    for key, value in old_range.items():
        old_min, old_max = value.range_value if isinstance(value, TensorData) else value
        nv = new_range[key]
        new_min, new_max = nv.range_value if isinstance(nv, TensorData) else nv
        if self.moving_average:
            min_value = old_min + self.averaging_constant * (new_min - old_min)
            max_value = old_max + self.averaging_constant * (new_max - old_max)
        else:
            min_value = np.minimum(old_min, new_min)
            max_value = np.maximum(old_max, new_max)
        if isinstance(value, TensorData) or isinstance(nv, TensorData):
            new_range[key] = TensorData(lowest=min_value, highest=max_value)
        else:
            new_range[key] = (min_value, max_value)
    return new_range


def ranges(max_intermediate_outputs):
    with tempfile.TemporaryDirectory() as d:
        m = Path(d) / "m.onnx"
        tiny_model(m)
        cal = create_calibrator(m, ["Add"], augmented_model_path=str(Path(d) / "aug.onnx"),
                                extra_options={"max_intermediate_outputs": max_intermediate_outputs})
        try:
            cal.collect_data(Reader())
        except ValueError as e:
            return f"ValueError: {e}"
        r = cal.compute_data()
        return {k: (float(np.min(v.lowest)), float(np.max(v.highest))) for k, v in r.data.items() if k == "X"}


if __name__ == "__main__":
    if "--patched" in sys.argv:
        MinMaxCalibrater.collect_data = fixed_collect_data
        MinMaxCalibrater.merge_range = fixed_merge_range
    import onnxruntime

    print("onnxruntime", onnxruntime.__version__, "(patched)" if "--patched" in sys.argv else "(as installed)")
    expected = (0.1, 100.0)
    ok = True
    for n in (None, 2, 5):
        got = ranges(n)
        good = isinstance(got, dict) and np.allclose(got["X"], expected, rtol=1e-6)
        ok &= good
        print(f"max_intermediate_outputs={n!s:4}  range of X = {got}   expected {expected}  {'OK' if good else 'WRONG'}")
    sys.exit(0 if ok else 1)
