"""Regression test to add upstream, in onnxruntime/test/python/quantization/test_calibration.py
(adapt to that file's existing helpers / unittest.TestCase class).

It fails on onnxruntime 1.32.0 and passes with fix.patch.
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper

from onnxruntime.quantization.calibrate import CalibrationDataReader, create_calibrator


class _Reader(CalibrationDataReader):
    def __init__(self, values):
        # A scalar fills all 4 channels; a list gives each channel its own value (per-channel case).
        self.it = iter({"X": np.broadcast_to(np.asarray(v, np.float32), (1, 4)).copy()} for v in values)

    def get_next(self):
        return next(self.it, None)


class TestMinMaxMaxIntermediateOutputs(unittest.TestCase):
    def _range(self, values, max_intermediate_outputs, per_channel=False):
        with tempfile.TemporaryDirectory() as d:
            x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 4])
            y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 4])
            zero = helper.make_tensor("zero", TensorProto.FLOAT, [1, 4], [0.0] * 4)
            g = helper.make_graph([helper.make_node("Add", ["X", "zero"], ["Y"])], "g", [x], [y], [zero])
            path = Path(d) / "m.onnx"
            onnx.save(helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)]), path)
            cal = create_calibrator(path, ["Add"], augmented_model_path=str(Path(d) / "aug.onnx"),
                                    extra_options={"max_intermediate_outputs": max_intermediate_outputs,
                                                   "per_channel": per_channel})
            cal.collect_data(_Reader(values))
            t = cal.compute_data().data["X"]
            return np.ravel(t.lowest), np.ravel(t.highest)

    def test_all_batches_contribute(self):
        values = [100.0, 0.1, 0.2, 0.3, 1.0]  # extreme value only in the first (flushed) batch
        expected = self._range(values, None)
        for n in (1, 2, 3, 5):  # 5 divides len(values): previously raised "No data is collected."
            with self.subTest(max_intermediate_outputs=n):
                np.testing.assert_allclose(self._range(values, n), expected, rtol=1e-6)

    def test_per_channel_batches_merge(self):
        # Batched merging previously used builtin min()/max(), which raise on per-channel arrays.
        values = [[100.0, 0.0, 0.0, 0.0]] + [[0.1 * i, 1.0, 2.0, 3.0] for i in range(1, 5)]
        expected = self._range(values, None, per_channel=True)
        self.assertEqual(expected[0].size, 4)  # really per-channel
        for n in (1, 2, 3, 5):
            with self.subTest(max_intermediate_outputs=n):
                np.testing.assert_allclose(self._range(values, n, per_channel=True), expected, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
