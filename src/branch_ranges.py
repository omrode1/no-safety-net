"""INT8 step sizes of each detection-head branch, read from the quantized QDQ models (no inference needed).

Hypothesis (NOTES, margin analysis): YOLO26n's INT8 shift hits the one-to-one class branch selectively. If its activations
span a much wider range (e.g. suppressed predictions pushed to very negative logits, the "specialist strategy"), its INT8
step is coarser. For every Conv in the head branches we read the scale of the activation entering it (the
DequantizeLinear on input 0) and, for the last conv of each branch, the scale of its output (the Q/DQ on the graph output).
range ~= scale * 255 for 8-bit activations.

Usage: python -m src.branch_ranges <int8 model.onnx> [...]   -> markdown table per model
"""
from __future__ import annotations

import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

BRANCH = re.compile(r"^/(one2one_cv[23]|cv[23])\.(\d)/")
NAMES = {"cv2": "o2m box", "cv3": "o2m cls", "one2one_cv2": "o2o box", "one2one_cv3": "o2o cls"}


def head_scales(path: Path) -> dict:
    import onnx
    from onnx import numpy_helper

    m = onnx.load(str(path))
    init = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    prod = {o: n for n in m.graph.node for o in n.output}
    outputs = {o.name for o in m.graph.output}
    res = defaultdict(lambda: {"in_scales": [], "out_scale": None})
    for n in m.graph.node:
        mm = BRANCH.match(n.name)
        if not (n.op_type == "Conv" and mm):
            continue
        key = (NAMES[mm.group(1)], int(mm.group(2)))
        dq = prod.get(n.input[0])
        if dq is not None and dq.op_type == "DequantizeLinear" and dq.input[1] in init:
            res[key]["in_scales"].append(float(np.asarray(init[dq.input[1]]).max()))
    for o in outputs:  # last conv of each branch feeds a Q -> DQ -> graph output
        dq = prod.get(o)
        if dq is None or dq.op_type != "DequantizeLinear":
            continue
        branch = {"o2m_box": "o2m box", "o2m_cls": "o2m cls", "o2o_box": "o2o box", "o2o_cls": "o2o cls"}[o[:7]]
        level = {"p3": 0, "p4": 1, "p5": 2}[o[-2:]]
        res[(branch, level)]["out_scale"] = float(np.asarray(init[dq.input[1]]).max())
    return dict(res)


def table(path: Path) -> str:
    r = head_scales(path)
    lines = [f"### {path}", "", "| branch | level | median input step | max input step | output step (range ≈ ×255) |",
             "|---|---|---|---|---|"]
    for key in sorted(r):
        v = r[key]
        ins = v["in_scales"]
        lines.append(f"| {key[0]} | P{key[1] + 3} | {np.median(ins):.4f} | {max(ins):.4f} | "
                     f"{v['out_scale']:.4f} (≈{v['out_scale'] * 255:.0f}) |" if ins and v["out_scale"] else
                     f"| {key[0]} | P{key[1] + 3} | {np.median(ins) if ins else float('nan'):.4f} | - | - |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    for p in sys.argv[1:]:
        print(table(Path(p)))
