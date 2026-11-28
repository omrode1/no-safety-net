"""Wrap an Ultralytics end-to-end YOLO (YOLO26 / YOLOv10) so it returns raw head tensors
from BOTH heads in one forward pass.

Why one graph with both heads instead of two ONNX files: the heads share the exact same
backbone and neck features (Detect.forward computes both from the same x). One graph makes
"same backbone" true by construction, and INT8 calibration of the backbone is then literally
shared, so any FP32-vs-INT8 difference between heads comes from the heads alone.

Outputs (12 for 3 levels), each (1, C, H, W), raw conv outputs with no sigmoid and no decode:
  o2m_box_p{3,4,5} (C=4),  o2m_cls_p{3,4,5} (C=80)   one-to-many head (used with NMS)
  o2o_box_p{3,4,5} (C=4),  o2o_cls_p{3,4,5} (C=80)   one-to-one head (NMS-free)
Never call Ultralytics fuse() on these models: on end2end models it deletes one of the heads.
"""
from __future__ import annotations

import torch
from torch import nn

LEVELS = ("p3", "p4", "p5")
OUTPUT_NAMES = [f"{h}_{k}_{lv}" for h in ("o2m", "o2o") for k in ("box", "cls") for lv in LEVELS]


class RawHeads(nn.Module):
    def __init__(self, det_model: nn.Module):
        super().__init__()
        self.layers = det_model.model  # nn.Sequential with .f (from) and .i (index) on each layer
        self.save = set(det_model.save)
        self.detect = self.layers[-1]
        if getattr(self.detect, "one2one_cv2", None) is None or self.detect.cv2 is None:
            raise ValueError("model must have both one-to-many and one-to-one heads (was fuse() called?)")
        if self.detect.reg_max != 1:
            raise NotImplementedError("decode.py assumes reg_max == 1 (no DFL); YOLOv10 needs a DFL decode")

    def features(self, x):
        """Run every layer except Detect, following Ultralytics' _predict_once routing."""
        y = []
        for m in self.layers[:-1]:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x)
            y.append(x if m.i in self.save else None)
        f = self.detect.f
        return [x if j == -1 else y[j] for j in f]

    def forward(self, x):
        feats = self.features(x)
        d = self.detect
        out = []
        for box_head, cls_head in ((d.cv2, d.cv3), (d.one2one_cv2, d.one2one_cv3)):
            out += [box_head[i](feats[i]) for i in range(d.nl)]
            out += [cls_head[i](feats[i]) for i in range(d.nl)]
        return tuple(out)


def load_rawheads(weights: str) -> RawHeads:
    from ultralytics import YOLO

    m = YOLO(weights).model.float().eval()
    return RawHeads(m).eval()


def export_onnx(model: RawHeads, path, opset: int = 17) -> None:
    x = torch.zeros(1, 3, 640, 640)
    torch.onnx.export(model, x, str(path), opset_version=opset, input_names=["images"],
                      output_names=OUTPUT_NAMES, dynamo=False, do_constant_folding=True)
