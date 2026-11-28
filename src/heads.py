"""Raw two-head outputs -> per-head decoded boxes / logits / final detections.

Shared by Phase 0 (sanity), Phase 2 (dumps) and anything else that consumes model outputs,
so every precision goes through byte-identical float post-processing.
"""
from __future__ import annotations

import numpy as np

from src import decode as D

HEADS = ("o2m", "o2o")  # o2m = one-to-many (+NMS), o2o = one-to-one (NMS-free)
LEVELS = ("p3", "p4", "p5")
# Graph output order of the raw two-head ONNX (src/rawhead.py). Lives here so this module needs no torch.
OUTPUT_NAMES = [f"{h}_{k}_{lv}" for h in HEADS for k in ("box", "cls") for lv in LEVELS]


def raw_to_heads(outs) -> dict:
    """12 raw tensors (each (1,C,H,W)) -> {head: (boxes xyxy model-input px (A,4), logits (A,80))}, float64."""
    o = {n: np.asarray(t, dtype=np.float64)[0] for n, t in zip(OUTPUT_NAMES, outs)}
    res = {}
    for h in HEADS:
        box = [o[f"{h}_box_{lv}"] for lv in LEVELS]
        cls = [o[f"{h}_cls_{lv}"] for lv in LEVELS]
        pts, strd = D.make_anchors([b.shape[1:] for b in box])
        raw_box = D.concat_levels(box)  # (A, 4*reg_max): YOLO26 reg_max=1, YOLOv10 reg_max=16 (DFL)
        dist = D.dfl(raw_box, raw_box.shape[1] // 4)
        res[h] = (D.decode_boxes(dist, pts, strd), D.concat_levels(cls))
    return res


def split_outputs(outs) -> dict:
    """Like raw_to_heads but with sigmoid scores instead of logits."""
    return {h: (b, D.sigmoid(l)) for h, (b, l) in raw_to_heads(outs).items()}


def detections(heads_sig: dict, ratio, pad, hw) -> dict:
    """Decoded heads (sigmoid scores) -> final detections per head, original-image coordinates.
    Fixed eval settings (§3.4): conf 0.001, max_det 300, NMS IoU 0.7 for the one-to-many head."""
    dets = {"o2m": D.postprocess_one2many(*heads_sig["o2m"]), "o2o": D.postprocess_one2one(*heads_sig["o2o"])}
    for d in dets.values():
        d["boxes"] = D.scale_to_original(d["boxes"], ratio, pad, hw)
    return dets


def detect(outs, ratio, pad, hw) -> dict:
    return detections(split_outputs(outs), ratio, pad, hw)
