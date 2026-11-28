"""Float post-processing of raw YOLO head tensors, done in NumPy outside the ONNX graph.

Why outside the graph: START_HERE §3.1. If top-k, sigmoid and concat live inside the
graph, INT8 can quantize a tensor that mixes pixel coordinates with confidences and
wipe the scores out. Here the graph only emits raw per-level conv outputs; everything
below runs in float64/float32 Python, identically for FP32, FP16 and INT8 models.

Every function mirrors Ultralytics 8.4.x behaviour (see ultralytics/nn/modules/head.py
Detect._inference / get_topk_index and ultralytics/utils/nms.py), so our AP matches
Ultralytics' AP for the same input. Parity is checked in src/phase0_sanity.py.
"""
from __future__ import annotations

import numpy as np

STRIDES = (8, 16, 32)


def make_anchors(shapes: list[tuple[int, int]], strides=STRIDES, offset: float = 0.5):
    """Anchor centres in grid units and their stride, row-major per level.

    shapes: [(H, W), ...] per level. Returns points (A, 2) as (x, y) and stride (A,).
    Same order as Ultralytics make_anchors, so anchor index i means the same cell everywhere.
    """
    pts, strd = [], []
    for (h, w), s in zip(shapes, strides):
        sy, sx = np.meshgrid(np.arange(h) + offset, np.arange(w) + offset, indexing="ij")
        pts.append(np.stack([sx.ravel(), sy.ravel()], -1))
        strd.append(np.full(h * w, s, dtype=np.float64))
    return np.concatenate(pts).astype(np.float64), np.concatenate(strd)


def concat_levels(per_level: list[np.ndarray]) -> np.ndarray:
    """[(C, H, W) per level] -> (A, C), anchors in Ultralytics order."""
    return np.concatenate([p.reshape(p.shape[0], -1) for p in per_level], axis=1).T


def dfl(raw: np.ndarray, reg_max: int) -> np.ndarray:
    """Distribution Focal Loss decode (YOLOv8/v10/11): (A, 4*reg_max) bin logits -> (A, 4) expected distances.

    Channel layout matches Ultralytics' DFL module (x.view(b, 4, reg_max, a)): side-major, i.e. channel
    side*reg_max + bin. Each side: softmax over bins, then sum(p_i * i). Runs in float here, never in the
    graph, so INT8 only touches the bin logits (§3.1). reg_max == 1 means no DFL (YOLO26): identity.
    """
    if reg_max == 1:
        return raw
    x = raw.reshape(len(raw), 4, reg_max)
    x = x - x.max(-1, keepdims=True)  # numerically stable softmax
    p = np.exp(x)
    p /= p.sum(-1, keepdims=True)
    return p @ np.arange(reg_max, dtype=p.dtype)


def decode_boxes(dist: np.ndarray, points: np.ndarray, stride: np.ndarray) -> np.ndarray:
    """ltrb distances (A, 4), grid units -> xyxy pixels (A, 4). Apply dfl() first when reg_max > 1."""
    x1y1 = points - dist[:, :2]
    x2y2 = points + dist[:, 2:]
    return np.concatenate([x1y1, x2y2], axis=1) * stride[:, None]


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _topk_desc(v: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k largest values, sorted descending (stable for ties)."""
    return np.argsort(-v, kind="stable")[:k]


def postprocess_one2one(boxes: np.ndarray, scores: np.ndarray, max_det: int = 300, conf: float = 0.001):
    """NMS-free path. Mirrors Detect.get_topk_index (non-agnostic, groups=1).

    Step 1: keep the max_det anchors with the highest max-class score.
    Step 2: among those anchors' (anchor, class) pairs, keep the top max_det.
    So one anchor can emit several classes, exactly like Ultralytics.
    Returns dict of boxes (N,4), scores (N,), cls (N,), anchor (N,) after the conf filter.
    """
    k = min(max_det, len(scores))
    ori = _topk_desc(scores.max(1), k)
    sub = scores[ori]  # (k, nc)
    flat = _topk_desc(sub.ravel(), k)
    nc = scores.shape[1]
    anchor = ori[flat // nc]
    cls = flat % nc
    s = sub.ravel()[flat]
    keep = s > conf
    return {"boxes": boxes[anchor][keep], "scores": s[keep], "cls": cls[keep], "anchor": anchor[keep]}


def postprocess_one2many(boxes, scores, conf: float = 0.001, iou: float = 0.7, max_det: int = 300,
                         max_nms: int = 30000, max_wh: float = 7680.0):
    """One-to-many + NMS path. Mirrors Ultralytics non_max_suppression with multi_label=True
    (the val default): every (anchor, class) above conf is a candidate, class-aware NMS by
    offsetting boxes per class. Uses torchvision NMS (imported lazily, so CI needs no torch).
    """
    import torch
    import torchvision

    a, c = np.nonzero(scores > conf)
    s = scores[a, c]
    order = np.argsort(-s, kind="stable")[:max_nms]
    a, c, s = a[order], c[order], s[order]
    b = boxes[a]
    off = b + (c[:, None] * max_wh)
    keep = torchvision.ops.nms(torch.from_numpy(off).float(), torch.from_numpy(s).float(), iou).numpy()[:max_det]
    return {"boxes": b[keep], "scores": s[keep], "cls": c[keep], "anchor": a[keep]}


def scale_to_original(boxes: np.ndarray, ratio: float, pad: tuple[float, float], orig_hw: tuple[int, int]):
    """Undo letterbox: model-input xyxy -> original-image xyxy, clipped to the image."""
    b = boxes.astype(np.float64).copy()
    b[:, [0, 2]] -= pad[0]
    b[:, [1, 3]] -= pad[1]
    b /= ratio
    h, w = orig_hw
    b[:, [0, 2]] = b[:, [0, 2]].clip(0, w)
    b[:, [1, 3]] = b[:, [1, 3]].clip(0, h)
    return b
