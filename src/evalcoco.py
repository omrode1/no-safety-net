"""COCO bbox AP with faster-coco-eval, restricted to a given list of image ids.

Settings are fixed for every model (§3.4): detections come in at conf=0.001, max_det=300,
and no score threshold is applied here.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from src.common import COCO, VAL_ANN, ensure_val_ann

# Memory (NOTES 2026-11-29, overnight): avoid re-parsing the annotation JSON in every process. Category ids come from a tiny cached file, and subset evaluations load the cached subset GT file instead.
# AP is identical either way: COCOeval is restricted to the same image ids and the category list is the same.
CATS = COCO / "annotations" / "categories_val2017.json"

STAT_NAMES = ["AP", "AP50", "AP75", "APs", "APm", "APl", "AR1", "AR10", "AR100", "ARs", "ARm", "ARl"]


@lru_cache(maxsize=2)
def _gt(path: str = str(VAL_ANN)):
    from faster_coco_eval import COCO as CocoApi

    if path == str(VAL_ANN):
        ensure_val_ann()
    return CocoApi(path)


@lru_cache(maxsize=1)
def cat_ids() -> list[int]:
    """Model class index (0..79) -> COCO category id. COCO's 80 ids in sorted order is the
    standard mapping that Ultralytics' coco80_to_coco91_class also encodes."""
    if not CATS.exists():
        ensure_val_ann()
        CATS.write_text(json.dumps(json.loads(Path(VAL_ANN).read_text())["categories"]))
    return sorted(c["id"] for c in json.loads(CATS.read_text()))


def to_coco_json(image_id: int, boxes: np.ndarray, scores: np.ndarray, cls: np.ndarray) -> list[dict]:
    ids = cat_ids()
    out = []
    for b, s, c in zip(boxes, scores, cls):
        x1, y1, x2, y2 = (float(v) for v in b)
        out.append({"image_id": int(image_id), "category_id": ids[int(c)],
                    "bbox": [round(x1, 3), round(y1, 3), round(x2 - x1, 3), round(y2 - y1, 3)],
                    "score": round(float(s), 5)})
    return out


def to_coco_array(image_id: int, boxes: np.ndarray, scores: np.ndarray, cls: np.ndarray) -> np.ndarray:
    """Same detections as to_coco_json, as rows [image_id, x, y, w, h, score, category_id] with identical rounding.
    ~50 bytes per detection instead of a Python dict (~500 B): at 5000 images x 300 dets x 2 heads the dict
    list alone needed 2-3 GB of RAM, more than this laptop had free (full-val, NOTES 2026-11-29)."""
    if len(scores) == 0:
        return np.zeros((0, 7))
    b = np.asarray(boxes, float)
    xywh = np.round(np.stack([b[:, 0], b[:, 1], b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], 1), 3)
    cat = np.asarray(cat_ids())[np.asarray(cls, int)]
    return np.column_stack([np.full(len(scores), int(image_id)), xywh, np.round(np.asarray(scores, float), 5), cat])


def coco_ap(dets, image_ids: list[int]) -> dict:
    """dets: list of COCO result dicts, or an (N, 7) array from to_coco_array."""
    from faster_coco_eval import COCOeval_faster

    if len(set(image_ids)) < 5000:
        from src.tide_eval import subset_gt

        gt = _gt(str(subset_gt(image_ids)))
    else:
        gt = _gt()
    if len(dets) == 0:
        return {k: 0.0 for k in STAT_NAMES}
    dt = gt.loadRes(dets)  # faster_coco_eval accepts the (N, 7) array natively (no dict list in memory)
    e = COCOeval_faster(gt, dt, "bbox", print_function=lambda *a, **k: None)
    e.params.imgIds = list(image_ids)
    e.evaluate()
    e.accumulate()
    e.summarize()
    return {k: float(v) for k, v in zip(STAT_NAMES, e.stats)}
