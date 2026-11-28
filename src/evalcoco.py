"""COCO bbox AP with faster-coco-eval, restricted to a given list of image ids.

Settings are fixed for every model (§3.4): detections come in at conf=0.001, max_det=300,
and no score threshold is applied here.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from src.common import VAL_ANN

STAT_NAMES = ["AP", "AP50", "AP75", "APs", "APm", "APl", "AR1", "AR10", "AR100", "ARs", "ARm", "ARl"]


@lru_cache(maxsize=1)
def _gt():
    from faster_coco_eval import COCO

    return COCO(str(VAL_ANN))


@lru_cache(maxsize=1)
def cat_ids() -> list[int]:
    """Model class index (0..79) -> COCO category id. COCO's 80 ids in sorted order is the
    standard mapping that Ultralytics' coco80_to_coco91_class also encodes."""
    return sorted(c["id"] for c in _gt().dataset["categories"])


def to_coco_json(image_id: int, boxes: np.ndarray, scores: np.ndarray, cls: np.ndarray) -> list[dict]:
    ids = cat_ids()
    out = []
    for b, s, c in zip(boxes, scores, cls):
        x1, y1, x2, y2 = (float(v) for v in b)
        out.append({"image_id": int(image_id), "category_id": ids[int(c)],
                    "bbox": [round(x1, 3), round(y1, 3), round(x2 - x1, 3), round(y2 - y1, 3)],
                    "score": round(float(s), 5)})
    return out


def coco_ap(dets: list[dict], image_ids: list[int]) -> dict:
    from faster_coco_eval import COCOeval_faster

    gt = _gt()
    if not dets:
        return {k: 0.0 for k in STAT_NAMES}
    dt = gt.loadRes(dets)
    e = COCOeval_faster(gt, dt, "bbox", print_function=lambda *a, **k: None)
    e.params.imgIds = list(image_ids)
    e.evaluate()
    e.accumulate()
    e.summarize()
    return {k: float(v) for k, v in zip(STAT_NAMES, e.stats)}
