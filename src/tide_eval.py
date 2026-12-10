"""TIDE error decomposition (Bolya et al., ECCV 2020) for dumped detections, incl. Dupe error (P2).

TIDE counts every GT image in the annotation file, so it needs a GT file restricted to the evaluated
images (otherwise every unevaluated image would add misses). That file is derived from
instances_val2017.json and cached under data/ (not committed; regenerated on demand).
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np

from src.common import COCO, VAL_ANN_FULL
from src.heads import HEADS

ERRORS = ("Cls", "Loc", "Both", "Dupe", "Bkg", "Miss")


def subset_gt(image_ids) -> Path:
    ids = sorted(int(i) for i in image_ids)
    # "_seg": built from the full annotations (2026-12-10). Older caches without the suffix may be box-only and are
    # never reused. (hash() of a tuple of ints is not salted by PYTHONHASHSEED, so the name is stable across runs.)
    out = COCO / "annotations" / f"instances_val2017_subset{len(ids)}_{abs(hash(tuple(ids))) % 10**8}_seg.json"
    if not out.exists():
        # From the full annotations, not the box-only copy: tidecv's COCO loader converts every annotation's
        # 'segmentation' to a mask, even in box mode, and fails without it (NOTES 2026-12-10).
        d = json.loads(VAL_ANN_FULL.read_text())
        keep = set(ids)
        d["images"] = [im for im in d["images"] if im["id"] in keep]
        d["annotations"] = [a for a in d["annotations"] if a["image_id"] in keep]
        out.write_text(json.dumps(d))
    return out


def dets_to_coco(dump: dict, head: str) -> list[dict]:
    """dump: phase3.load_dump output."""
    from src.evalcoco import to_coco_json

    res = []
    for iid, rec in dump.items():
        d = rec[head]
        res += to_coco_json(iid, d["det_box"], d["det_score"], d["det_cls"])
    return res


def tide_errors(gt_file: Path, dets: list[dict], name: str) -> dict:
    """Main TIDE errors (dAP at IoU 0.5) plus the special FalsePos / FalseNeg errors."""
    from tidecv import TIDE, datasets

    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "dets.json"
        f.write_text(json.dumps(dets))
        gt = datasets.COCO(str(gt_file))
        gt.max_dets = 300  # TIDE's COCO loader defaults to 100; our evaluation uses 300 everywhere (§3.4)
        tide = TIDE()
        tide.evaluate(gt, datasets.COCOResult(str(f), name=name), mode=TIDE.BOX, name=name)
        main = tide.get_main_errors()[name]
        special = tide.get_special_errors()[name]
        ap50 = tide.runs[name].ap
    return {**{k: float(main[k]) for k in ERRORS}, **{k: float(v) for k, v in special.items()}, "AP50": float(ap50)}
