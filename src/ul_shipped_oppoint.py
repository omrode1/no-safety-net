"""Operating-point duplicates and objects lost for a ul_shipped_check run, from Ultralytics' own predictions.json.

TIDE's Dupe error is an AP-level number over all confidences; ultralytics#27751 quotes duplicates per image at the
reference model's F1-optimal confidence. This computes that on the shipped export (one-to-one head only): the reference
is the run's FP16 engine (the deployment baseline); its F1-optimal threshold is applied to every variant. 95% CIs by
bootstrap over images (2000 resamples, seed 0). Same metric code as the study (src/metrics/oppoint.py).

  python -m src.ul_shipped_oppoint runs/<date>_ul-shipped-trt11-yolo26n_<time>   (writes oppoint.json there)
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.metrics.oppoint import best_threshold, dupes, flips, image_record

ANN = Path(__file__).resolve().parents[1] / "data" / "coco" / "annotations" / "instances_val2017.json"


def load_gt():
    a = json.loads(ANN.read_text())
    cats = sorted(c["id"] for c in a["categories"])
    gt = defaultdict(lambda: ([], [], []))
    for o in a["annotations"]:
        x, y, w, h = o["bbox"]
        b, c, cr = gt[o["image_id"]]
        b.append([x, y, x + w, y + h]); c.append(o["category_id"]); cr.append(bool(o["iscrowd"]))
    return [i["id"] for i in a["images"]], gt


def records(pred_json: Path, ids, gt):
    from src.ul_shipped_check import to_coco_ids

    det = defaultdict(lambda: ([], [], []))
    for d in json.loads(to_coco_ids(pred_json).read_text()):
        x, y, w, h = d["bbox"]
        b, s, c = det[d["image_id"]]
        b.append([x, y, x + w, y + h]); s.append(d["score"]); c.append(d["category_id"])
    out = []
    for i in ids:
        b, s, c = det[i]
        gb, gc, gcr = gt[i]
        out.append(image_record(b, s, c, gb, gc, gcr))
    return out


def boot(x: np.ndarray, n=2000, seed=0):
    r = np.random.default_rng(seed)
    m = np.array([x[r.integers(0, len(x), len(x))].mean() for _ in range(n)])
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main(run: Path) -> None:
    ids, gt = load_gt()
    recs = {v.parent.parent.name: records(v, ids, gt) for v in sorted(run.glob("*/val/predictions.json"))}
    ref = recs["fp16"]
    t = best_threshold(ref)
    ref_d = np.array([dupes(r, t) for r in ref], float)
    out = {"reference": "fp16", "threshold_f1_opt": t, "dupes_per_img_ref": float(ref_d.mean()), "variants": {}}
    for v, rs in recs.items():
        d = np.array([dupes(r, t) for r in rs], float)
        fl = [flips(a, b, t, t) for a, b in zip(ref, rs)]
        lost = np.array([f["lost"] for f in fl], float)
        ngt = np.array([f["n_gt"] for f in fl], float)
        det_ref = sum(int((a["gt_score"] >= t).sum()) for a in ref)
        out["variants"][v] = {"dupes_per_img": float(d.mean()), "ddupes_per_img": boot(d - ref_d),
                              "objects_lost_frac_of_ref_detected": float(lost.sum() / max(det_ref, 1)),
                              "n_gt": int(ngt.sum())}
        print(f"{v:12s} dupes/img {ref_d.mean():.3f} -> {d.mean():.3f}  delta {boot(d - ref_d)}  "
              f"lost {100 * lost.sum() / max(det_ref, 1):.1f}% of FP16-detected", flush=True)
    (run / "oppoint.json").write_text(json.dumps(out, indent=2))
    print("t =", t, "->", run / "oppoint.json")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
