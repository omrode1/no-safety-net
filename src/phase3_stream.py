"""Phase 3 for full val2017 (5000 images) on a 7.4 GB laptop: same metrics as src/phase3.py, streamed by shard.

Why a separate module: phase3.py loads whole dumps (~1 GB per config at 5000 images) and re-parses the GT JSON, which
this machine cannot afford next to everything else (several runs were killed for low memory, NOTES 2026-11-28). This
module reuses phase3's metric functions unchanged and only changes how data is held:
  - dumps are read one shard (500 images) at a time, FP32 and all seeds of a family together, then dropped;
  - per-image detection records are trimmed to detections with score >= KEEP_SCORE after matching: every threshold-based
    metric (best_threshold grid >= 0.05, counts, flips, duplicates, calibration at the operating threshold) is unchanged;
  - ground truth is cached once as compact arrays (data/coco/annotations/gt_val2017.npz).
TIDE is optional (--tide): tidecv loads the full GT in Python objects, so it runs only if asked.

Usage: python -m src.phase3_stream --source runs/<phase2 full-val dir> [--b 1000] [--tide]
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.common import COCO, ensure_val_ann, new_run_dir, write_env
from src.heads import HEADS
from src.phase3 import det_record, family_of, image_metrics, summarize_family

KEEP_SCORE = 0.05  # lowest threshold any Phase 3 metric evaluates (best_threshold grid starts at 0.05)
GT_CACHE = COCO / "annotations" / "gt_val2017.npz"


def build_gt_cache() -> None:
    """One-time: full val GT -> compact arrays (boxes xyxy, class index, crowd) with per-image offsets."""
    if GT_CACHE.exists():
        return
    d = json.loads(ensure_val_ann().read_text())
    cat = {c: i for i, c in enumerate(sorted(c["id"] for c in d["categories"]))}
    per = defaultdict(list)
    for a in d["annotations"]:
        x, y, w, h = a["bbox"]
        per[a["image_id"]].append((x, y, x + w, y + h, cat[a["category_id"]], int(a["iscrowd"])))
    ids = sorted(im["id"] for im in d["images"])
    del d
    rows = [r for i in ids for r in per.get(i, [])]
    offs = np.concatenate([[0], np.cumsum([len(per.get(i, [])) for i in ids])])
    arr = np.array(rows, float).reshape(-1, 6)
    np.savez(GT_CACHE, ids=np.array(ids), offs=offs, boxes=arr[:, :4], cls=arr[:, 4].astype(int), crowd=arr[:, 5].astype(bool))


_GT = {}


def load_gt_cached(image_ids) -> dict:
    # Read the cache ONCE and hand out small copies. The first version indexed the NpzFile per image: every z[key]
    # re-read the whole array, and each per-image slice was a view that kept its own full copy alive
    # (~1.6 MB x images: 0.76 GB at 500 images, ~8 GB at 5000). Found by measuring RSS per stage (NOTES 2026-11-29).
    if not _GT:
        build_gt_cache()
        with np.load(GT_CACHE) as zf:
            _GT.update({k: zf[k] for k in zf.files})
        _GT["pos"] = {int(i): k for k, i in enumerate(_GT["ids"])}
    z, out = _GT, {}
    for i in image_ids:
        k = z["pos"][int(i)]
        s = slice(z["offs"][k], z["offs"][k + 1])
        out[int(i)] = (z["boxes"][s].copy(), z["cls"][s].copy(), z["crowd"][s].copy())
    return out


def load_shard(path: Path) -> dict:
    """Same per-image structure as phase3.load_dump, for one shard file."""
    with np.load(path) as zf:
        z = {k: zf[k] for k in zf.files}
    out = {}
    for i, iid in enumerate(z["image_id"].tolist()):
        rec = {"meta": (float(z["ratio"][i]), tuple(z["pad"][i]), tuple(z["hw"][i]))}
        for h in HEADS:
            co, do = z[f"{h}_cand_offsets"], z[f"{h}_dets_offsets"]
            cs, ds = slice(co[i], co[i + 1]), slice(do[i], do[i + 1])
            rec[h] = {"anchor": z[f"{h}_cand_anchor"][cs].astype(np.int64), "logits": z[f"{h}_cand_logits"][cs],
                      "box": z[f"{h}_cand_box"][cs], "det_box": z[f"{h}_dets_box"][ds].astype(np.float64),
                      "det_score": z[f"{h}_dets_score"][ds].astype(np.float64),
                      "det_cls": z[f"{h}_dets_cls"][ds].astype(np.int64),
                      "det_anchor": z[f"{h}_dets_anchor"][ds].astype(np.int64)}
        out[iid] = rec
    return out


def compact(rec: dict) -> dict:
    """Drop detections below KEEP_SCORE after matching. GT-level fields are kept whole."""
    k = rec["score"] >= KEEP_SCORE
    out = dict(rec)
    for key in ("score", "tp", "ignored", "iou", "dup", "laece_target", "cls"):
        out[key] = rec[key][k]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--b", type=int, default=1000)
    ap.add_argument("--tide", action="store_true")
    a = ap.parse_args()
    src = a.source.resolve()
    p2 = json.loads((src / "metrics.json").read_text())["configs"]
    fams = defaultdict(list)
    for p in sorted((src / "dumps").iterdir()):
        f = family_of(p.name)
        if f:
            fams[f].append(p.name)
    shards = sorted(p.name for p in (src / "dumps" / "fp32").glob("shard_*.npz"))
    run = new_run_dir(f"phase3s-{src.name.split('_')[1]}")
    write_env(run, {"phase": 3, "streamed": True, "source": str(src.relative_to(src.parents[1])), "bootstrap": a.b,
                    "keep_score": KEEP_SCORE, "families": dict(fams), "tide": a.tide,
                    "threshold": "F1-optimal for FP32 on split A (even positions)", "eval_split": "B (odd positions)"})
    print("run dir:", run, flush=True)
    out = {"families": {}}
    for fam, cfgs in fams.items():
        per_head = {h: [{"img": {}, "rec": {}} for _ in cfgs] for h in HEADS}
        ref_records = {h: {} for h in HEADS}
        ids = []
        for sh in shards:
            ref = load_shard(src / "dumps" / "fp32" / sh)
            gt = load_gt_cached(ref)
            ids += sorted(ref)
            for h in HEADS:
                for i in ref:
                    ref_records[h][i] = compact(det_record(ref[i], h, gt[i]))
            for k, cfg in enumerate(cfgs):
                q = load_shard(src / "dumps" / cfg / sh)
                for h in HEADS:
                    for i in ref:
                        per_head[h][k]["img"][i] = image_metrics(ref[i], q[i], gt[i], h)
                        per_head[h][k]["rec"][i] = compact(det_record(q[i], h, gt[i]))
                del q
            del ref
            print(f"  {fam}: {sh} done ({len(ids)} images)", flush=True)
        ids = sorted(ids)
        out["families"][fam] = {"configs": cfgs}
        for h in HEADS:
            res = summarize_family(fam, per_head[h], ref_records[h], ids, a.b)
            res["dAP_per_seed"] = [p2[c]["dAP"][h] for c in cfgs]
            res["dAP_mean_over_seeds"] = float(np.mean(res["dAP_per_seed"]))
            out["families"][fam][h] = res
        (run / "metrics.json").write_text(json.dumps(out, indent=2, default=float))
        del per_head, ref_records
    if a.tide:
        from src.tide_eval import dets_to_coco, subset_gt, tide_errors

        gt_file = subset_gt(ids)
        for name in ["fp32"] + [c for cs in fams.values() for c in cs]:
            dump = {}
            for sh in shards:
                dump.update(load_shard(src / "dumps" / name / sh))
            out.setdefault("tide", {})[name] = {h: tide_errors(gt_file, dets_to_coco(dump, h), f"{name}_{h}") for h in HEADS}
            del dump
            (run / "metrics.json").write_text(json.dumps(out, indent=2, default=float))
    print("->", run / "metrics.json")


if __name__ == "__main__":
    main()
