"""Phase 3: P1-P5 metrics from Phase 2 dumps (no model is run here; §6 "metrics recomputable from dumps").

For each quantized config family (e.g. INT8 MinMax-512 'emu', 3 calibration seeds) and each head:
  P1 box drift     per image: mean IoU(FP32 box, INT8 box) at FP32 anchors with max score >= 0.1
  P2 score gap     per GT: top1 - top2 score (GT class) among overlapping predictions, FP32 vs INT8,
                   on candidates (before NMS / top-k) and on final detections; + duplicates at threshold
  P3 rank          per image: Kendall tau-b over FP32 top-100 anchors; top-10 / top-100 Jaccard
  P4 calibration   D-ECE and LaECE_0 of detections kept at the operating threshold
  P5 op. point     F1 / LRP at the FP32-tuned threshold applied unchanged to INT8; GT flips
Operating thresholds are F1-optimal for FP32 on split A (even positions of the sorted image list) and
everything at a threshold is evaluated on split B (odd positions), so threshold choice and evaluation
never see the same images (Kuzucu et al., ECCV 2024).
Seeds: per-image (or per-GT) values are averaged over seeds first, then a paired bootstrap over images
gives the 95% CI. Writes a NEW run dir: runs/<date>_phase3-<source>_<time>/.

Usage: python -m src.phase3 --source runs/2026-11-28_phase2-yolo26n-subset500_172623 [--b 1000]
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.common import new_run_dir, write_env
from src.decode import scale_to_original, sigmoid
from src.heads import HEADS
from src.metrics import bootstrap as B
from src.metrics.calib import class_averaged_ece
from src.metrics.drift import anchor_drift
from src.metrics.gap import dets_as_class_scores, score_gaps
from src.metrics.match import match_image
from src.metrics.oppoint import best_threshold, dupes, f1, flips, image_record, lrp, total_counts
from src.metrics.rank import kendall_topk, topk_jaccard

K_OWN = 300  # each dump's own candidate budget (Phase 2 --k)


# ---------------------------------------------------------------- loading

def load_gt(image_ids) -> dict:
    # Read the small per-subset GT file (built once by tide_eval.subset_gt) instead of re-parsing the full annotations:
    # (The YOLOv10n Phase 3 low-memory kill was first blamed on this parse; the file is only 20 MB, so that was unlikely.)
    from src.tide_eval import subset_gt

    d = json.loads(subset_gt(image_ids).read_text())
    cat = {c: i for i, c in enumerate(sorted(c["id"] for c in d["categories"]))}
    want = set(int(i) for i in image_ids)
    gt = {i: ([], [], []) for i in want}
    for a in d["annotations"]:
        if a["image_id"] in want:
            x, y, w, h = a["bbox"]
            gt[a["image_id"]][0].append([x, y, x + w, y + h])
            gt[a["image_id"]][1].append(cat[a["category_id"]])
            gt[a["image_id"]][2].append(bool(a["iscrowd"]))
    return {i: (np.array(b, float).reshape(-1, 4), np.array(c, int), np.array(cr, bool)) for i, (b, c, cr) in gt.items()}


def load_dump(d: Path) -> dict:
    """-> {image_id: {"meta": (ratio, pad, hw), head: {...}}} with float64 arrays."""
    out = {}
    for f in sorted(d.glob("shard_*.npz")):
        with np.load(f) as zf:
            z = {k: zf[k] for k in zf.files}  # NpzFile re-reads from disk on every z[key]; read each array once
        for i, iid in enumerate(z["image_id"].tolist()):
            rec = {"meta": (float(z["ratio"][i]), tuple(z["pad"][i]), tuple(z["hw"][i]))}
            for h in HEADS:
                co, do = z[f"{h}_cand_offsets"], z[f"{h}_dets_offsets"]
                cs, ds = slice(co[i], co[i + 1]), slice(do[i], do[i + 1])
                # float32 as stored (halves RAM vs float64); metric code upcasts where it computes
                rec[h] = {"anchor": z[f"{h}_cand_anchor"][cs].astype(np.int64),
                          "logits": z[f"{h}_cand_logits"][cs],
                          "box": z[f"{h}_cand_box"][cs],
                          "det_box": z[f"{h}_dets_box"][ds].astype(np.float64),
                          "det_score": z[f"{h}_dets_score"][ds].astype(np.float64),
                          "det_cls": z[f"{h}_dets_cls"][ds].astype(np.int64),
                          "det_anchor": z[f"{h}_dets_anchor"][ds].astype(np.int64)}
            out[iid] = rec
    return out


# ---------------------------------------------------------------- per image

def prepare(rec: dict, head: str, own_only: bool) -> dict:
    """Candidate scores/boxes in original coords. own_only keeps this model's own top-K anchors
    (a quantized dump also stores the FP32 reference anchors, which must not count as its predictions)."""
    c = rec[head]
    scores = sigmoid(c["logits"].astype(np.float64))  # per-image upcast: same maths as float64 dumps
    mx = scores.max(1)
    own = np.sort(np.argsort(-mx, kind="stable")[:K_OWN]) if own_only else np.arange(len(mx))
    r, pad, hw = rec["meta"]
    return {"anchor": c["anchor"], "box_in": c["box"].astype(np.float64), "scores": scores, "max": mx, "own": own,
            "box": scale_to_original(c["box"], r, pad, hw)}


def image_metrics(ref_rec, q_rec, gt, head) -> dict:
    gb, gc, gcr = gt
    R, Q = prepare(ref_rec, head, own_only=False), prepare(q_rec, head, own_only=True)
    out = {}
    iou = anchor_drift(R["anchor"], R["box_in"], R["max"], Q["anchor"], Q["box_in"], min_score=0.1)
    out["drift_iou"] = float(iou.mean()) if len(iou) else np.nan
    out["drift_frac_lt09"] = float((iou < 0.9).mean()) if len(iou) else np.nan
    gr = score_gaps(R["box"], R["scores"], gb, gc, gcr)
    gq = score_gaps(Q["box"][Q["own"]], Q["scores"][Q["own"]], gb, gc, gcr)
    out["gap_cand_ref"], out["gap_cand_q"] = gr["gap"], gq["gap"]
    out["top2_cand_ref"], out["top2_cand_q"] = gr["top2"], gq["top2"]
    dr, dq = ref_rec[head], q_rec[head]
    out["gap_det_ref"] = score_gaps(dr["det_box"], dets_as_class_scores(dr["det_score"], dr["det_cls"]), gb, gc, gcr)["gap"]
    out["gap_det_q"] = score_gaps(dq["det_box"], dets_as_class_scores(dq["det_score"], dq["det_cls"]), gb, gc, gcr)["gap"]
    own_a, own_s = Q["anchor"][Q["own"]], Q["max"][Q["own"]]
    out["kendall100"] = kendall_topk(R["anchor"], R["max"], Q["anchor"], Q["max"], k=100)
    # Control for P3: rank agreement only among anchors FP32 scores >= 0.05. The NMS-free head's top-100 is
    # mostly near-zero scores whose order is noise; this asks whether ranking of *relevant* predictions changes.
    pos = R["max"] >= 0.05
    out["kendall_pos"] = (kendall_topk(R["anchor"][pos], R["max"][pos], Q["anchor"], Q["max"], k=10**6)
                          if pos.sum() >= 3 else np.nan)
    out["n_pos"] = int(pos.sum())
    out["jac10"] = topk_jaccard(R["anchor"], R["max"], own_a, own_s, k=10)
    out["jac100"] = topk_jaccard(R["anchor"], R["max"], own_a, own_s, k=100)
    return out


def det_record(rec, head, gt) -> dict:
    d = rec[head]
    gb, gc, gcr = gt
    r = image_record(d["det_box"], d["det_score"], d["det_cls"], gb, gc, gcr)
    # LaECE_0 target: IoU with a same-class GT under "any overlap" matching (tau -> 0)
    m0 = match_image(d["det_box"], d["det_score"], d["det_cls"], gb, gc, gcr, iou_thr=1e-9)
    r["laece_target"] = m0["iou"]
    r["cls"] = d["det_cls"]
    return r


# ---------------------------------------------------------------- aggregation helpers

def calib_at(records, t):
    conf, tgt_d, tgt_l, cls = [], [], [], []
    for r in records:
        k = (r["score"] >= t) & ~r["ignored"]
        conf.append(r["score"][k]); tgt_d.append(r["tp"][k].astype(float)); tgt_l.append(r["laece_target"][k])
        cls.append(r["cls"][k])
    conf, tgt_d, tgt_l, cls = map(np.concatenate, (conf, tgt_d, tgt_l, cls))
    return class_averaged_ece(conf, tgt_d, cls), class_averaged_ece(conf, tgt_l, cls)


def summarize_family(name, seeds_data, ref_records, ids, b) -> dict:
    """seeds_data: list over seeds of {"img": {iid: image_metrics}, "rec": {iid: det_record}} for one head."""
    n_seeds = len(seeds_data)
    res = {"seeds": n_seeds}
    # P1 / P3 per image, averaged over seeds
    for key in ("drift_iou", "drift_frac_lt09", "kendall100", "kendall_pos", "n_pos", "jac10", "jac100"):
        v = np.nanmean([[s["img"][i][key] for i in ids] for s in seeds_data], axis=0)
        res[key] = B.mean_ci(v, b=b)
    # P2 per GT: paired delta, averaged over seeds; resample images
    for kind in ("cand", "det"):
        ref = np.concatenate([seeds_data[0]["img"][i][f"gap_{kind}_ref"] for i in ids])
        q = np.nanmean([np.concatenate([s["img"][i][f"gap_{kind}_q"] for i in ids]) for s in seeds_data], axis=0)
        grp = np.concatenate([np.full(len(seeds_data[0]["img"][i][f"gap_{kind}_ref"]), n) for n, i in enumerate(ids)])
        ok = np.isfinite(ref) & np.isfinite(q)
        res[f"gap_{kind}_ref"] = B.grouped_mean_ci(ref[ok], grp[ok], b=b)
        res[f"gap_{kind}_q"] = B.grouped_mean_ci(q[ok], grp[ok], b=b)
        res[f"dgap_{kind}"] = B.grouped_mean_ci(q[ok] - ref[ok], grp[ok], b=b)
        if kind == "cand":
            t2r = np.concatenate([seeds_data[0]["img"][i]["top2_cand_ref"] for i in ids])
            t2q = np.nanmean([np.concatenate([s["img"][i]["top2_cand_q"] for i in ids]) for s in seeds_data], axis=0)
            ok2 = np.isfinite(t2r) & np.isfinite(t2q)
            res["dtop2_cand"] = B.grouped_mean_ci(t2q[ok2] - t2r[ok2], grp[ok2], b=b)
    # P4 / P5 on split B at the FP32 threshold from split A
    A, Bs = ids[0::2], ids[1::2]
    t_ref = best_threshold([ref_records[i] for i in A])
    t_own = [best_threshold([s["rec"][i] for i in A]) for s in seeds_data]
    res["t_ref"], res["t_q_own"] = t_ref, t_own
    nB = len(Bs)
    refB = [ref_records[i] for i in Bs]
    qB = [[s["rec"][i] for i in Bs] for s in seeds_data]

    # Per-image [TP, FP, FN, loc] at each fixed threshold, computed once; a resample just sums rows.
    from src.metrics.oppoint import counts as _counts

    c_ref = np.array([_counts(r, t_ref) for r in refB])
    c_q_ref_t = [np.array([_counts(r, t_ref) for r in qb]) for qb in qB]
    c_q_own_t = [np.array([_counts(r, t_own[k]) for r in qb]) for k, qb in enumerate(qB)]

    def op_stat(fn, own=False):
        cq = c_q_own_t if own else c_q_ref_t

        def stat(idx):
            return np.mean([fn(c[idx].sum(0)) for c in cq]) - fn(c_ref[idx].sum(0))
        return stat

    res["f1_ref"] = f1(total_counts(refB, t_ref))
    res["lrp_ref"] = lrp(total_counts(refB, t_ref))
    res["df1_at_ref_t"] = B.bootstrap_ci(op_stat(f1), nB, b=b)
    res["dlrp_at_ref_t"] = B.bootstrap_ci(op_stat(lrp), nB, b=b)
    res["df1_at_own_t"] = B.bootstrap_ci(op_stat(f1, own=True), nB, b=b)
    res["dlrp_at_own_t"] = B.bootstrap_ci(op_stat(lrp, own=True), nB, b=b)
    dup_ref = np.array([dupes(r, t_ref) for r in refB], float)
    dup_q = np.mean([[dupes(r, t_ref) for r in qb] for qb in qB], axis=0)
    res["dupes_per_img_ref"] = float(dup_ref.mean())
    res["ddupes_per_img"] = B.mean_ci(dup_q - dup_ref, b=b)
    fl = [[flips(refB[j], qb[j], t_ref, t_ref) for j in range(nB)] for qb in qB]
    lost = np.mean([[f["lost"] for f in s] for s in fl], axis=0)
    gained = np.mean([[f["gained"] for f in s] for s in fl], axis=0)
    ngt = np.array([f["n_gt"] for f in fl[0]], float)
    res["flips_lost_frac"] = B.bootstrap_ci(lambda i: lost[i].sum() / max(ngt[i].sum(), 1), nB, b=b)
    res["flips_gained_frac"] = B.bootstrap_ci(lambda i: gained[i].sum() / max(ngt[i].sum(), 1), nB, b=b)

    def cal_stat(which):
        def stat(idx):
            r = calib_at([refB[j] for j in idx], t_ref)[which]
            return np.mean([calib_at([qb[j] for j in idx], t_ref)[which] for qb in qB]) - r
        return stat

    bc = max(b // 5, 100)  # calibration resamples are slower; fewer suffice for a CI on the delta
    res["dece_ref"], res["laece_ref"] = calib_at(refB, t_ref)
    res["ddece"] = B.bootstrap_ci(cal_stat(0), nB, b=bc)
    res["dlaece"] = B.bootstrap_ci(cal_stat(1), nB, b=bc)
    return res


def family_of(config: str) -> str | None:
    """int8_minmax_n512_s8_s0_emu -> int8_minmax_n512_s8_emu ; fp16 -> fp16 ; fp32 -> None."""
    if config == "fp32":
        return None
    # Only the seed right before the exec suffix. A plain r"_s\d+_" also matches the activation type "_s8_"
    # (first Phase 3 run grouped by seed instead of averaging seeds; NOTES 2026-11-28).
    return re.sub(r"_s\d+_(emu|real|ov|trt)$", r"_\1", config)


# ---------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True, help="Phase 2 run dir")
    ap.add_argument("--b", type=int, default=1000, help="bootstrap resamples")
    ap.add_argument("--skip", default=None, help="regex: config families to leave out (e.g. a broken fp16 arm)")
    a = ap.parse_args()
    src = a.source.resolve()
    p2 = json.loads((src / "metrics.json").read_text())["configs"]
    run = new_run_dir(f"phase3-{src.name.split('_')[1]}")
    write_env(run, {"phase": 3, "source": str(src.relative_to(src.parents[1])), "bootstrap": a.b,
                    "drift_min_score": 0.1, "gap_iou": 0.5, "kendall_k": 100, "jaccard_k": [10, 100],
                    "threshold": "F1-optimal for FP32 on split A (even positions)", "eval_split": "B (odd positions)",
                    "ece_bins": 25, "match_iou": 0.5, "laece_match_iou": "> 0"})
    print("run dir:", run, flush=True)

    ref = load_dump(src / "dumps" / "fp32")
    ids = sorted(ref)
    gt = load_gt(ids)
    ref_records = {h: {i: det_record(ref[i], h, gt[i]) for i in ids} for h in HEADS}
    families = defaultdict(list)
    for cfg in sorted(p.name for p in (src / "dumps").iterdir()):
        fam = family_of(cfg)
        if fam and not (a.skip and re.search(a.skip, fam)):
            families[fam].append(cfg)

    from src.tide_eval import dets_to_coco, subset_gt, tide_errors

    gt_file = subset_gt(ids)
    out = {"tide_fp32": {h: tide_errors(gt_file, dets_to_coco(ref, h), f"fp32_{h}") for h in HEADS}, "families": {}}
    for fam, cfgs in families.items():
        per_head = {h: [] for h in HEADS}
        tide = {h: [] for h in HEADS}
        for cfg in cfgs:
            q = load_dump(src / "dumps" / cfg)
            for h in HEADS:
                per_head[h].append({"img": {i: image_metrics(ref[i], q[i], gt[i], h) for i in ids},
                                    "rec": {i: det_record(q[i], h, gt[i]) for i in ids}})
                tide[h].append(tide_errors(gt_file, dets_to_coco(q, h), f"{cfg}_{h}"))
            del q
            print(f"  loaded {cfg}", flush=True)
        out["families"][fam] = {"configs": cfgs}
        for h in HEADS:
            res = summarize_family(fam, per_head[h], ref_records[h], ids, a.b)
            daps = [p2[c]["dAP"][h] for c in cfgs]
            res["dAP_mean_over_seeds"] = float(np.mean(daps))
            res["dAP_per_seed"] = daps
            res["tide_per_seed"] = tide[h]
            res["dtide_mean"] = {k: float(np.mean([t[k] for t in tide[h]]) - out["tide_fp32"][h][k])
                                 for k in out["tide_fp32"][h]}
            out["families"][fam][h] = res
            (run / "metrics.json").write_text(json.dumps(out, indent=2, default=float))
        print(f"done {fam}", flush=True)
    (run / "metrics.json").write_text(json.dumps(out, indent=2, default=float))
    print("->", run / "metrics.json")


if __name__ == "__main__":
    main()
