"""Phase 3b: three follow-ups from Phase 3, computed from existing Phase 2 dumps (no model runs).

1. Threshold-free confidence shift (P2/P4): for each GT, Δlogit (INT8 − FP32) of FP32's top-1 and top-2
   predictions for the GT's class, read at the same anchors. Is the primary prediction's confidence what drops?
2. Equal-size rank agreement (P3): Kendall τ over FP32's top-10 and top-20 anchors, identical set size for
   both heads (the Phase 3 control used a score floor, which gave ~12 vs ~82 anchors).
3. Label-free score alignment (P5 fix): pair FP32 and INT8 final detections by (anchor, class) on split A
   images (no labels needed), fit a monotone map g: INT8 score -> FP32 score (class-agnostic, and per class),
   apply g to INT8 on split B and reuse the FP32 threshold unchanged. Compared with: raw INT8 at the FP32
   threshold, and INT8 with its own threshold re-tuned on labeled split A.

Seeds averaged per image (per GT), paired bootstrap over images, as in Phase 3.
Usage: python -m src.phase3b --source runs/<phase2 dir> [--source ...] [--b 1000]
Writes a NEW run dir per source: runs/<date>_phase3b-<source name>_<time>/ (metrics.json, summary.md).
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.common import new_run_dir, write_env
from src.heads import HEADS
from src.metrics import bootstrap as B
from src.metrics.conf_shift import gt_anchor_logit_shift
from src.metrics.isotonic import Isotonic
from src.metrics.oppoint import best_threshold, counts, f1, image_record, lrp
from src.metrics.rank import kendall_topk
from src.phase3 import family_of, load_dump, load_gt, prepare

MIN_PAIRS_PER_CLASS = 30  # below this a class falls back to the class-agnostic map


def image_extras(ref_rec, q_rec, gt, head) -> dict:
    gb, gc, gcr = gt
    R, Q = prepare(ref_rec, head, own_only=False), prepare(q_rec, head, own_only=True)
    s = gt_anchor_logit_shift(R["anchor"], R["box"], ref_rec[head]["logits"].astype(np.float64),
                              q_rec[head]["anchor"], q_rec[head]["logits"].astype(np.float64), gb, gc, gcr)
    return {"d_top1": s["d_top1"], "d_top2": s["d_top2"],
            "tau10": kendall_topk(R["anchor"], R["max"], Q["anchor"], Q["max"], k=10),
            "tau20": kendall_topk(R["anchor"], R["max"], Q["anchor"], Q["max"], k=20)}


def paired_scores(ref_rec, q_rec, head):
    """FP32 and INT8 final detections of one image paired by (anchor, class). Returns (q_score, ref_score, cls)."""
    r, q = ref_rec[head], q_rec[head]
    rk = {(int(a), int(c)): s for a, c, s in zip(r["det_anchor"], r["det_cls"], r["det_score"])}
    out = [(s, rk[(int(a), int(c))], int(c)) for a, c, s in zip(q["det_anchor"], q["det_cls"], q["det_score"])
           if (int(a), int(c)) in rk]
    return out


def fit_alignment(pairs):
    """pairs: list of (q, ref, cls). -> (class-agnostic map, {cls: map})."""
    if not pairs:
        return None, {}
    q, r, c = map(np.array, zip(*pairs))
    g_all = Isotonic().fit(q, r)
    per = {k: Isotonic().fit(q[c == k], r[c == k]) for k in np.unique(c) if (c == k).sum() >= MIN_PAIRS_PER_CLASS}
    return g_all, per


def aligned_record(q_rec, head, gt, g_all, per):
    d = q_rec[head]
    s = d["det_score"].astype(np.float64)
    if g_all is not None:
        s_all = g_all.predict(s)
        s = np.array([per[c].predict([v])[0] if per is not None and c in per else a
                      for v, a, c in zip(s, s_all, d["det_cls"])]) if per is not None else s_all
    gb, gc, gcr = gt
    return image_record(d["det_box"], s, d["det_cls"], gb, gc, gcr)


def raw_record(rec, head, gt):
    d = rec[head]
    gb, gc, gcr = gt
    return image_record(d["det_box"], d["det_score"], d["det_cls"], gb, gc, gcr)


def summarize(seeds, ref_recB, ids, A, Bs, gt, ref, b) -> dict:
    res = {"seeds": len(seeds)}
    # 1. confidence shift per GT (seed-averaged), resample images
    for k in ("d_top1", "d_top2"):
        v = np.nanmean([np.concatenate([s["img"][i][k] for i in ids]) for s in seeds], axis=0)
        grp = np.concatenate([np.full(len(seeds[0]["img"][i][k]), n) for n, i in enumerate(ids)])
        ok = np.isfinite(v)
        res[k] = B.grouped_mean_ci(v[ok], grp[ok], b=b)
        res[k + "_median"] = float(np.median(v[ok])) if ok.any() else float("nan")
        res[k + "_frac_neg"] = float((v[ok] < 0).mean()) if ok.any() else float("nan")
    # 2. equal-size τ
    for k in ("tau10", "tau20"):
        res[k] = B.mean_ci(np.nanmean([[s["img"][i][k] for i in ids] for s in seeds], axis=0), b=b)
    # 3. score alignment, F1 at FP32 threshold on split B
    t_ref = best_threshold([ref_recB["A"][i] for i in A])
    res["t_ref"] = t_ref
    c_ref = np.array([counts(ref_recB["B"][i], t_ref) for i in Bs])
    variants = defaultdict(list)
    for s in seeds:
        variants["raw"].append(np.array([counts(s["rawB"][i], t_ref) for i in Bs]))
        variants["align_agnostic"].append(np.array([counts(s["agnB"][i], t_ref) for i in Bs]))
        variants["align_per_class"].append(np.array([counts(s["pcB"][i], t_ref) for i in Bs]))
        t_own = best_threshold([s["rawA"][i] for i in A])
        variants["own_threshold_labeled"].append(np.array([counts(s["rawB"][i], t_own) for i in Bs]))
    res["f1_ref"] = f1(c_ref.sum(0))
    for name, cs in variants.items():
        res[f"df1_{name}"] = B.bootstrap_ci(lambda idx, cs=cs: np.mean([f1(c[idx].sum(0)) for c in cs]) - f1(c_ref[idx].sum(0)),
                                            len(Bs), b=b)
        res[f"dlrp_{name}"] = B.bootstrap_ci(lambda idx, cs=cs: np.mean([lrp(c[idx].sum(0)) for c in cs]) - lrp(c_ref[idx].sum(0)),
                                             len(Bs), b=b)
    res["pairs_per_seed"] = [s["n_pairs"] for s in seeds]
    return res


def run_source(src: Path, b: int) -> Path:
    ref = load_dump(src / "dumps" / "fp32")
    ids = sorted(ref)
    gt = load_gt(ids)
    A, Bs = ids[0::2], ids[1::2]
    fams = defaultdict(list)
    for p in sorted((src / "dumps").iterdir()):
        f = family_of(p.name)
        if f and f.startswith("int8") and f.endswith("_emu"):
            fams[f].append(p.name)
    run = new_run_dir(f"phase3b-{src.name.split('_')[1]}")
    write_env(run, {"phase": "3b", "source": str(src.relative_to(src.parents[1])), "bootstrap": b,
                    "families": dict(fams), "min_pairs_per_class": MIN_PAIRS_PER_CLASS,
                    "split": "A = even positions (fit/threshold), B = odd positions (evaluate)"})
    out = {}
    for fam, cfgs in fams.items():
        out[fam] = {}
        per_head = {h: [] for h in HEADS}
        for cfg in cfgs:
            q = load_dump(src / "dumps" / cfg)
            for h in HEADS:
                pairs = [p for i in A for p in paired_scores(ref[i], q[i], h)]
                g_all, per = fit_alignment(pairs)
                per_head[h].append({
                    "img": {i: image_extras(ref[i], q[i], gt[i], h) for i in ids},
                    "rawA": {i: raw_record(q[i], h, gt[i]) for i in A},
                    "rawB": {i: raw_record(q[i], h, gt[i]) for i in Bs},
                    "agnB": {i: aligned_record(q[i], h, gt[i], g_all, None) for i in Bs},
                    "pcB": {i: aligned_record(q[i], h, gt[i], g_all, per) for i in Bs},
                    "n_pairs": len(pairs)})
            del q
            print(f"  {src.name}: loaded {cfg}", flush=True)
        for h in HEADS:
            refrec = {"A": {i: raw_record(ref[i], h, gt[i]) for i in A}, "B": {i: raw_record(ref[i], h, gt[i]) for i in Bs}}
            out[fam][h] = summarize(per_head[h], refrec, ids, A, Bs, gt, ref, b)
        (run / "metrics.json").write_text(json.dumps(out, indent=2, default=float))
    (run / "summary.md").write_text(render(src.name, out), encoding="utf-8")
    return run


def render(name, out) -> str:
    def ci(v, f="{:+.3f}"):
        return f"{f.format(v['est'])} [{f.format(v['lo'])}, {f.format(v['hi'])}]" + (" *" if v["lo"] > 0 or v["hi"] < 0 else "")

    lines = [f"# Phase 3b: {name}", "", "`*` = 95% CI excludes 0. Δ = INT8 − FP32. Seeds averaged.", ""]
    for fam, d in out.items():
        lines += [f"## {fam}", "", "| | NMS head | NMS-free head |", "|---|---|---|"]
        rows = [("Δlogit of FP32 top-1 (per GT)", "d_top1"), ("Δlogit of FP32 top-2 (per GT)", "d_top2"),
                ("Kendall τ, FP32 top-10", "tau10"), ("Kendall τ, FP32 top-20", "tau20"),
                ("ΔF1 raw INT8 @ FP32 threshold", "df1_raw"),
                ("ΔF1 label-free alignment (class-agnostic) @ FP32 thr.", "df1_align_agnostic"),
                ("ΔF1 label-free alignment (per class) @ FP32 thr.", "df1_align_per_class"),
                ("ΔF1 own threshold re-tuned with labels", "df1_own_threshold_labeled")]
        for label, k in rows:
            lines.append(f"| {label} | {ci(d['o2m'][k])} | {ci(d['o2o'][k])} |")
        lines.append(f"| median Δlogit top-1 / share negative | {d['o2m']['d_top1_median']:+.2f} / {d['o2m']['d_top1_frac_neg']:.2f} | "
                     f"{d['o2o']['d_top1_median']:+.2f} / {d['o2o']['d_top1_frac_neg']:.2f} |")
        lines += [""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, action="append", required=True)
    ap.add_argument("--b", type=int, default=1000)
    a = ap.parse_args()
    for s in a.source:
        print("->", run_source(s.resolve(), a.b), flush=True)


if __name__ == "__main__":
    main()
