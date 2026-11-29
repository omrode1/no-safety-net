"""Why is P5 YOLO26n-specific? Margin × shift analysis on existing dumps (no model runs).

For FP32 true positives kept at the FP32 F1-optimal threshold t (tuned on split A, measured on split B):
  margin m = logit(score) - logit(t)           how far above the threshold the TP sits in FP32
  shift  d = INT8 logit - FP32 logit           at the same anchor and class (per seed)
  predicted loss = share with m + d < 0        the TP falls below t from score shift alone
Compared with observed loss (GTs detected by FP32 at t, missed by INT8 at t). Then a counterfactual swap across models
(NMS-free heads, and NMS heads): margins of model X with shifts of model Y, to see which factor carries the difference.

Usage: python -m src.margin_analysis --source <phase2 dir> [--source ...] [--b 1000]
Writes a NEW run dir: runs/<date>_margin-analysis_<time>/ (metrics.json, summary.md).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from src.common import new_run_dir, write_env
from src.heads import HEADS
from src.metrics import bootstrap as B
from src.metrics.drift import lookup
from src.metrics.margin import cross_rate, logit, swap_rate
from src.metrics.oppoint import best_threshold, image_record
from src.phase3 import family_of, load_dump, load_gt


def label(src: Path) -> str:
    model = re.search(r"phase2-(\w+?)-subset", src.name).group(1)
    cfgs = sorted(p.name for p in (src / "dumps").iterdir() if p.name != "fp32")
    fam = next((family_of(c) for c in cfgs if family_of(c).endswith("_emu")), "?")
    w = re.search(r"_w(\d+)_", fam)
    kf = re.search(r"_kf([a-z0-9]+)_", fam)
    base = (f"W{w.group(1)}A8" if w else ("per-tensor" if "_pt" in fam else
                                          f"MinMax-{re.search(r'_n(\d+)_', fam).group(1)}"))
    n = re.search(r"_n(\d+)_", fam).group(1)
    if "_nncfov_" in fam:
        return f"{model} NNCF+OpenVINO ({n} calib)"
    if "_nncf_" in fam:
        return f"{model} NNCF ({n} calib)"
    return f"{model} {base}" + (f" keep-FP32 {kf.group(1)}" if kf else "") + (" head-outputs-FP32" if "_fout_" in fam else "")


def rec(d, gt):
    gb, gc, gcr = gt
    return image_record(d["det_box"], d["det_score"], d["det_cls"], gb, gc, gcr)


def analyse(src: Path, b: int) -> dict:
    ref = load_dump(src / "dumps" / "fp32")
    ids = sorted(ref)
    gt = load_gt(ids)
    A, Bs = ids[0::2], ids[1::2]
    cfgs = [p.name for p in sorted((src / "dumps").iterdir()) if p.name != "fp32" and family_of(p.name).endswith("_emu")]
    qs = [load_dump(src / "dumps" / c) for c in cfgs]
    out = {"label": label(src), "source": src.name, "configs": cfgs}
    for h in HEADS:
        t = best_threshold([rec(ref[i][h], gt[i]) for i in A])
        lt = float(logit(t))
        m_all, d_seeds, grp, missing = [], [[] for _ in qs], [], 0
        lost_obs = []
        for n, i in enumerate(Bs):
            r = ref[i][h]
            rr = rec(r, gt[i])
            keep = rr["tp"] & (rr["score"] >= t)
            for j in np.nonzero(keep)[0]:
                a, c = int(r["det_anchor"][j]), int(r["det_cls"][j])
                ref_l = float(logit(r["det_score"][j]))
                ds = []
                for q in qs:
                    qa = q[i][h]["anchor"]
                    try:
                        p = lookup(qa, np.array([a]))[0]
                    except KeyError:
                        ds = None
                        break
                    ds.append(float(q[i][h]["logits"][p, c]) - ref_l)
                if ds is None:
                    missing += 1
                    continue
                m_all.append(ref_l - lt)
                for k, v in enumerate(ds):
                    d_seeds[k].append(v)
                grp.append(n)
            det_ref = rr["gt_score"] >= t
            lost_obs.append([(det_ref & ~(rec(q[i][h], gt[i])["gt_score"] >= t)).sum() / max(det_ref.sum(), 1) for q in qs]
                            if det_ref.any() else [np.nan] * len(qs))
        m, grp = np.array(m_all), np.array(grp)
        D = np.array(d_seeds)  # (seeds, n_tp)
        crossed = np.mean(m[None, :] + D < 0, axis=0)  # per-TP crossing rate averaged over seeds
        res = {"threshold": t, "n_tp": int(len(m)), "tp_missing_anchor": missing,
               "margin_median": float(np.median(m)), "shift_median": float(np.median(D)),
               "shift_mean": B.grouped_mean_ci(D.mean(0), grp, b=b),
               "frac_margin_lt_0p5": B.grouped_mean_ci((m < 0.5).astype(float), grp, b=b),
               "frac_margin_lt_1": B.grouped_mean_ci((m < 1.0).astype(float), grp, b=b),
               "predicted_loss": B.grouped_mean_ci(crossed, grp, b=b),
               "predicted_loss_independent": float(np.mean([swap_rate(m, d) for d in D])),
               "observed_lost_gt_frac": float(np.nanmean(lost_obs)),
               "_m": m.tolist(), "_d": D.ravel().tolist()}
        out[h] = res
    return out


def render(results: list[dict], swaps: dict) -> str:
    def ci(v, s=1, f="{:.3f}"):
        return f"{f.format(v['est'] * s)} [{f.format(v['lo'] * s)}, {f.format(v['hi'] * s)}]"

    L = ["# Margin × shift: why is the P5 penalty YOLO26n-specific?", "",
         "FP32 true positives kept at the FP32 F1-optimal threshold (split A → split B). margin = logit(score) − logit(t); "
         "shift = INT8 − FP32 logit at the same anchor/class (3 seeds). Predicted loss = share with margin + shift < 0.", "",
         "| setting | head | t | TPs | median margin | share margin < 0.5 | median shift | predicted loss | observed objects lost |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        for h, name in (("o2m", "NMS"), ("o2o", "NMS-free")):
            x = r[h]
            L.append(f"| {r['label']} | {name} | {x['threshold']:.2f} | {x['n_tp']} | {x['margin_median']:.2f} | "
                     f"{ci(x['frac_margin_lt_0p5'], 100, '{:.1f}')}% | {x['shift_median']:+.2f} | "
                     f"{ci(x['predicted_loss'], 100, '{:.1f}')}% | {100 * x['observed_lost_gt_frac']:.1f}% |")
    for h, name in (("o2o", "NMS-free"), ("o2m", "NMS")):
        labs = [r["label"] for r in results]
        L += ["", f"## Counterfactual swap, {name} head: predicted loss (%) with margins of row × shifts of column", "",
              "| margins \\ shifts | " + " | ".join(labs) + " |", "|---|" + "---|" * len(labs)]
        for a in labs:
            L.append(f"| {a} | " + " | ".join(f"{100 * swaps[h][a][bb]:.1f}" for bb in labs) + " |")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, action="append", required=True)
    ap.add_argument("--b", type=int, default=1000)
    a = ap.parse_args()
    results = []
    for s in a.source:
        results.append(analyse(s.resolve(), a.b))
        print("done", results[-1]["label"], flush=True)
    swaps = {h: {r["label"]: {q["label"]: swap_rate(np.array(r[h]["_m"]), np.array(q[h]["_d"])) for q in results}
                 for r in results} for h in HEADS}
    run = new_run_dir("margin-analysis")
    write_env(run, {"analysis": "margin x shift (P5 follow-up)", "sources": [r["source"] for r in results],
                    "bootstrap": a.b, "split": "A even (threshold), B odd (evaluate)"})
    slim = [{k: ({kk: vv for kk, vv in v.items() if not kk.startswith("_")} if isinstance(v, dict) else v)
             for k, v in r.items()} for r in results]
    (run / "metrics.json").write_text(json.dumps({"results": slim, "swaps": swaps}, indent=2, default=float))
    np.savez_compressed(run / "margins_shifts.npz", **{f"{r['label']}|{h}|{k}": np.array(r[h][f'_{k}'])
                                                       for r in results for h in HEADS for k in ("m", "d")})
    md = render(results, swaps)
    (run / "summary.md").write_text(md, encoding="utf-8")
    print(run)
    print(md.encode("ascii", "replace").decode())


if __name__ == "__main__":
    main()
