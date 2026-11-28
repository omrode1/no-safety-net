"""Render a Phase 3 metrics.json as markdown: one table per prediction P1-P5, both heads side by side.

Usage: python -m src.report_phase3 runs/<phase3 dir>   -> writes <dir>/summary.md and prints it
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def ci(v, scale=1.0, fmt="{:+.3f}") -> str:
    if isinstance(v, dict):
        return f"{fmt.format(v['est'] * scale)} [{fmt.format(v['lo'] * scale)}, {fmt.format(v['hi'] * scale)}]"
    return fmt.format(v * scale)


def excludes_zero(v) -> str:
    return " *" if isinstance(v, dict) and (v["lo"] > 0 or v["hi"] < 0) else ""


ROWS = {
    "P1 box drift (FP32 anchors with score >= 0.1)": [
        ("mean IoU(FP32 box, INT8 box)", "drift_iou", 1, "{:.3f}"),
        ("fraction with IoU < 0.9", "drift_frac_lt09", 1, "{:.3f}")],
    "P2 score gap and duplicates": [
        ("gap before NMS/top-k: FP32", "gap_cand_ref", 1, "{:.3f}"),
        ("gap before NMS/top-k: INT8", "gap_cand_q", 1, "{:.3f}"),
        ("Δgap before NMS/top-k", "dgap_cand", 1, "{:+.3f}"),
        ("Δ top-2 score before NMS/top-k", "dtop2_cand", 1, "{:+.3f}"),
        ("Δgap after NMS/top-k (final dets)", "dgap_det", 1, "{:+.3f}"),
        ("Δ duplicates per image at FP32 threshold", "ddupes_per_img", 1, "{:+.3f}")],
    "P3 rank agreement": [
        ("Kendall τ, FP32 top-100", "kendall100", 1, "{:.3f}"),
        ("Kendall τ, FP32 anchors with score >= 0.05 (control)", "kendall_pos", 1, "{:.3f}"),
        ("anchors with FP32 score >= 0.05 per image", "n_pos", 1, "{:.1f}"),
        ("top-10 Jaccard", "jac10", 1, "{:.3f}"),
        ("top-100 Jaccard", "jac100", 1, "{:.3f}")],
    "P4 calibration at FP32 threshold (split B)": [
        ("ΔD-ECE", "ddece", 1, "{:+.4f}"),
        ("ΔLaECE₀", "dlaece", 1, "{:+.4f}")],
    "P5 operating point (split B)": [
        ("ΔF1 at FP32 threshold", "df1_at_ref_t", 1, "{:+.4f}"),
        ("ΔLRP at FP32 threshold (lower=better)", "dlrp_at_ref_t", 1, "{:+.4f}"),
        ("ΔF1 at INT8's own re-tuned threshold", "df1_at_own_t", 1, "{:+.4f}"),
        ("GTs lost (detected by FP32, missed by INT8)", "flips_lost_frac", 1, "{:.3f}"),
        ("GTs gained", "flips_gained_frac", 1, "{:.3f}")],
}


def render(m: dict) -> str:
    out = ["Values: estimate [95% bootstrap CI over images], seeds averaged per image. `*` = CI excludes 0.",
           "o2m = one-to-many head + NMS; o2o = one-to-one NMS-free head. Δ = INT8 − FP32 (paired).", ""]
    t = m["tide_fp32"]
    out += ["**FP32 TIDE (dAP):** " + "; ".join(f"{h}: Dupe {t[h]['Dupe']:.2f}, Bkg {t[h]['Bkg']:.2f}, Loc {t[h]['Loc']:.2f}"
                                                for h in ("o2m", "o2o")), ""]
    for fam, d in m["families"].items():
        out += [f"## {fam}  (configs: {', '.join(d['configs'])})", ""]
        out += ["| | NMS head (o2m) | NMS-free head (o2o) |", "|---|---|---|"]
        out += [f"| ΔAP (mean over seeds) | {d['o2m']['dAP_mean_over_seeds'] * 100:+.2f} | {d['o2o']['dAP_mean_over_seeds'] * 100:+.2f} |"]
        for k in ("Dupe", "Bkg", "Cls", "Loc", "Miss", "FalsePos"):
            out += [f"| ΔTIDE {k} (dAP) | {d['o2m']['dtide_mean'][k]:+.2f} | {d['o2o']['dtide_mean'][k]:+.2f} |"]
        out += [f"| FP32 threshold (split A) | {d['o2m']['t_ref']:.2f} | {d['o2o']['t_ref']:.2f} |"]
        for title, rows in ROWS.items():
            out += [f"| **{title}** | | |"]
            for label, key, sc, fmt in rows:
                a, b = d["o2m"].get(key), d["o2o"].get(key)
                out += [f"| {label} | {ci(a, sc, fmt)}{excludes_zero(a)} | {ci(b, sc, fmt)}{excludes_zero(b)} |"]
        out += [""]
    return "\n".join(out)


if __name__ == "__main__":
    run = Path(sys.argv[1])
    md = render(json.loads((run / "metrics.json").read_text()))
    (run / "summary.md").write_text(md, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")  # Windows console default (cp1252) cannot print "Δ"
    print(md)
