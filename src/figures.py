"""Headline figure for the write-up: objects lost at the FP32-tuned threshold (P5) and the head-selective confidence
shift, for every setting run. Reads existing metrics only (no models). Writes a NEW run dir with headline.png and
headline.md (the same numbers as a table: the accessible view of the figure).

Usage: python -m src.figures
"""
from __future__ import annotations

import json
from pathlib import Path

from src.common import RUNS, new_run_dir, write_env

# (label, phase3 or phase3s run, family, margin-analysis run, margin label)
SETTINGS = [
    ("YOLO26n · full val", "2026-11-29_phase3s-phase2-yolo26n-full_030146", "int8_minmax_n512_s8_emu",
     "2026-11-29_margin-analysis_000726", "yolo26n MinMax-512"),
    ("YOLO26n · full val · o2o-cls FP32", "2026-11-29_phase3s-phase2-yolo26n-full_040023", "int8_minmax_n512_s8_kfo2ocls_emu",
     "2026-11-29_margin-analysis_000726", "yolo26n MinMax-512 keep-FP32 o2ocls"),
    ("YOLO26n · NNCF", "2026-11-29_phase3-phase2-yolo26n-subset500_043722", "int8_minmax_n512_s8_nncf_emu",
     "2026-11-29_margin-analysis_050907", "yolo26n NNCF (512 calib)"),
    ("YOLO26s · full val", "2026-11-30_phase3s-phase2-yolo26s-full_152230", "int8_minmax_n512_s8_emu",
     "2026-11-29_margin-analysis_053112", "yolo26s MinMax-512"),
    ("YOLO26s · full val · o2o-cls FP32", "2026-11-30_phase3s-phase2-yolo26s-full_170748", "int8_minmax_n512_s8_kfo2ocls_emu",
     "2026-11-29_margin-analysis_053112", "yolo26s MinMax-512 keep-FP32 o2ocls"),
    ("YOLOv10n · full val", "2026-11-29_phase3s-phase2-yolov10n-full_020228", "int8_minmax_n512_s8_emu",
     "2026-11-29_margin-analysis_000726", "yolov10n MinMax-512"),
    ("YOLOv10n · NNCF", "2026-11-29_phase3-phase2-yolov10n-subset500_043722", "int8_minmax_n512_s8_nncf_emu",
     "2026-11-29_margin-analysis_050907", "yolov10n NNCF (512 calib)"),
    ("YOLOv10s · full val", "2026-11-30_phase3s-phase2-yolov10s-full_190254", "int8_minmax_n512_s8_emu",
     "2026-11-29_margin-analysis_005354", "yolov10s MinMax-512"),
]
COLORS = {"o2m": "#257de0", "o2o": "#f47230"}  # validated categorical slots 1-2; orange <3:1 on white -> labels + table
MARKERS = {"o2m": "o", "o2o": "s"}
NAMES = {"o2m": "NMS head (one-to-many + NMS)", "o2o": "NMS-free head (one-to-one)"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def collect() -> list[dict]:
    rows = []
    for label, p3, fam, mrun, mlabel in SETTINGS:
        m = json.loads((RUNS / p3 / "metrics.json").read_text())["families"][fam]
        mg = {r["label"]: r for r in json.loads((RUNS / mrun / "metrics.json").read_text())["results"]}[mlabel]
        rows.append({"label": label, "source": p3, "margin_run": mrun, "seeds": m["o2m"]["seeds"],
                     **{f"lost_{h}": m[h]["flips_lost_frac"] for h in ("o2m", "o2o")},
                     **{f"dap_{h}": 100 * m[h]["dAP_mean_over_seeds"] for h in ("o2m", "o2o")},
                     **{f"shift_{h}": mg[h]["shift_median"] for h in ("o2m", "o2o")}})
    return rows


def figure(rows, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(rows)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 0.62 * n + 2.4), sharey=True, facecolor="white",
                                 gridspec_kw={"width_ratios": [1.25, 1]})
    ys = list(range(n))[::-1]
    for h, dy in (("o2m", 0.14), ("o2o", -0.14)):
        x = [100 * r[f"lost_{h}"]["est"] for r in rows]
        lo = [100 * (r[f"lost_{h}"]["est"] - r[f"lost_{h}"]["lo"]) for r in rows]
        hi = [100 * (r[f"lost_{h}"]["hi"] - r[f"lost_{h}"]["est"]) for r in rows]
        a1.errorbar(x, [y + dy for y in ys], xerr=[lo, hi], fmt=MARKERS[h], color=COLORS[h], markersize=7,
                    elinewidth=1.4, capsize=0, markeredgecolor="white", markeredgewidth=1.2, label=NAMES[h], zorder=3)
        a2.plot([r[f"shift_{h}"] for r in rows], [y + dy for y in ys], MARKERS[h], color=COLORS[h], markersize=7,
                markeredgecolor="white", markeredgewidth=1.2, zorder=3)
    for y, r in zip(ys, rows):  # direct label: the penalty in pp next to the NMS-free point
        pen = 100 * (r["lost_o2o"]["est"] - r["lost_o2m"]["est"])
        a1.annotate(f"{pen:+.1f} pp", (100 * r["lost_o2o"]["hi"], y - 0.14), textcoords="offset points", xytext=(6, 0),
                    va="center", fontsize=8.5, color=INK)
    for ax in (a1, a2):
        ax.grid(True, axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
        ax.tick_params(colors=INK2, labelsize=9, length=0)
        for y in ys[:-1]:
            ax.axhline(y - 0.5, color=GRID, linewidth=0.6, zorder=0)
    a1.set_yticks(ys)
    a1.set_yticklabels([f"{r['label']}  ({r['seeds']} seeds)" for r in rows], color=INK, fontsize=9.5)
    a1.set_xlabel("Objects detected by FP32 but lost by INT8 at the FP32-tuned threshold (%)", color=INK2, fontsize=9)
    a2.axvline(0, color=AXIS, linewidth=1)
    a2.set_xlabel("Median INT8 logit shift of confident FP32 true positives", color=INK2, fontsize=9)
    a1.margins(x=0.18)
    fig.suptitle("INT8 hits the one-to-one head's confidence; on YOLO26 that costs objects, and the FP32-branch fix removes it",
                 x=0.01, ha="left", color=INK, fontsize=12.5, y=0.995)
    fig.text(0.01, 0.958, "Paired INT8 − FP32 per head; bars: 95% bootstrap CI over images. Full val = 5000 images, others = "
             "500-image subset." + chr(10) + "Right panel always from the 500-image margin analysis. "
             "INT8 = ORT MinMax-512 unless 'NNCF'.",
             color=INK2, fontsize=8.5, ha="left", va="top")
    h, lab = a1.get_legend_handles_labels()
    fig.legend(h, lab, loc="upper left", bbox_to_anchor=(0.005, 0.915), ncol=2, frameon=False, fontsize=9.5, labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.885))
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def table(rows) -> str:
    ci = lambda v: f"{100 * v['est']:.1f}% [{100 * v['lo']:.1f}, {100 * v['hi']:.1f}]"
    out = ["| setting | seeds | ΔAP NMS / NMS-free | objects lost NMS | objects lost NMS-free | penalty | confident-TP shift NMS / NMS-free |",
           "|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r['label']} | {r['seeds']} | {r['dap_o2m']:+.2f} / {r['dap_o2o']:+.2f} | {ci(r['lost_o2m'])} | "
                   f"{ci(r['lost_o2o'])} | {100 * (r['lost_o2o']['est'] - r['lost_o2m']['est']):+.1f} pp | "
                   f"{r['shift_o2m']:+.2f} / {r['shift_o2o']:+.2f} |")
    return "\n".join(out)


def main() -> None:
    rows = collect()
    run = new_run_dir("figures-headline")
    write_env(run, {"analysis": "headline figure", "settings": [r["label"] for r in rows],
                    "sources": [[r["source"], r["margin_run"]] for r in rows]})
    figure(rows, run / "headline.png")
    (run / "headline.md").write_text("# Headline: objects lost at the FP32 threshold, per head\n\n![headline](headline.png)\n\n"
                                     + table(rows) + "\n", encoding="utf-8")
    print(run)


if __name__ == "__main__":
    main()
