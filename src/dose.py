"""Dose-response for P5: does the NMS-free head's extra operating-point loss grow with overall INT8 damage?

Reads every Phase 3 run (latest one per Phase 2 source), keeps INT8 'emu' families, and puts each
(model, dose) on a common x-axis: dose = mean ΔAP of the two heads (how hard INT8 hit that model).
Outputs, in a NEW run dir (§6): dose.json, dose.md (table, the accessible view of the figure), dose.png.

Figure: small multiples, rows = metric (ΔF1 at FP32 threshold, objects lost), columns = model; both
heads in every panel with their own 95% bootstrap CIs. The NMS-free penalty is the vertical gap between
the two series. CIs on the gap itself are not drawn: Phase 3 stores per-head CIs only, and a
difference CI cannot be derived from them honestly.

Usage: python -m src.dose
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from src.common import RUNS, new_run_dir, write_env

HEADS = {"o2m": "NMS head (one-to-many + NMS)", "o2o": "NMS-free head (one-to-one)"}
COLORS = {"o2m": "#257de0", "o2o": "#f47230"}  # validated slots 1-2 (scatter, all pairs); orange <3:1 -> labels + table
MARKERS = {"o2m": "o", "o2o": "s"}  # secondary encoding, so identity is never color alone
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def dose_label(fam: str) -> str:
    n = re.search(r"_n(\d+)_", fam).group(1)
    if "_nncfov_" in fam:
        return f"NNCF+OpenVINO ({n} calib)"
    if "_nncf_" in fam:
        return f"NNCF ({n} calib)"
    w = re.search(r"_w(\d+)_", fam)
    kf = re.search(r"_kf([a-z0-9]+)_", fam)
    return (f"MinMax-{n}" + (" per-tensor" if "_pt" in fam else "") + (f" W{w.group(1)}A8" if w else "")
            + (f" keep-FP32 {kf.group(1)}" if kf else ""))


def collect() -> list[dict]:
    latest = {}
    for run in sorted(RUNS.glob("*_phase3-*")):
        cfg = json.loads((run / "config.json").read_text())
        if (run / "metrics.json").exists():
            latest[cfg["source"]] = run  # sorted by name = by time, so the last one wins
    rows = []
    for source, run in sorted(latest.items()):
        model = re.search(r"phase2-(\w+?)-subset", source).group(1)
        fams = json.loads((run / "metrics.json").read_text()).get("families", {})
        for fam, d in fams.items():
            if not fam.startswith("int8") or not fam.endswith("_emu") or "o2o" not in d:
                continue
            r = {"model": model, "family": fam, "dose": dose_label(fam), "phase3_run": run.name,
                 "seeds": d["o2m"]["seeds"]}
            for h in HEADS:
                m = d[h]
                r[f"dAP_{h}"] = 100 * m["dAP_mean_over_seeds"]
                r[f"df1_{h}"] = m["df1_at_ref_t"]
                r[f"lost_{h}"] = m["flips_lost_frac"]
                r[f"dgap_{h}"] = m["dgap_cand"]["est"]
                r[f"tau_{h}"] = m["kendall_pos"]["est"] if "kendall_pos" in m else None
            r["x_damage"] = (r["dAP_o2m"] + r["dAP_o2o"]) / 2
            r["f1_penalty"] = r["df1_o2o"]["est"] - r["df1_o2m"]["est"]
            r["lost_penalty"] = r["lost_o2o"]["est"] - r["lost_o2m"]["est"]
            rows.append(r)
    # One row per (model, setting). Identical settings can exist twice (the interrupted ladder reran some);
    # INT8 PTQ here is deterministic, so duplicates agree; keep the latest Phase 3 run.
    dedup = {}
    for r in sorted(rows, key=lambda r: r["phase3_run"]):
        dedup[(r["model"], r["family"])] = r
    return sorted(dedup.values(), key=lambda r: (r["model"], -r["x_damage"]))


def table(rows) -> str:
    out = ["| model | dose | seeds | ΔAP NMS / NMS-free | ΔF1 NMS | ΔF1 NMS-free | F1 penalty | lost NMS | lost NMS-free | lost penalty |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    ci = lambda v, s=1, f="{:+.3f}": f"{f.format(v['est'] * s)} [{f.format(v['lo'] * s)}, {f.format(v['hi'] * s)}]"
    for r in rows:
        out.append(f"| {r['model']} | {r['dose']} | {r['seeds']} | {r['dAP_o2m']:+.2f} / {r['dAP_o2o']:+.2f} | "
                   f"{ci(r['df1_o2m'])} | {ci(r['df1_o2o'])} | {r['f1_penalty']:+.3f} | "
                   f"{ci(r['lost_o2m'], 100, '{:.1f}')}% | {ci(r['lost_o2o'], 100, '{:.1f}')}% | {100 * r['lost_penalty']:+.1f} pp |")
    return "\n".join(out)


def figure(rows, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = sorted({r["model"] for r in rows})
    metrics = [("df1", "ΔF1 at FP32-tuned threshold", 1), ("lost", "Objects lost vs FP32 (%)", 100)]
    fig, axes = plt.subplots(len(metrics), len(models), figsize=(5.4 * len(models), 7.4), squeeze=False,
                             sharex=True, facecolor="white")
    for j, model in enumerate(models):
        rs = sorted((r for r in rows if r["model"] == model), key=lambda r: r["x_damage"])
        for i, (key, ylabel, scale) in enumerate(metrics):
            ax = axes[i][j]
            span = max((r["x_damage"] for r in rows), default=0) - min((r["x_damage"] for r in rows), default=0)
            dodge = {"o2m": -0.012 * max(span, 1), "o2o": 0.012 * max(span, 1)}  # keep the two CIs from overlapping
            ends = {h: rs[0][f"{key}_{h}"]["est"] * scale for h in HEADS} if rs else {}
            for h in HEADS:
                x = [r["x_damage"] + dodge[h] for r in rs]
                y = [r[f"{key}_{h}"]["est"] * scale for r in rs]
                lo = [(r[f"{key}_{h}"]["est"] - r[f"{key}_{h}"]["lo"]) * scale for r in rs]
                hi = [(r[f"{key}_{h}"]["hi"] - r[f"{key}_{h}"]["est"]) * scale for r in rs]
                ax.errorbar(x, y, yerr=[lo, hi], color=COLORS[h], marker=MARKERS[h], markersize=7, linewidth=2,
                            elinewidth=1.2, capsize=0, markeredgecolor="white", markeredgewidth=1.5, label=HEADS[h],
                            zorder=3)
                if rs:  # direct label at the most-damaged end; the higher series labels above, the lower below
                    other = ends["o2m" if h == "o2o" else "o2o"]
                    up = y[0] >= other
                    ax.annotate("NMS-free" if h == "o2o" else "NMS", (x[0], y[0]), textcoords="offset points",
                                xytext=(-8, 8 if up else -8), ha="right", va="bottom" if up else "top",
                                fontsize=9, color=INK)
            if key == "df1":
                ax.axhline(0, color=AXIS, linewidth=1, zorder=1)
            ax.grid(True, color=GRID, linewidth=0.8)
            ax.set_axisbelow(True)
            ax.margins(x=0.15)  # room for direct labels at the panel edge, clear of the y tick labels
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                ax.spines[s].set_color(AXIS)
            ax.tick_params(colors=INK2, labelsize=9)
            if j == 0:
                ax.set_ylabel(ylabel, color=INK2, fontsize=10)
            if i == 0:
                ax.set_title(model, color=INK, fontsize=12, loc="left", pad=8)
            if i == len(metrics) - 1:
                ax.set_xlabel("INT8 damage: mean ΔAP of both heads (more negative = harsher)", color=INK2, fontsize=9)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.suptitle("Does the NMS-free head's operating-point loss grow with INT8 damage?", color=INK, fontsize=13,
                 x=0.01, ha="left", y=0.995)
    fig.text(0.01, 0.905, "Each point is one INT8 setting (named in dose.md). Bars: 95% bootstrap CI over images.",
             color=INK2, fontsize=9, ha="left")
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.005, 0.97), ncol=2, frameon=False,
               fontsize=10, labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.885))
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def main() -> None:
    rows = collect()
    run = new_run_dir("dose-response")
    write_env(run, {"phase": 4, "analysis": "dose-response of P5", "sources": sorted({r["phase3_run"] for r in rows})})
    (run / "dose.json").write_text(json.dumps(rows, indent=2))
    md = "# Dose-response of P5 (INT8 emu, 500 images)\n\n![dose-response](dose.png)\n\n" + table(rows) + "\n"
    (run / "dose.md").write_text(md, encoding="utf-8")
    figure(rows, run / "dose.png")
    print(run)
    print(table(rows).encode("ascii", "replace").decode())


if __name__ == "__main__":
    main()
