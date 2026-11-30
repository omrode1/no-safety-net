"""CPU latency of the mixed-precision fixes: what does keeping a few head convs in float cost in INT8 speed?

Why: paper §4 and the upstream Ultralytics PR (#27450) say keeping the head's output convs in float "costs
little INT8 speed". Until now that was an argument (3-12 small 1x1/3x3 convs out of ~100), not a measurement.

Method:
- ONNX Runtime CPU, graph optimisations ON ('real' exec), so QDQ pairs fuse into integer kernels and float
  islands pay their real Q/DQ boundary cost. Same models the accuracy numbers came from (seed 0 recipes).
- Fixed threads per session (intra_op = T, sequential execution), one real letterboxed val image.
- Laptop timings drift (thermal, background load), so models are interleaved: each round times every model
  back to back, and the headline is the per-round ratio to all-INT8 (paired), median over rounds.
- Models for a setting that has no saved INT8 model (e.g. YOLO26s headout) are quantized here with the same
  recipe as Phase 2 (src/quantize.py), into this run's models/.
- Activations: the study uses S8 (src/quantize.py explains why: U8S8 kernels overflow on this non-VNNI CPU and
  cost accuracy). But on x86 without VNNI, ORT's fast integer GEMM path is U8 activations x S8 weights; S8S8
  is slower than FP32 here (smoke test: 170 vs 93 ms on YOLO26n). So '--act u8' re-quantizes every setting
  with U8 activations (otherwise identical recipe) to measure speed on the path a deployment would use.

Caveat: our raw-heads export keeps BOTH heads (one-to-many and one-to-one), so absolute latency is slightly
higher than a deployed one-to-one-only model; the float convs' share of compute is slightly understated.

Usage:
  python -m src.latency --size n s --act s8 u8 --threads 1 4 --rounds 7 --iters 50
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np

from src.common import RUNS, VAL_IMAGES, WEIGHTS, load_image, new_run_dir, write_env

HEADOUT = r"^/(one2one_)?cv[23][.][0-9]/(one2one_)?cv[23][.][0-9][.]2/Conv$"
O2OCLSOUT = r"^/one2one_cv3[.][0-9]/one2one_cv3[.][0-9][.]2/Conv$"
O2OCLS = r"^/one2one_cv3[.]"

# Saved seed-0 models from the accuracy runs (same recipe: MinMax, 512 calib images, S8/S8 per-channel, QDQ).
SAVED = {
    "n": {"int8": "2026-11-28_phase2-yolo26n-subset500_172623/models/int8_minmax_n512_s8_s0.onnx",
          "o2ocls": "2026-11-28_phase2-yolo26n-subset500_232530/models/int8_minmax_n512_s8_kfo2ocls_s0.onnx",
          "headout": "2026-11-30_phase2-yolo26n-subset500_122051/models/int8_minmax_n512_s8_kfheadout_s0.onnx",
          "o2oclsout": "2026-11-30_phase2-yolo26n-subset500_122418/models/int8_minmax_n512_s8_kfo2oclsout_s0.onnx"},
    "s": {"int8": "2026-11-30_phase2-yolo26s-full_102249/models/int8_minmax_n512_s8_s0.onnx",
          "o2ocls": "2026-11-30_phase2-yolo26s-full_153015/models/int8_minmax_n512_s8_kfo2ocls_s0.onnx"},
}
KEEP = {"o2ocls": O2OCLS, "headout": HEADOUT, "o2oclsout": O2OCLSOUT}
ORDER = ["fp32", "int8", "o2oclsout", "headout", "o2ocls"]


def float_convs(path: Path) -> int:
    """Conv nodes whose weight is not fed by a DequantizeLinear, i.e. that run in float."""
    import onnx

    g = onnx.load(str(path)).graph
    dq_out = {o for n in g.node if n.op_type == "DequantizeLinear" for o in n.output}
    return sum(1 for n in g.node if n.op_type == "Conv" and n.input[1] not in dq_out)


def model_set(size: str, run: Path, act: str) -> dict[str, Path]:
    from src.quantize import quantize

    fp32 = WEIGHTS / f"yolo26{size}_rawheads_fp32.onnx"
    out = {"fp32": fp32}
    for tag in ORDER[1:]:
        saved = act == "s8" and tag in SAVED[size]
        p = RUNS / SAVED[size][tag] if saved else run / "models" / f"yolo26{size}_{tag}_{act}_s0.onnx"
        if not p.exists():
            p.parent.mkdir(exist_ok=True)
            print(f"quantizing yolo26{size} {tag} {act} -> {p.name}", flush=True)
            quantize(fp32, p, seed=0, n_calib=512, act=act, keep_float=KEEP.get(tag))
        out[tag] = p
    return out


def mac_share(size: str) -> dict:
    """Hardware-independent bound: share of the model's conv MACs that each keep-float setting leaves in float.
    'o2o_only' divides by a model without the one-to-many branch (what a one-to-one deployment runs); headout's
    12 convs include 6 one-to-many ones, so its o2o_only share is an overestimate."""
    import re

    import onnx

    g = onnx.shape_inference.infer_shapes(onnx.load(str(WEIGHTS / f"yolo26{size}_rawheads_fp32_pre.onnx"))).graph
    shp = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in [*g.value_info, *g.output]}
    w = {i.name: list(i.dims) for i in g.initializer}
    macs = {}
    for n in g.node:
        if n.op_type == "Conv":
            o, k = shp[n.output[0]], w[n.input[1]]
            macs[n.name] = o[1] * o[2] * o[3] * k[1] * k[2] * k[3]
    tot = sum(macs.values())
    o2m = sum(v for k, v in macs.items() if re.match(r"^/cv[23][.]", k))
    out = {"total_gmac": tot / 1e9}
    for tag, rx in KEEP.items():
        f = sum(v for k, v in macs.items() if re.search(rx, k))
        out[tag] = {"all": f / tot, "o2o_only": f / (tot - o2m)}
    return out


def session(path: Path, threads: int):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads, so.inter_op_num_threads = threads, 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def bench(models: dict[str, Path], x: np.ndarray, threads: int, rounds: int, iters: int, warmup: int) -> dict:
    sess = {k: session(p, threads) for k, p in models.items()}
    feeds = {k: {s.get_inputs()[0].name: x} for k, s in sess.items()}
    for k, s in sess.items():
        for _ in range(warmup):
            s.run(None, feeds[k])
    per_round: dict[str, list[float]] = {k: [] for k in sess}
    for r in range(rounds):
        order = list(sess) if r % 2 == 0 else list(sess)[::-1]  # alternate order: no model always goes first
        for k in order:
            t = []
            for _ in range(iters):
                t0 = time.perf_counter()
                sess[k].run(None, feeds[k])
                t.append(time.perf_counter() - t0)
            per_round[k].append(1000 * statistics.median(t))
    res = {}
    for k, ms in per_round.items():
        ratio = [m / b for m, b in zip(ms, per_round["int8"])]
        res[k] = {"median_ms": statistics.median(ms), "min_ms": min(ms), "max_ms": max(ms), "round_ms": ms,
                  "vs_int8": statistics.median(ratio), "vs_int8_min": min(ratio), "vs_int8_max": max(ratio)}
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", nargs="+", default=["n", "s"], choices=["n", "s"])
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--act", nargs="+", default=["s8", "u8"], choices=["s8", "u8"])
    ap.add_argument("--macs-only", type=Path, help="add macs.json to an existing latency run dir and exit")
    a = ap.parse_args()
    if a.macs_only:
        f = a.macs_only / "macs.json"
        if f.exists():
            raise SystemExit(f"{f} exists; not overwriting (§6)")
        f.write_text(json.dumps({s: mac_share(s) for s in ("n", "s")}, indent=2))
        print(f.read_text())
        return

    import onnxruntime as ort

    run = new_run_dir("latency")
    write_env(run, {"phase": "latency", **vars(a), "image": "000000000139.jpg", "ort": ort.__version__,
                    "exec": "real (ORT_ENABLE_ALL)", "provider": "CPUExecutionProvider"})
    print("run dir:", run, flush=True)
    x = load_image(VAL_IMAGES / "000000000139.jpg")[0]
    out: dict = {}
    for size in a.size:
        for act in a.act:
            key = f"{size}_{act}"
            models = model_set(size, run, act)
            out[key] = {"models": {k: {"path": str(p.relative_to(p.parents[2])) if k != "fp32" else p.name,
                                       "float_convs": float_convs(p)} for k, p in models.items()}}
            for t in a.threads:
                print(f"yolo26{size} {act}, {t} thread(s) ...", flush=True)
                out[key][f"t{t}"] = bench(models, x, t, a.rounds, a.iters, a.warmup)
                (run / "metrics.json").write_text(json.dumps(out, indent=2))
    lines = ["# CPU latency of the mixed-precision fixes", "",
             f"ORT {ort.__version__} CPU, graph optimisations on, {a.rounds} interleaved rounds x {a.iters} runs.",
             "ms = median over rounds of each round's median; 'vs INT8' = median per-round ratio [min, max].", ""]
    for key in out:
        size, act = key.split("_")
        for t in a.threads:
            lines += [f"## YOLO26{size}, {act.upper()} activations, {t} thread(s)", "",
                      "| model | float convs | ms | vs all-INT8 |", "|---|---|---|---|"]
            for k in ORDER:
                r, fc = out[key][f"t{t}"][k], out[key]["models"][k]["float_convs"]
                lines.append(f"| {k} | {fc} | {r['median_ms']:.1f} | {r['vs_int8']:.3f} "
                             f"[{r['vs_int8_min']:.3f}, {r['vs_int8_max']:.3f}] |")
            lines.append("")
    (run / "macs.json").write_text(json.dumps({s: mac_share(s) for s in a.size}, indent=2))
    (run / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
