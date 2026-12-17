"""TensorRT 11.5 latency of Ultralytics' own INT8 export: stock recipe vs + `one2one_cv3` excluded (ultralytics#27775).

Why: on #27751 the maintainer asked for end-to-end inference latency of the stock and modified INT8 engines on the same
TensorRT 11.5 setup as the accuracy numbers. The engines are exactly the ones those numbers came from
(`runs/2026-12-15_ul-shipped-trt11-yolo26{n,s}_*`, built by `src/ul_shipped_check.py` with Ultralytics 8.4.220's
unpatched `export(format="engine", quantize=8|16, nms=False)`); FP16 is the reference a deployment would otherwise ship.

Two measurements, both batch 1, 640x640, engines interleaved per round (order alternating) because a laptop GPU's clock
drifts with temperature; headline = median over rounds of each round's ratio to stock INT8 (paired):
  (a) engine time: input/outputs resident on the GPU, CUDA events around execute_async_v3 (same code as
      `src/latency_trt.py`; Ultralytics' metadata header is skipped before deserializing);
  (b) end to end: `YOLO(engine).predict(img)` on the first N val2017 images (sorted ids), Ultralytics' own per-image
      `speed` (preprocess + inference + postprocess, ms), so image decode is excluded as in Ultralytics' benchmarks.

  .venv-trt11/bin/python -m src.latency_ul_trt11 [--rounds 9 --iters 200 --e2e-rounds 5 --e2e-images 200]
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from src.common import ROOT, new_run_dir, write_env
from src.latency_trt import Engine, gpu_state

RUNS = {"n": ROOT / "runs/2026-12-15_ul-shipped-trt11-yolo26n_143139", "s": ROOT / "runs/2026-12-15_ul-shipped-trt11-yolo26s_145133"}
VARIANTS = ["fp16", "int8", "int8_o2ocls"]
VAL = ROOT / "data" / "coco" / "val2017"


def header_offset(path: Path) -> int:
    """Byte offset of the serialized engine, read by Ultralytics' own parser (it prepends a JSON metadata header)."""
    from ultralytics.nn.backends.base import BaseBackend

    return BaseBackend.engine_header(path)[0]


def ratios(ms: dict[str, list[float]], ref: str = "int8") -> dict:
    out = {}
    for k, v in ms.items():
        r = [m / b for m, b in zip(v, ms[ref])]
        out[k] = {"ms_median": statistics.median(v), "ratio_to_int8_median": statistics.median(r),
                  "ratio_min": min(r), "ratio_max": max(r), "rounds_ms": v}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", nargs="+", default=["n", "s"])
    ap.add_argument("--rounds", type=int, default=9)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--e2e-rounds", type=int, default=5)
    ap.add_argument("--e2e-images", type=int, default=200)
    a = ap.parse_args()
    import tensorrt as trt
    import torch
    from ultralytics import YOLO, __version__ as ul_version

    run = new_run_dir("latency-ul-trt11")
    engines = {s: {v: next((RUNS[s] / v).glob("*.engine")) for v in VARIANTS} for s in a.size}
    write_env(run, {"phase": "latency-ul-trt11", **vars(a), "tensorrt": trt.__version__, "ultralytics": ul_version,
                    "torch": torch.__version__, "engines": {s: {v: str(p.relative_to(ROOT)) for v, p in e.items()}
                                                            for s, e in engines.items()},
                    "gpu_start": gpu_state()})
    print("run dir:", run, "|", gpu_state(), flush=True)
    imgs = sorted(VAL.glob("*.jpg"))[: a.e2e_images]
    out: dict = {"gpu": {"start": gpu_state()}}
    for size in a.size:
        # (a) engine time
        eng = {v: Engine(p, header_offset(p)) for v, p in engines[size].items()}
        ms: dict[str, list[float]] = {v: [] for v in VARIANTS}
        for r in range(a.rounds):
            order = VARIANTS if r % 2 == 0 else VARIANTS[::-1]
            for v in order:
                ms[v].append(statistics.median(eng[v].time(a.iters, a.warmup)))
            print(f"yolo26{size} engine round {r + 1}/{a.rounds}: " + ", ".join(f"{v} {ms[v][-1]:.3f}" for v in VARIANTS),
                  "|", gpu_state(), flush=True)
        del eng
        torch.cuda.empty_cache()
        # (b) end to end, Ultralytics predict
        models = {v: YOLO(str(p), task="detect") for v, p in engines[size].items()}
        for v, m in models.items():  # warm up: first call builds the predictor and runs Ultralytics' own warmup
            for im in imgs[:10]:
                m.predict(str(im), imgsz=640, device=0, verbose=False)
        e2e: dict[str, dict[str, list[float]]] = {k: {v: [] for v in VARIANTS} for k in ("total", "preprocess", "inference", "postprocess")}
        for r in range(a.e2e_rounds):
            order = VARIANTS if r % 2 == 0 else VARIANTS[::-1]
            for v in order:
                sp = {k: [] for k in ("preprocess", "inference", "postprocess")}
                for im in imgs:
                    res = models[v].predict(str(im), imgsz=640, device=0, verbose=False)[0]
                    for k in sp:
                        sp[k].append(res.speed[k])
                for k in sp:
                    e2e[k][v].append(statistics.median(sp[k]))
                e2e["total"][v].append(statistics.median([sum(t) for t in zip(*sp.values())]))
            print(f"yolo26{size} e2e round {r + 1}/{a.e2e_rounds}: " +
                  ", ".join(f"{v} {e2e['total'][v][-1]:.2f}" for v in VARIANTS), "|", gpu_state(), flush=True)
        out[f"yolo26{size}"] = {"engine": ratios(ms), "e2e_total": ratios(e2e["total"]),
                                "e2e_parts_ms_median": {k: {v: statistics.median(x) for v, x in e2e[k].items()}
                                                        for k in ("preprocess", "inference", "postprocess")}}
        del models
        torch.cuda.empty_cache()
    out["gpu"]["end"] = gpu_state()
    (run / "metrics.json").write_text(json.dumps(out, indent=2))
    for size in a.size:
        o = out[f"yolo26{size}"]
        for v in VARIANTS:
            print(f"yolo26{size} {v:12s} engine {o['engine'][v]['ms_median']:.3f} ms (x{o['engine'][v]['ratio_to_int8_median']:.3f})"
                  f"  e2e {o['e2e_total'][v]['ms_median']:.2f} ms (x{o['e2e_total'][v]['ratio_to_int8_median']:.3f})")
    print("->", run / "metrics.json")


if __name__ == "__main__":
    main()
