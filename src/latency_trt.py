"""GPU latency of the fixes under TensorRT: what does keeping the head's output convs in float cost in INT8 speed?

Why: the only latency numbers so far (src/latency.py, NOTES 2026-12-01) come from a laptop CPU without VNNI, where INT8
is slower than FP32, so "the fix is cheap" partly reflected INT8 buying nothing there. On a GPU with INT8 tensor cores
the comparison is meaningful, and FP16 is the realistic alternative a deployment would otherwise ship.

Engines (all built here, in one session, same TensorRT and timing cache; seed-0 calibration as in the accuracy runs):
- fp32:          TensorRT FP32 (TF32 off, see src/trt.py)
- fp16:          FP16 flag only (the usual GPU deployment baseline)
- int8:          TensorRT MinMax calibration, INT8 + FP16 fallback (setting ii in paper §3.5)
- headrule:      int8 + the 12 head output convs constrained to FP16 (Ultralytics' TensorRT rule)
- headrule_in:   headrule + the activations feeding those convs in FP16 (the variant that removes most of the penalty
                 on TensorRT, §3.5)
- headrule32:    int8 + the 12 convs constrained to FP32

Timing: batch 1, static 1x3x640x640, input and outputs resident on the GPU (no host copies), so this is engine time.
Each iteration is bracketed by CUDA events. A laptop GPU's boost clock drifts with temperature, so engines are
interleaved: every round times every engine back to back (order alternating), and the headline is each engine's
per-round ratio to int8 (paired), median over rounds.

Caveat (as for the CPU study): the raw-heads export keeps both heads, so absolute latency is a little higher than a
deployed one-to-one-only model's and the float convs' share is slightly understated.

Usage: python -m src.latency_trt --size n s --rounds 9 --iters 200
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
from pathlib import Path

from src.common import WEIGHTS, new_run_dir, write_env

HEADOUT = r"^/(one2one_)?cv[23][.][0-9]/(one2one_)?cv[23][.][0-9][.]2/Conv$"
SETTINGS = {  # name -> build_engine kwargs
    "fp32": {"mode": "fp32"},
    "fp16": {"mode": "fp16"},
    "int8": {"mode": "cal"},
    "headrule": {"mode": "cal", "keep_float": HEADOUT},
    "headrule_in": {"mode": "cal", "keep_float": HEADOUT, "keep_input": True},
    "headrule32": {"mode": "cal", "keep_float": HEADOUT, "keep_dtype": "fp32"},
}


def gpu_state() -> str:
    q = "name,driver_version,clocks.sm,clocks.max.sm,temperature.gpu,power.draw"
    return subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"], capture_output=True,
                          text=True).stdout.strip()


class Engine:
    """Deserialized engine with GPU-resident input/outputs; time() returns per-iteration ms from CUDA events."""

    def __init__(self, path: Path, offset: int = 0):
        import tensorrt as trt
        import torch

        from src.trt import _logger

        self.torch = torch
        self.engine = trt.Runtime(_logger()).deserialize_cuda_engine(path.read_bytes()[offset:])
        self.ctx = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream()
        self.bufs = []
        for i in range(self.engine.num_io_tensors):
            n = self.engine.get_tensor_name(i)
            dt = {trt.float32: torch.float32, trt.float16: torch.float16, trt.int32: torch.int32, trt.int64: torch.int64,
                  trt.int8: torch.int8, trt.bool: torch.bool}[self.engine.get_tensor_dtype(n)]
            shape = tuple(self.engine.get_tensor_shape(n))
            b = (torch.rand(shape, device="cuda").to(dt) if dt.is_floating_point  # input: any image-like data
                 else torch.zeros(shape, dtype=dt, device="cuda"))
            self.ctx.set_tensor_address(n, b.data_ptr())
            self.bufs.append(b)

    def time(self, iters: int, warmup: int) -> list[float]:
        torch = self.torch
        s = self.stream.cuda_stream
        for _ in range(warmup):
            self.ctx.execute_async_v3(s)
        ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(iters)]
        with torch.cuda.stream(self.stream):
            for a, b in ev:
                a.record(self.stream)
                if not self.ctx.execute_async_v3(s):
                    raise RuntimeError("TensorRT execution failed")
                b.record(self.stream)
        self.stream.synchronize()
        return [a.elapsed_time(b) for a, b in ev]


def main() -> None:
    import tensorrt as trt
    import torch

    from src.trt import build_engine

    ap = argparse.ArgumentParser()
    ap.add_argument("--size", nargs="+", default=["n", "s"], choices=["n", "s"])
    ap.add_argument("--rounds", type=int, default=9)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--settings", nargs="+", default=list(SETTINGS), choices=list(SETTINGS),
                    help="engines to build here (int8 is the ratio baseline and is always built)")
    ap.add_argument("--extra", nargs="*", default=[], metavar="SIZE:NAME=ENGINE",
                    help="also time an existing engine, e.g. n:mo_shipped=runs/<phase2 run>/models/<tag>.engine "
                         "(ModelOpt engines from phase2 --quantizer modelopt; their build recipe is next to them)")
    a = ap.parse_args()
    settings = {k: SETTINGS[k] for k in SETTINGS if k in a.settings or k == "int8"}
    extras: dict[str, dict[str, Path]] = {}
    for e in a.extra:
        size, rest = e.split(":", 1)
        name, path = rest.split("=", 1)
        extras.setdefault(size, {})[name] = Path(path)

    run = new_run_dir("latency-trt")
    write_env(run, {"phase": "latency-trt", **vars(a), "tensorrt": trt.__version__, "gpu_start": gpu_state(),
                    "batch": 1, "input": "1x3x640x640 fp32, GPU-resident", "settings": settings,
                    "extra_engines": {s: {k: str(v) for k, v in d.items()} for s, d in extras.items()}})
    print("run dir:", run, flush=True)
    (run / "models").mkdir()
    out: dict = {}
    built: dict = {}  # what each engine was actually built with (records the keep_input fallback)
    for size in a.size:
        onnx = WEIGHTS / f"yolo26{size}_rawheads_fp32.onnx"
        if not onnx.exists():  # same export as phase2 (Ultralytics fetches the .pt if absent)
            from src.rawhead import export_onnx, load_rawheads

            export_onnx(load_rawheads(str(WEIGHTS / f"yolo26{size}.pt")), onnx)
        engines = {}
        for name, kw in settings.items():
            p = run / "models" / f"yolo26{size}_{name}.engine"
            print(f"building yolo26{size} {name} ...", flush=True)
            try:
                build_engine(onnx, p, **kw)
                built[f"{size}_{name}"] = kw
            except RuntimeError:
                if kw.get("keep_input") is not True:
                    raise
                # No TensorRT kernel for one INT8-in/FP16-out Conv+SiLU on some GPUs (src/trt.py): run the producing
                # convs in FP16 too. More float than the accuracy-tested engine, so its cost is an upper bound.
                kw = {**kw, "keep_input": "compute"}
                print(f"  {name}: plain keep_input build failed; retrying with keep_input='compute'", flush=True)
                build_engine(onnx, p, **kw)
                built[f"{size}_{name}"] = kw
            engines[name] = Engine(p)
        for name, p in extras.get(size, {}).items():
            engines[name] = Engine(p)
            built[f"{size}_{name}"] = {"existing_engine": str(p)}
        rounds: dict[str, list[float]] = {k: [] for k in engines}
        for r in range(a.rounds):
            order = list(engines) if r % 2 == 0 else list(engines)[::-1]
            for k in order:
                rounds[k].append(statistics.median(engines[k].time(a.iters, a.warmup)))
            print(f"yolo26{size} round {r + 1}/{a.rounds}: " + ", ".join(f"{k} {rounds[k][-1]:.3f}" for k in engines),
                  flush=True)
        res = {}
        for k, ms in rounds.items():
            ratio = [m / b for m, b in zip(ms, rounds["int8"])]
            res[k] = {"median_ms": statistics.median(ms), "min_ms": min(ms), "max_ms": max(ms), "round_ms": ms,
                      "vs_int8": statistics.median(ratio), "vs_int8_min": min(ratio), "vs_int8_max": max(ratio)}
        out[size] = res
        del engines
        torch.cuda.empty_cache()
        (run / "metrics.json").write_text(json.dumps({**out, "built_with": built}, indent=2))
    (run / "gpu_end.txt").write_text(gpu_state() + "\n")

    lines = ["# TensorRT GPU latency of the fixes", "",
             f"TensorRT {trt.__version__}, {torch.cuda.get_device_name(0)}, batch 1, engine time (GPU-resident I/O).",
             f"{a.rounds} interleaved rounds x {a.iters} runs; ms = median over rounds of each round's median; "
             "'vs INT8' = median per-round ratio [min, max].", ""]
    for size, res in out.items():
        lines += [f"## YOLO26{size}", "", "| engine | ms | vs all-INT8 |", "|---|---|---|"]
        for k, r in res.items():
            star = " *" if built.get(f"{size}_{k}", {}).get("keep_input") == "compute" else ""
            lines.append(f"| {k}{star} | {r['median_ms']:.3f} | {r['vs_int8']:.3f} [{r['vs_int8_min']:.3f}, {r['vs_int8_max']:.3f}] |")
        lines.append("")
    if any(v.get("keep_input") == "compute" for v in built.values()):
        lines += ["\\* built with keep_input='compute' (the producing Conv+SiLU also runs in FP16): the plain engine had no "
                  "TensorRT kernel on this GPU. More float than the accuracy-tested engine, so an upper bound on cost.", ""]
    (run / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
