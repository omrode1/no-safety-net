"""Phase 2: quantize + dump for one end-to-end YOLO checkpoint, both heads.

Order matters: FP32 is dumped first and is the *reference* whose candidate anchors every other
precision also stores (see dump.py). Then INT8 for each calibration seed, executed simulated ('emu',
primary) and with ORT's real integer kernels ('real', robustness), then FP16 (PyTorch CUDA) last.

Memory (the laptop has 7.4 GB): every step runs in its OWN subprocess, so ORT sessions, the CUDA
context and the COCO ground truth are fully released between steps. The first attempt ran all steps
in one process and was killed for low memory while loading CUDA for FP16 (NOTES 2026-11-28).
Each finished step writes steps/<name>.json; --resume skips finished steps and never touches
existing dumps, so an interrupted run continues in the same directory without overwriting (§6).

Usage:
  python -m src.phase2 --weights yolo26n.pt                        # new run: 500-image subset, seeds 0 1 2
  python -m src.phase2 --resume runs/<dir>                         # continue an interrupted run
  python -m src.phase2 --weights yolo26n.pt --split full --seeds 0
Guardrail (§6): if any config loses >10 AP, or returns no detections on every image, stop and diagnose.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from src.common import ROOT, WEIGHTS, all_val_ids, new_run_dir, val_subset, write_env
from src.heads import HEADS

MAX_AP_DROP = 0.10


def step_names(cfg: dict) -> list[str]:
    names = ["fp32"]
    for s in cfg["seeds"]:
        names += [f"{int8_tag(cfg, s)}_{e}" for e in cfg["exec"]]
    if not cfg["no_fp16"]:
        names.append("fp16")
    return names


def int8_tag(cfg: dict, seed: int) -> str:
    pt = "_pt" if cfg.get("per_tensor", False) else ""  # older configs predate the flag
    wb = f"_w{cfg['weight_bits']}" if cfg.get("weight_bits", 8) < 8 else ""
    kf = f"_kf{cfg['kf_tag']}" if cfg.get("keep_float") else ""
    kf += f"_sym{cfg['sym_tag']}" if cfg.get("sym_tensors") else ""
    kf += "_ncout" if cfg.get("no_conv_out") else ""
    kf += {"ort": "", "nncf": "_nncf", "nncf-ov": "_nncfov", "trt": "_trtcal", "modelopt": "_mo"}[cfg.get("quantizer", "ort")]
    return f"int8_{cfg['method']}_n{cfg['n_calib']}_{cfg['act']}{pt}{wb}{kf}{'_fout' if cfg['out_float'] else ''}_s{seed}"


def run_step(run: Path, cfg: dict, name: str) -> None:
    """Worker: one step in a fresh process. Imports heavy modules only here."""
    from src.dump import OrtRunner, OvRunner, TorchFP16Runner, dump, load_candidate_anchors
    from src.quantize import quantize
    stem = cfg["weights"].replace(".pt", "")
    fp32 = WEIGHTS / f"{stem}_rawheads_fp32.onnx"
    if not fp32.exists():
        # PyTorch is imported only when an export is needed. Importing it in every step's worker cost several hundred
        # MB plus a large commit charge per step, and steps kept getting killed for low memory right at start-up (NOTES).
        from src.rawhead import export_onnx, load_rawheads

        export_onnx(load_rawheads(str(WEIGHTS / cfg["weights"])), fp32)
    ids = val_subset(500) if cfg["split"] == "subset500" else all_val_ids()
    dumps, models = run / "dumps", run / "models"
    models.mkdir(exist_ok=True)
    k = cfg["k"]
    if name == "fp32":
        res, extra = dump(OrtRunner(fp32, "real"), ids, dumps / "fp32", k=k), {"precision": "fp32"}
    else:
        ref = load_candidate_anchors(dumps / "fp32")
        if name == "fp16":
            res = dump(TorchFP16Runner(WEIGHTS / cfg["weights"]), ids, dumps / "fp16", ref, k)
            extra = {"precision": "fp16", "runtime": "torch-cuda"}
        else:
            tag, exec_ = name.rsplit("_", 1)
            seed = int(tag.rsplit("_s", 1)[1])
            model = models / (f"{tag}.xml" if cfg.get("quantizer") == "nncf-ov" else f"{tag}.onnx")
            if cfg.get("quantizer") == "trt":  # TensorRT's own calibration on the FP32 model (src/trt.py)
                from src.trt import TrtRunner, build_engine

                engine = models / f"{tag}.engine"
                if not engine.exists():
                    build_engine(fp32, engine, "cal", seed=seed, n_calib=cfg["n_calib"], keep_float=cfg.get("keep_float"),
                                 keep_dtype=cfg.get("trt_keep_dtype", "fp16"), keep_input=cfg.get("trt_keep_input", False))
                recipe = json.loads(Path(str(engine) + ".json").read_text())
                res = dump(TrtRunner(engine), ids, dumps / name, ref, k)
                extra = {"precision": "int8", "exec": exec_, "recipe": recipe}
                (run / "steps" / f"{name}.json").write_text(json.dumps({**extra, **res}, indent=2))
                return
            if model.exists():
                recipe = json.loads(Path(str(model) + ".json").read_text())
            elif cfg.get("quantizer") == "nncf-ov":  # OpenVINO-native: IR + NNCF, run with exec 'ov'
                from src.quantize_nncf import quantize_nncf_ov

                recipe = quantize_nncf_ov(fp32, model, seed=seed, n_calib=cfg["n_calib"])
            elif cfg.get("quantizer") == "modelopt":  # Ultralytics' TensorRT 11 recipe, in its own venv (quantize_modelopt.py)
                mo_py = ROOT / ".venv-modelopt" / "bin" / "python"
                cmd = [str(mo_py), "-m", "src.quantize_modelopt", str(fp32), str(model), "--seed", str(seed),
                       "--n-calib", str(cfg["n_calib"]), "--method", {"minmax": "max", "entropy": "entropy"}[cfg["method"]]]
                if cfg.get("keep_float"):
                    cmd += ["--exclude", cfg["keep_float"]]
                subprocess.run(cmd, cwd=ROOT, check=True)
                recipe = json.loads(Path(str(model) + ".json").read_text())
            elif cfg.get("quantizer", "ort") == "nncf":  # second toolchain (src/quantize_nncf.py)
                from src.quantize_nncf import quantize_nncf

                recipe = quantize_nncf(fp32, model, seed=seed, n_calib=cfg["n_calib"])
            else:
                base, wb_info = fp32, None
                if cfg.get("weight_bits", 8) < 8:  # low-bit weight dose: round weights first (src/weightbits.py)
                    from src.weightbits import apply as round_weights

                    base = models / f"fp32_w{cfg['weight_bits']}.onnx"
                    if not base.exists():
                        wb_info = round_weights(fp32, base, cfg["weight_bits"])
                        Path(str(base) + ".json").write_text(json.dumps(wb_info, indent=2))
                    wb_info = json.loads(Path(str(base) + ".json").read_text())
                recipe = quantize(base, model, seed=seed, n_calib=cfg["n_calib"], method=cfg["method"],
                                  per_channel=not cfg.get("per_tensor", False), act=cfg["act"],
                                  out_float=cfg["out_float"], keep_float=cfg.get("keep_float"),
                                  sym_tensors=cfg.get("sym_tensors"), no_conv_out=cfg.get("no_conv_out", False))
                if wb_info:
                    recipe["weight_bits"] = wb_info
                    Path(str(model) + ".json").write_text(json.dumps(recipe, indent=2))
            if exec_ == "trt":  # the same QDQ model, explicit quantization on TensorRT (src/trt.py)
                from src.trt import TrtRunner, build_engine

                engine = models / f"{tag}.engine"
                if not engine.exists():
                    recipe["trt"] = build_engine(model, engine, "strong" if cfg.get("quantizer") == "modelopt" else "qdq")
                runner = TrtRunner(engine)
            else:
                runner = OvRunner(model) if exec_ == "ov" else OrtRunner(model, exec_)
            res = dump(runner, ids, dumps / name, ref, k)
            extra = {"precision": "int8", "exec": exec_, "recipe": recipe}
    (run / "steps" / f"{name}.json").write_text(json.dumps({**extra, **res}, indent=2))


def wait_for_ram(max_wait_s: int = 1800) -> None:
    """If NSN_MIN_FREE_GB is set, wait (up to 30 min) until that much RAM is available before starting a step.
    Why: unattended runs on this 7.4 GB laptop died at step start-up when free RAM was low (NOTES 2026-11-30);
    a step that starts with headroom usually finishes."""
    import os
    import time

    need = float(os.environ.get("NSN_MIN_FREE_GB", "0"))
    if need <= 0:
        return
    import psutil

    t0 = time.time()
    while (free := psutil.virtual_memory().available / 2**30) < need and time.time() - t0 < max_wait_s:
        print(f"  waiting for RAM: {free:.2f} GB free < {need} GB", flush=True)
        time.sleep(60)


def adopt_legacy(run: Path) -> None:
    """The first (single-process) attempt recorded finished steps only in metrics.json. Import them."""
    m = run / "metrics.json"
    if not m.exists():
        return
    for name, res in json.loads(m.read_text()).get("configs", {}).items():
        f = run / "steps" / f"{name}.json"
        if not f.exists() and (run / "dumps" / name).exists():
            f.write_text(json.dumps(res, indent=2))


def summarize(run: Path, cfg: dict) -> dict:
    steps = {p.stem: json.loads(p.read_text()) for p in sorted((run / "steps").glob("*.json"))}
    base = steps.get("fp32")
    for name, res in steps.items():
        if base:
            res["dAP"] = {h: res[h]["AP"] - base[h]["AP"] for h in HEADS}
    (run / "metrics.json").write_text(json.dumps({"configs": steps}, indent=2))
    return steps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="yolo26n.pt")
    ap.add_argument("--split", choices=["subset500", "full"], default="subset500")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--exec", nargs="+", default=["emu", "real"], choices=["emu", "real", "ov", "trt"])
    ap.add_argument("--quantizer", default="ort", choices=["ort", "nncf", "nncf-ov", "trt", "modelopt"],
                    help="PTQ toolchain ('trt': TensorRT's own MinMax calibration; needs --exec trt)")
    ap.add_argument("--method", default="minmax", choices=["minmax", "entropy", "percentile"])
    ap.add_argument("--n-calib", type=int, default=512)
    ap.add_argument("--act", default="s8", choices=["s8", "s8sym", "u8"])
    ap.add_argument("--out-float", action="store_true", help="keep head outputs float (ablation)")
    ap.add_argument("--per-tensor", action="store_true", help="per-tensor INT8 weights (harsher dose)")
    ap.add_argument("--weight-bits", type=int, default=8, help="round weights to N<8 bits before INT8 (dose)")
    ap.add_argument("--keep-float", default=None, help="regex: nodes kept in FP32 (mixed precision)")
    ap.add_argument("--kf-tag", default=None, help="short name for --keep-float in config names, e.g. o2ocls")
    ap.add_argument("--sym-tensors", default=None, help="regex: activation tensors made symmetric (with --act s8)")
    ap.add_argument("--sym-tag", default=None, help="short name for --sym-tensors in config names, e.g. o2m")
    ap.add_argument("--no-conv-out", action="store_true", help="leave Conv outputs unquantized (TensorRT-like fusion)")
    ap.add_argument("--trt-keep-dtype", default="fp16", choices=["fp16", "fp32"], help="--quantizer trt: kept layers' dtype")
    ap.add_argument("--trt-keep-input", nargs="?", const=True, default=False, choices=[True, "compute"],
                    help="--quantizer trt: kept layers' inputs also float; 'compute' also runs the producing Conv+SiLU "
                         "in float (needed where TensorRT has no INT8-in/FP16-out kernel, NOTES 2026-12-11)")
    ap.add_argument("--no-fp16", action="store_true")
    ap.add_argument("--k", type=int, default=300)
    ap.add_argument("--resume", type=Path, help="continue an existing run dir (its config wins)")
    ap.add_argument("--worker", nargs=2, metavar=("RUN_DIR", "STEP"), help=argparse.SUPPRESS)
    a = ap.parse_args()

    if a.worker:
        run = Path(a.worker[0])
        run_step(run, json.loads((run / "config.json").read_text()), a.worker[1])
        return

    if a.keep_float and not a.kf_tag:
        raise SystemExit("--keep-float needs --kf-tag (a short name used in config names)")
    if a.sym_tensors and not a.sym_tag:
        raise SystemExit("--sym-tensors needs --sym-tag (a short name used in config names)")
    if a.sym_tensors and a.act != "s8":
        raise SystemExit("--sym-tensors needs --act s8 (an asymmetric base recipe)")
    if a.no_conv_out and a.out_float:
        raise SystemExit("--no-conv-out already leaves head outputs float; drop --out-float")
    if (a.sym_tensors or a.no_conv_out) and a.quantizer != "ort":
        raise SystemExit("--sym-tensors and --no-conv-out change the ORT recipe only; they need --quantizer ort")
    if a.resume:
        run = a.resume.resolve()
        cfg = json.loads((run / "config.json").read_text())
        cfg.setdefault("resumed", 0)
        print(f"resuming {run}")
    else:
        cfg = {"phase": 2, **{k: v for k, v in vars(a).items() if k not in ("resume", "worker")}, "imgsz": 640,
               "letterbox": "square", "conf": 0.001, "iou_nms": 0.7, "max_det": 300, "reference": "fp32"}
        run = new_run_dir(f"phase2-{cfg['weights'].replace('.pt', '')}-{cfg['split']}")
        write_env(run, cfg)
        print("run dir:", run, flush=True)
    (run / "steps").mkdir(exist_ok=True)
    adopt_legacy(run)

    for name in step_names(cfg):
        if (run / "steps" / f"{name}.json").exists():
            print(f"{name:32s} done (skipped)")
            continue
        if (run / "dumps" / name).exists():
            raise SystemExit(f"{run / 'dumps' / name} exists without a finished step record: a step died mid-dump. "
                             "Not overwriting (§6); inspect it, then start a new run.")
        wait_for_ram()
        r = subprocess.run([sys.executable, "-m", "src.phase2", "--worker", str(run), name], cwd=ROOT)
        if r.returncode != 0:
            raise SystemExit(f"step {name} failed (exit {r.returncode})")
        steps = summarize(run, cfg)
        res = steps[name]
        line = "  ".join(f"{h} AP {res[h]['AP']:.4f}" + (f" (d {res['dAP'][h]:+.4f})" if "dAP" in res else "")
                         for h in HEADS)
        print(f"{name:32s} {line}  [{res['seconds']}s]", flush=True)
        n_ids = 500 if cfg["split"] == "subset500" else 5000
        for h in HEADS:
            if res.get("dAP", {}).get(h, 0) < -MAX_AP_DROP or res["images_with_no_dets"][h] == n_ids:
                raise SystemExit(f"STOP (§6): {name}/{h} lost >10 AP or produced no detections. Diagnose first.")
    summarize(run, cfg)
    print("done ->", run / "metrics.json")


if __name__ == "__main__":
    main()
