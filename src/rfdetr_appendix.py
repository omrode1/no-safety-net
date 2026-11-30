"""RF-DETR appendix: does INT8 PTQ cost a DETR (one-to-one by design) more at its operating point than AP shows?

RF-DETR has no NMS head in the same checkpoint, so there is no paired head-vs-head control here. The appendix asks the
P5 question on its own: at the FP32 F1-optimal threshold (split A even -> split B odd), how many FP32-detected objects
does INT8 lose, how does that compare with ΔAP, and is the matched detections' confidence shifted down?

Same INT8 recipe as the YOLO study (src/quantize.py): ORT quantize_static, QDQ, per-channel S8 weights, S8 activations,
Conv/Gemm/MatMul, MinMax on 512 train2017 calibration images (same seeded pool), 3 seeds, executed simulated
(graph optimisations off). Preprocessing is RF-DETR's own: plain resize to the model resolution (no letterbox),
RGB, ImageNet mean/std. Post-processing is RF-DETR's own, in float NumPy: sigmoid, top-300 over (query x class),
cxcywh (normalised) -> xyxy in original pixels.

Runs in .venv-rfdetr (rfdetr needs its own torch/transformers; it is only imported for `export`).
Every step is its own process (laptop RAM, as in phase2.py).

Usage:
  python -m src.rfdetr_appendix export  --size nano
  python -m src.rfdetr_appendix run     --size nano [--seeds 0 1 2] [--resume runs/<dir>]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from src.common import ROOT, VAL_IMAGES, WEIGHTS, new_run_dir, val_subset, write_env

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
TOPK = 300
MAX_AP_DROP = 0.10


def fp32_path(size: str) -> Path:
    return WEIGHTS / f"rfdetr_{size}_fp32.onnx"


# ---------------------------------------------------------------- export (needs rfdetr)

def export(size: str) -> Path:
    import shutil
    import tempfile

    import rfdetr

    cls = {"nano": "RFDETRNano", "small": "RFDETRSmall", "medium": "RFDETRMedium", "base": "RFDETRBase"}[size]
    model = getattr(rfdetr, cls)()
    out = fp32_path(size)
    with tempfile.TemporaryDirectory() as td:
        model.export(output_dir=td)
        onnx_files = sorted(Path(td).rglob("*.onnx"))
        if not onnx_files:
            raise RuntimeError(f"rfdetr export wrote no .onnx into {td}")
        shutil.copy(onnx_files[0], out)
    res = int(model.model.resolution) if hasattr(model.model, "resolution") else None
    info = {"rfdetr": rfdetr.__version__ if hasattr(rfdetr, "__version__") else "?", "class": cls, "resolution": res}
    Path(str(out) + ".json").write_text(json.dumps(info, indent=2))
    print(out, info)
    return out


# ---------------------------------------------------------------- pre / post

def input_info(onnx_path: Path) -> tuple[str, int]:
    import onnx

    m = onnx.load(str(onnx_path), load_external_data=False)
    i = m.graph.input[0]
    return i.name, int(i.type.tensor_type.shape.dim[2].dim_value)


def load(path: Path, res: int):
    import cv2

    im = cv2.imread(str(path))
    if im is None:
        raise FileNotFoundError(path)
    h, w = im.shape[:2]
    x = cv2.resize(im, (res, res), interpolation=cv2.INTER_LINEAR)[:, :, ::-1].astype(np.float32) / 255.0
    x = ((x - MEAN) / STD).transpose(2, 0, 1)[None]
    return np.ascontiguousarray(x, np.float32), (h, w)


def postprocess(boxes: np.ndarray, logits: np.ndarray, hw) -> tuple[np.ndarray, ...]:
    """RF-DETR PostProcess in NumPy. boxes (Q,4) cxcywh in [0,1], logits (Q,C). Returns xyxy px, score, label, query."""
    q, c = logits.shape
    prob = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
    flat = prob.ravel()
    idx = np.argsort(-flat, kind="stable")[:TOPK]
    query, label = idx // c, idx % c
    cx, cy, bw, bh = boxes[query].astype(np.float64).T
    h, w = hw
    xyxy = np.stack([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h], 1)
    return xyxy, flat[idx], label, query


def output_roles(sess) -> tuple[str, str]:
    """(boxes output, logits output): boxes has last dim 4."""
    outs = sess.get_outputs()
    b = next(o.name for o in outs if o.shape[-1] == 4)
    lg = next(o.name for o in outs if o.name != b)
    return b, lg


# ---------------------------------------------------------------- quantize

def quantize(fp32: Path, out: Path, seed: int, n_calib: int) -> dict:
    import hashlib

    from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                          quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process

    from src.common import CALIB_IMAGES
    from src.quantize import calib_names

    pre = fp32.with_name(fp32.stem + "_pre.onnx")
    if not pre.exists():
        quant_pre_process(str(fp32), str(pre))
    name, res = input_info(fp32)
    names = calib_names(seed, n_calib)

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter(names)

        def get_next(self):
            n = next(self.it, None)
            return None if n is None else {name: load(CALIB_IMAGES / n, res)[0]}

    quantize_static(str(pre), str(out), Reader(), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                    op_types_to_quantize=["Conv", "Gemm", "MatMul"], calibrate_method=CalibrationMethod.MinMax)
    recipe = {"source": fp32.name, "seed": seed, "n_calib": n_calib, "method": "minmax", "per_channel": True,
              "activations": "s8", "weights": "s8", "format": "QDQ", "ops": ["Conv", "Gemm", "MatMul"],
              "calib_sha1": hashlib.sha1("\n".join(names).encode()).hexdigest()}
    Path(str(out) + ".json").write_text(json.dumps(recipe, indent=2))
    return recipe


# ---------------------------------------------------------------- dump

def session(model: Path):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL  # 'emu': QDQ executed in float
    so.intra_op_num_threads = 4
    return ort.InferenceSession(str(model), so, providers=["CPUExecutionProvider"])


def dump(model: Path, ids: list[int], out: Path) -> dict:
    """Per image: the top-300 detections (orig px). Writes out.npz, returns AP and timing."""
    from src.evalcoco import cat_ids, coco_ap

    sess = session(model)
    name, res = input_info(model)
    ob, ol = output_roles(sess)
    id2idx = {c: i for i, c in enumerate(cat_ids())}
    t0 = time.time()
    rows, store = [], {"image_id": [], "off": [0], "box": [], "score": [], "cls": []}
    for iid in ids:
        x, hw = load(VAL_IMAGES / f"{iid:012d}.jpg", res)
        b, lg = sess.run([ob, ol], {name: x})
        xyxy, sc, lab, _ = postprocess(b[0], lg[0], hw)
        keep = np.array([int(l) in id2idx for l in lab], bool)  # label = COCO category id; drop non-COCO slots
        xyxy, sc, cls = xyxy[keep], sc[keep], np.array([id2idx[int(l)] for l in lab[keep]], int)
        store["image_id"].append(iid)
        store["box"].append(xyxy.astype(np.float32))
        store["score"].append(sc.astype(np.float32))
        store["cls"].append(cls.astype(np.int16))
        store["off"].append(store["off"][-1] + len(sc))
        if len(sc):
            b4 = xyxy.copy()
            b4[:, 2:] -= b4[:, :2]
            cat = np.asarray(cat_ids())[cls]
            rows.append(np.column_stack([np.full(len(sc), iid), np.round(b4, 3), np.round(sc, 5), cat]))
    secs = round(time.time() - t0, 1)
    np.savez_compressed(out, image_id=np.array(store["image_id"]), off=np.array(store["off"]),
                        box=np.concatenate(store["box"]), score=np.concatenate(store["score"]),
                        cls=np.concatenate(store["cls"]))
    ap = coco_ap(np.concatenate(rows) if rows else np.zeros((0, 7)), ids)
    return {"AP": ap["AP"], "AP50": ap.get("AP50"), "seconds": secs, "n_images": len(ids)}


def load_dets(f: Path) -> dict:
    with np.load(f) as z:
        z = {k: z[k] for k in z.files}
    o = z["off"]
    return {int(i): {"box": z["box"][o[n]:o[n + 1]].astype(np.float64), "score": z["score"][o[n]:o[n + 1]].astype(np.float64),
                     "cls": z["cls"][o[n]:o[n + 1]].astype(np.int64)} for n, i in enumerate(z["image_id"].tolist())}


# ---------------------------------------------------------------- analysis

def analyse(run: Path, b: int = 1000) -> dict:
    """P5-style metrics for each INT8 seed against FP32, averaged over seeds; CIs by bootstrap over split-B images."""
    from src.metrics import bootstrap as B
    from src.metrics.oppoint import best_threshold, counts, f1, flips, image_record
    from src.phase3 import load_gt

    steps = {p.stem: json.loads(p.read_text()) for p in sorted((run / "steps").glob("*.json"))}
    ref = load_dets(run / "dumps" / "fp32.npz")
    ids = sorted(ref)
    gt = load_gt(ids)
    rec = lambda d, i: image_record(d[i]["box"], d[i]["score"], d[i]["cls"], *gt[i])
    R = {i: rec(ref, i) for i in ids}
    qs = [load_dets(f) for f in sorted((run / "dumps").glob("int8_*.npz"))]
    Q = [{i: rec(q, i) for i in ids} for q in qs]
    A, Bs = ids[0::2], ids[1::2]
    t = best_threshold([R[i] for i in A])
    t_own = [best_threshold([q[i] for i in A]) for q in Q]
    c_ref = np.array([counts(R[i], t) for i in Bs])
    c_q = [np.array([counts(q[i], t) for i in Bs]) for q in Q]
    c_qo = [np.array([counts(q[i], to) for i in Bs]) for q, to in zip(Q, t_own)]
    nB = len(Bs)
    df1 = lambda cq: (lambda idx: np.mean([f1(c[idx].sum(0)) for c in cq]) - f1(c_ref[idx].sum(0)))
    fl = [[flips(R[i], q[i], t, t) for i in Bs] for q in Q]
    lost = np.mean([[f["lost"] for f in s] for s in fl], axis=0)
    ngt = np.array([f["n_gt"] for f in fl[0]], float)
    # Confidence shift of the detection that claims each GT, for GTs FP32 detects at t (confident TPs) and INT8 still matches.
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    shifts, grp = [], []
    for n, i in enumerate(Bs):
        r = R[i]["gt_score"]
        conf = r >= t
        for q in Q:
            s = q[i]["gt_score"]
            ok = conf & np.isfinite(s)
            shifts.append(lg(s[ok]) - lg(r[ok]))
            grp.append(np.full(ok.sum(), n))
    shifts, grp = np.concatenate(shifts), np.concatenate(grp)
    int8_ap = [v["AP"] for k, v in steps.items() if k.startswith("int8_")]
    return {"threshold_fp32": t, "threshold_int8_own": t_own, "AP_fp32": steps["fp32"]["AP"], "AP_int8": int8_ap,
            "dAP_mean_over_seeds": float(np.mean(int8_ap) - steps["fp32"]["AP"]),
            "f1_ref": f1(c_ref.sum(0)), "df1_at_ref_t": B.bootstrap_ci(df1(c_q), nB, b=b),
            "df1_at_own_t": B.bootstrap_ci(df1(c_qo), nB, b=b),
            "flips_lost_frac": B.bootstrap_ci(lambda idx: lost[idx].sum() / max(ngt[idx].sum(), 1), nB, b=b),
            "matched_shift_median": float(np.median(shifts)),
            "matched_shift_mean": B.grouped_mean_ci(shifts, grp, b=b), "seeds": len(Q)}


# ---------------------------------------------------------------- driver

def run_step(run: Path, cfg: dict, name: str) -> None:
    fp32 = fp32_path(cfg["size"])
    ids = val_subset(500)
    if name == "fp32":
        res = {"precision": "fp32", **dump(fp32, ids, run / "dumps" / "fp32.npz")}
    else:
        seed = int(name.rsplit("_s", 1)[1])
        model = run / "models" / f"{name}.onnx"
        recipe = json.loads(Path(str(model) + ".json").read_text()) if model.exists() else \
            quantize(fp32, model, seed, cfg["n_calib"])
        res = {"precision": "int8", "exec": "emu", "recipe": recipe, **dump(model, ids, run / "dumps" / f"{name}.npz")}
    (run / "steps" / f"{name}.json").write_text(json.dumps(res, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export", "run", "analyse"])
    ap.add_argument("--size", default="nano")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--n-calib", type=int, default=512)
    ap.add_argument("--resume", type=Path)
    ap.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.worker:
        run = Path(a.worker[0])
        run_step(run, json.loads((run / "config.json").read_text()), a.worker[1])
        return
    if a.cmd == "export":
        export(a.size)
        return
    if a.cmd == "analyse":
        run = a.resume.resolve()
    elif a.resume:
        run = a.resume.resolve()
    else:
        cfg = {"study": "rfdetr-appendix", "size": a.size, "seeds": a.seeds, "n_calib": a.n_calib, "split": "subset500",
               "exec": "emu", "topk": TOPK, "fp32_info": json.loads(Path(str(fp32_path(a.size)) + ".json").read_text())}
        run = new_run_dir(f"rfdetr-{a.size}-subset500")
        write_env(run, cfg)
        print("run dir:", run, flush=True)
    if a.cmd == "run":
        cfg = json.loads((run / "config.json").read_text())
        for d in ("steps", "dumps", "models"):
            (run / d).mkdir(exist_ok=True)
        for name in ["fp32"] + [f"int8_minmax_n{cfg['n_calib']}_s8_s{s}" for s in cfg["seeds"]]:
            if (run / "steps" / f"{name}.json").exists():
                print(f"{name:28s} done (skipped)")
                continue
            r = subprocess.run([sys.executable, "-m", "src.rfdetr_appendix", "run", "--worker", str(run), name], cwd=ROOT)
            if r.returncode != 0:
                raise SystemExit(f"step {name} failed (exit {r.returncode})")
            res = json.loads((run / "steps" / f"{name}.json").read_text())
            base = json.loads((run / "steps" / "fp32.json").read_text())["AP"]
            print(f"{name:28s} AP {res['AP']:.4f} (d {res['AP'] - base:+.4f})  [{res['seconds']}s]", flush=True)
            if res["AP"] - base < -MAX_AP_DROP:
                raise SystemExit(f"STOP (§6): {name} lost >10 AP. Diagnose first.")
    m = analyse(run)
    (run / "metrics.json").write_text(json.dumps(m, indent=2, default=float))
    print(json.dumps(m, indent=2, default=float))


if __name__ == "__main__":
    main()
