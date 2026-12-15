"""The ModelOpt duplicate leak, measured through Ultralytics' own export and val, as it ships (ultralytics#27751).

Why: the 2026-12-14 numbers come from our copy of `modelopt_quantize_onnx`, run on a graph that exposes both heads' raw
outputs. The maintainers' lesson from #27450 was to test the export as it ships, so this runs Ultralytics 8.4.220's own
code end to end: `YOLO(...).export(format="engine", quantize=8|16, nms=False)`, then `YOLO(engine).val(save_json=True)`.
Their exporter picks the ModelOpt path only on TensorRT >= 11, and we have 10.15. Two shims emulate TensorRT 11 and
change nothing else:
  1. `tensorrt.__version__` reads "11.0.0", so the exporter takes its TensorRT 11 branch (ModelOpt INT8 Q/DQ or FP16
     AutoCast, no precision builder flags, no calibrator);
  2. `Builder.create_network` adds STRONGLY_TYPED, because TensorRT 11 networks are strongly typed by default and
     TensorRT 10 networks are not.
So the remaining deviation from what ships is TensorRT 10.15's kernels and fusions instead of TensorRT 11's.
With real TensorRT 11 installed (.venv-trt11, tensorrt-cu12 11.5.0.63) no shim is applied: the export is exactly as shipped.

Variants per model: fp16 (the deployment baseline, ModelOpt AutoCast), int8 (shipped recipe), int8_o2ocls (shipped +
`one2one_cv3` excluded, the proposal in #27751, injected by wrapping ModelOpt's quantize to append that pattern).
Calibration: `data/coco_yolo/coco_calib.yaml` (our fixed train2017 calibration pool, never val; Ultralytics takes its
first ~500 images). Evaluation: full val2017 via `coco_val.yaml`, laid out like Ultralytics' own coco.yaml (`val2017.txt`,
`images/val2017/` of per-file symlinks, `labels/val2017/`, `annotations/instances_val2017.json`) so that `val()` finds the
labels (a symlinked *directory* is resolved away from them) and treats it as COCO (91-class ids in predictions.json); AP from pycocotools on predictions.json, duplicates from
TIDE's Dupe error (as quoted in #27751), both computed here from the saved JSON.

Runs in .venv-trt11 (real TensorRT 11.5) or .venv-modelopt (TensorRT 10.15 + shims); both have ultralytics 8.4.220 and
nvidia-modelopt 0.49.0:
  .venv-trt11/bin/python -m src.ul_shipped_check --weights yolo26n.pt [--variants fp16 int8 int8_o2ocls]
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from src.common import ROOT, WEIGHTS, new_run_dir, write_env

DATA = ROOT / "data" / "coco_yolo"
ANN = ROOT / "data" / "coco" / "annotations" / "instances_val2017.json"
O2OCLS = r".*/one2one_cv3\."


def emulate_trt11() -> None:
    import tensorrt as trt

    trt.__version__ = "11.0.0"
    orig = trt.Builder.create_network
    trt.Builder.create_network = lambda self, flags=0: orig(
        self, flags | (1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)))


def extra_exclusion(pattern: str | None):
    """Wrap modelopt's quantize so the exporter's own nodes_to_exclude gets one more pattern (None: unchanged)."""
    import modelopt.onnx.quantization as moq

    if not hasattr(moq, "_nsn_orig_quantize"):
        moq._nsn_orig_quantize = moq.quantize
    orig = moq._nsn_orig_quantize
    seen: dict = {}

    def quantize(*args, **kw):
        if pattern:
            kw["nodes_to_exclude"] = list(kw.get("nodes_to_exclude") or []) + [pattern]
        seen.update({k: kw.get(k) for k in ("nodes_to_exclude", "calibration_method", "calibration_eps")})
        seen["n_calib"] = int(next(iter(kw["calibration_data"].values())).shape[0])
        return orig(*args, **kw)

    moq.quantize = quantize
    return seen


def to_coco_ids(pred_json: Path) -> Path:
    """predictions.json from a non-COCO-recognised val uses ids 1..80; map them to COCO's 91-class ids if so."""
    from ultralytics.data.converter import coco80_to_coco91_class

    preds = json.loads(pred_json.read_text())
    ids = {d["category_id"] for d in preds}
    if max(ids) > 80 or ids - set(range(1, 81)):
        return pred_json  # already COCO ids
    m = coco80_to_coco91_class()
    for d in preds:
        d["category_id"] = m[d["category_id"] - 1]
    out = pred_json.with_name("predictions_coco_ids.json")
    out.write_text(json.dumps(preds))
    return out


def coco_eval(pred_json: Path) -> dict:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    from tidecv import TIDE, datasets

    pred_json = to_coco_ids(pred_json)
    gt = COCO(str(ANN))
    dt = gt.loadRes(str(pred_json))
    e = COCOeval(gt, dt, "bbox")
    e.evaluate(); e.accumulate(); e.summarize()
    tide = TIDE()
    tide.evaluate(datasets.COCO(str(ANN)), datasets.COCOResult(str(pred_json)), mode=TIDE.BOX, name="run")
    main = tide.get_all_errors()["main"]["run"]
    return {"AP": float(e.stats[0]), "AP50": float(e.stats[1]), "tide_main_dAP": {k: float(v) for k, v in main.items()}}


def main() -> None:
    from ultralytics import YOLO, __version__ as ul_version

    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="yolo26n.pt")
    ap.add_argument("--reuse-run", default=None,
                    help="earlier run dir: reuse its <variant>/*.engine instead of exporting again (val only)")
    ap.add_argument("--variants", nargs="+", default=["fp16", "int8", "int8_o2ocls"],
                    choices=["fp16", "int8", "int8_o2ocls"])
    a = ap.parse_args()
    import modelopt
    import tensorrt as trt

    real_trt = trt.__version__
    emulated = int(real_trt.split(".")[0]) < 11
    if emulated:
        emulate_trt11()
    run = new_run_dir(f"ul-shipped-trt{real_trt.split('.')[0]}-{a.weights.replace('.pt', '')}")
    write_env(run, {"phase": "ul-shipped-check", **vars(a), "ultralytics": ul_version, "modelopt": modelopt.__version__,
                    "tensorrt_real": real_trt, "tensorrt_emulated": "11 (version string + STRONGLY_TYPED)" if emulated else "no (real TensorRT >= 11)",
                    "calib_data": str(DATA / "coco_calib.yaml"), "val_data": str(DATA / "coco_val.yaml"),
                    "export": "format=engine, nms=False, imgsz=640, batch=1, quantize=8|16", "o2ocls_pattern": O2OCLS})
    print("run dir:", run, flush=True)
    out: dict = {}
    for v in a.variants:
        work = run / v
        work.mkdir()
        pt = work / a.weights
        shutil.copy2(WEIGHTS / a.weights, pt)  # the exporter writes .onnx/.engine next to the .pt
        seen = extra_exclusion(O2OCLS if v == "int8_o2ocls" else None)
        old = sorted((Path(a.reuse_run) / v).glob("*.engine")) if a.reuse_run else []
        if old:
            engine = str(old[0])
            seen = json.loads((Path(a.reuse_run) / "metrics.json").read_text()).get(v, {}).get("modelopt_call", {})
            seen["reused_engine"] = engine
        else:
            engine = YOLO(str(pt)).export(format="engine", quantize=16 if v == "fp16" else 8, nms=False, imgsz=640,
                                          batch=1, device=0, data=str(DATA / "coco_calib.yaml"))
        m = YOLO(engine, task="detect")
        r = m.val(data=str(DATA / "coco_val.yaml"), imgsz=640, batch=1, device=0, save_json=True, project=str(work),
                  name="val", plots=False)
        pred = Path(r.save_dir) / "predictions.json"
        res = {"ul_val_map50_95": float(r.box.map), "modelopt_call": seen, **coco_eval(pred)}
        out[v] = res
        for f in work.glob("*.pt"):
            f.unlink()  # a copy of the weights; never commit weights
        (run / "metrics.json").write_text(json.dumps(out, indent=2, default=str))
        print(v, json.dumps({k: res[k] for k in ("AP", "tide_main_dAP")}), flush=True)
    if "fp16" in out:
        for v in out:
            out[v]["dAP_vs_fp16"] = out[v]["AP"] - out["fp16"]["AP"]
            out[v]["dDupe_vs_fp16"] = out[v]["tide_main_dAP"]["Dupe"] - out["fp16"]["tide_main_dAP"]["Dupe"]
        (run / "metrics.json").write_text(json.dumps(out, indent=2, default=str))
    print("->", run / "metrics.json")


if __name__ == "__main__":
    main()
