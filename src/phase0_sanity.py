"""Phase 0 sanity checks for one end-to-end YOLO checkpoint (both heads).

A. Decode parity: our NumPy decode of the raw head tensors reproduces Ultralytics' own
   decoded outputs for the same input (both heads). Proves decode.py is a faithful copy.
B. ONNX parity: ONNX Runtime FP32 raw outputs match PyTorch FP32 (max abs diff < 1e-3).
C. FP32 AP of both heads on the fixed 500-image val subset (ONNX Runtime, CPU).
D. (--full) FP32 AP on all 5000 val images, to compare with published numbers.

Usage: python -m src.phase0_sanity --weights yolo26n.pt [--full]
Writes a new runs/<date>_phase0-sanity_<time>/ with config, env, metrics.json and dumps/.
Exit code 1 if any check fails.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from src import decode as D
from src.common import VAL_IMAGES, WEIGHTS, all_val_ids, load_image, new_run_dir, val_subset, write_env
from src.evalcoco import coco_ap, to_coco_json
from src.rawhead import OUTPUT_NAMES, export_onnx, load_rawheads

TOL_ONNX = 1e-3   # §5 Phase 0: ONNX FP32 vs PyTorch FP32 on raw outputs (absolute part)
RTOL_ONNX = 1e-4  # relative part, for large-magnitude logits (see check_onnx_parity)
TOL_SCORE = 1e-4  # decoded sigmoid scores
TOL_BOX_PX = 1e-2  # decoded boxes, pixels at 640 input
TOL_DECODE = 1e-3  # our decode vs Ultralytics decode (pixels / probabilities)


def split_outputs(outs) -> dict:
    """12 raw tensors -> per head: decoded xyxy boxes (A,4) in model-input pixels, sigmoid scores (A,80)."""
    o = {n: np.asarray(t)[0] for n, t in zip(OUTPUT_NAMES, outs)}
    res = {}
    for h in ("o2m", "o2o"):
        box = [o[f"{h}_box_{lv}"] for lv in ("p3", "p4", "p5")]
        cls = [o[f"{h}_cls_{lv}"] for lv in ("p3", "p4", "p5")]
        pts, strd = D.make_anchors([b.shape[1:] for b in box])
        res[h] = (D.decode_boxes(D.concat_levels(box).astype(np.float64), pts, strd),
                  D.sigmoid(D.concat_levels(cls).astype(np.float64)))
    return res


def detect(outs, ratio, pad, hw) -> dict:
    """Raw outputs -> final detections per head in original-image coordinates."""
    heads = split_outputs(outs)
    dets = {"o2m": D.postprocess_one2many(*heads["o2m"]), "o2o": D.postprocess_one2one(*heads["o2o"])}
    for d in dets.values():
        d["boxes"] = D.scale_to_original(d["boxes"], ratio, pad, hw)
    return dets


def check_decode_parity(raw, images) -> dict:
    """Compare against Ultralytics' Detect head run in both modes on the same tensor."""
    det_model = raw.layers  # same modules as the Ultralytics DetectionModel
    detect_m = raw.detect
    worst = {"o2m_box": 0.0, "o2m_score": 0.0, "o2o_box": 0.0, "o2o_score": 0.0, "o2o_cls_mismatch": 0}
    for p in images:
        x, *_ = load_image(p)
        xt = torch.from_numpy(x)
        with torch.no_grad():
            ours = split_outputs([t.numpy() for t in raw(xt)])
            feats = raw.features(xt)
            detect_m.end2end = False
            y_m = detect_m(feats)[0][0].numpy().T  # (A, 84): xywh + sigmoid scores
            detect_m.end2end = True
            y_o = detect_m(feats)[0][0].numpy()    # (300, 6): xyxy, score, cls
            detect_m.end2end = False
        b, s = ours["o2m"]
        xywh = np.concatenate([(b[:, :2] + b[:, 2:]) / 2, b[:, 2:] - b[:, :2]], 1)
        worst["o2m_box"] = max(worst["o2m_box"], float(np.abs(xywh - y_m[:, :4]).max()))
        worst["o2m_score"] = max(worst["o2m_score"], float(np.abs(s - y_m[:, 4:]).max()))
        d = D.postprocess_one2one(*ours["o2o"], conf=-1.0)  # no conf filter: compare all 300 rows
        worst["o2o_box"] = max(worst["o2o_box"], float(np.abs(d["boxes"] - y_o[:, :4]).max()))
        worst["o2o_score"] = max(worst["o2o_score"], float(np.abs(d["scores"] - y_o[:, 4]).max()))
        worst["o2o_cls_mismatch"] += int((d["cls"] != y_o[:, 5].astype(int)).sum())
    worst["pass"] = (max(worst["o2m_box"], worst["o2o_box"]) < TOL_DECODE
                     and max(worst["o2m_score"], worst["o2o_score"]) < TOL_DECODE)
    return worst


def check_onnx_parity(raw, sess, images) -> dict:
    """Raw outputs must satisfy |a-b| <= TOL_ONNX + RTOL_ONNX*|a| elementwise (allclose form).

    Why not a pure 1e-3 absolute bound (the brief's wording): logits reach about +-150, where
    float32 spacing is ~1e-5 and conv accumulation order differs between PyTorch and ORT, so
    abs diffs of ~1e-3 are normal float32 rounding (relative error ~1e-5, see NOTES 2026-11-28).
    We also check what the metrics actually consume: sigmoid scores and decoded box pixels.
    """
    per_out = {n: 0.0 for n in OUTPUT_NAMES}
    allclose = True
    score_diff = box_diff = 0.0
    for p in images:
        x, *_ = load_image(p)
        with torch.no_grad():
            pt = [t.numpy() for t in raw(torch.from_numpy(x))]
        ox = sess.run(OUTPUT_NAMES, {"images": x})
        for n, a, b in zip(OUTPUT_NAMES, pt, ox):
            per_out[n] = max(per_out[n], float(np.abs(a - b).max()))
            allclose &= bool(np.all(np.abs(a - b) <= TOL_ONNX + RTOL_ONNX * np.abs(a)))
        hp, ho = split_outputs(pt), split_outputs(ox)
        for h in hp:
            box_diff = max(box_diff, float(np.abs(hp[h][0] - ho[h][0]).max()))
            score_diff = max(score_diff, float(np.abs(hp[h][1] - ho[h][1]).max()))
    return {"max_abs_diff_raw": max(per_out.values()), "per_output": per_out, "allclose_raw": allclose,
            "max_abs_diff_score": score_diff, "max_abs_diff_box_px": box_diff,
            "pass": allclose and score_diff < TOL_SCORE and box_diff < TOL_BOX_PX}


def run_ap(sess, image_ids, dump_path=None) -> dict:
    coco = {"o2m": [], "o2o": []}
    dump = {h: {k: [] for k in ("image_id", "boxes", "scores", "cls", "anchor")} for h in coco}
    t0 = time.time()
    for n, iid in enumerate(image_ids, 1):
        x, r, pad, hw = load_image(VAL_IMAGES / f"{iid:012d}.jpg")
        dets = detect(sess.run(OUTPUT_NAMES, {"images": x}), r, pad, hw)
        for h, d in dets.items():
            coco[h] += to_coco_json(iid, d["boxes"], d["scores"], d["cls"])
            dump[h]["image_id"].append(np.full(len(d["scores"]), iid))
            for k in ("boxes", "scores", "cls", "anchor"):
                dump[h][k].append(d[k])
        if n % 500 == 0:
            print(f"  {n}/{len(image_ids)} images, {time.time() - t0:.0f}s", flush=True)
    if dump_path is not None:
        np.savez_compressed(dump_path, **{f"{h}_{k}": np.concatenate(v) for h in dump for k, v in dump[h].items()})
    return {h: coco_ap(coco[h], image_ids) for h in coco} | {"seconds": round(time.time() - t0, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="yolo26n.pt")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--full", action="store_true")
    a = ap.parse_args()

    import onnxruntime as ort

    run = new_run_dir("phase0-sanity")
    (run / "dumps").mkdir()
    cfg = {"phase": 0, "weights": a.weights, "subset_n": a.n, "subset_seed": 0, "imgsz": 640, "letterbox": "square",
           "conf": 0.001, "iou_nms": 0.7, "max_det": 300, "precision": "fp32", "runtime": "onnxruntime-cpu",
           "full_val": a.full}
    write_env(run, cfg)
    print("run dir:", run)

    raw = load_rawheads(str(WEIGHTS / a.weights))
    onnx_path = WEIGHTS / (a.weights.replace(".pt", "") + "_rawheads_fp32.onnx")
    export_onnx(raw, onnx_path)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    ids = val_subset(a.n)
    probe = [VAL_IMAGES / f"{i:012d}.jpg" for i in ids[:20]]
    m = {"onnx": str(onnx_path.name)}
    print("A. decode parity vs Ultralytics ...", flush=True)
    m["decode_parity"] = check_decode_parity(raw, probe[:10])
    print("  ", {k: v for k, v in m["decode_parity"].items()})
    print("B. ONNX vs PyTorch parity ...", flush=True)
    m["onnx_parity"] = check_onnx_parity(raw, sess, probe)
    print("  ", {k: v for k, v in m["onnx_parity"].items() if k != "per_output"})
    print(f"C. FP32 AP on {a.n}-image subset ...", flush=True)
    m["ap_subset"] = run_ap(sess, ids, run / "dumps" / f"fp32_subset{a.n}.npz")
    if a.full:
        print("D. FP32 AP on full val2017 ...", flush=True)
        m["ap_full"] = run_ap(sess, all_val_ids(), run / "dumps" / "fp32_full.npz")
    for k in ("ap_subset", "ap_full"):
        if k in m:
            print(f"   {k}: o2m(NMS) AP={m[k]['o2m']['AP']:.4f}  o2o(NMS-free) AP={m[k]['o2o']['AP']:.4f}")
    (run / "metrics.json").write_text(json.dumps(m, indent=2))
    ok = m["decode_parity"]["pass"] and m["onnx_parity"]["pass"]
    print("ALL CHECKS PASS" if ok else "CHECK FAILED", "->", run / "metrics.json")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
