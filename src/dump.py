"""Run a model over images and dump everything later metrics need (§5 Phase 2).

Per config, `dumps/<name>/shard_XXX.npz` holds, for each head (o2m / o2o):
  dets_*  final detections (conf 0.001, max_det 300; NMS IoU 0.7 for o2m), original-image xyxy,
          with the anchor index each detection came from.
  cand_*  candidates: the top-K anchors by max class logit, PLUS (for non-reference precisions) the
          reference run's candidate anchors for the same image. Stored: anchor index, all 80 logits
          (float32), decoded box (model-input px, float32).
Why the union with the reference: P1 (box drift), P2 (score gap) and P3 (rank agreement) compare FP32
and INT8 at the *same anchor*. An anchor in FP32's top-K can fall out of INT8's top-K, and we still need
its INT8 value. Saving all 8400 anchors x 80 classes would be ~2.8 MB/image/head; this is ~0.1 MB.
Metrics are recomputable from these files without re-running any model (§6).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from src.common import VAL_IMAGES, load_image
from src.evalcoco import coco_ap, to_coco_array
from src.heads import HEADS, detections, raw_to_heads
from src.decode import sigmoid

SHARD = 500


class OrtRunner:
    """ONNX Runtime CPU. exec='emu' disables graph optimisation, so a QDQ model runs as float maths on
    dequantized values (INT8 simulated, kernel-independent). exec='real' lets ORT fuse QDQ into integer kernels."""

    def __init__(self, path: Path, exec: str = "real"):
        import onnxruntime as ort

        so = ort.SessionOptions()
        if exec == "emu":
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        self.sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self.names = [o.name for o in self.sess.get_outputs()]

    def __call__(self, x: np.ndarray):
        return self.sess.run(self.names, {"images": x})


class OvRunner:
    """OpenVINO CPU runtime (second execution toolchain). Compiles the ONNX file directly; QDQ pairs become real INT8."""

    def __init__(self, path: Path):
        import openvino as ov

        self.model = ov.Core().compile_model(str(path), "CPU")
        self.outs = {o.get_any_name(): o for o in self.model.outputs}
        from src.heads import OUTPUT_NAMES

        self.order = [self.outs[n] for n in OUTPUT_NAMES]

    def __call__(self, x: np.ndarray):
        r = self.model({"images": x})
        return [r[o] for o in self.order]


class TorchFP16Runner:
    """PyTorch .half() on CUDA (decision §9.1). Outputs are cast back to float32 for identical post-processing."""

    def __init__(self, weights: Path):
        import torch

        from src.rawhead import load_rawheads

        self.torch = torch
        self.model = load_rawheads(str(weights)).half().cuda().eval()

    def __call__(self, x: np.ndarray):
        with self.torch.no_grad():
            out = self.model(self.torch.from_numpy(x).half().cuda())
        return [t.float().cpu().numpy() for t in out]


def load_candidate_anchors(dump_dir: Path) -> dict:
    """{head: {image_id: sorted anchor indices}} from a previous dump (used as the reference)."""
    ref = {h: {} for h in HEADS}
    for f in sorted(dump_dir.glob("shard_*.npz")):
        with np.load(f) as zf:
            z = {k: zf[k] for k in zf.files}  # NpzFile re-reads from disk on every access; read once
        for h in HEADS:
            off = z[f"{h}_cand_offsets"]
            for i, iid in enumerate(z["image_id"]):
                ref[h][int(iid)] = z[f"{h}_cand_anchor"][off[i]:off[i + 1]]
    return ref


def _flush(path: Path, buf: dict) -> None:
    out = {"image_id": np.array(buf["image_id"], np.int64),
           "ratio": np.array(buf["ratio"]), "pad": np.array(buf["pad"]), "hw": np.array(buf["hw"])}
    for h in HEADS:
        for kind in ("cand", "dets"):
            parts = buf[h][kind]
            lens = [len(p["anchor"]) for p in parts]
            out[f"{h}_{kind}_offsets"] = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
            for k in parts[0]:
                out[f"{h}_{kind}_{k}"] = np.concatenate([p[k] for p in parts])
    np.savez(path, **out)


def _new_buf() -> dict:
    return {"image_id": [], "ratio": [], "pad": [], "hw": [], **{h: {"cand": [], "dets": []} for h in HEADS}}


def dump(runner, image_ids: list[int], out_dir: Path, ref: dict | None = None, k: int = 300) -> dict:
    """Run `runner` on every image, write shards to out_dir, return AP per head + timing."""
    out_dir.mkdir(parents=True, exist_ok=False)  # never overwrite (§6)
    coco = {h: [] for h in HEADS}
    buf, shard, t0 = _new_buf(), 0, time.time()
    n_empty = {h: 0 for h in HEADS}
    for n, iid in enumerate(image_ids, 1):
        x, r, pad, hw = load_image(VAL_IMAGES / f"{iid:012d}.jpg")
        heads = raw_to_heads(runner(x))
        dets = detections({h: (b, sigmoid(l)) for h, (b, l) in heads.items()}, r, pad, hw)
        buf["image_id"].append(iid)
        buf["ratio"].append(r)
        buf["pad"].append(pad)
        buf["hw"].append(hw)
        for h in HEADS:
            boxes, logits = heads[h]
            idx = np.argsort(-logits.max(1), kind="stable")[:k]
            if ref is not None:
                idx = np.union1d(idx, ref[h][iid])
            idx = np.sort(idx)
            buf[h]["cand"].append({"anchor": idx.astype(np.int32), "logits": logits[idx].astype(np.float32),
                                   "box": boxes[idx].astype(np.float32)})
            d = dets[h]
            buf[h]["dets"].append({"anchor": d["anchor"].astype(np.int32), "box": d["boxes"].astype(np.float32),
                                   "score": d["scores"].astype(np.float32), "cls": d["cls"].astype(np.int16)})
            coco[h].append(to_coco_array(iid, d["boxes"], d["scores"], d["cls"]))  # compact rows, not dicts
            n_empty[h] += int(len(d["scores"]) == 0)
        if n % SHARD == 0 or n == len(image_ids):
            _flush(out_dir / f"shard_{shard:03d}.npz", buf)
            buf, shard = _new_buf(), shard + 1
    res = {h: coco_ap(np.concatenate(coco[h]) if coco[h] else np.zeros((0, 7)), image_ids) for h in HEADS}
    res["images_with_no_dets"] = n_empty
    res["seconds"] = round(time.time() - t0, 1)
    return res
