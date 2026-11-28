"""Paths, the fixed evaluation subset, image preprocessing and run-directory bookkeeping."""
from __future__ import annotations

import json
import random
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COCO = ROOT / "data" / "coco"
VAL_IMAGES = COCO / "val2017"
VAL_ANN_FULL = COCO / "annotations" / "instances_val2017.json"
# Box-only copy of the val annotations (segmentation polygons removed: 20 MB -> 6.4 MB). bbox AP uses only
# bbox/area/iscrowd/category, so results are identical (all 12 COCO stats verified equal, NOTES 2026-11-29).
# Built once by ensure_val_ann(). (An earlier comment blamed a '450 MB' file for overnight memory kills: wrong, that is
# the train annotation size; the real culprit was the GT cache bug in phase3_stream.)
VAL_ANN = COCO / "annotations" / "instances_val2017_bbox.json"
CALIB_IMAGES = COCO / "train2017_calib"
WEIGHTS = ROOT / "weights"
RUNS = ROOT / "runs"
IMGSZ = 640


def ensure_val_ann() -> Path:
    """Build the box-only annotation file without ever holding the full JSON object tree in memory."""
    if VAL_ANN.exists():
        return VAL_ANN
    dec = json.JSONDecoder()
    text = VAL_ANN_FULL.read_text()

    def value_after(key: str, start: int = 0):
        i = text.index(f'"{key}"', start)
        i = text.index(":", i) + 1
        while text[i].isspace():
            i += 1
        return i

    out = {}
    for key in ("info", "licenses", "images", "categories"):
        out[key], _ = dec.raw_decode(text, value_after(key))
    i = value_after("annotations")
    assert text[i] == "["
    i += 1
    anns = []
    while True:
        while text[i].isspace() or text[i] == ",":
            i += 1
        if text[i] == "]":
            break
        a, i = dec.raw_decode(text, i)
        a.pop("segmentation", None)
        anns.append(a)
    del text
    out["annotations"] = anns
    tmp = VAL_ANN.with_suffix(".part")
    tmp.write_text(json.dumps(out))
    tmp.rename(VAL_ANN)
    return VAL_ANN


def val_subset(n: int = 500, seed: int = 0) -> list[int]:
    """Fixed random subset of val2017 image ids. The list is committed under configs/
    so every phase evaluates the exact same images, even if this code changes."""
    f = ROOT / "configs" / f"val_subset_{n}_seed{seed}.txt"
    if f.exists():
        return [int(x) for x in f.read_text().split()]
    ids = sorted(int(p.stem) for p in VAL_IMAGES.glob("*.jpg"))
    sub = sorted(random.Random(seed).sample(ids, n))
    f.write_text("\n".join(map(str, sub)) + "\n")
    return sub


def all_val_ids() -> list[int]:
    return sorted(int(p.stem) for p in VAL_IMAGES.glob("*.jpg"))


def letterbox(img: np.ndarray, size: int = IMGSZ):
    """Square letterbox, same maths as Ultralytics LetterBox(auto=False, center=True).

    Why square, not Ultralytics' rectangular val batches: ONNX and INT8 calibration need one
    fixed input shape, and every precision must see identical pixels. This costs a little AP
    against published numbers (logged in NOTES), but it is the same for every model.
    Returns (padded BGR image, ratio, (pad_x, pad_y)).
    """
    import cv2

    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    dw, dh = (size - nw) / 2, (size - nh) / 2
    if (w, h) != (nw, nh):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return img, r, (left, top)


def load_image(path: Path):
    """-> (input tensor (1,3,640,640) float32 RGB in [0,1], ratio, pad, (h, w))."""
    import cv2

    im = cv2.imread(str(path))
    if im is None:
        raise FileNotFoundError(path)
    lb, r, pad = letterbox(im)
    x = lb[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    return np.ascontiguousarray(x), r, pad, im.shape[:2]


def git_state() -> dict:
    def run(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()

    return {"commit": run("rev-parse", "HEAD"), "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(run("status", "--porcelain"))}


def new_run_dir(tag: str) -> Path:
    """runs/<date>_<tag>_<time>/ : always new, never overwritten (§6)."""
    now = datetime.now()
    d = RUNS / f"{now:%Y-%m-%d}_{tag}_{now:%H%M%S}"
    d.mkdir(parents=True, exist_ok=False)
    return d


def write_env(run_dir: Path, config: dict) -> None:
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    (run_dir / "env.txt").write_text(f"python {sys.version}\n\n{freeze}")
    (run_dir / "config.json").write_text(json.dumps({**config, "git": git_state()}, indent=2))
