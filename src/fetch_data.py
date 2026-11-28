"""Download COCO val2017 (eval) and a fixed pool of train2017 images (INT8 calibration).

Why a separate calibration pool from train2017: §3.5 of START_HERE — calibrating on the
images we evaluate on would leak. Why a *pool* of 1024 instead of the 18 GB train zip:
we only need up to 512 images per calibration seed (3 seeds, sizes 64/256/512), and the
2 GB download guardrail (§6). The pool is drawn with a fixed seed and its file list is
written to data/coco/calib_pool.txt, so every later run uses the exact same images.

Usage:  python src/fetch_data.py [--pool 1024] [--seed 0]
Stdlib only, so it can run before the venv exists. Safe to re-run: skips existing files.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "data" / "coco"
VAL_ZIP = "http://images.cocodataset.org/zips/val2017.zip"  # ~780 MB
ANN_ZIP = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"  # ~240 MB
TRAIN_IMG = "http://images.cocodataset.org/train2017/{name}"


def download(url: str, dst: Path) -> None:
    if dst.exists():
        print(f"skip (exists): {dst.name}")
        return
    tmp = dst.with_suffix(dst.suffix + ".part")
    print(f"downloading {url}")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total and done % (50 << 20) < (1 << 20):
                print(f"  {done / total:5.1%} of {total >> 20} MB", flush=True)
    tmp.rename(dst)  # rename only after a complete download, so a crash never leaves a "valid" partial file


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)

    # 1. Annotations. Keep only the files we need, extracting members by name.
    ann_zip = ROOT / "annotations_trainval2017.zip"
    download(ANN_ZIP, ann_zip)
    with zipfile.ZipFile(ann_zip) as z:
        for m in ("annotations/instances_val2017.json", "annotations/captions_train2017.json"):
            if not (ROOT / m).exists():
                z.extract(m, ROOT)

    # 2. val2017 images (5000).
    val_zip = ROOT / "val2017.zip"
    download(VAL_ZIP, val_zip)
    if not (ROOT / "val2017").exists() or len(list((ROOT / "val2017").glob("*.jpg"))) < 5000:
        with zipfile.ZipFile(val_zip) as z:
            z.extractall(ROOT)

    # 3. Calibration pool from train2017. captions_train2017.json is used only for its image
    #    list (it is much smaller to load than instances_train2017.json; labels are not needed
    #    for calibration).
    pool_file = ROOT / "calib_pool.txt"
    if pool_file.exists():
        names = pool_file.read_text().split()
    else:
        imgs = json.loads((ROOT / "annotations/captions_train2017.json").read_text())["images"]
        names = sorted(im["file_name"] for im in imgs)
        names = random.Random(a.seed).sample(names, a.pool)
        pool_file.write_text("\n".join(names) + "\n")
    out = ROOT / "train2017_calib"
    out.mkdir(exist_ok=True)
    todo = [n for n in names if not (out / n).exists()]
    print(f"calibration pool: {len(names)} images, {len(todo)} to fetch")

    def fetch(n: str) -> None:
        urllib.request.urlretrieve(TRAIN_IMG.format(name=n), out / n)

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(fetch, todo))
    missing = [n for n in names if not (out / n).exists()]
    if missing:
        sys.exit(f"{len(missing)} calibration images failed to download")
    print("done:", ROOT)


if __name__ == "__main__":
    main()
