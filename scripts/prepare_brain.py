"""Download the Figshare brain tumour MRI set (Cheng et al.) and build the arrays used here.

    python scripts/prepare_brain.py fetch     download and unpack (about 900 MB)
    python scripts/prepare_brain.py build     native array + every shortcut variant at 224

Nothing downloaded is committed. Slices that are not 512x512 are dropped and counted, because
upsampling them would leave its own resampling trace, which is one of the things measured.
"""

from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "figshare_brain"
OUT = ROOT / "data" / "processed" / "brain"
ARTICLE = "https://api.figshare.com/v2/articles/1512427"
SIZE = 224
JPEG_Q = [50, 72, 95]
KERNELS = [Image.NEAREST, Image.BILINEAR, Image.BICUBIC]


def fetch() -> None:
    import requests
    RAW.mkdir(parents=True, exist_ok=True)
    files = requests.get(ARTICLE, timeout=60).json()["files"]
    for f in files:
        dest = RAW / f["name"]
        if dest.exists() and dest.stat().st_size == f["size"]:
            print("have", f["name"])
            continue
        print("get ", f["name"], f["size"] // 2**20, "MB", flush=True)
        with requests.get(f["download_url"], stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(dest, "wb") as fh:
                for chunk in r.iter_content(1 << 20):
                    fh.write(chunk)
        if dest.stat().st_size != f["size"]:
            raise RuntimeError(f"size mismatch for {f['name']}")
    mats = RAW / "mat"
    mats.mkdir(exist_ok=True)
    for z in sorted(RAW.glob("*.zip")):
        with zipfile.ZipFile(z) as zf:
            for name in zf.namelist():
                if name.endswith(".mat"):
                    target = mats / Path(name).name
                    if not target.exists():
                        target.write_bytes(zf.read(name))
    print("mat files:", len(list(mats.glob("*.mat"))))


def _to_uint8(img: np.ndarray) -> np.ndarray:
    img = img.astype(np.float64)
    lo, hi = img.min(), img.max()
    if hi <= lo:
        return np.zeros(img.shape, np.uint8)
    return np.round(255 * (img - lo) / (hi - lo)).astype(np.uint8)


def build() -> None:
    import h5py
    OUT.mkdir(parents=True, exist_ok=True)
    mats = sorted((RAW / "mat").glob("*.mat"), key=lambda p: int(p.stem))
    native, labels, pids, dropped = [], [], [], 0
    for p in mats:
        with h5py.File(p, "r") as f:
            cj = f["cjdata"]
            img = np.array(cj["image"]).T
            if img.shape != (512, 512):
                dropped += 1
                continue
            native.append(_to_uint8(img))
            labels.append(int(np.array(cj["label"]).squeeze()) - 1)
            pids.append("".join(chr(int(c)) for c in np.array(cj["PID"]).squeeze(axis=None).ravel()))
    native = np.stack(native)
    labels = np.array(labels, dtype=np.int64)
    uniq = {p: i for i, p in enumerate(sorted(set(pids)))}
    groups = np.array([uniq[p] for p in pids], dtype=np.int64)
    n = len(native)
    print(f"kept {n}, dropped {dropped} non-512 slices, {len(uniq)} patients,"
          f" class counts {np.bincount(labels).tolist()}", flush=True)

    def resize(a: np.ndarray, kernel=Image.BILINEAR) -> np.ndarray:
        return np.asarray(Image.fromarray(a).resize((SIZE, SIZE), kernel))

    base = np.stack([resize(a) for a in native])
    np.save(OUT / "base.npy", base)

    jpeg = np.empty((len(JPEG_Q), n, SIZE, SIZE), np.uint8)
    for s, q in enumerate(JPEG_Q):
        for i, a in enumerate(native):
            buf = io.BytesIO()
            Image.fromarray(a).save(buf, format="JPEG", quality=q)
            buf.seek(0)
            jpeg[s, i] = resize(np.asarray(Image.open(buf)))
        print("jpeg state", s, "q", q, flush=True)
    np.save(OUT / "jpeg.npy", jpeg)

    res = np.empty((len(KERNELS), n, SIZE, SIZE), np.uint8)
    for s, k in enumerate(KERNELS):
        for i, a in enumerate(native):
            res[s, i] = resize(a, k)
    np.save(OUT / "resample.npy", res)

    np.save(OUT / "labels.npy", labels)
    np.save(OUT / "groups.npy", groups)
    (OUT / "meta.json").write_text(json.dumps({
        "n": n, "dropped_non_512": dropped, "patients": len(uniq),
        "class_counts": np.bincount(labels).tolist(),
        "classes": ["meningioma", "glioma", "pituitary"],
        "size": SIZE, "jpeg_quality_per_state": JPEG_Q,
        "resample_kernel_per_state": ["nearest", "bilinear", "bicubic"],
        "pipeline": "native 512 -> [jpeg encode/decode at state quality] -> resize to 224",
    }, indent=2))
    print("done")


if __name__ == "__main__":
    {"fetch": fetch, "build": build}[sys.argv[1]]()
