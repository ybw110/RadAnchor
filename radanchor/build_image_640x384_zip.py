"""Fast Multiprocessing Builder for Aspect-Preserved `image_640x384.zip` (16:9).

Streams 1920x1080 JPEGs directly from `image.zip`, resizes to 640x384 (exact 16:9 ratio),
and writes a ZIP_STORED archive (~2.1 GB for all 54,120 frames) for ultra-fast GPU training.
"""

from __future__ import annotations

import argparse
import io
import os
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

_WORKER_ZF: zipfile.ZipFile | None = None
_WORKER_ZIP_PATH: str | None = None


def _init_worker(src_zip: str) -> None:
    global _WORKER_ZF, _WORKER_ZIP_PATH
    _WORKER_ZIP_PATH = src_zip
    _WORKER_ZF = zipfile.ZipFile(src_zip, "r")


def _resize_one(args: tuple[str, int, int, int]) -> tuple[str, bytes]:
    member, w, h, quality = args
    assert _WORKER_ZF is not None
    raw = _WORKER_ZF.read(member)
    im = Image.open(io.BytesIO(raw)).convert("RGB")
    if im.size != (w, h):
        im = im.resize((w, h), resample=Image.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality, optimize=False)
    return os.path.basename(member), buf.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build compact image_640x384.zip from image.zip")
    parser.add_argument("--src_zip", type=str, required=True)
    parser.add_argument("--dst_zip", type=str, required=True)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--quality", type=int, default=85)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    t0 = time.time()
    src = Path(args.src_zip)
    dst = Path(args.dst_zip)
    tmp_dst = dst.with_suffix(".zip.tmp")

    with zipfile.ZipFile(src, "r") as zf:
        members = [m for m in zf.namelist() if m.lower().endswith(".jpg")]
    print(f"[INFO] Found {len(members)} images in {src}. Resizing to {args.width}x{args.height} (q={args.quality})...", flush=True)

    tasks = [(m, args.width, args.height, args.quality) for m in members]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(str(src),)) as ex:
        with zipfile.ZipFile(tmp_dst, "w", compression=zipfile.ZIP_STORED) as zout:
            for idx, (fname, data) in enumerate(ex.map(_resize_one, tasks, chunksize=64), 1):
                zout.writestr(fname, data)
                if idx % 5000 == 0 or idx == len(members):
                    elapsed = time.time() - t0
                    sz_gb = tmp_dst.stat().st_size / (1024 ** 3)
                    print(f"  [{idx:5d}/{len(members)}] {elapsed:6.1f}s | {sz_gb:.2f} GB", flush=True)

    tmp_dst.replace(dst)
    print(f"[DONE] Saved {dst} ({dst.stat().st_size / (1024**3):.2f} GB) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
