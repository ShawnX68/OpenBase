#!/usr/bin/env python3
"""Download compact open-source ONNX models from OpenCV Zoo for OpenBase local AI."""

from __future__ import annotations

import argparse
import os
import sys
import urllib.request
from pathlib import Path

MODELS = {
    "object_detection_yolox_2022nov.onnx": [
        "https://github.com/opencv/opencv_zoo/raw/main/models/object_detection_yolox/object_detection_yolox_2022nov.onnx",
        "https://huggingface.co/opencv/object_detection_yolox/resolve/main/object_detection_yolox_2022nov.onnx",
    ],
    "face_detection_yunet_2023mar.onnx": [
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
    ],
    "face_recognition_sface_2021dec.onnx": [
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "https://huggingface.co/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec.onnx",
    ],
}


def download_file(urls: list[str], dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 10_000:
        print(f"[models] Already present: {dest.name} ({dest.stat().st_size // 1024} KB)")
        return True

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")

    for url in urls:
        try:
            print(f"[models] Downloading {dest.name} from {url} ...")
            req = urllib.request.Request(url, headers={"User-Agent": "OpenBase/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as out:
                while True:
                    chunk = resp.read(1024 * 128)
                    if not chunk:
                        break
                    out.write(chunk)
            if tmp.stat().st_size > 10_000:
                tmp.replace(dest)
                print(f"[models] Saved {dest.name} ({dest.stat().st_size // 1024} KB)")
                return True
        except Exception as exc:
            print(f"[models] Warning: failed from {url}: {exc}")
            tmp.unlink(missing_ok=True)
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Download OpenBase ONNX AI models")
    parser.add_argument(
        "--models-dir",
        default=os.environ.get("OPENBASE_MODELS_DIR", "/app/models"),
        help="Destination directory for ONNX models",
    )
    parser.add_argument(
        "--non-fatal",
        action="store_true",
        help="Exit 0 even if offline / download fails (allows server startup without internet)",
    )
    args = parser.parse_args()

    models_dir = Path(args.models_dir)
    all_ok = True
    for filename, urls in MODELS.items():
        if not download_file(urls, models_dir / filename):
            all_ok = False

    if not all_ok and not args.non_fatal:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
