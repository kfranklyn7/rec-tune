"""Download and prepare the YAMNet ONNX model with 1024-D embedding output."""

from __future__ import annotations

import os
from pathlib import Path
import requests
import numpy as np
import onnxruntime as ort

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "data" / "models"

YAMNET_ONNX_URL = "https://huggingface.co/jafet21/yamnetonnx/resolve/main/yamnet.onnx"
YAMNET_CLASS_MAP_URL = "https://huggingface.co/jafet21/yamnetonnx/resolve/main/yamnet_class_map.csv"


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1024:
        return
    print(f"Downloading {url} -> {dest} ...")
    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        with open(tmp, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)
        os.replace(tmp, dest)


def inspect_model(onnx_path: Path) -> None:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    print("Inputs:")
    for inp in sess.get_inputs():
        print(f"  name={inp.name!r}, shape={inp.shape}, type={inp.type}")
    print("Outputs:")
    for out in sess.get_outputs():
        print(f"  name={out.name!r}, shape={out.shape}, type={out.type}")


def ensure_yamnet_model() -> Path:
    onnx_path = MODELS_DIR / "yamnet.onnx"
    csv_path = MODELS_DIR / "yamnet_class_map.csv"
    download_file(YAMNET_ONNX_URL, onnx_path)
    download_file(YAMNET_CLASS_MAP_URL, csv_path)
    return onnx_path


if __name__ == "__main__":
    path = ensure_yamnet_model()
    inspect_model(path)
