from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def sanitize_id(value: str) -> str:
    value = str(value).replace("\\", "/").strip("/")
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value)
    value = re.sub(r"_+", "_", value).strip("_")
    return value or "sequence"


def read_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, sort_keys=True)
        f.write("\n")


def to_jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    return value


def list_image_files(path: str | Path) -> list[Path]:
    path = Path(path)
    return sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def list_sequence_dirs(root: str | Path) -> list[Path]:
    root = Path(root)
    if not root.exists():
        return []
    return sorted(p for p in root.iterdir() if p.is_dir())


def load_image(path: str | Path, grayscale: bool = False) -> np.ndarray:
    with Image.open(path) as img:
        if grayscale:
            img = img.convert("L")
        else:
            img = img.convert("RGB")
        return np.asarray(img)


def resize_image(arr: np.ndarray, size_hw: tuple[int, int] | None) -> np.ndarray:
    if size_hw is None:
        return arr
    h, w = size_hw
    if arr.shape[0] == h and arr.shape[1] == w:
        return arr
    img = Image.fromarray(normalize_uint8(arr))
    img = img.resize((w, h), Image.BILINEAR)
    return np.asarray(img)


def save_image(path: str | Path, arr: np.ndarray, size_hw: tuple[int, int] | None = None) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    arr = resize_image(arr, size_hw)
    Image.fromarray(normalize_uint8(arr)).save(path)


def normalize_uint8(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.dtype == np.uint8:
        return arr
    if np.issubdtype(arr.dtype, np.floating):
        finite = np.isfinite(arr)
        if not finite.any():
            return np.zeros(arr.shape, dtype=np.uint8)
        lo = float(np.nanmin(arr[finite]))
        hi = float(np.nanmax(arr[finite]))
        if hi <= lo:
            return np.zeros(arr.shape, dtype=np.uint8)
        arr = (arr - lo) / (hi - lo) * 255.0
        return np.clip(arr, 0, 255).astype(np.uint8)
    info = np.iinfo(arr.dtype) if np.issubdtype(arr.dtype, np.integer) else None
    if info is not None and info.max > 255:
        arr = arr.astype(np.float32) / float(info.max) * 255.0
    return np.clip(arr, 0, 255).astype(np.uint8)


def load_frame_stack(paths: Iterable[Path], grayscale: bool = True) -> np.ndarray:
    frames = [load_image(p, grayscale=grayscale) for p in paths]
    if not frames:
        raise ValueError("no image frames found")
    return np.stack(frames, axis=0)


def infer_timestamps(n: int, fps: float) -> np.ndarray:
    if fps <= 0:
        raise ValueError("fps must be positive")
    return np.arange(n, dtype=np.float64) / float(fps)


def align_length(*arrays: np.ndarray) -> tuple[np.ndarray, ...]:
    length = min(len(a) for a in arrays if a is not None)
    return tuple(a[:length] if a is not None else a for a in arrays)

