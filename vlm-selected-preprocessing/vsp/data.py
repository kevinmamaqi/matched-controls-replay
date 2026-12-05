"""RETA discovery, image IO, hashing, and deterministic image-level folds.

Layout expected under ``data_root`` (the RETA release layout used elsewhere in the PhD archive):

    train/img/<id>.jpg   train/vessel/<id>_vessel.png   train/mask/<id>_mask.png
    test/img/<id>.jpg                                   test/mask/<id>_mask.png

``mask`` is the field-of-view (FOV) mask. ``vessel`` is the vessel annotation; it is public only
for the 54 training images. The 27 test images stay untouched until a final blind audit.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class Sample:
    image_id: str
    split: str
    img_path: Path
    fov_path: Path
    vessel_path: Path | None

    @property
    def labelled(self) -> bool:
        return self.vessel_path is not None


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_array(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def discover(data_root: str | Path, split: str = "train") -> list[Sample]:
    root = Path(data_root) / split
    img_dir = root / "img"
    if not img_dir.is_dir():
        raise FileNotFoundError(f"no image directory at {img_dir}")
    samples: list[Sample] = []
    for img_path in sorted(img_dir.glob("*.jpg")):
        stem = img_path.stem
        fov_path = root / "mask" / f"{stem}_mask.png"
        vessel_path = root / "vessel" / f"{stem}_vessel.png"
        if not fov_path.exists():
            raise FileNotFoundError(f"missing FOV mask for {stem}: {fov_path}")
        samples.append(
            Sample(
                image_id=stem,
                split=split,
                img_path=img_path,
                fov_path=fov_path,
                vessel_path=vessel_path if vessel_path.exists() else None,
            )
        )
    if not samples:
        raise FileNotFoundError(f"no .jpg images under {img_dir}")
    return samples


def read_rgb(path: str | Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def read_binary(path: str | Path) -> np.ndarray:
    """Read a mask image as uint8 {0,1}. Any channel > 127 counts as foreground."""
    arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise FileNotFoundError(path)
    if arr.ndim == 3:
        arr = arr.max(axis=2)
    return (arr > 127).astype(np.uint8)


def write_rgb_png(path: str | Path, rgb: np.ndarray) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise IOError(f"could not write {path}")


def make_folds(image_ids: list[str], n_folds: int, seed: int) -> dict[str, int]:
    """Deterministic image-level folds: sort ids, shuffle once with ``seed``, deal round-robin."""
    ids = sorted(image_ids)
    rng = np.random.RandomState(seed)
    order = rng.permutation(len(ids))
    return {ids[j]: int(i % n_folds) for i, j in enumerate(order)}


def save_folds(path: str | Path, folds: dict[str, int], meta: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps({"meta": meta, "folds": folds}, indent=2, sort_keys=True) + "\n")


def load_folds(path: str | Path) -> dict[str, int]:
    return json.loads(Path(path).read_text())["folds"]


def data_manifest(samples: list[Sample]) -> list[dict]:
    rows = []
    for s in samples:
        rows.append(
            {
                "image_id": s.image_id,
                "split": s.split,
                "img": str(s.img_path),
                "img_sha256": sha256_file(s.img_path),
                "fov_sha256": sha256_file(s.fov_path),
                "vessel_sha256": sha256_file(s.vessel_path) if s.vessel_path else None,
            }
        )
    return rows
