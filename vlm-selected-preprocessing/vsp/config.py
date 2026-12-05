"""Frozen experiment configuration.

Every number here is part of the pre-registered design. Change it only by opening a new
configuration file with a new name; never edit a config after a run has used it.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

CONDITIONS = ("raw", "fixed", "shuffled", "vlm")
FIXED_RECIPE = "R1"  # RETA-style CLAHE is the conventional fixed-preprocessing control.


@dataclass(frozen=True)
class Config:
    data_root: str = "data"
    work_root: str = "work"
    # Cross-validation on the 54 public labelled RETA training images.
    n_folds: int = 5
    fold_seed: int = 20260908
    # Shuffled-control permutation seed.
    shuffle_seed: int = 20260908
    # Segmentation training (identical for every condition).
    seeds: tuple[int, ...] = (17,)
    crop: int = 512
    batch_size: int = 4
    max_steps: int = 3000
    lr: float = 1e-3
    weight_decay: float = 1e-4
    base_channels: int = 16
    eval_every: int = 1000
    threshold: float = 0.5  # fixed; never tuned on the held-out fold
    device: str = "auto"
    vlm_model: str = "openai/gpt-5.6-luna"
    vlm_effort: str = "high"
    prompt_version: str = "v1"
    recipe_version: str = "v1"
    # Statistics.
    bootstrap_resamples: int = 10000
    bootstrap_seed: int = 20260908

    @classmethod
    def load(cls, path: str | Path | None) -> "Config":
        if path is None:
            return cls()
        raw = json.loads(Path(path).read_text())
        known = {f.name for f in fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        if "seeds" in raw:
            raw["seeds"] = tuple(int(s) for s in raw["seeds"])
        return cls(**raw)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["seeds"] = list(self.seeds)
        return d

    def dump(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n")

    @property
    def work(self) -> Path:
        return Path(self.work_root)

    @property
    def data(self) -> Path:
        return Path(self.data_root)
