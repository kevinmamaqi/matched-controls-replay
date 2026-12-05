"""Frozen experiment configuration for NNA-GATE1-01.

Every number here is part of the pre-registered design. Change it only by opening a new
configuration file with a new name; never edit a config after a run has used it.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

IDENTITY_ID = "T0"  # untouched RGB


@dataclass(frozen=True)
class Config:
    data_root: str = "data"
    work_root: str = "work"
    # Cross-validation on the 54 public labelled RETA training images: 6 folds of 9 so that every
    # training set (45) and every fold (9) is exactly divisible by K = 3 (the pilot used 5 folds).
    n_folds: int = 6
    fold_seed: int = 20260908
    # Nuisance family: per-channel gamma tone curves. K = len(gammas). A gamma of exactly 1.0 is the
    # identity and shares the raw image cache. Values are frozen at sign-off, after calibration.
    gammas: tuple[float, ...] = (0.50, 1.00, 2.00)
    # Balanced identity -> regime assignments (one fixed/crossed pair per seed).
    assignment_seeds: tuple[int, ...] = (1, 2, 3)
    # Crossed arms rotate the regime every `rotate_every_epochs` epochs: a(i, e) = (a0(i) + e // r) mod K.
    rotate_every_epochs: int = 1
    # Segmentation training (identical for every condition). Budget is defined in presentations per
    # training identity; steps = n_train * presentations_per_identity / batch_size (must be an integer).
    seeds: tuple[int, ...] = (17,)
    presentations_per_identity: int = 276  # divisible by K=3; 45 x 276 / 4 = 3105 steps
    crop: int = 512
    batch_size: int = 4
    lr: float = 1e-3
    weight_decay: float = 1e-4
    base_channels: int = 16
    eval_every: int = 1000  # diagnostic only, never used for checkpoint selection
    threshold: float = 0.5  # fixed; never tuned on the held-out fold
    device: str = "auto"
    # Statistics.
    bootstrap_resamples: int = 10000
    bootstrap_seed: int = 20260908
    # Pre-committed practical-interest threshold for the primary contrast crossed - fixed (Dice).
    min_effect_dice: float = 0.002
    # Gate G2 (transform calibration) thresholds, pre-committed.
    calib_min_separability: float = 0.90       # regime-classifier accuracy (chance = 1/K), grouped CV
    calib_min_contrast_retention: float = 0.60  # mean absolute vessel-vs-ring green contrast kept, every regime
    calib_max_level_loss: float = 0.25         # fraction of the 256 grey levels merged by a gamma LUT

    def __post_init__(self):
        if len(self.gammas) < 2:
            raise ValueError("need at least two appearance regimes")
        if self.presentations_per_identity % self.K != 0:
            raise ValueError("presentations_per_identity must be divisible by K so every identity sees "
                             "every regime equally often under the crossed schedule")
        if self.presentations_per_identity % self.rotate_every_epochs != 0:
            raise ValueError("presentations_per_identity must be divisible by rotate_every_epochs")
        if (self.presentations_per_identity // self.rotate_every_epochs) % self.K != 0:
            raise ValueError("the number of rotation blocks must be divisible by K")

    @property
    def K(self) -> int:
        return len(self.gammas)

    @property
    def regime_ids(self) -> tuple[str, ...]:
        return tuple(f"G{k}" for k in range(self.K))

    @classmethod
    def load(cls, path: str | Path | None) -> "Config":
        if path is None:
            return cls()
        raw = json.loads(Path(path).read_text())
        known = {f.name for f in fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        for key in ("seeds", "assignment_seeds"):
            if key in raw:
                raw[key] = tuple(int(s) for s in raw[key])
        if "gammas" in raw:
            raw["gammas"] = tuple(float(g) for g in raw["gammas"])
        return cls(**raw)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["seeds"] = list(self.seeds)
        d["assignment_seeds"] = list(self.assignment_seeds)
        d["gammas"] = list(self.gammas)
        return d

    def dump(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n")

    @property
    def work(self) -> Path:
        return Path(self.work_root)

    @property
    def data(self) -> Path:
        return Path(self.data_root)


def condition_names(cfg: Config) -> list[str]:
    """Canonical arm order: raw, common regimes, fixed pairs, crossed pairs."""
    names = ["raw"] + [f"common_{r}" for r in cfg.regime_ids]
    for s in cfg.assignment_seeds:
        names.append(f"fixed_s{s}")
    for s in cfg.assignment_seeds:
        names.append(f"crossed_s{s}")
    return names
