"""The nuisance family: per-channel gamma tone curves (transform version gamma-v1).

T_gamma(x) = 255 * (x / 255) ** gamma, applied through a 256-entry look-up table to every RGB channel.
Properties that matter for the design:
- monotone, so vessel geometry and every mask are untouched (a label-preserving nuisance);
- maps [0, 255] onto [0, 255] with 0 -> 0 and 255 -> 255, so nothing clips;
- gamma = 1.0 is the exact identity (LUT[v] = v), so the neutral regime *is* the raw image;
- pixels outside the FOV are copied through unchanged (0 stays 0 anyway).

The strength of the family is one scalar per regime, which keeps "appearance separability" a
one-dimensional, measurable quantity for the calibration gate.
"""

from __future__ import annotations

import numpy as np

from .config import IDENTITY_ID, Config

TRANSFORM_VERSION = "gamma-v1"


def gamma_lut(gamma: float) -> np.ndarray:
    v = np.arange(256, dtype=np.float64) / 255.0
    return np.round(255.0 * np.power(v, float(gamma))).astype(np.uint8)


def is_identity(gamma: float) -> bool:
    return bool(np.array_equal(gamma_lut(gamma), np.arange(256, dtype=np.uint8)))


def cache_id(cfg: Config, transform_id: str) -> str:
    """Regimes whose gamma is the exact identity share the raw image cache."""
    if transform_id == IDENTITY_ID:
        return IDENTITY_ID
    k = regime_index(transform_id)
    return IDENTITY_ID if is_identity(cfg.gammas[k]) else transform_id


def regime_index(transform_id: str) -> int:
    if not transform_id.startswith("G"):
        raise KeyError(f"not a regime id: {transform_id!r}")
    return int(transform_id[1:])


def _check(rgb: np.ndarray, fov: np.ndarray) -> None:
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"expected uint8 HxWx3 RGB, got {rgb.dtype} {rgb.shape}")
    if fov.shape != rgb.shape[:2]:
        raise ValueError(f"FOV shape {fov.shape} does not match image {rgb.shape[:2]}")


def apply_transform(cfg: Config, transform_id: str, rgb: np.ndarray, fov: np.ndarray) -> np.ndarray:
    _check(rgb, fov)
    if transform_id == IDENTITY_ID:
        return rgb.copy()
    gamma = cfg.gammas[regime_index(transform_id)]
    out = gamma_lut(gamma)[rgb]
    outside = fov == 0
    out[outside] = rgb[outside]
    if out.shape != rgb.shape or out.dtype != np.uint8:
        raise RuntimeError(f"transform {transform_id} changed shape/dtype: {out.shape} {out.dtype}")
    return out


def describe(cfg: Config) -> dict:
    return {
        "version": TRANSFORM_VERSION,
        "family": "per-channel gamma LUT, FOV-outside copied through",
        "regimes": {r: {"gamma": g, "identity": is_identity(g), "cache_id": cache_id(cfg, r),
                        "distinct_levels": int(len(np.unique(gamma_lut(g))))}
                    for r, g in zip(cfg.regime_ids, cfg.gammas)},
        IDENTITY_ID: {"gamma": 1.0, "identity": True, "cache_id": IDENTITY_ID, "distinct_levels": 256},
    }
