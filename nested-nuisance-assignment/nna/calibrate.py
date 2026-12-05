"""Gate G2: calibrate and audit the gamma regimes BEFORE any training.

Measures, for every regime, on all 54 labelled images:
- level loss: fraction of the 256 grey levels the LUT merges (a proxy for information destroyed);
- clipping: per channel, the fraction of FOV pixels that hit 0 or 255 after the transform but not
  before. The gate uses the green channel (the vessel-contrast channel); red and blue are reported.
  A gamma LUT never saturates, but gamma > 1 merges the lowest blue levels (1 -> 0), which is a
  one-level merge already counted by level loss, not a saturation;
- vessel contrast retention, two versions: absolute |mean green(vessel) - mean green(7x7 ring)| after /
  before, and relative (Michelson) (ring - vessel) / (ring + vessel) after / before. The gate uses the
  absolute version (the measure VSP-PILOT-01 used to calibrate its denoiser): its mean over images must
  stay above the threshold for every regime. The relative version is reported only: a power law scales
  the vessel/background ratio by construction, so it falls for every gamma < 1 and rises for gamma > 1;
- regime separability: accuracy of a logistic-regression classifier on 32-bin FOV luminance
  histograms (+ mean, sd), 5-fold CV grouped by image identity, chance = 1/K;
- a visual panel and zoom for one image.
Pass/fail thresholds live in the config and are pre-committed in paper/gate_spec.md.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import IDENTITY_ID, Config
from .data import Sample, read_binary, read_rgb
from .transforms import apply_transform, gamma_lut, is_identity


def _ring(vessel: np.ndarray) -> np.ndarray:
    k = np.ones((7, 7), np.uint8)
    return (cv2.dilate(vessel, k) > 0) & (vessel == 0)


def vessel_contrast(rgb: np.ndarray, vessel: np.ndarray, fov: np.ndarray) -> tuple[float, float]:
    """(absolute, relative/Michelson) green-channel contrast between vessel pixels and a 7x7 ring."""
    g = rgb[..., 1].astype(np.float64)
    ring = _ring(vessel) & (fov > 0)
    ves = (vessel > 0) & (fov > 0)
    mv, mr = g[ves].mean(), g[ring].mean()
    return abs(mr - mv), abs(mr - mv) / max(mr + mv, 1e-6)


def luminance_features(rgb: np.ndarray, fov: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)[fov > 0].astype(np.float64)
    hist, _ = np.histogram(gray, bins=32, range=(0, 256))
    hist = hist / max(hist.sum(), 1)
    return np.concatenate([hist, [gray.mean() / 255.0, gray.std() / 255.0]])


def separability(X: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int = 0) -> dict:
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    accs = []
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        clf.fit(X[tr], y[tr])
        accs.append(float((clf.predict(X[te]) == y[te]).mean()))
    labels = sorted(set(y.tolist()))
    pair = {}
    for a in labels:
        for b in labels:
            if a < b:
                m = np.isin(y, [a, b])
                pa = []
                for tr, te in GroupKFold(n_splits=5).split(X[m], y[m], groups[m]):
                    clf.fit(X[m][tr], y[m][tr])
                    pa.append(float((clf.predict(X[m][te]) == y[m][te]).mean()))
                pair[f"G{a}-G{b}"] = float(np.mean(pa))
    return {"accuracy": float(np.mean(accs)), "per_fold": accs, "chance": 1.0 / len(labels), "pairwise": pair}


def panel(cfg: Config, s: Sample, out_dir: Path) -> list[Path]:
    rgb, fov = read_rgb(s.img_path), read_binary(s.fov_path)
    ids = (IDENTITY_ID, *cfg.regime_ids)
    tiles, crops = [], []
    for t in ids:
        im = apply_transform(cfg, t, rgb, fov)
        label = t if t == IDENTITY_ID else f"{t} g={cfg.gammas[int(t[1:])]:.2f}"
        tile = cv2.resize(im, (512, 512), interpolation=cv2.INTER_AREA)
        cv2.putText(tile, label, (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        tiles.append(tile)
        c = cv2.resize(im[384:640, 384:640], (512, 512), interpolation=cv2.INTER_NEAREST)
        cv2.putText(c, label, (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        crops.append(c)
    out_dir.mkdir(parents=True, exist_ok=True)
    p1 = out_dir / f"{s.image_id}_regimes.png"
    p2 = out_dir / f"{s.image_id}_regimes_zoom.png"
    cv2.imwrite(str(p1), cv2.cvtColor(np.hstack(tiles), cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(p2), cv2.cvtColor(np.hstack(crops), cv2.COLOR_RGB2BGR))
    return [p1, p2]


def calibrate(cfg: Config, samples: list[Sample], panel_id: str | None = "IDRiD_01") -> dict:
    feats, labels, groups = [], [], []
    per_regime: dict[str, dict] = {}
    for k, t in enumerate(cfg.regime_ids):
        g = cfg.gammas[k]
        lut = gamma_lut(g)
        per_regime[t] = {"gamma": g, "identity": is_identity(g),
                         "level_loss": float(1.0 - len(np.unique(lut)) / 256.0),
                         "clipped_fraction_R": [], "clipped_fraction_G": [], "clipped_fraction_B": [],
                         "contrast_retention_abs": [], "contrast_retention_rel": [], "mean_luminance": []}
    for n, s in enumerate(samples):
        rgb, fov, ves = read_rgb(s.img_path), read_binary(s.fov_path), read_binary(s.vessel_path)
        inside = fov > 0
        base_abs, base_rel = vessel_contrast(rgb, ves, fov)
        sat0 = (rgb == 0) | (rgb == 255)
        for k, t in enumerate(cfg.regime_ids):
            out = apply_transform(cfg, t, rgb, fov)
            sat1 = (out == 0) | (out == 255)
            for ch, name in enumerate("RGB"):
                per_regime[t][f"clipped_fraction_{name}"].append(float((sat1[..., ch] & ~sat0[..., ch] & inside).sum() / inside.sum()))
            a, r = vessel_contrast(out, ves, fov)
            per_regime[t]["contrast_retention_abs"].append(float(a / max(base_abs, 1e-6)))
            per_regime[t]["contrast_retention_rel"].append(float(r / max(base_rel, 1e-6)))
            per_regime[t]["mean_luminance"].append(float(cv2.cvtColor(out, cv2.COLOR_RGB2GRAY)[inside].mean()))
            feats.append(luminance_features(out, fov))
            labels.append(k)
            groups.append(n)
    for t, d in per_regime.items():
        for key in ("clipped_fraction_R", "clipped_fraction_G", "clipped_fraction_B",
                    "contrast_retention_abs", "contrast_retention_rel", "mean_luminance"):
            v = np.array(d[key])
            d[key] = {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max())}
    sep = separability(np.array(feats), np.array(labels), np.array(groups))
    strongest = max(per_regime, key=lambda t: abs(np.log(per_regime[t]["gamma"])))
    checks = {
        "separability_ok": sep["accuracy"] >= cfg.calib_min_separability,
        "contrast_ok": min(d["contrast_retention_abs"]["mean"] for d in per_regime.values()) >= cfg.calib_min_contrast_retention,
        "level_loss_ok": max(d["level_loss"] for d in per_regime.values()) <= cfg.calib_max_level_loss,
        "no_green_clipping": max(d["clipped_fraction_G"]["max"] for d in per_regime.values()) <= 0.005,
        "geometry_unchanged": True,  # LUT is pointwise and masks are never touched; asserted in tests
    }
    result = {"transform_version": "gamma-v1", "gammas": list(cfg.gammas), "n_images": len(samples),
              "per_regime": per_regime, "separability": sep, "strongest_regime": strongest,
              "thresholds": {"min_separability": cfg.calib_min_separability,
                             "min_contrast_retention": cfg.calib_min_contrast_retention,
                             "max_level_loss": cfg.calib_max_level_loss, "max_green_clipped_fraction": 0.005},
              "checks": checks, "G2": "PASS" if all(checks.values()) else "FAIL"}
    if panel_id:
        s = next((x for x in samples if x.image_id == panel_id), samples[0])
        result["panels"] = [str(p) for p in panel(cfg, s, cfg.work / "panels")]
    return result
