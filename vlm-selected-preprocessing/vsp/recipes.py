"""The fixed preprocessing menu (recipe version v1).

Every recipe maps an RGB uint8 image plus its FOV mask to an RGB uint8 image of identical shape.
Nothing here crops, resizes, warps, inpaints, or synthesises structure. Pixels outside the FOV are
copied through unchanged so the black border never contaminates the retina through blur halos.

Parameters are frozen. The VLM chooses a recipe ID only; it never chooses parameters.

Calibration note (2026-09-08, before any VLM or segmentation result existed): the denoising strength
of R4 was set by measuring, on IDRiD_01, how much of the green-channel contrast between vessel pixels
and a 7x7 ring around them survives the denoiser alone. NL-means h=3 kept 82 %, h=2 89 %, h=1 97 %,
Gaussian sigma 0.7 96 %. h=3 visibly erased thin vessels, so R4 uses h=1: an edge-preserving denoiser
that is genuinely mild.
"""

from __future__ import annotations

import numpy as np
import cv2

RECIPE_VERSION = "v1"
RECIPE_IDS = ("R0", "R1", "R2", "R3", "R4", "R5")

RECIPE_DESCRIPTIONS = {
    "R0": "identity",
    "R1": "CLAHE on the L channel of CIELAB",
    "R2": "local contrast enhancement (large-radius unsharp mask on L)",
    "R3": "mild illumination flattening + median-targeted gamma on L",
    "R4": "mild non-local-means denoising, then CLAHE",
    "R5": "mild small-radius sharpening, then CLAHE",
}

PARAMS = {
    "clahe": {"clip_limit": 2.0, "tile_grid": 8},
    "lce": {"sigma": 20.0, "amount": 1.5},
    "illum": {"sigma": 60.0, "target_median": 0.45, "gamma_min": 0.7, "gamma_max": 1.4},
    "denoise": {"h": 1, "h_color": 1, "template_window": 7, "search_window": 21},
    "sharpen": {"sigma": 1.0, "amount": 0.7},
}


def _check(rgb: np.ndarray, fov: np.ndarray) -> None:
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"expected uint8 HxWx3 RGB, got {rgb.dtype} {rgb.shape}")
    if fov.shape != rgb.shape[:2]:
        raise ValueError(f"FOV shape {fov.shape} does not match image {rgb.shape[:2]}")


def _restore_outside_fov(out: np.ndarray, rgb: np.ndarray, fov: np.ndarray) -> np.ndarray:
    out = out.copy()
    outside = fov == 0
    out[outside] = rgb[outside]
    return out


def _masked_blur(x: np.ndarray, fov: np.ndarray, sigma: float) -> np.ndarray:
    """Normalised convolution: Gaussian blur that ignores pixels outside the FOV."""
    f = fov.astype(np.float32)
    num = cv2.GaussianBlur(x * f, (0, 0), sigma)
    den = cv2.GaussianBlur(f, (0, 0), sigma)
    return num / np.maximum(den, 1e-6)


def _split_lab(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)


def _merge_lab(lab: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def clahe_l(rgb: np.ndarray) -> np.ndarray:
    p = PARAMS["clahe"]
    lab = _split_lab(rgb)
    op = cv2.createCLAHE(clipLimit=p["clip_limit"], tileGridSize=(p["tile_grid"], p["tile_grid"]))
    lab[..., 0] = op.apply(lab[..., 0])
    return _merge_lab(lab)


def r0_identity(rgb: np.ndarray, fov: np.ndarray) -> np.ndarray:
    return rgb.copy()


def r1_clahe(rgb: np.ndarray, fov: np.ndarray) -> np.ndarray:
    return _restore_outside_fov(clahe_l(rgb), rgb, fov)


def r2_local_contrast(rgb: np.ndarray, fov: np.ndarray) -> np.ndarray:
    p = PARAMS["lce"]
    lab = _split_lab(rgb).astype(np.float32)
    L = lab[..., 0]
    base = _masked_blur(L, fov, p["sigma"])
    lab[..., 0] = np.clip(L + p["amount"] * (L - base), 0, 255)
    out = _merge_lab(np.round(lab).astype(np.uint8))
    return _restore_outside_fov(out, rgb, fov)


def r3_illumination(rgb: np.ndarray, fov: np.ndarray) -> np.ndarray:
    p = PARAMS["illum"]
    lab = _split_lab(rgb).astype(np.float32)
    L01 = lab[..., 0] / 255.0
    inside = fov > 0
    bg = _masked_blur(L01, fov, p["sigma"])
    mean_bg = float(bg[inside].mean()) if inside.any() else 1.0
    flat = np.clip(L01 * (mean_bg / np.maximum(bg, 1e-3)), 0.0, 1.0)
    med = float(np.median(flat[inside])) if inside.any() else 0.5
    med = min(max(med, 1e-3), 1 - 1e-3)
    gamma = float(np.log(p["target_median"]) / np.log(med))
    gamma = min(max(gamma, p["gamma_min"]), p["gamma_max"])
    lab[..., 0] = np.clip(np.power(flat, gamma) * 255.0, 0, 255)
    out = _merge_lab(np.round(lab).astype(np.uint8))
    return _restore_outside_fov(out, rgb, fov)


def r4_denoise_clahe(rgb: np.ndarray, fov: np.ndarray) -> np.ndarray:
    p = PARAMS["denoise"]
    den = cv2.fastNlMeansDenoisingColored(
        rgb, None, p["h"], p["h_color"], p["template_window"], p["search_window"]
    )
    return _restore_outside_fov(clahe_l(den), rgb, fov)


def r5_sharpen_clahe(rgb: np.ndarray, fov: np.ndarray) -> np.ndarray:
    p = PARAMS["sharpen"]
    x = rgb.astype(np.float32)
    blur = cv2.GaussianBlur(x, (0, 0), p["sigma"])
    sharp = np.clip(x + p["amount"] * (x - blur), 0, 255).astype(np.uint8)
    return _restore_outside_fov(clahe_l(sharp), rgb, fov)


RECIPES = {
    "R0": r0_identity,
    "R1": r1_clahe,
    "R2": r2_local_contrast,
    "R3": r3_illumination,
    "R4": r4_denoise_clahe,
    "R5": r5_sharpen_clahe,
}


def apply_recipe(recipe_id: str, rgb: np.ndarray, fov: np.ndarray) -> np.ndarray:
    if recipe_id not in RECIPES:
        raise KeyError(f"unknown recipe {recipe_id!r}; allowed: {RECIPE_IDS}")
    _check(rgb, fov)
    out = RECIPES[recipe_id](rgb, fov)
    if out.shape != rgb.shape or out.dtype != np.uint8:
        raise RuntimeError(f"recipe {recipe_id} changed shape/dtype: {out.shape} {out.dtype}")
    return out
