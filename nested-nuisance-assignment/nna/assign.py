"""Identity -> regime assignments, the per-epoch schedule for every condition, and the image cache.

Conditions (K regimes G0..G{K-1}, assignment seeds s):
    raw          every image untouched (T0) at train and test time
    common_Gk    every image -> Gk at train and test time
    fixed_s      image i -> G[a_s(i)] at every epoch and at test time (nuisance NESTED in identity)
    crossed_s    image i -> G[(a_s(i) + e // r) mod K] at epoch e; test time G[a_s(i)]
                 (nuisance CROSSED with identity; identical base assignment and test input as fixed_s)

Balanced assignment: within every fold the images are shuffled with the assignment seed and dealt
cyclically over a seeded permutation of the regimes, continuing the cycle across folds. With fold sizes
divisible by K (6 folds of 9 for RETA, K = 3) every fold, every training set (45 = 15 per regime) and
the whole set (54 = 18 per regime) are exactly balanced. `build_conditions` refuses any fold layout
whose training sets are not exactly balanced, because the design's central promise is that the regime
marginal is identical between fixed_s and crossed_s in every single epoch.

Marginal identity between fixed_s and crossed_s: in every epoch the crossed schedule is a cyclic
relabelling of the fixed one; with exact balance the per-epoch regime counts are identical, and over
any block of K rotation steps the two schedules present each regime the same number of times while
crossed_s shows every identity under every regime equally often. `verify_schedule` checks all of it.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from .config import IDENTITY_ID, Config, condition_names
from .data import Sample, read_binary, read_rgb, sha256_file, write_rgb_png
from .transforms import TRANSFORM_VERSION, apply_transform, cache_id


def balanced_assignment(image_ids: list[str], folds: dict[str, int], K: int, seed: int) -> dict[str, int]:
    rng = np.random.RandomState(seed)
    label_perm = [int(x) for x in rng.permutation(K)]
    order: list[str] = []
    for f in sorted(set(folds[i] for i in image_ids)):
        members = sorted(i for i in image_ids if folds[i] == f)
        rng.shuffle(members)
        order.extend(members)
    return {img: label_perm[k % K] for k, img in enumerate(order)}


def build_conditions(image_ids: list[str], folds: dict[str, int], cfg: Config) -> dict:
    ids = sorted(image_ids)
    conds: dict[str, dict] = {"raw": {"kind": "raw"}}
    for k, r in enumerate(cfg.regime_ids):
        conds[f"common_{r}"] = {"kind": "common", "regime": k}
    pairs = {}
    for s in cfg.assignment_seeds:
        base = balanced_assignment(ids, folds, cfg.K, s)
        global_counts = dict(sorted(Counter(base.values()).items()))
        fold_counts = {f: dict(sorted(Counter(base[i] for i in ids if folds[i] == f).items()))
                       for f in sorted(set(folds.values()))}
        meta = {"assignment_seed": s, "global_counts": {str(k): v for k, v in global_counts.items()},
                "fold_counts": {str(f): {str(k): v for k, v in c.items()} for f, c in fold_counts.items()}}
        for f in sorted(set(folds.values())):
            train_counts = Counter(base[i] for i in ids if folds[i] != f)
            if len(set(train_counts.values())) != 1:
                raise ValueError(f"assignment seed {s}, fold {f}: training-set regime counts {dict(train_counts)} are "
                                 f"not equal; the design needs n_train divisible by K (use n_folds so that every "
                                 f"training set has n_train % K == 0)")
        pairs[s] = (base, meta)
    for s, (base, meta) in pairs.items():
        conds[f"fixed_s{s}"] = {"kind": "fixed", "assignment_seed": s, "base": base, "meta": meta}
    for s, (base, meta) in pairs.items():
        conds[f"crossed_s{s}"] = {"kind": "crossed", "assignment_seed": s, "base": base, "meta": meta,
                                  "rotate_every_epochs": cfg.rotate_every_epochs}
    assert list(conds) == condition_names(cfg)
    return {"meta": {"transform_version": TRANSFORM_VERSION, "K": cfg.K, "gammas": list(cfg.gammas),
                     "regime_ids": list(cfg.regime_ids), "n_images": len(ids)},
            "conditions": conds}


def test_transform(cond: dict, image_id: str) -> str:
    kind = cond["kind"]
    if kind == "raw":
        return IDENTITY_ID
    if kind == "common":
        return f"G{cond['regime']}"
    return f"G{cond['base'][image_id]}"


def train_transform(cond: dict, image_id: str, epoch: int, K: int) -> str:
    kind = cond["kind"]
    if kind == "crossed":
        r = int(cond.get("rotate_every_epochs", 1))
        return f"G{(cond['base'][image_id] + epoch // r) % K}"
    return test_transform(cond, image_id)


def schedule_matrix(cond: dict, image_ids: list[str], n_epochs: int, K: int) -> np.ndarray:
    """A[i, e] = regime index used by identity i at epoch e (-1 = untouched)."""
    A = np.full((len(image_ids), n_epochs), -1, dtype=np.int16)
    for i, img in enumerate(image_ids):
        for e in range(n_epochs):
            t = train_transform(cond, img, e, K)
            A[i, e] = -1 if t == IDENTITY_ID else int(t[1:])
    return A


def verify_schedule(fixed: np.ndarray, crossed: np.ndarray, K: int, rotate_every: int) -> dict:
    """Per-epoch regime counts of the crossed schedule are a rotation of the fixed ones, and over every
    block of K rotation steps the two schedules have identical counts."""
    n_epochs = fixed.shape[1]
    block = K * rotate_every
    if n_epochs % block:
        return {"ok": False, "reason": f"{n_epochs} epochs not divisible by K*rotate_every={block}"}
    rotation_ok, block_ok, epoch_ok = True, True, True
    for e in range(n_epochs):
        cf = Counter(fixed[:, e].tolist())
        cc = Counter(crossed[:, e].tolist())
        shift = (e // rotate_every) % K
        if any(cc[(k + shift) % K] != cf[k] for k in range(K)):
            rotation_ok = False
        if cf != cc:
            epoch_ok = False
    for b in range(0, n_epochs, block):
        if Counter(fixed[:, b:b + block].ravel().tolist()) != Counter(crossed[:, b:b + block].ravel().tolist()):
            block_ok = False
    per_identity = all(Counter(crossed[i].tolist()) == {k: n_epochs // K for k in range(K)} for i in range(crossed.shape[0]))
    nested = all(len(set(fixed[i].tolist())) == 1 for i in range(fixed.shape[0]))
    total_ok = Counter(fixed.ravel().tolist()) == Counter(crossed.ravel().tolist())
    return {"ok": bool(rotation_ok and block_ok and epoch_ok and total_ok and per_identity and nested),
            "per_epoch_counts_are_rotations": rotation_ok, "per_epoch_counts_identical": epoch_ok,
            "per_block_counts_identical": block_ok, "total_counts_identical": total_ok,
            "every_identity_sees_every_regime_equally": per_identity, "fixed_is_nested": nested,
            "n_epochs": int(n_epochs), "block": int(block)}


def save_conditions(path: Path, conditions: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(conditions, indent=2, sort_keys=True) + "\n")


def load_conditions(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def cache_path(cfg: Config, image_id: str, transform_id: str) -> Path:
    return cfg.work / "transform_cache" / cache_id(cfg, transform_id) / f"{image_id}.png"


def materialise(samples: list[Sample], cfg: Config) -> dict:
    """Cache every (image, transform) pair once; identity regimes share the T0 cache."""
    needed = set()
    for s in samples:
        for t in (IDENTITY_ID, *cfg.regime_ids):
            needed.add((s.image_id, cache_id(cfg, t)))
    by_id = {s.image_id: s for s in samples}
    manifest = {}
    for image_id, cid in sorted(needed):
        p = cfg.work / "transform_cache" / cid / f"{image_id}.png"
        if not p.exists():
            s = by_id[image_id]
            out = apply_transform(cfg, cid, read_rgb(s.img_path), read_binary(s.fov_path))
            write_rgb_png(p, out)
        manifest[f"{image_id}:{cid}"] = {"path": str(p), "sha256": sha256_file(p), "transform_version": TRANSFORM_VERSION}
    (cfg.work / "transform_cache" / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest
