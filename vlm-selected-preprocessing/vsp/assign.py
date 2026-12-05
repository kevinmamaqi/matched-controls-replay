"""Build the four condition assignments and materialise processed images.

Conditions:
    raw       every image -> R0
    fixed     every image -> R1 (RETA-style CLAHE)
    vlm       image -> the recipe the VLM chose for that image
    shuffled  the VLM recipe multiset, permuted across images with a fixed seed, with the fewest
              possible images keeping their own recipe, so the two arms differ as much as the
              recipe distribution allows.

Processed images are cached once per (image, recipe) pair; conditions only reference the cache.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from .config import CONDITIONS, FIXED_RECIPE, Config
from .data import Sample, read_binary, read_rgb, sha256_file, write_rgb_png
from .recipes import RECIPE_VERSION, apply_recipe


def shuffled_assignment(vlm: dict[str, str], seed: int) -> tuple[dict[str, str], dict]:
    """Permute the VLM recipe multiset across images with the minimum possible number of images
    that keep their own recipe (max(0, 2*m - n), m = size of the largest recipe group).

    Construction: group images by recipe, shuffle within groups and the group order with ``seed``,
    then rotate the recipe list by n // 2 along that order. This is deterministic and reaches the
    theoretical minimum, unlike a random search.
    """
    ids = sorted(vlm)
    rng = np.random.RandomState(seed)
    groups: dict[str, list[str]] = {}
    for i in ids:
        groups.setdefault(vlm[i], []).append(i)
    recipe_order = sorted(groups)
    rng.shuffle(recipe_order)
    ordered: list[str] = []
    for r in recipe_order:
        g = list(groups[r])
        rng.shuffle(g)
        ordered.extend(g)
    n = len(ordered)
    shift = n // 2
    recipes = [vlm[i] for i in ordered]
    assignment = {ordered[k]: recipes[(k + shift) % n] for k in range(n)}
    fixed = int(sum(assignment[i] == vlm[i] for i in ids))
    min_possible = max(0, 2 * max(len(g) for g in groups.values()) - n)
    assert Counter(assignment.values()) == Counter(recipes)
    assert fixed == min_possible, (fixed, min_possible)
    return assignment, {"seed": seed, "method": "grouped-rotation", "shift": shift,
                        "fixed_points": fixed, "min_possible_fixed_points": min_possible, "n": n}


def build_assignments(image_ids: list[str], vlm_decisions: dict[str, dict] | None, cfg: Config,
                      extra_controllers: dict[str, dict[str, dict]] | None = None) -> dict:
    """extra_controllers: {tag: decisions} adds conditions ``vlm_<tag>`` and ``shuffled_<tag>``
    (same seed, same construction as the registered pair). The registered ``vlm``/``shuffled``
    entries are unaffected."""
    ids = sorted(image_ids)
    out = {
        "raw": {i: "R0" for i in ids},
        "fixed": {i: FIXED_RECIPE for i in ids},
    }
    meta = {"recipe_version": RECIPE_VERSION, "fixed_recipe": FIXED_RECIPE}

    def _pair(decisions: dict[str, dict], vlm_key: str, shuf_key: str, meta_key: str):
        missing = [i for i in ids if i not in decisions]
        if missing:
            raise RuntimeError(f"{vlm_key}: decisions missing for {len(missing)} images: {missing[:5]}...")
        vlm = {i: decisions[i]["parsed"]["recipe_id"] for i in ids}
        shuffled, smeta = shuffled_assignment(vlm, cfg.shuffle_seed)
        out[vlm_key] = vlm
        out[shuf_key] = shuffled
        meta[meta_key] = {"model": next(iter(decisions.values())).get("model_served"), "shuffle": smeta,
                          "recipe_counts": dict(sorted(Counter(vlm.values()).items()))}

    if vlm_decisions:
        _pair(vlm_decisions, "vlm", "shuffled", "controller")
        meta["shuffle"] = meta["controller"]["shuffle"]
        meta["vlm_recipe_counts"] = meta["controller"]["recipe_counts"]
    for tag, decisions in (extra_controllers or {}).items():
        _pair(decisions, f"vlm_{tag}", f"shuffled_{tag}", f"controller_{tag}")
    return {"meta": meta, "conditions": out}


def save_assignments(path: Path, assignments: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(assignments, indent=2, sort_keys=True) + "\n")


def load_assignments(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def cache_path(work: Path, image_id: str, recipe_id: str) -> Path:
    return work / "recipe_cache" / recipe_id / f"{image_id}.png"


def materialise(samples: list[Sample], assignments: dict, work: Path, conditions=None) -> dict:
    """Apply every (image, recipe) pair needed by the requested conditions; return a manifest."""
    conditions = conditions or list(assignments["conditions"])
    by_id = {s.image_id: s for s in samples}
    needed = set()
    for c in conditions:
        for image_id, recipe_id in assignments["conditions"][c].items():
            needed.add((image_id, recipe_id))
    manifest = {}
    for image_id, recipe_id in sorted(needed):
        p = cache_path(work, image_id, recipe_id)
        if not p.exists():
            s = by_id[image_id]
            rgb = read_rgb(s.img_path)
            fov = read_binary(s.fov_path)
            out = apply_recipe(recipe_id, rgb, fov)
            write_rgb_png(p, out)
        manifest[f"{image_id}:{recipe_id}"] = {"path": str(p), "sha256": sha256_file(p),
                                               "recipe_version": RECIPE_VERSION}
    (work / "recipe_cache" / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest
