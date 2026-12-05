"""Aggregate per-image metrics across folds/seeds, compute paired contrasts, write the report.

Unit of inference is the image. For each condition, an image's score is the mean over seeds of its
out-of-fold score. Contrasts are paired per image; 95% CIs come from an image-level bootstrap with a
fixed seed; p-values come from an exact-style sign-flip permutation test on the paired deltas.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .config import CONDITIONS, Config

METRICS = ("dice", "aupr", "cldice", "sensitivity", "specificity")
CONTRASTS = (
    ("vlm", "shuffled"),   # primary: does image-to-recipe matching matter?
    ("vlm", "fixed"),      # is the VLM better than plain CLAHE?
    ("vlm", "raw"),        # does VLM preprocessing help at all?
    ("fixed", "raw"),      # does conventional preprocessing help at all?
    ("shuffled", "raw"),   # does recipe diversity help without matching?
    ("shuffled", "fixed"),
)


def collect(work: Path) -> list[dict]:
    rows = []
    for mpath in sorted((work / "runs").glob("*/fold*/seed*/metrics.json")):
        seed_dir = mpath.parent
        condition = seed_dir.parent.parent.name
        fold = int(seed_dir.parent.name.replace("fold", ""))
        seed = int(seed_dir.name.replace("seed", ""))
        per_image = json.loads(mpath.read_text())
        for image_id, m in per_image.items():
            rows.append({"condition": condition, "fold": fold, "seed": seed, "image_id": image_id,
                         **{k: m[k] for k in METRICS}})
    return rows


def per_image_table(rows: list[dict]) -> dict[str, dict[str, dict[str, float]]]:
    """condition -> image_id -> metric -> mean over seeds."""
    acc: dict[str, dict[str, dict[str, list[float]]]] = {}
    for r in rows:
        acc.setdefault(r["condition"], {}).setdefault(r["image_id"], {m: [] for m in METRICS})
        for m in METRICS:
            acc[r["condition"]][r["image_id"]][m].append(r[m])
    return {c: {i: {m: float(np.nanmean(v)) for m, v in mm.items()} for i, mm in imgs.items()}
            for c, imgs in acc.items()}


def paired_contrast(a: dict[str, dict], b: dict[str, dict], metric: str, n_boot: int, seed: int) -> dict:
    ids = sorted(set(a) & set(b))
    if not ids:
        return {"n": 0}
    d = np.array([a[i][metric] - b[i][metric] for i in ids], dtype=np.float64)
    d = d[~np.isnan(d)]
    n = len(d)
    rng = np.random.RandomState(seed)
    boots = np.array([d[rng.randint(0, n, n)].mean() for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    # Sign-flip permutation test (two-sided), Monte Carlo with the same resample count.
    obs = abs(d.mean())
    flips = rng.choice([-1.0, 1.0], size=(n_boot, n))
    perm = np.abs((flips * d).mean(axis=1))
    p = float((np.sum(perm >= obs) + 1) / (n_boot + 1))
    return {"n": n, "mean_delta": float(d.mean()), "ci95": [float(lo), float(hi)], "p_signflip": p,
            "wins": int((d > 0).sum()), "losses": int((d < 0).sum()), "ties": int((d == 0).sum()),
            "excludes_zero": bool(lo > 0 or hi < 0)}


def fmt(x: float, nd: int = 4) -> str:
    return "nan" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def build_report(cfg: Config, work: Path, out_dir: Path, vlm_decisions: dict[str, dict] | None,
                 assignments: dict | None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = collect(work)
    if not rows:
        raise RuntimeError(f"no metrics found under {work / 'runs'}")
    table = per_image_table(rows)
    # Conditions whose CV is not finished are reported as incomplete and excluded from all contrasts,
    # so a partial arm can never be compared on a subset of images.
    full_n = max(len(v) for v in table.values())
    incomplete = {c: len(v) for c, v in table.items() if len(v) < full_n}
    table = {c: v for c, v in table.items() if c not in incomplete}
    conditions = [c for c in CONDITIONS if c in table] + sorted(c for c in table if c not in CONDITIONS)

    # Coverage: which folds/seeds exist per condition.
    coverage = {c: sorted({(r["fold"], r["seed"]) for r in rows if r["condition"] == c}) for c in conditions}
    n_images = {c: len(table[c]) for c in conditions}

    summary = {c: {m: {"mean": float(np.nanmean([v[m] for v in table[c].values()])),
                       "sd": float(np.nanstd([v[m] for v in table[c].values()], ddof=1)) if len(table[c]) > 1 else float("nan")}
                   for m in METRICS} for c in conditions}
    pairs = list(CONTRASTS)
    extra_vlms = [c for c in conditions if c.startswith("vlm_")]
    for v in extra_vlms:
        tag = v[len("vlm_"):]
        pairs += [(v, f"shuffled_{tag}"), (v, "fixed"), (v, "raw"), (v, "vlm"), (f"shuffled_{tag}", "raw")]
    for i, v1 in enumerate(extra_vlms):
        for v2 in extra_vlms[i + 1:]:
            pairs.append((v1, v2))
    contrasts = {}
    for a, b in pairs:
        if a in table and b in table:
            contrasts[f"{a}-{b}"] = {m: paired_contrast(table[a], table[b], m, cfg.bootstrap_resamples, cfg.bootstrap_seed)
                                     for m in ("dice", "aupr", "cldice")}

    # Per-image CSV, joined with the VLM notes where available.
    all_ids = sorted(set().union(*[set(table[c]) for c in conditions]))
    fieldnames = ["image_id"] + [f"{c}_{m}" for c in conditions for m in METRICS]
    if vlm_decisions:
        fieldnames += ["vlm_recipe", "shuffled_recipe", "illumination", "contrast", "blur", "noise",
                       "artifact_interference", "confidence", "reason", "expected_effect",
                       "d_dice_vlm_raw", "d_dice_vlm_shuffled", "d_dice_vlm_fixed"]
    with open(out_dir / "per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for i in all_ids:
            row = {"image_id": i}
            for c in conditions:
                for m in METRICS:
                    row[f"{c}_{m}"] = fmt(table[c].get(i, {}).get(m, float("nan")))
            if vlm_decisions and i in vlm_decisions:
                p = vlm_decisions[i]["parsed"]
                row.update({"vlm_recipe": p["recipe_id"], "confidence": p["confidence"], "reason": p["reason"],
                            "expected_effect": p["expected_effect"], **p["quality"]})
                if assignments and "shuffled" in assignments["conditions"]:
                    row["shuffled_recipe"] = assignments["conditions"]["shuffled"].get(i)
                for other, key in (("raw", "d_dice_vlm_raw"), ("shuffled", "d_dice_vlm_shuffled"), ("fixed", "d_dice_vlm_fixed")):
                    if "vlm" in table and other in table and i in table["vlm"] and i in table[other]:
                        row[key] = fmt(table["vlm"][i]["dice"] - table[other][i]["dice"])
            w.writerow(row)

    # Recipe-conditional descriptive stats (post hoc; hypothesis-generating only).
    by_recipe = {}
    if vlm_decisions and "vlm" in table and "raw" in table:
        groups: dict[str, list[float]] = {}
        for i in table["vlm"]:
            if i in table["raw"] and i in vlm_decisions:
                groups.setdefault(vlm_decisions[i]["parsed"]["recipe_id"], []).append(table["vlm"][i]["dice"] - table["raw"][i]["dice"])
        by_recipe = {r: {"n": len(v), "mean_d_dice_vs_raw": float(np.mean(v))} for r, v in sorted(groups.items())}

    result = {"conditions": conditions, "n_images": n_images, "incomplete": incomplete, "coverage": {c: [list(x) for x in v] for c, v in coverage.items()},
              "summary": summary, "contrasts": contrasts, "by_vlm_recipe": by_recipe,
              "vlm_recipe_counts": dict(sorted(Counter(d["parsed"]["recipe_id"] for d in vlm_decisions.values()).items())) if vlm_decisions else None}
    (out_dir / "summary.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    (out_dir / "summary.md").write_text(render_markdown(result))
    return result


def render_markdown(r: dict) -> str:
    lines = ["# VSP-PILOT-01 results", ""]
    lines.append("## Coverage")
    for c in r["conditions"]:
        lines.append(f"- `{c}`: {r['n_images'][c]} images, (fold, seed) pairs: {len(r['coverage'][c])}")
    for c, n in (r.get("incomplete") or {}).items():
        lines.append(f"- `{c}`: INCOMPLETE ({n} images so far) — excluded from tables and contrasts")
    lines += ["", "## Per-condition means (image-level, out-of-fold, mean over seeds)", "",
              "| Condition | Dice | AUPR | clDice | Sens | Spec |", "|---|---:|---:|---:|---:|---:|"]
    for c in r["conditions"]:
        s = r["summary"][c]
        lines.append(f"| {c} | {fmt(s['dice']['mean'])} ± {fmt(s['dice']['sd'],3)} | {fmt(s['aupr']['mean'])} | "
                     f"{fmt(s['cldice']['mean'])} | {fmt(s['sensitivity']['mean'])} | {fmt(s['specificity']['mean'])} |")
    lines += ["", "## Paired contrasts (image-level; bootstrap 95% CI; sign-flip p)", "",
              "| Contrast | Metric | n | Δ mean | 95% CI | p | wins/losses |", "|---|---|---:|---:|---|---:|---|"]
    for name, mm in r["contrasts"].items():
        for m, c in mm.items():
            if c.get("n", 0) == 0:
                continue
            star = " *" if c["excludes_zero"] else ""
            lines.append(f"| {name} | {m} | {c['n']} | {fmt(c['mean_delta'])}{star} | [{fmt(c['ci95'][0])}, {fmt(c['ci95'][1])}] | "
                         f"{c['p_signflip']:.4f} | {c['wins']}/{c['losses']} |")
    if r.get("vlm_recipe_counts"):
        lines += ["", "## VLM recipe distribution", ""]
        lines += [f"- {k}: {v}" for k, v in r["vlm_recipe_counts"].items()]
    if r.get("by_vlm_recipe"):
        lines += ["", "## ΔDice (vlm − raw) by VLM-chosen recipe (descriptive, post hoc)", "",
                  "| Recipe | n | mean ΔDice |", "|---|---:|---:|"]
        lines += [f"| {k} | {v['n']} | {fmt(v['mean_d_dice_vs_raw'])} |" for k, v in r["by_vlm_recipe"].items()]
    lines += ["", "`*` marks a bootstrap CI that excludes zero. Primary endpoint: `vlm-shuffled` Dice. "
              "Conditions named `vlm_<tag>` / `shuffled_<tag>` are extra controllers added after the registered design.", ""]
    return "\n".join(lines)
