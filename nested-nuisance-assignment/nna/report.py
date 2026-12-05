"""Aggregate per-image metrics, compute the pre-registered contrasts, write the report.

Unit of inference is the image (n = 54). Per condition, an image's score is the mean over training
seeds of its out-of-fold score. Contrasts are paired per image; 95 % CIs are image-level bootstraps
with a fixed seed; p-values are two-sided sign-flip permutation tests on the paired deltas.

Three quantities from the research canvas (Section 13):
    transformation cost   mean_k M(common_Gk) - M(raw)
    heterogeneity cost    M_i(fixed_s) - M_i(common_G[a_s(i)])    same test input per image
    crossing benefit      M_i(crossed_s) - M_i(fixed_s)            same test input per image (PRIMARY)
Assignment seeds are reported separately and then pooled by averaging each image's delta over seeds
before bootstrapping, so seeds are never counted as extra images.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .config import IDENTITY_ID, Config, condition_names

METRICS = ("dice", "aupr", "cldice", "sensitivity", "specificity")
STAT_METRICS = ("dice", "aupr", "cldice")


def collect(work: Path) -> tuple[list[dict], list[dict]]:
    rows, regime_rows = [], []
    for mpath in sorted((work / "runs").glob("*/fold*/seed*/metrics.json")):
        seed_dir = mpath.parent
        condition = seed_dir.parent.parent.name
        fold = int(seed_dir.parent.name.replace("fold", ""))
        seed = int(seed_dir.name.replace("seed", ""))
        for image_id, m in json.loads(mpath.read_text()).items():
            rows.append({"condition": condition, "fold": fold, "seed": seed, "image_id": image_id,
                         "test_transform": m.get("test_transform"), **{k: m[k] for k in METRICS}})
        rp = seed_dir / "metrics_by_regime.json"
        if rp.exists():
            for t, per in json.loads(rp.read_text()).items():
                for image_id, m in per.items():
                    regime_rows.append({"condition": condition, "fold": fold, "seed": seed, "image_id": image_id,
                                        "regime": t, **{k: m[k] for k in METRICS}})
    return rows, regime_rows


def per_image_table(rows: list[dict], key: str = "condition") -> dict:
    acc: dict = {}
    for r in rows:
        acc.setdefault(r[key], {}).setdefault(r["image_id"], {m: [] for m in METRICS})
        for m in METRICS:
            acc[r[key]][r["image_id"]][m].append(r[m])
    return {c: {i: {m: float(np.nanmean(v)) for m, v in mm.items()} for i, mm in imgs.items()} for c, imgs in acc.items()}


def paired_stats(d: np.ndarray, n_boot: int, seed: int) -> dict:
    d = d[~np.isnan(d)]
    n = len(d)
    if n == 0:
        return {"n": 0}
    rng = np.random.RandomState(seed)
    boots = np.array([d[rng.randint(0, n, n)].mean() for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    obs = abs(d.mean())
    flips = rng.choice([-1.0, 1.0], size=(n_boot, n))
    perm = np.abs((flips * d).mean(axis=1))
    p = float((np.sum(perm >= obs) + 1) / (n_boot + 1))
    q = np.percentile(d, [10, 90])
    return {"n": n, "mean_delta": float(d.mean()), "median_delta": float(np.median(d)), "ci95": [float(lo), float(hi)],
            "p_signflip": p, "wins": int((d > 0).sum()), "losses": int((d < 0).sum()), "ties": int((d == 0).sum()),
            "frac_helped": float((d > 0).mean()), "frac_harmed": float((d < 0).mean()),
            "worst_decile_mean": float(d[d <= q[0]].mean()), "best_decile_mean": float(d[d >= q[1]].mean()),
            "excludes_zero": bool(lo > 0 or hi < 0)}


def _deltas(a: dict, b: dict, metric: str, ids: list[str]) -> np.ndarray:
    return np.array([a[i][metric] - b[i][metric] for i in ids], dtype=np.float64)


def _deltas_matched(a: dict, common: dict[str, dict], base: dict[str, int], metric: str, ids: list[str]) -> np.ndarray:
    """a[i] minus the common arm of image i's own regime (identical test input)."""
    return np.array([a[i][metric] - common[f"common_G{base[i]}"][i][metric] for i in ids], dtype=np.float64)


def decision_label(pooled: dict, per_seed: list[dict], min_effect: float) -> str:
    if pooled.get("n", 0) == 0:
        return "NOT_EVALUABLE"
    m, ex = pooled["mean_delta"], pooled["excludes_zero"]
    seed_signs = [s["mean_delta"] > 0 for s in per_seed if s.get("n")]
    if m >= min_effect and ex and all(seed_signs):
        return "STRONG_SUPPORT"
    if ex and m < 0:
        return "CONTRADICTION"
    if m > 0:
        return "WEAK_INCONCLUSIVE"
    return "FALSIFIED_AT_THIS_SCALE"


def build_report(cfg: Config, conditions: dict, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, regime_rows = collect(cfg.work)
    if not rows:
        raise RuntimeError(f"no metrics found under {cfg.work / 'runs'}")
    table = per_image_table(rows)
    full_n = max(len(v) for v in table.values())
    incomplete = {c: len(v) for c, v in table.items() if len(v) < full_n}
    table = {c: v for c, v in table.items() if c not in incomplete}
    order = [c for c in condition_names(cfg) if c in table] + sorted(c for c in table if c not in condition_names(cfg))
    ids = sorted(next(iter(table.values())))
    coverage = {c: sorted({(r["fold"], r["seed"]) for r in rows if r["condition"] == c}) for c in order}
    summary = {c: {m: {"mean": float(np.nanmean([v[m] for v in table[c].values()])),
                       "sd": float(np.nanstd([v[m] for v in table[c].values()], ddof=1))} for m in METRICS} for c in order}
    nb, bseed = cfg.bootstrap_resamples, cfg.bootstrap_seed
    conds = conditions["conditions"]
    common = {c: table[c] for c in order if c.startswith("common_")}
    contrasts: dict = {}

    # Transformation cost: each common regime versus raw, and their average.
    if "raw" in table:
        for c in common:
            contrasts[f"{c}-raw"] = {m: paired_stats(_deltas(table[c], table["raw"], m, ids), nb, bseed) for m in STAT_METRICS}
        if len(common) == cfg.K:
            avg = {m: paired_stats(np.mean([_deltas(table[c], table["raw"], m, ids) for c in common], axis=0), nb, bseed)
                   for m in STAT_METRICS}
            contrasts["transformation_cost(mean_common-raw)"] = avg

    # Per assignment seed: crossing benefit (primary), heterogeneity cost, crossed vs matched common.
    pooled_d: dict[str, dict[str, list[np.ndarray]]] = {"crossing_benefit": {}, "heterogeneity_cost": {}, "crossed-matched_common": {}}
    per_seed = {"crossing_benefit": [], "heterogeneity_cost": [], "crossed-matched_common": []}
    for s in cfg.assignment_seeds:
        fx, cr = f"fixed_s{s}", f"crossed_s{s}"
        if fx in table and cr in table:
            st = {m: paired_stats(_deltas(table[cr], table[fx], m, ids), nb, bseed) for m in STAT_METRICS}
            contrasts[f"{cr}-{fx}"] = st
            per_seed["crossing_benefit"].append({"assignment_seed": s, **st["dice"]})
            for m in STAT_METRICS:
                pooled_d["crossing_benefit"].setdefault(m, []).append(_deltas(table[cr], table[fx], m, ids))
        base = conds[fx]["base"] if fx in conds else None
        if base and len(common) == cfg.K:
            if fx in table:
                st = {m: paired_stats(_deltas_matched(table[fx], common, base, m, ids), nb, bseed) for m in STAT_METRICS}
                contrasts[f"{fx}-common(matched)"] = st
                per_seed["heterogeneity_cost"].append({"assignment_seed": s, **st["dice"]})
                for m in STAT_METRICS:
                    pooled_d["heterogeneity_cost"].setdefault(m, []).append(_deltas_matched(table[fx], common, base, m, ids))
            if cr in table:
                st = {m: paired_stats(_deltas_matched(table[cr], common, base, m, ids), nb, bseed) for m in STAT_METRICS}
                contrasts[f"{cr}-common(matched)"] = st
                per_seed["crossed-matched_common"].append({"assignment_seed": s, **st["dice"]})
                for m in STAT_METRICS:
                    pooled_d["crossed-matched_common"].setdefault(m, []).append(_deltas_matched(table[cr], common, base, m, ids))
    pooled = {}
    for name, per_m in pooled_d.items():
        if per_m:
            pooled[name] = {m: paired_stats(np.mean(ds, axis=0), nb, bseed) for m, ds in per_m.items()}
            pooled[name]["n_assignment_seeds"] = len(next(iter(per_m.values())))

    # Secondary: robustness when the held-out image is shown under every regime (mean over regimes).
    robustness = {}
    if regime_rows:
        reg = {}
        for r in regime_rows:
            if r["regime"] == IDENTITY_ID or r["condition"] in incomplete:
                continue
            reg.setdefault(r["condition"], {}).setdefault(r["image_id"], []).append(r["dice"])
        reg_mean = {c: {i: float(np.mean(v)) for i, v in imgs.items()} for c, imgs in reg.items()}
        for s in cfg.assignment_seeds:
            fx, cr = f"fixed_s{s}", f"crossed_s{s}"
            if fx in reg_mean and cr in reg_mean:
                d = np.array([reg_mean[cr][i] - reg_mean[fx][i] for i in ids])
                robustness[f"{cr}-{fx}(all_regimes_dice)"] = paired_stats(d, nb, bseed)
        robustness["mean_dice_over_regimes"] = {c: float(np.mean(list(v.values()))) for c, v in reg_mean.items()}

    label = decision_label(pooled.get("crossing_benefit", {}).get("dice", {}), per_seed["crossing_benefit"], cfg.min_effect_dice)

    fieldnames = ["image_id"] + [f"{c}_{m}" for c in order for m in METRICS]
    for s in cfg.assignment_seeds:
        fieldnames += [f"regime_s{s}", f"d_dice_crossing_s{s}", f"d_dice_heterogeneity_s{s}"]
    with open(out_dir / "per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for i in ids:
            row = {"image_id": i}
            for c in order:
                for m in METRICS:
                    row[f"{c}_{m}"] = f"{table[c][i][m]:.4f}"
            for s in cfg.assignment_seeds:
                fx, cr = f"fixed_s{s}", f"crossed_s{s}"
                if fx in conds:
                    row[f"regime_s{s}"] = f"G{conds[fx]['base'][i]}"
                if fx in table and cr in table:
                    row[f"d_dice_crossing_s{s}"] = f"{table[cr][i]['dice'] - table[fx][i]['dice']:.4f}"
                if fx in table and len(common) == cfg.K:
                    matched = common[f"common_G{conds[fx]['base'][i]}"][i]["dice"]
                    row[f"d_dice_heterogeneity_s{s}"] = f"{table[fx][i]['dice'] - matched:.4f}"
            w.writerow(row)

    result = {"conditions": order, "n_images": {c: len(table[c]) for c in order}, "incomplete": incomplete,
              "coverage": {c: [list(x) for x in v] for c, v in coverage.items()}, "summary": summary,
              "contrasts": contrasts, "per_assignment_seed": per_seed, "pooled": pooled, "robustness": robustness,
              "decision": {"label": label, "rule": "STRONG_SUPPORT if pooled crossed-fixed Dice mean >= min_effect_dice, "
                           "CI excludes 0, and every assignment seed is positive; CONTRADICTION if CI excludes 0 below 0; "
                           "WEAK_INCONCLUSIVE if mean > 0 otherwise; FALSIFIED_AT_THIS_SCALE if mean <= 0 with CI including 0",
                           "min_effect_dice": cfg.min_effect_dice}}
    (out_dir / "summary.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    (out_dir / "summary.md").write_text(render_markdown(result))
    return result


def fmt(x, nd: int = 4) -> str:
    return "nan" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def _row(name: str, m: str, c: dict) -> str:
    star = " *" if c.get("excludes_zero") else ""
    return (f"| {name} | {m} | {c['n']} | {fmt(c['mean_delta'])}{star} | [{fmt(c['ci95'][0])}, {fmt(c['ci95'][1])}] | "
            f"{c['p_signflip']:.4f} | {c['wins']}/{c['losses']} | {fmt(c['worst_decile_mean'])} / {fmt(c['best_decile_mean'])} |")


def render_markdown(r: dict) -> str:
    L = ["# NNA-GATE1-01 results", "", "## Coverage"]
    for c in r["conditions"]:
        L.append(f"- `{c}`: {r['n_images'][c]} images, (fold, seed) pairs: {len(r['coverage'][c])}")
    for c, n in (r.get("incomplete") or {}).items():
        L.append(f"- `{c}`: INCOMPLETE ({n} images so far) — excluded from tables and contrasts")
    L += ["", "## Per-condition means (image-level, out-of-fold, mean over training seeds)", "",
          "| Condition | Dice | AUPR | clDice | Sens | Spec |", "|---|---:|---:|---:|---:|---:|"]
    for c in r["conditions"]:
        s = r["summary"][c]
        L.append(f"| {c} | {fmt(s['dice']['mean'])} ± {fmt(s['dice']['sd'], 3)} | {fmt(s['aupr']['mean'])} | "
                 f"{fmt(s['cldice']['mean'])} | {fmt(s['sensitivity']['mean'])} | {fmt(s['specificity']['mean'])} |")
    hdr = ["| Contrast | Metric | n | Δ mean | 95% CI | p | wins/losses | worst / best decile |",
           "|---|---|---:|---:|---|---:|---|---|"]
    L += ["", "## Pooled contrasts (per-image delta averaged over assignment seeds, then image-level bootstrap)", ""] + hdr
    for name, mm in r["pooled"].items():
        for m in STAT_METRICS:
            if m in mm and mm[m].get("n"):
                L.append(_row(f"{name} [{mm['n_assignment_seeds']} seeds]", m, mm[m]))
    L += ["", "## All contrasts (image-level; bootstrap 95% CI; sign-flip p)", ""] + hdr
    for name, mm in r["contrasts"].items():
        for m, c in mm.items():
            if c.get("n"):
                L.append(_row(name, m, c))
    if r.get("robustness"):
        L += ["", "## Secondary: held-out images scored under every regime (mean Dice over regimes)", ""]
        for k, v in r["robustness"].items():
            if k == "mean_dice_over_regimes":
                L += [f"- `{c}`: {fmt(x)}" for c, x in v.items()]
            else:
                L.append(f"- `{k}`: Δ {fmt(v['mean_delta'])} [{fmt(v['ci95'][0])}, {fmt(v['ci95'][1])}], wins/losses {v['wins']}/{v['losses']}")
    d = r["decision"]
    L += ["", f"## Decision label (pre-committed): `{d['label']}`", "", f"Rule: {d['rule']} (min_effect_dice = {d['min_effect_dice']}).", "",
          "`*` marks a bootstrap CI that excludes zero. Primary endpoint: pooled `crossing_benefit` Dice "
          "(crossed_s − fixed_s, identical test input per image). `common(matched)` = the common arm of the image's own regime.", ""]
    return "\n".join(L)
