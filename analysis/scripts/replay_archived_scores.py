"""Reproduce the 37 reported MCET contrasts from immutable per-fold score JSONs.

From the repository root: python3 analysis/scripts/replay_archived_scores.py
"""
import csv
from collections import Counter
import json
import platform
from pathlib import Path

import numpy as np


def main():
    root = Path(__file__).resolve().parents[1]
    evidence = root / "evidence"
    baseline = json.loads((evidence / "baseline.json").read_text())
    vsp = root.parent / "vlm-selected-preprocessing/work/runs"
    nna = root.parent / "nested-nuisance-assignment/work/runs"
    fits = 0
    folds = [
        json.loads((evidence / pilot / "work/folds.json").read_text())["folds"]
        for pilot in ("vsp", "nna")
    ]
    ids = sorted(folds[0])
    assert len(ids) == 54 and ids == sorted(folds[1])
    arms_by_pilot = {}
    for run_dir, mapping in zip((vsp, nna), folds):
        arms = {}
        for file in sorted(run_dir.glob("*/fold*/seed17/metrics.json")):
            arm, fold = file.parts[-4:-2]
            fold_number = int(fold[4:])
            values = json.loads(file.read_text())
            assert sorted(values) == sorted(i for i in ids if mapping[i] == fold_number)
            existing = arms.setdefault(arm, {})
            assert existing.keys().isdisjoint(values)
            for image_id, metrics in values.items():
                measured = [metrics[key] for key in ("dice", "aupr", "cldice", "sensitivity", "specificity")]
                assert np.isfinite(measured).all(), (file, image_id)
            existing.update(values)
            fits += 1
        assert all(len(scores) == 54 for scores in arms.values())
        arms_by_pilot[run_dir] = arms
    assert fits == 100
    with (evidence / "nna/work/reports/gate1_2026-09-09/per_image.csv").open(newline="") as stream:
        regimes = {row["image_id"]: [row[f"regime_s{s}"] for s in (1, 2, 3)] for row in csv.DictReader(stream)}

    choices = json.loads((evidence / "vsp/work/assignments.json").read_text())["conditions"]
    selected, shuffled = choices["vlm"], choices["shuffled"]
    assert Counter(selected.values()) == Counter(shuffled.values()) == {"R1": 19, "R3": 35}
    assert sum(selected[i] != shuffled[i] for i in ids) == 38
    changed_folds = 0
    for fold in set(folds[0].values()):
        members = [i for i in ids if folds[0][i] == fold]
        changed_folds += Counter(selected[i] for i in members) != Counter(shuffled[i] for i in members)
    assert changed_folds == 4
    conditions = json.loads((evidence / "nna/work/conditions.json").read_text())["conditions"]
    for seed in (1, 2, 3):
        for arm in (f"fixed_s{seed}", f"crossed_s{seed}"):
            for i in ids:
                assigned = "G" + str(conditions[arm]["base"][i])
                assert assigned == regimes[i][seed - 1] == arms_by_pilot[nna][arm][i]["test_transform"]

    rows = baseline["contrasts"]
    assert len(rows) == 37
    for row in rows:
        kind, contrast, metric = row["key"].split(".")
        arms = arms_by_pilot[vsp if row["study"].startswith("VSP") else nna]

        def scores(arm):
            return np.array([arms[arm][i][metric] for i in ids])

        def differences(seed):
            matched = np.array([arms["common_" + regimes[i][seed - 1]][i][metric] for i in ids])
            nested = scores(f"fixed_s{seed}")
            crossed = scores(f"crossed_s{seed}")
            return {
                "crossing_benefit": crossed - nested,
                "heterogeneity_cost": nested - matched,
                "crossed-matched_common": crossed - matched,
            }[contrast]

        if kind == "pooled":
            delta = np.mean([differences(seed) for seed in (1, 2, 3)], axis=0)
        elif contrast.startswith("transformation_cost"):
            delta = np.mean([scores(f"common_G{s}") - scores("raw") for s in (0, 1, 2)], axis=0)
        else:
            first, second = contrast.split("-")
            delta = scores(first) - scores(second)

        rng = np.random.RandomState(20260908)
        observed = delta.mean()
        bootstrap = delta[rng.randint(0, len(ids), size=(10000, len(ids)))].mean(axis=1)
        low, high = np.percentile(bootstrap, [2.5, 97.5])
        signs = rng.choice([-1.0, 1.0], size=(10000, len(ids)))
        p = (1 + (abs((signs * delta).mean(axis=1)) >= abs(observed)).sum()) / 10001
        recorded = row["recorded"]
        expected = [recorded["mean_delta"], *recorded["ci95"], recorded["p_signflip"]]
        assert np.allclose([observed, low, high, p], expected, atol=1e-14, rtol=0), row["key"]
        assert ((delta > 0).sum(), (delta < 0).sum()) == (recorded["wins"], recorded["losses"]), row["key"]

        if row["key"] in ("contrasts.vlm-shuffled.dice", "pooled.crossing_benefit.dice",
                          "pooled.heterogeneity_cost.dice"):
            print(f"{row['key']}: {observed:+.10f} [{low:+.10f}, {high:+.10f}], "
                  f"p={p:.10f}, wins/losses={(delta > 0).sum()}/{(delta < 0).sum()}")

    print(f"PASS: {len(rows)} contrasts, {fits} completed fits, {len(ids)} matched image IDs")
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, Monte Carlo seed 20260908")


if __name__ == "__main__":
    main()
