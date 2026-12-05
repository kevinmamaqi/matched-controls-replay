"""Study 2 descriptive means and post hoc intervals at three equally weighted test appearances."""
import json
from pathlib import Path

import numpy as np


def main():
    analysis = Path(__file__).resolve().parents[1]
    evidence = analysis / "evidence"
    folds = json.loads((evidence / "nna/work/folds.json").read_text())["folds"]
    ids = sorted(folds)
    expected = json.loads((evidence / "baseline.json").read_text())["quoted"]["nna_mean_dice_over_all_regimes"]
    runs = analysis.parent / "nested-nuisance-assignment/work/runs"
    scores = {}
    for arm, original_mean in expected.items():
        images = {}
        for fold in sorted(set(folds.values())):
            path = runs / arm / f"fold{fold}/seed17/metrics_by_regime.json"
            data = json.loads(path.read_text())
            members = {i for i in ids if folds[i] == fold}
            # T0 duplicates the identity gamma and has no extra weight.
            regimes = [data[key] for key in ("G0", "G1", "G2")]
            for key, regime in zip(("G0", "G1", "G2"), regimes):
                assert regime.keys() == members
                assert all(row["test_transform"] == key for row in regime.values())
            for i in members:
                images[i] = np.mean([regime[i]["dice"] for regime in regimes])
        scores[arm] = np.array([images[i] for i in ids])
        assert len(ids) == 54 and abs(scores[arm].mean() - original_mean) < 1e-14, arm

    crossed = np.mean([scores[f"crossed_s{s}"] for s in (1, 2, 3)], axis=0)
    nested = np.mean([scores[f"fixed_s{s}"] for s in (1, 2, 3)], axis=0)
    draws = np.random.RandomState(20260908).randint(0, len(ids), size=(10000, len(ids)))
    print("arm,all_regime_mean,crossed_minus_arm,lower95,upper95")
    for name, arm in [("crossed", crossed), ("nested", nested),
                      *((f"common_G{k}", scores[f"common_G{k}"]) for k in range(3))]:
        if name == "crossed":
            print(f"{name},{arm.mean():.10f},,,")
            continue
        delta = crossed - arm
        lower, upper = np.percentile(delta[draws].mean(axis=1), [2.5, 97.5])
        print(f"{name},{arm.mean():.10f},{delta.mean():+.10f},{lower:+.10f},{upper:+.10f}")


if __name__ == "__main__":
    main()
