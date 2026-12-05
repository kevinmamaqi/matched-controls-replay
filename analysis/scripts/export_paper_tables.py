"""Export the reviewed contrasts and anonymized figure data using the frozen aggregates."""
import csv
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "evidence"
OUT = ROOT / "paper/manuscript"


def read_scores(path):
    with path.open(newline="") as stream:
        return {r["image_id"]: r for r in csv.DictReader(stream)}


def main():
    report = json.loads((EV / "baseline.json").read_text())
    rows = report["contrasts"]
    assert not report["failures"] and len(rows) == len({(r["study"], r["key"]) for r in rows}) == 37
    with (OUT / "table-s1.csv").open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(("experiment", "contrast", "design_timing", "analysis_role", "n_images", "mean_difference",
                    "lower_95", "upper_95", "p_signflip_unadjusted", "wins", "losses"))
        for r in rows:
            a = r["recorded"]
            primary = r["key"] in ("contrasts.vlm-shuffled.dice", "pooled.crossing_benefit.dice")
            role = "primary" if primary else "secondary"
            if r["key"] == "contrasts.vlm-shuffled.dice":
                role = "primary, downgraded to descriptive"
            if r["role"] == "posthoc":
                role = "exploratory"
            timing = r["role"]
            if r["key"].startswith("contrasts.shuffled-fixed."):
                timing = "original four-arm report"
                role = "additional descriptive comparison"
            w.writerow((r["study"], r["quantity"].replace(" (primary endpoint)", ""), timing,
                        role, a["n"], a["mean_delta"],
                        *a["ci95"], a["p_signflip"], a["wins"], a["losses"]))

    vsp = read_scores(EV / "vsp/work/reports/registered_4arm_2026-09-08/per_image.csv")
    nna = read_scores(EV / "nna/work/reports/gate1_2026-09-09/per_image.csv")
    assert len(vsp) == 54 and vsp.keys() == nna.keys()
    differences = [
        {i: float(r["d_dice_vlm_shuffled"]) for i, r in vsp.items()},
        {i: mean(float(r[f"d_dice_crossing_s{s}"]) for s in (1, 2, 3)) for i, r in nna.items()},
        {i: mean(float(r[f"d_dice_heterogeneity_s{s}"]) for s in (1, 2, 3)) for i, r in nna.items()},
    ]
    contrasts = {r["key"]: r["recorded"]["mean_delta"] for r in rows}
    keys = ("contrasts.vlm-shuffled.dice", "pooled.crossing_benefit.dice", "pooled.heterogeneity_cost.dice")
    distributions = [sorted(d.values()) for d in differences]
    for values, key in zip(distributions, keys):
        assert abs(mean(values) - contrasts[key]) < 0.0001, key
    with (OUT / "table-s2.csv").open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(("experiment", "contrast", "omitted_evaluation_fold", "remaining_images", "mean_dice_difference"))
        for experiment, key, d in zip(("vsp", "nna", "nna"), keys, differences):
            folds = json.loads((EV / experiment / "work/folds.json").read_text())["folds"]
            assert folds.keys() == d.keys()
            for fold in sorted(set(folds.values())):
                kept = [v for i, v in d.items() if folds[i] != fold]
                w.writerow((experiment, key, fold, len(kept), mean(kept)))
    with (OUT / "figure-data.csv").open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(("rank", "selection", "crossing", "mixture"))
        for rank, values in enumerate(zip(*distributions), start=1):
            w.writerow((rank, *(f"{v:.7f}" for v in values)))


if __name__ == "__main__":
    main()
