# Matched controls and pre-committed effect thresholds in small-sample segmentation experiments

This repository contains the data and code for the score analysis in the article by Kevin Mamaqi Kapllani, Pere Martí-Puig and Bartomeu Ayala-Márquez. From the root of the extracted supplement or repository run

```sh
python3 analysis/scripts/replay_archived_scores.py
```

Requires Python and NumPy (tested with Python 3.14 and NumPy 2.4.2). If needed, install NumPy in a virtual environment with `python3 -m pip install numpy==2.4.2`. Use normal Python execution with assertions enabled. No network, images, model weights or pilot checkout are needed for analysis.

The script computes all 37 paired comparisons from the per-fit metrics.json files, checking the recorded means, percentile limits, two-sided sign-flip probabilities and directional counts. The three printed rows give the primary Dice results and the fixed mixture versus the matched specialist. Every sign and bootstrap draw uses an image as its unit. Study 2 averages three assignment differences within each photograph before counting or resampling.

## Inputs and outputs

* Each pilot directory holds the unrounded scores under work/runs/ARM/foldK/seed17. Keys are stable RETA image IDs. Each image appears once per arm, in its evaluation fold. Dice, average precision (aupr) and centreline Dice (cldice) are on a 0–1 scale.
* In analysis/evidence, each study's work/folds.json maps images to folds. Study 1 assignments.json gives the selected and shuffled recipe of every image for each controller (vlm denotes the planned controller). Study 2 conditions.json gives the base regimes, seeds and schedules. The fixed and crossed arms use the same test transform for a given seed and image. Protocol S1 gives the recipe and regime definitions.
* Each paper/experiment_spec.md records the locally frozen design. The Study 1 specification records the controller substitution before choices were obtained (8 September 2026). Its gate_spec.md records the diversity failure and subsequent post hoc controllers. The Study 2 gate_spec.md dates the contrast and clipping amendments before training (9 September 2026). The rules folder reproduces decision-table excerpts and the original Study 2 follow-up and scale discussion. The reviewer copies of the Study 1 specifications omit the service name. Dates, model identifiers and decision criteria are retained. The specifications were frozen locally.
* The expected values in analysis/evidence/baseline.json are checked only after computing the paired rows. Table S1 presents these validated recorded values. Table S2 and the independently ranked figure series use the original rounded image differences. To regenerate all three CSVs in analysis/paper/manuscript after a successful score replay, run `python3 analysis/scripts/export_paper_tables.py`. The two per_image.csv extracts provide the original rounded differences for this step.

## Secondary evaluation across test appearances

Run `python3 analysis/scripts/all_regime_dice.py` to reproduce the all-appearance table. The script reads the separate `metrics_by_regime.json` files for all 60 Study 2 fits and checks each arm mean against its archived value. It weights the three test appearances equally within each image and pools mixture assignments within image. The additional paired intervals compare cycling with each other training condition by resampling photographs. They were calculated post hoc and have no decision threshold.

## Experimental source

The two study directories contain the original Python modules for training, image transformations, assignments, evaluation and reporting, with each study's configuration and dependency list. Study 1 uses the stored controller assignments for replay. Its transmitted prompt is in Protocol S1. The reviewer copy omits the live network client, the CLI that imports it and its transport settings. These files document how the scores were produced. Score replay needs only Python and NumPy.

The underlying photographs and masks are distributed separately through the [RETA deposit](https://doi.org/10.6084/m9.figshare.16960855). The per-fit files in this repository contain derived metrics keyed by the published image identifiers.
