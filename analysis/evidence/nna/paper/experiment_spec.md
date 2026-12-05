# Experiment spec — NNA-GATE1-01

> The design to freeze. After sign-off, no changes without a NEW config file and a new branch.

## Claim this serves

Claim C1 in `claim_registry.md`: with identical appearance marginals, nested and crossed nuisance
assignment produce measurably different learning outcomes on RETA.

## Hypothesis & control

- H1: `crossed_s > fixed_s` · H0: equal · control: `fixed_s` with the same base assignment, the same
  test-time transform per image and the same crop stream.
- Pass signature: pooled crossed − fixed Dice mean ≥ +0.002, bootstrap 95 % CI excludes 0, positive
  mean for every assignment seed.
- Decomposition reported alongside: transformation cost (mean common − raw), heterogeneity cost
  (fixed − common of the image's own regime), crossed − matched common.

## Design matrix

| Axis | Values |
|---|---|
| Data | 54 public labelled RETA training images, 1024×1024, FOV masks; 27 test images untouched |
| Folds | 6 image-level folds of 9 (seed 20260908) so every training set has 45 = 15 × 3 identities |
| Nuisance family | per-channel gamma LUT (gamma-v1), K = 3, **γ ∈ {0.50, 1.00, 2.00}** (frozen 2026-09-09; see `gate_spec.md`) |
| Arms | `raw`; `common_G0`, `common_G1`, `common_G2`; `fixed_s{1,2,3}`; `crossed_s{1,2,3}` |
| Assignment | balanced per fold (3/3/3), globally 18/18/18, one base assignment per seed shared by the fixed/crossed pair |
| Crossed schedule | $a_{i,e} = (a_{i,0} + e) \bmod 3$, rotation every epoch; test transform $G_{a_{i,0}}$ |
| Budget | 276 presentations per identity (divisible by 3) → 45 × 276 / 4 = 3,105 steps of 4 × 512² crops |
| Model | 2-D U-Net, base 16, depth 4, BN + ReLU (1.94 M params), from scratch |
| Optimiser | AdamW lr 1e-3, wd 1e-4, OneCycle (10 % warm-up); FOV-masked BCE + soft Dice |
| Augmentation | 8 dihedral transforms only, identical stream across arms; **no photometric augmentation** |
| Threshold | fixed 0.5 (Dice, clDice); AUPR threshold-free |
| Training seeds | 17 (Gate 1); 17/18/19 (Gate 2) |
| **Run count** | **10 × 6 × 1 = 60** (Gate 1); 180 with Gate 2 |

`common_G1` (γ = 1) is pixel-identical to `raw`; the pair measures the run-to-run noise of the
non-deterministic MPS kernels and is kept for that reason.

## What is held constant between fixed_s and crossed_s (checked by G3)

Identities, folds, presentation stream (epoch permutations, crop coordinates, dihedral codes; SHA-256 in
every banner), batch composition, optimiser and schedule, steps, presentations per identity, regime
counts in every epoch, transform parameters, masks, initialisation seed, evaluation images and their
test-time transform, threshold, final-checkpoint rule. The only difference is $P(T \mid I)$.

## Datasets & split policy (leakage-free)

Only the 54 labelled training images. Transforms are pointwise per image with no fitted statistics.
Every image is scored under its own condition's test transform; fixed and crossed pairs share it.
Final checkpoint scored; no early stopping or checkpoint selection on the held-out fold; threshold never
tuned. Additionally every held-out image is scored under T0 and every regime (secondary robustness).

## Metrics

Dice (primary), AUPR, clDice (skeletonisation-based), sensitivity, specificity inside the FOV on the full
1024×1024 prediction (`nna/metrics.py`, identical to VSP-PILOT-01).

## Statistics

Unit = image (n = 54). Per-image score = mean over training seeds of its out-of-fold score. Per
assignment seed: paired deltas, 10,000-resample bootstrap CI (seed 20260908), two-sided sign-flip
permutation p, wins/losses, fraction helped/harmed, worst/best decile means. Pooled: each image's delta
averaged over assignment seeds, then the same bootstrap; seeds are never counted as extra images.
Decision label computed by `nna/report.py` from the pre-committed rule (`min_effect_dice = 0.002`).

## Determinism

Folds, assignments, presentation stream and model init are seeded. MPS kernels are not bit-deterministic;
the `common_G1 − raw` pair quantifies that floor. Replication uses more seeds, not bitwise claims.

## Parallelisation

Runs are independent per (condition, fold); the run directory is the resume key and is never overwritten.
Run sequentially on the M4 Pro (two earlier OS low-memory kills in the pilot came from parallel jobs).

## Outputs (immutable)

`work/runs/<condition>/fold<k>/seed<s>/{banner.json, schedule.json, schedule_matrix.npy, train_log.jsonl,
metrics.json, metrics_by_regime.json, probs/, model_final.pt, summary.json}` →
`work/gate_G3.json` → `work/reports/{summary.md, summary.json, per_image.csv}` →
`paper/RESULTS_NNA-GATE1-01_<date>.md` (from `research-loop/templates/result_doc.md`).

## Pre-registration checklist (freeze before the launch)

| Item | Status |
|---|---|
| scientific hypothesis, control, predicted signatures | `idea_card.md` |
| transform family and exact values | gamma-v1, {0.50, 1.00, 2.00} — signed off by Kevin 2026-09-09 |
| K, folds, assignment algorithm, assignment seeds | 3; 6 folds seed 20260908; balanced cyclic deal; seeds 1, 2, 3 (`work/conditions.json`) |
| crossed schedule | rotation every epoch, verified by G3 |
| model, optimiser, budget, stopping rule, augmentation | table above; final checkpoint; dihedral only |
| primary metric, statistics, effect threshold | Dice; paired bootstrap + sign-flip; 0.002 — signed off by Kevin 2026-09-09 |
| continuation / stop rule | `gate_spec.md` decision table; `report.py` label |
| configuration hash | `work/FROZEN_HASHES_2026-09-09.txt` (configs/gate1.json a3cdafa1…, conditions.json ff0795d1…, folds.json 16a44255…, data_manifest.json 13965aa3…, gate_G2.json 792471e6…) |

## Frozen?

`YES — frozen 2026-09-09 after Kevin confirmed the defaults; READY_FOR_FULL_RUN; launched locally the same day`
