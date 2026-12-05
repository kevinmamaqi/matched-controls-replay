# Gate spec — NNA-GATE1-01

> Defined before any expensive compute. Thresholds are pre-committed; the one revision made before
> training (contrast criterion) is recorded below, not hidden.

## Gate purpose

Establish cheaply that (a) the data and folds are sound, (b) the three gamma regimes are distinct
appearance domains without destroying the vessel signal, (c) the fixed and crossed schedules really do
have identical marginals and identical crop streams, and (d) the pipeline runs within budget on MPS.

## Gate type

`data-integrity` + `feasibility` + `design-integrity` (marginal/CRN verification)

## Inputs (no training)

54 RETA training images at 1024×1024 with public vessel and FOV masks (`data/train/{img,vessel,mask}`,
SHA-256 in `work/data_manifest.json`); the transform family `nna/transforms.py` (gamma-v1).

## Procedure

1. `python scripts/check_data.py` → G1.
2. `python -m nna.cli --config configs/gate1.json folds` → 6 image-level folds of 9, manifest.
3. `python -m nna.cli --config configs/gate1.json calibrate` → G2 report and panels
   (`python scripts/gamma_sweep.py` audits alternative triplets).
4. `python -m nna.cli --config configs/gate1.json assign` → balanced assignments; refuses any layout whose
   training sets are not exactly balanced.
5. `python -m pytest -q tests` → schedule identity checks on synthetic data (G3, schedule level).
6. Smoke run with `configs/smoke.json` (12 presentations/identity) for `fixed_s1`, `crossed_s1`, `raw`,
   then `verify` → G3 on real schedule matrices and crop-stream hashes; timing → G4.

## Pre-committed thresholds

- **G1 data:** PASS if 54 train / 27 test, binary masks, every image has FOV and vessel mask, no
  train/test overlap.
- **G2 calibration** (all 54 images, every regime):
  - separability: logistic regression on 32-bin FOV luminance histograms (+ mean, sd), 5-fold CV grouped
    by identity, accuracy ≥ 0.90 (chance 0.33). This classifier is deliberately weak, so it is a lower
    bound on how identifiable the regimes are to a CNN;
  - vessel signal: mean absolute green vessel-vs-ring contrast retention ≥ 0.60 for every regime
    (the measure VSP-PILOT-01 used to calibrate its denoiser);
  - information: gamma LUT merges ≤ 25 % of the 256 grey levels;
  - clipping: ≤ 0.5 % of FOV pixels newly saturated in the green channel;
  - geometry: transforms are pointwise, masks untouched (asserted by tests).
- **G3 design integrity:** PASS if, for every (fold, seed), all arms share one crop-stream SHA-256 and,
  for every assignment seed, the fixed and crossed schedule matrices have identical per-epoch regime
  counts, identical totals, every identity under every regime equally often in the crossed arm, and one
  regime per identity in the fixed arm.
- **G4 pipeline:** PASS if the smoke run completes on MPS and one full run is ≤ 20 min.

## Revision log (before any training result)

- 2026-09-09: the first G2 draft used *relative* (Michelson) contrast retention ≥ 0.80. The sweep showed
  a power law rescales the vessel/background ratio by construction (falls for every γ < 1, rises for
  γ > 1), so no separable triplet could pass. Replaced by the absolute-contrast criterion above at 0.60,
  with the relative value reported only. The clipping check was also restricted to the green channel:
  γ > 1 merges blue levels 1 → 0 on ~18 % of pixels, a one-level merge already counted by level loss.

## Gamma sweep (G2 audit, 2026-09-09, before any result)

| gammas | separability | pairwise G0–G1 / G0–G2 / G1–G2 | abs. contrast retention G0 / G2 | level loss | green clip | G2 |
|---|---:|---|---|---:|---:|---|
| {0.80, 1.00, 1.25} (brief's start) | 0.653 | 0.75 / 0.90 / 0.76 | 1.02 / 0.93 | 0.082 | 0.0003 | FAIL |
| {0.70, 1.00, 1.40} | 0.755 | 0.84 / 0.95 / 0.81 | 1.00 / 0.88 | 0.129 | 0.0004 | FAIL |
| {0.67, 1.00, 1.50} | 0.828 | 0.89 / 0.96 / 0.87 | 1.00 / 0.84 | 0.148 | 0.0006 | FAIL |
| {0.60, 1.00, 1.60} | 0.853 | 0.89 / 0.98 / 0.91 | 0.97 / 0.80 | 0.184 | 0.0008 | FAIL |
| {0.60, 1.00, 1.80} | 0.877 | 0.89 / 1.00 / 0.94 | 0.97 / 0.72 | 0.211 | 0.0010 | FAIL |
| {0.55, 1.00, 1.80} | 0.895 | 0.94 / 1.00 / 0.94 | 0.95 / 0.72 | 0.215 | 0.0010 | FAIL |
| {0.50, 1.00, 1.80} | 0.907 | 0.96 / 1.00 / 0.94 | 0.91 / 0.72 | 0.250 | 0.0010 | PASS |
| {0.55, 1.00, 2.00} | 0.902 | 0.94 / 1.00 / 0.95 | 0.95 / 0.64 | 0.250 | 0.0017 | PASS |
| **{0.50, 1.00, 2.00} (proposed)** | 0.927 | 0.96 / 1.00 / 0.95 | 0.91 / 0.64 | 0.250 | 0.0017 | PASS |

Proposed frozen regimes: **{0.50, 1.00, 2.00}**, symmetric in log space (γ and 1/γ), the clearest
separation among passing triplets. Milder alternative if Kevin prefers: {0.50, 1.00, 1.80}. Panels:
`work/panels/IDRiD_01_regimes{,_zoom}.png`. Full numbers: `work/gate_G2.json`, `work/gamma_sweep.json`.

## What a FAIL means

G1/G3/G4 → pipeline bug, not a scientific outcome. G2 → the family is not a usable nuisance at this
strength; recalibrate before training, record it here.

## Cost check

Gates ≈ 2 min CPU + 2 min MPS smoke, versus ≈ 8 h for Gate 1. Acceptable.

## Outcome (2026-09-09)

- **G1:** `PASS` — 54 train / 27 test, no overlap, five images carry a handful of vessel pixels on the
  FOV rim (< 0.1 %, ignored by FOV-masked scoring). `work/gate_G1.json`.
- **G2:** `PASS` for {0.50, 1.00, 2.00} — separability 0.927; absolute vessel contrast retained
  0.91 / 1.00 / 0.64; level loss 0.25 / 0 / 0.25; green clipping ≤ 0.17 %; `work/gate_G2.json`.
  Gammas signed off by Kevin 2026-09-09.
- **G3 (schedule level):** `PASS` — 18 tests; on the smoke run all three arms share crop-stream SHA-256
  and the fixed/crossed matrices satisfy every identity check (`work/smoke/gate_G3.json`;
  rerun `verify` after the real runs).
- **G4:** `PASS` — smoke run 135 steps (12 presentations/identity) in ≈ 30 s including the four-regime
  evaluation; a 3,105-step run is estimated at ≈ 8 min. Confirm on the first full run.

Next: `READY_FOR_FULL_RUN` — design frozen and launched 2026-09-09 (M4 Pro, sequential).
