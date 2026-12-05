# Gate spec — VSP-PILOT-01

> Define BEFORE any expensive compute. Thresholds here are pre-committed.

## Gate purpose

Cheaply establish (a) that the data and pipeline are sound and (b) that the VLM's per-image decisions
are heterogeneous enough for the SHUFFLED control to differ from the VLM arm.

## Gate type

`data-integrity` + `feasibility` + `shortcut-probe` (degenerate-controller probe)

## Inputs (already available — no training)

- 54 RETA training images at 1024×1024 with public vessel and FOV masks
  (`data/train/{img,vessel,mask}`; SHA-256 recorded in `work/data_manifest.json`).
- The frozen prompt (`vsp/controller.py`, `prompt_version=v1`) and recipe menu (`vsp/recipes.py`, `v1`).

## Procedure (cheap: CPU / single-seed / subset)

1. `python -m vsp.cli folds` → 5 image-level folds, sizes 11/11/11/11/10, manifest with hashes.
2. `python -m pytest -q tests` → recipes preserve shape/dtype/outside-FOV pixels; metrics sane;
   tiny end-to-end training on synthetic data completes.
3. `python -m vsp.cli vlm` → one request per image, stored once, never regenerated.
4. `python -m vsp.cli assign` → recipe counts and the shuffled permutation's fixed-point count.
5. Smoke-train one real fold for ~60 steps to measure step time and confirm MPS works.

## Pre-committed pass/fail thresholds (numeric, fixed now)

- **G1 data:** PASS if 54 images, all masks binary, every image has a FOV and vessel mask, and no
  image ID appears in the test split. FAIL otherwise.
- **G2 controller validity:** PASS if 54/54 responses parse to a recipe in {R0..R5} with no refusal.
  FAIL if any image cannot be decided after one retry.
- **G3 controller heterogeneity:** PASS if the most frequent recipe covers ≤ 40/54 images (≤ 75 %)
  **and** at least 3 distinct recipes are used. FAIL otherwise.
- **G4 pipeline:** PASS if the smoke run completes on MPS and one full-budget run is ≤ 20 minutes.

## What a FAIL means for the branch

- G1/G2/G4 FAIL → fix the pipeline; not a scientific outcome.
- G3 FAIL → the VLM sees RETA as homogeneous. Record it as a negative finding (`negative_result.md`),
  still train RAW / FIXED / VLM for the descriptive comparison, but do **not** claim anything about
  image-specific selection; the branch is `DOWNGRADED` to "VLM ≈ fixed preprocessing".

## Cost check

- gate cost: ~10 minutes + ~$1 — versus full-run cost of ~20 U-Net runs. Acceptable.

## Outcome

- **G1 data:** `PASS` (2026-09-08) — 54 train / 27 test, all masks binary, no train/test overlap; five images
  carry 2–24 vessel pixels on the FOV rim (< 0.1 % of vessel pixels, ignored by FOV-masked scoring). `work/gate_G1.json`.
- **G4 pipeline:** `PASS` (2026-09-08) — MPS smoke run 60 steps in ~13 s; a 3,000-step run is ~8 min, well under 20.
- **G2 controller validity:** `PASS` (2026-09-08) — 54/54 valid decisions from `openai/gpt-5.6-luna` (one transient TLS failure on IDRiD_47, succeeded on rerun); prompt v1, all responses inside the menu.
  Tokens: 100,656 prompt / 21,064 completion for the whole set.
- **G3 controller heterogeneity:** `FAIL` on the distinct-recipe criterion, `PASS` on dominance (2026-09-08) —
  recipe counts R3 = 35, R1 = 19, no other recipe used (R0 identity never chosen). Top recipe 35/54 ≤ 40 ✓;
  distinct recipes 2 < 3 ✗. Quality fields are near-uniform (contrast "low" on 53/54, illumination an issue on
  54/54, confidence 0.84–0.91). Consequence per the pre-committed rule: the branch is `DOWNGRADED`. The
  `vlm` and `shuffled` arms are still trained (cheap, descriptive); the shuffled permutation swaps recipes on
  38 of 54 images (16 fixed points, the minimum for a 35/19 split). Any `vlm − shuffled` result is reported as
  hypothesis-generating, not as a confirmatory test of image-specific selection.
- **G3 replication (not part of the registered design, 2026-09-08):** the same prompt through `gpt-5.6-terra`
  and `gpt-5.6-sol` gives 3 distinct recipes each (Terra: R1 24, R3 29, R5 1; Sol: R1 22, R3 13, R5 19), so both
  would pass G3 on paper, but cross-model agreement on recipe_id is at chance (kappa −0.05 to 0.19; all three agree
  on 11/54 images). The recipe a fundus image "needs" is therefore not a stable property of the image under this
  prompt; it is a property of the model. `work/reports/controller_comparison.md`.
