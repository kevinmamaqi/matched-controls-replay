# Experiment spec — VSP-PILOT-01

> The FROZEN design. After sign-off, no changes without opening a NEW config file and branch.

## Claim this serves

See `idea_card.md`. Primary endpoint: paired image-level Dice, `vlm − shuffled`.

## Hypothesis & control

- H1: `vlm > shuffled` · H0: equal · control: SHUFFLED-VLM (recipe multiset preserved, images permuted)
- Pass signature: bootstrap 95 % CI excludes 0 and mean ΔDice ≥ +0.005.
- Secondary: `vlm − fixed`, `vlm − raw`, `fixed − raw`, `shuffled − raw` on Dice, AUPR, clDice.

## Design matrix

| Axis | Values |
|---|---|
| Segmentation model | 2-D U-Net, base 16 channels, depth 4, BN+ReLU (~1.9 M params) |
| Conditions | raw (R0), fixed (R1 CLAHE), shuffled, vlm |
| Folds | 5 image-level folds, seed 20260908, sizes 11/11/11/11/10 |
| Seeds | 17 (pilot); 17/18/19 for replication if the pilot passes |
| Steps / batch / crop | 3,000 / 4 / 512×512 |
| Optimiser | AdamW lr 1e-3, wd 1e-4, OneCycle (10 % warm-up) |
| Loss | FOV-masked BCE + soft Dice |
| Augmentation | 8 dihedral transforms only; **no photometric augmentation** |
| Threshold | fixed 0.5 (Dice, clDice); AUPR threshold-free |
| **Run count** | **4 × 5 × 1 = 20** (pilot) |

## VLM controller (frozen)

- Model `openai/gpt-5.6-luna` (`POST /v1/chat/completions`,
  `reasoning_effort = high`, `response_format = json_object`, no `temperature`/`top_p`: Luna rejects them).
  JSON is validated locally against the schema (recipe enum, quality enums); one retry on invalid JSON.
  Requests run in parallel (8 in flight) and each response is written to disk as soon as it returns.
- Controller change log: the design of 2026-09-08 named `claude-opus-5` (Anthropic API, structured
  output). Before any decision was generated, Kevin chose `openai/gpt-5.6-luna` instead. The Anthropic backend is kept in the code as a second controller for replication.
- Input: the RETA 1024×1024 JPEG bytes exactly as released, one image per request.
- Prompt version `v1` (SHA-256 recorded per decision). The prompt does not mention RETA, masks, or
  segmentation scores. Identity (R0) is explicitly allowed.
- Decisions are generated once, stored under `work/vlm/<id>.json` with raw text, parsed JSON, usage,
  response id, and hashes, and never regenerated. Failures are not persisted as decisions.

## Recipe menu (version v1, parameters frozen in `vsp/recipes.py`)

R0 identity · R1 CLAHE(L, clip 2.0, 8×8) · R2 local contrast (unsharp on L, σ 20, amount 1.5) ·
R3 illumination flattening (σ 60) + gamma to median 0.45 (γ ∈ [0.7, 1.4]) · R4 NL-means (h 1, edge-preserving; calibrated on IDRiD_01 before any result, see `vsp/recipes.py`) + CLAHE ·
R5 unsharp (σ 1.0, amount 0.7) + CLAHE. All preserve size and coordinates; pixels outside the FOV are
copied through.

## Datasets & split policy (leakage-free)

- Only the 54 public labelled RETA training images are used. The 27 official test images (hidden
  vessel masks) are not touched by this pilot.
- Preprocessing is per image and needs no fitted statistics, so nothing is fitted on held-out images.
- Every image is preprocessed by its own condition's recipe both when it trains and when it is scored.
- The final checkpoint is scored; no early stopping or checkpoint selection on the held-out fold.
- Threshold is fixed at 0.5 and never tuned.

## Metrics

Dice, AUPR, clDice (skeletonize-based), sensitivity, specificity, all inside the RETA FOV mask, on the
full 1024×1024 prediction (single forward pass, no tiling).

## Statistics

Unit = image (n = 54). Per-image score = mean over seeds of its out-of-fold score. Paired deltas;
bootstrap CI with 10,000 resamples, seed 20260908; two-sided sign-flip permutation p with the same
resample count. No pixel-level significance claims.

## Determinism

Folds, shuffle, crop stream, and model init are seeded. The crop/augmentation stream depends on
(fold, seed) only, so all four arms see identical crop coordinates in identical order. MPS kernels are
not bit-deterministic; seeds are recorded and replication uses more seeds rather than claiming
bitwise reproducibility.

## Outputs (immutable)

`work/runs/<condition>/fold<k>/seed<s>/{banner.json,train_log.jsonl,metrics.json,probs/,summary.json}`
→ `work/reports/{summary.md,summary.json,per_image.csv}` → `paper/RESULTS_VSP-PILOT-01_<date>.md`.

## Frozen?

`YES — design frozen 2026-09-08 (configs/default.json). Step budget confirmed by the smoke timing,
not by any metric.`
