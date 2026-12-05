Source: nested-nuisance-assignment/AGENTS.md. **Owner:** Kevin · **Prepared:** 9 September 2026 · **Status:** design prepared and gated (G1–G4 pass);

## 4. Decision rule (pre-committed)

Primary endpoint: pooled paired image-level Dice, `crossed_s − fixed_s`, n = 54, three assignment seeds.

| Outcome | Label | Next |
|---|---|---|
| mean ≥ +0.002, CI excludes 0, every seed positive | `STRONG_SUPPORT` | Gate 2: training seeds 18, 19 (120 runs); then FIVES |
| mean > 0 but any condition above fails | `WEAK_INCONCLUSIVE` | add training seeds and one stronger safe severity; no grid |
| mean ≤ 0, CI includes 0 | `FALSIFIED_AT_THIS_SCALE` | one replication with a different transform family, then stop |
| CI excludes 0 below 0 | `CONTRADICTION` | investigate optimisation before theorising |

Report transformation cost, heterogeneity cost and crossed − matched common alongside, interpreted with
the matrix in `notes/research-canvas.md` § 8.

