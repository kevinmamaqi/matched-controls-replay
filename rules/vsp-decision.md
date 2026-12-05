Source: vlm-selected-preprocessing/AGENTS.md. **Owner:** Kevin · **Prepared:** 8 September 2026 · **Status:** registered four-arm pilot complete on 2026-09-08 with label **STOP** (vlm ≈ shuffled, both below fixed and raw);

## 4. Decision rule (pre-committed)

Primary endpoint: paired image-level Dice, `vlm − shuffled`, n = 54.

| Outcome | Label |
|---|---|
| CI excludes 0 and mean Δ ≥ +0.005 | `CONTINUE` → replicate with seeds 17/18/19, then a second dataset |
| CI includes 0 and \|Δ\| < 0.005 | `STOP` for the image-specific-selection claim; report the 4-arm table as a clean negative |
| anything else | `INCONCLUSIVE` → add seeds before any interpretation |

`vlm − fixed`, `vlm − raw`, `fixed − raw`, and `shuffled − raw` are reported alongside and interpreted
with the table in `notes/deep-research/vlm-preprocessing-reta-2026-09-08.md` § "What the possible
results would actually mean".

