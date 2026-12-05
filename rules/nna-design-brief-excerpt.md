Source: notes/research-canvas-original-2026-09-09.md (sections 18 and 19).

# 18. What effect size should we expect?

There is currently **no direct estimate** of:

\[
M(B)-M(A),
\]

because the original pilot never ran a true fully crossed appearance condition.

So this project should not pretend that the pilot establishes statistical power.

However, the existing results give a plausible scale.

The original same-test-input comparison found around:

\[
0.003-0.004
\]

Dice difference attributable to changing the training appearance mixture.

I would therefore regard:

\[
0.002-0.003
\]

mean Dice as a sensible **practical-interest range** for the first gate.

The final threshold should be frozen before the new results are observed.

The most important evidence will eventually be **the predicted scaling laws**, not whether one particular experiment gains 0.0027 or 0.0031 Dice.

---

# 19. Stage-one decision gate

### Strong support

Proceed if:

1. \(B>A\);
2. the mean difference is at least roughly 0.002–0.003 Dice;
3. the paired CI excludes zero;
4. the sign is consistent across assignment seeds.

---

### Weak/inconclusive

If:

\[
0<\Delta_{\mathrm{cross}}<0.002
\]

or the CI overlaps zero, run:

- additional training seeds;
- one stronger but still safe transformation severity.

Do not immediately launch a huge experiment grid.

---

### Falsification

If:

\[
A\approx B
\]

under multiple balanced assignments and sensible transformation strength, the central nesting hypothesis has little support on RETA.

One replication with a different controlled transform family would be justified.

If that also fails, stop this direction.

That is a useful negative result rather than a reason to invent a more complicated architecture.

---

