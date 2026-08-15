# Archived analysis — August 2026

A completed pre-registered analysis, superseded by the Stage 0–3 work in the
repository root. Kept, not deleted: its results are real, its failure mode is
instructive, and removing a negative result because a later design looked better
is the sort of thing pre-registration exists to prevent.

## What it asked

Governed by [`../analysis-plan-v0.2-FROZEN.md`](../analysis-plan-v0.2-FROZEN.md).

**Hypothesis A.** Among SC=1 pairs in the 11 patients with a localised SOZ, are
*boundary* pairs (exactly one endpoint in the SOZ, decision D-001) more often
EC=1 than 0-SOZ pairs?

**Hypothesis C.** Among unilateral-SOZ pairs measurable in both directions, when
the two directions disagree, does the responding direction run SOZ → non-SOZ?

**Hypothesis B.** Measurement reliability, including a κ ≥ 0.6 pooling gate.

## What it found

| | primary test | result |
|---|---|---|
| A | geometry-constrained permutation, 10,000 draws | statistic +0.058, **p = 0.152** |
| C | binomial GLMM, patient random effect | 0.583, **CI95 [0.479, 0.681]** |
| C | within-patient permutation | 0.532, **p = 0.656** |
| B | between-polarity κ | 0.580 (gate failed) |

Both confirmatory hypotheses negative. Sensitivity analyses agreed (A with pooled
EC: p = 0.301).

## Why it is worth keeping

**The naive versions were both positive.** Hypothesis A's naive permutation gave
p = 0.035 and its GLMM an odds ratio of 2.29 [1.95, 2.69]; hypothesis C's pooled
binomial gave p = 5.9e-07. An unregistered version of this project would have
reported two findings. The permutation null for A sits at **+0.027, not zero** —
spatially clustered SOZ labels produce a positive boundary-vs-0-SOZ difference on
their own — and C's pooled result came almost entirely from one patient (sub-05
supplied 43% of discordant pairs at 97.5% outflow).

**The diagnosis produced the current project.** The frozen plan's §0 framed A as
openness — *do structurally connected pairs respond?* — while §3 operationalised
it as SOZ modulation of openness. Those are different questions. The first is
strongly true (13/13 patients); the second is a second-order effect, confounded
with inter-electrode distance, and below this measurement's resolution.

## Two defects, both documented

**BUG-C-001** — the first C confirmatory run computed nothing (`p = nan`). The
directional unit was keyed on the stimulus pair, which carries a fixed SOZ label,
so no unit could hold both directions. Its synthetic validation passed because
the fixture shared the same wrong model. Fixed, re-run with approval, recorded in
[`../DECISIONS.md`](../DECISIONS.md).

**SEEG detector** — this analysis applied the ECoG rule (negative peaks only) to
all patients. The source paper and code accept a negative *or positive* early
sharp potential for SEEG, which is 8 of 13 patients. Corrected afterwards; see
[`../AUTO-DECISIONS.md`](../AUTO-DECISIONS.md) A-013. Cohort between-polarity κ
rises from 0.580 to 0.604 with the fix, meaning the gate failure that forced a
methodological decision here was partly an artefact.

**These results were not recomputed after either fix.** Re-running a superseded
analysis to see whether its answer changes is precisely what the pre-registration
prohibited. They are archived as they were produced, with the defects stated.

## Contents

| file | |
|---|---|
| `04_hypothesis_A.py` | permutation, GLMM, blinding enforcement, confirmatory STOP |
| `05_hypothesis_C.py` | directional analysis, within-patient permutation, baseline |
| `test_geometry_permutation.py` | tests for the geometry-constrained null (D-003) |

Outputs and preserved run logs remain under `results/` and `results/logs/`
(`04_hypothesis_A_*`, `05_hypothesis_C_*`). The statistical machinery itself is
still in `src/streef/statistics.py`.
