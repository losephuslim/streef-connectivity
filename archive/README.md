# Archive

Nothing in this folder is needed to run or understand the current analysis. It is
kept because it is the record of how the current analysis came to be, and because
deleting a completed negative result is the wrong instinct.

Start at [`../README.md`](../README.md). Come here only if you want the history.

---

## `prior-analysis/` — a completed, superseded analysis

A pre-registered analysis of the same data that asked a **different, second-order
question**: whether, *among* structurally connected pairs, SOZ involvement
further raised the response rate (hypothesis A), plus a directional variant
(hypothesis C). Both were negative.

| | primary test | naive version |
|---|---|---|
| A | spatially constrained permutation, statistic +0.058, **p = 0.152** | p = 0.035; GLMM OR 2.29 [1.95, 2.69] |
| C | GLMM with patient random effect, 0.583, **CI95 [0.479, 0.681]**; within-patient permutation p = 0.656 | pooled binomial p = 5.9 × 10⁻⁷ |

Two things make it worth keeping.

**The naive versions were positive and wrong.** The permutation null for A sits at
+0.027, not zero — spatially clustered SOZ labels alone produce a positive
boundary-vs-non-boundary difference. C's pooled result came almost entirely from
one patient (43% of discordant pairs, 97.5% one-directional). Pre-registering the
clustering-aware test is what separated the two answers.

**Diagnosing why it came out flat produced the current project.** The hypothesis
had drifted from the question: the narrative asked whether structural connections
are open, while the model tested whether the SOZ makes already-open connections
*more* open. The first turned out to be strongly true (13/13 patients); the second
is confounded with geometry and below the resolution of a measurement with
κ = 0.58.

It also ran with a detector defect — the ECoG rule (negative peaks only) applied
to all patients, where the paper and the original code accept a negative **or
positive** early sharp potential for SEEG, i.e. 8 of 13 patients. The archived
results were deliberately **not** recomputed after the fix: re-running a
superseded analysis to see whether its answer improves is exactly what
pre-registration exists to prevent.

```
04_hypothesis_A.py            structural-edge expression, SOZ contrast
05_hypothesis_C.py            directional asymmetry
statistics.py                 permutation, GLMM, directional machinery
test_statistics.py            tests for the above
test_geometry_permutation.py  tests for the geometry-constrained permutation
results/                      the confirmatory outputs and readiness reports
```

These scripts import `streef.statistics`, which now lives here rather than in
`src/`, so they are **not runnable in place** without putting it back on the path.
That is intentional: they are a record, not a maintained code path.

## `planning/` — the pre-registration trail

```
analysis-plan-v0.1.md             first draft
analysis-plan-v0.2-FROZEN.md      the frozen pre-registration
NEXT-STEP-layer1.md               the learning plan for the file-reading layer
DECISIONS.md                      D-001 … D-003, BUG-C-001
```

`DECISIONS.md` is the most useful file here. It records each methodological choice
with the options considered, the cost accepted, and — for D-003 — the measurements
that led to rejecting a proposed alternative. `BUG-C-001` documents a software
defect found *after* a confirmatory run, and the preserve → document → report →
approve sequence followed in response.

## `audit/` — the pre-analysis feasibility audit

Run before any hypothesis was frozen, to check the dataset could actually falsify
them. It caught four things that would otherwise have become findings:

- sleep/wake state and stimulus pair are fully confounded (exactly one shared pair)
- the channel-selection rule is not deterministically recoverable from public
  metadata (SEEG: 85/1,057 mismatches), so the derivative's `ch_select` is adopted
- stimulation is 5 + 5 with opposite polarities, not 10 identical repeats
- visual labels cover only 6–21% of channel × pair cells and are detector-biased

Its denominators are reproduced exactly by the current pipeline, which is a useful
independent check on the channel mapping.

## `CLAUDE.md` — the AI working agreement

Rules governing how this repository was built with Claude Code: what required a
human decision, what was blinded until its analysis, and where the confirmatory
runs had to stop. It applied to the archived analysis.

Moving it back to the repository root would make Claude Code follow it again in
future sessions; it lives here because it is not part of the science.
