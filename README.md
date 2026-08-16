# STReEF: does a structural connection carry an evoked response?

Diffusion imaging says two pieces of cortex are wired together. Single-pulse
electrical stimulation asks the tissue directly. This repository puts the two
side by side in the same 13 patients.

The question, as plainly as it can be put:

> **P(EC = 1 | SC = 1) > P(EC = 1 | SC = 0)?**
> If DWI says there is a pathway, does stimulating one end actually produce a
> response at the other?

**Data:** [STReEF — OpenNeuro ds005448](https://openneuro.org/datasets/ds005448)
(UMC Utrecht RESPect; 13 patients, 5 ECoG / 8 SEEG, ages 10–50). Not
redistributed here.

**SPES-derived effective connectivity is not spontaneous seizure propagation.**
Nothing here licenses a claim about how seizures spread.

---

## Where the question comes from

Jeong et al. define a "seizure-associated network" as the nodes **structurally**
connected to the seizure onset zone. That uses a structural connection as
evidence of electrophysiological communication without measuring whether the
pathway conducts. STReEF can measure it, because the same patients have DWI
tractography and raw SPES.

Jelsma et al. 2025 already compared the two networks and found them related but
not identical (median Jaccard 0.25). This project starts by reproducing that,
then asks the edge-level question their network-level comparison implies, and
finally points it at Jeong's specific assumption.

```
Stage 0   reproduce Jelsma et al. from the published SC/EC matrices
   ↓
Stage 1   rebuild EC from raw SPES, independently
   ↓
Stage 2   P(EC=1|SC=1) vs P(EC=1|SC=0), per patient        ← primary
   ↓
Stage 3   the same comparison restricted to SOZ ↔ non-SOZ  ← Jeong's assumption
          …and is the SOZ boundary any different?
```

---

## Results

### Stage 0 — reproducing Jelsma et al. 2025

Computed from the authors' published derivatives only.

| | this repository | Jelsma et al. 2025 |
|---|---|---|
| median Jaccard index | **0.252** (IQR 0.213–0.284) | 0.25 (IQR 0.20–0.29) |
| median expected Jaccard | **0.103** (IQR 0.072–0.163) | 0.1 (IQR 0.07–0.17) |
| Jaccard above chance | 13/13 patients | — |
| SC–EC degree ρ > 0, significant | 10/13 | 9/13 |
| SC–EC betweenness | 3/13 | "not consistent" |
| group model β (degree, + node proximity) | **0.119**, CI [0.028, 0.210], t = 2.57, p = 0.010 | 0.13, CI [0.04, 0.21], t(852) = 2.79, p = 0.0054 |
| total nodes | **857** | df 852 + 5 parameters ✓ |
| SOZ as predictor | p = 0.32, n.s. | not significant |
| VEA as predictor | p = 0.33, n.s. | not significant |

Close enough to call the reproduction successful. The two small gaps — one extra
patient reaching significance on degree, β 0.119 vs 0.13 — are consistent with
estimator differences between `statsmodels` and the authors' R multilevel fit.

### Stage 1 — rebuilding EC from raw signal

| | |
|---|---|
| Runs validated | 18 / 18 |
| Custom reader vs MNE | max disagreement 4.6e-13 µV |
| Channel chain, sub-01 | 133 vhdr → 112 analysis-type → 104 nodes |
| Trials | 6,654 total, 474 excluded (7.1%), each with a recorded reason |
| sub-01 N1s | 893, median latency **29.3 ms**, median amplitude −307 µV |
| Agreement with `N1sChecked` on its manually checked subset | **0.982** (708 cells) |

The 29.3 ms median and the 708 checked cells match values recorded independently
in the pre-registered audit.

**Measurement QC (formerly "hypothesis B").** Reported, not used as a gate:

| | |
|---|---|
| detection rate, cohort | 19.1% of 44,668 scored cells |
| between-polarity Cohen κ | **0.604** |
| test–retest κ (sub-08, 22 min apart) | 0.461 |
| split-half amplitude r | 0.947 |
| within-polarity all-or-nothing | 17.5% of responsive units |

For context, reported inter-reviewer agreement on CCEP presence is around 0.6, so
the automatic measurement is roughly as repeatable as a human reader. That is a
real limit on how small an effect this data can resolve, and it is why the
primary result is a direction counted across patients rather than a small effect
size squeezed out of pooled edges.

### Stage 2 — the primary result

`P(EC=1 | SC=1)` vs `P(EC=1 | SC=0)`, computed per patient, 13 patients.

| | |
|---|---|
| patients with Δ > 0 | **13 / 13** |
| median Δ | **+0.287** (IQR +0.236 to +0.484) |
| range | +0.082 to +0.597 |
| sign test | **p = 0.00024** |

**A structural connection is more often electrically expressed than a
non-connection, in every patient.**

**About half of that is distance.** SC=1 pairs sit a median **16 mm closer**
together (28.0 vs 44.2 mm) and evoked responses fall off steeply with distance,
so the raw Δ overstates the structural effect. Matched on distance:

| distance | P(EC=1 \| SC=1) | P(EC=1 \| SC=0) | Δ | patients + |
|---|---|---|---|---|
| 0–15 mm | 0.855 | 0.839 | +0.016 | 8/13 |
| 15–25 mm | 0.714 | 0.579 | **+0.135** | 8/13 |
| 25–35 mm | 0.413 | 0.279 | **+0.134** | 9/12 |
| 35–50 mm | 0.221 | 0.108 | **+0.113** | 7/10 |
| 50 mm + | 0.062 | 0.042 | +0.021 | 3/10 |

The effect survives distance matching but shrinks to roughly +0.13, and lives in
the 15–50 mm range. Below 15 mm almost everything responds (ceiling); beyond
50 mm almost nothing does (floor). **The honest headline is the stratified
number, not +0.287.**

One caveat that belongs next to the result: Δ correlates *negatively* with how
many SC=1 pairs a patient has (Spearman ρ = −0.56, p = 0.046). Better-sampled
patients show smaller effects, which is what noisy small-sample estimates look
like.

### Stage 3 — Jeong's assumption, and whether the SOZ is special

Restricted to SOZ ↔ non-SOZ relationships in the 11 patients with a localised SOZ:

| | |
|---|---|
| patients with Δ > 0 | **11 / 11** |
| median Δ | **+0.274** (IQR +0.138 to +0.438) |
| sign test | **p = 0.00098** |

So Jeong's operational assumption holds: an electrode that DWI links to the SOZ
is more often electrophysiologically connected to it than one DWI does not link.

But the SOZ is **not special**:

| | |
|---|---|
| median Δ at the SOZ boundary | +0.274 |
| median Δ over all pairs | +0.279 |
| median paired difference | **+0.002** |
| patients where SOZ boundary > overall | 6 / 11 |
| sign test | **p = 1.00** |

**Structure predicts evoked response near the SOZ exactly as well as it does
anywhere else in the brain.** Jeong's premise is supported, but as an instance of
a general property of cortex rather than anything specific to the epileptogenic
network. That is consistent with Jelsma et al. finding SOZ a non-significant
predictor in their group model, and with this project's own earlier, more
elaborate analysis (below).

### Replication on independently derived EC

Everything above uses the authors' published EC, so Stage 0 and Stage 2 rest on
the same input. Re-running Stages 2 and 3 on the EC this pipeline builds from raw
signal (`--ec-source recomputed`) reproduces every conclusion:

| | published EC | recomputed EC |
|---|---|---|
| Stage 2, patients with Δ > 0 | 13 / 13 | **13 / 13** |
| Stage 2, median Δ | +0.287 | +0.246 |
| Stage 3, patients with Δ > 0 | 11 / 11 | **11 / 11** |
| Stage 3, median Δ | +0.274 | +0.213 |
| SOZ boundary vs rest, paired difference | +0.002 (6/11, p = 1.0) | −0.026 (5/11, p = 1.0) |

The recomputed effects are slightly smaller, which is expected: the published EC
was visually curated and ours is raw detector output.

---

## Figures

| | |
|---|---|
| `figures/stage0/fig1_jelsma_reproduction.png` | SC ∩ EC overlap vs chance; topology agreement |
| `figures/stage1/fig2_raw_to_ccep.png` | one pulse → epoch → adjusted CAR → N1 → distribution |
| `figures/stage23/fig3_primary_published.png` | per-patient SC=0 → SC=1; distance-matched; Δ vs sampling |
| `figures/stage23/fig4_soz_published.png` | SOZ-boundary result; SOZ boundary vs rest of brain |

---

## Repository structure

Every file, and what it is for.

### `src/streef/` — the library

| module | responsibility |
|---|---|
| `config.py` | every fixed constant, each traced to the paper, the authors' code, or BIDS metadata |
| `io.py` | dataset discovery, BIDS layout, MNE as the canonical reader |
| `raw_reader.py` | a minimal independent BrainVision reader, existing **only** to cross-check MNE |
| `channel_mapping.py` | the vhdr → channels.tsv → `ch_select` identity chain; name-based, hard errors only |
| `events.py` | SPES timing from integer samples, polarity, trial inclusion and exclusion reasons |
| `preprocessing.py` | epoching, signal QC, the adjusted common average reference |
| `ccep.py` | `peakfinder` port, N1 detection, EC matrix construction |
| `pipeline.py` | per-run orchestration: raw file in, detections out. No per-subject code paths |
| `reliability.py` | measurement repeatability, reported as QC |
| `network.py` | Stage 0: Jaccard, expected Jaccard, degree, betweenness, group model |
| `expression.py` | Stages 2–3: per-patient `P(EC\|SC)` contrasts, distance stratification |
| `plotting.py` | QC and result figures |

### `scripts/` — the runnable analysis, in order

| script | what it does |
|---|---|
| `00_reproduce_jelsma.py` | Stage 0: reproduce the published paper from its own derivatives |
| `01_validate_data.py` | header, reader, channel-mapping and event validation across all 18 runs |
| `02_build_ccep_sub01.py` | Stage 1: full raw → CCEP → N1 chain on one subject, with QC figures |
| `03_measurement_qc.py` | cohort preprocessing + measurement repeatability |
| `04_structural_expression.py` | Stages 2–3: the primary result and the SOZ comparison |
| `run_all.py` | runs the above in order |
| `_bootstrap.py` | shared import path, logging, and run manifests (git commit, versions, timestamp) |

### `tests/` — 102 tests

| file | what it guards |
|---|---|
| `synth_brainvision.py` | generates the synthetic BrainVision suite (not a test itself) |
| `test_reader.py` | byte-level sample access; includes the must-fail corruption case |
| `test_channel_mapping.py` | the three-tier identity chain, separately from reader validation |
| `test_timing.py` | the 2048 Hz convention and every window offset |
| `test_epoching.py` | boundary handling, artefact exclusion, adjusted CAR |
| `test_ccep.py` | `peakfinder`, N1 detection against planted synthetic responses |
| `test_network.py` | Stage 0 formulas, and reproduction of the published Jaccard values |
| `test_expression.py` | Stages 2–3, including a guard that the unit of analysis stays the patient |
| `conftest.py` | fixtures; dataset-backed tests skip cleanly without `STREEF_ROOT` |

### `docs/`

| file | contents |
|---|---|
| `RESULTS.md` | every result with its method context, limitations and claim boundaries; readable standalone |
| `methods.md` | implementation-level description of each pipeline stage |
| `implementation-notes.md` | judgement calls where the paper or code was ambiguous, with the reason and the possible consequence of each |

### `figures/`, `results/`

Committed outputs, so the repository can be read without downloading 45 GB.
`results/cohort/` and `results/logs/` are regenerable and therefore ignored.

### `archive/`

The previous, superseded analysis and the pre-registration trail behind it.
Not needed to run or understand anything above — see
[`archive/README.md`](archive/README.md).

## Installation and data

```bash
pip install -r requirements.txt
```

```bash
export STREEF_ROOT="/path/to/07.STReEF"
```

Python ≥ 3.11; developed against MNE 1.12.1, NumPy 2.4, SciPy 1.17, pandas 3.0,
statsmodels 0.14, networkx 3.6. Raw data is read-only and never copied into the
repository.

## Reproduction

```bash
pytest tests -q
```

```bash
python scripts/00_reproduce_jelsma.py
```

```bash
python scripts/01_validate_data.py
```

```bash
python scripts/02_build_ccep_sub01.py
```

```bash
python scripts/03_measurement_qc.py
```

```bash
python scripts/04_structural_expression.py
```

`--ec-source recomputed` runs Stages 2 and 3 on the EC this pipeline derives from
raw signal instead of the published matrices, as an independent replication.

## Validation

Tests split into synthetic (run anywhere) and dataset-backed (skipped without
`STREEF_ROOT`). The synthetic BrainVision suite plants values encoding their own
address, so a misread reports *how* it is wrong; one case,
`bigendian-MUSTFAIL`, is deliberately corrupt and must fail, because a suite in
which everything passes has not shown it can fail.

Channel mapping is validated separately from reader cross-validation: MNE and
the custom reader both take channel order from the same header, so a mapping bug
moves both together and they agree on the wrong electrode.

## Limitations

- SPES is a surrogate stimulus; spontaneous seizure propagation is not observed.
- Roughly half the raw Stage 2 effect is inter-electrode distance.
- The measurement itself is only moderately repeatable (κ = 0.58 between
  polarities, 21% direction discordance), which limits how small an effect is
  resolvable.
- Per-patient Δ shrinks with better sampling (ρ = −0.56), so small-n patients
  inflate the median.
- The published EC is a **curated** product: rebuilding it from the visually
  checked labels reproduces it bit-identically for sub-01, sub-08 and sub-12, so
  a raw detector cannot match it exactly by construction.
- Structural connectivity is thresholded streamline density (> 0.1), inheriting
  every known limitation of tractography.
- Sleep/wake state and stimulus pair are confounded in this dataset; exactly one
  stimulus pair is shared across states.
- Hardware low-pass at 468 Hz excludes fast ripples.
- Responses earlier than ~9.8 ms fall inside the stimulation-artefact window.

## Claim boundaries

*Structural connectivity is associated with a higher probability of a
SPES-evoked response, and this association is not specific to the seizure onset
zone.*

Not: *seizures propagate along these tracts.* Not: *DWI predicts which
connections matter clinically.*

## A previous, more elaborate version of this project

`archive/prior-analysis/` holds a completed pre-registered analysis that
asked a different question: whether, **among** structurally connected pairs, SOZ
involvement further raised the response rate, plus a directional variant. Both
were negative (spatially constrained permutation p = 0.152; directional GLMM
CI [0.479, 0.681]).

It is kept because it is informative in two ways. First, the naive versions of
both tests were positive — p = 0.035 and p = 5.9e-07 — and only the analyses
that respected patient clustering were negative; the pre-registration is what
separated them. Second, diagnosing *why* it came out flat is what produced this
project: the hypothesis had drifted from the question. The narrative asked
whether structural connections are open, and the model tested whether the SOZ
makes already-open connections more open — a second-order effect, confounded
with geometry, and too small to resolve with this measurement.

**It also ran with a detector defect.** That analysis applied the ECoG rule
(negative peaks only) to all patients, whereas the source paper and code accept a
negative *or positive* early sharp potential for SEEG — 8 of the 13 patients.
Fixing it raised agreement with the published EC substantially for those
patients (sub-11 κ 0.488 → 0.814; sub-12 0.387 → 0.691; sub-13 0.463 → 0.641)
and raised cohort between-polarity κ from 0.580 to **0.604**.

That last number is worth stating plainly: the polarity gate "failure" that
forced a methodological decision in the archived analysis was partly an artefact
of the bug. With the corrected detector it would have passed. The archived
results were **not** recomputed — the project had already moved to the question
above, and re-running a superseded analysis to see whether its answer changes is
exactly the practice its pre-registration existed to prevent. The defect is
recorded here so nobody reads those numbers as final.

Full record: `archive/planning/DECISIONS.md` (D-001 to D-003, BUG-C-001) and
`docs/implementation-notes.md`.
