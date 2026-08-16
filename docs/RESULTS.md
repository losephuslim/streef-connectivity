# STReEF — results summary (self-contained handoff)

Status: analysis complete, 2026-08-16. All numbers below are computed, not
estimated. Code: 102 passing tests. Data is not redistributed.

---

## 1. Question and data

**Question.** Diffusion imaging (DWI tractography) says two cortical sites are
structurally connected. Does stimulating one actually evoke a response at the
other?

```
P(EC = 1 | SC = 1)  >  P(EC = 1 | SC = 0) ?
```

- **SC** = binary structural connectivity, DWI tractography between electrode
  contact areas, edge when streamline density > 0.1.
- **EC** = binary effective connectivity, single-pulse electrical stimulation
  (SPES) → cortico-cortical evoked potential (CCEP), edge when an N1 is detected.

**Dataset.** STReEF, OpenNeuro `ds005448` (UMC Utrecht RESPect). 13 patients,
5 ECoG / 8 SEEG, ages 10–50, 18 recording runs, 857 analysis nodes total,
45 GB raw. Same patients have both DWI and raw SPES — that pairing is what makes
the question answerable.

**Motivating gap.** Jeong et al. 2026 define a "seizure-associated network" as
the nodes *structurally* connected to the seizure onset zone (SOZ), i.e. they use
structural connection as evidence of electrophysiological communication without
measuring whether the pathway conducts.

**Prior work being extended.** Jelsma, Zijlmans, Heijink, Hoefnagels, Raemaekers,
Otte, van Klink & van Blooijs (2025), *NeuroImage: Reports* 5(3):100274, using
this dataset. Public code: `github.com/UMCU-EpiLAB/umcuEpi_CCEP_DTI`.

---

## 2. Stage 0 — reproduction of Jelsma et al. 2025

Computed from the authors' published SC/EC derivative matrices only (no raw
signal), using their equations 1.1–1.7.

| quantity | this work | published |
|---|---|---|
| median Jaccard index | **0.252** (IQR 0.213–0.284) | 0.25 (IQR 0.20–0.29) |
| median expected Jaccard | **0.103** (IQR 0.072–0.163) | 0.1 (IQR 0.07–0.17) |
| Jaccard above chance | 13/13 patients | — |
| SC–EC **degree** Spearman ρ>0 & p<0.05 | **10/13** | 9/13 |
| SC–EC **betweenness** ρ>0 & p<0.05 | **3/13** | "not consistent" |
| group multilevel β (SC degree ~ EC degree + node proximity + (1\|patient)) | **0.119**, CI95 [0.028, 0.210], t = 2.57, p = 0.010 | 0.13, CI95 [0.04, 0.21], t(852) = 2.79, p = 0.0054 |
| ICC (intercept-only) | 0.372 | — |
| total nodes | **857** | df 852 + 5 params = 857 ✓ |
| SOZ as predictor | β = −1.01, **p = 0.32** | not significant |
| VEA as predictor | β = +0.034, **p = 0.33** | not significant |
| node proximity | β = −0.189, p = 0.0003 | (significant spatial covariate) |

**Verdict: reproduction successful.** Residual gaps (10/13 vs 9/13 on degree;
β 0.119 vs 0.13) are consistent with estimator differences between `statsmodels`
MixedLM and the authors' R multilevel fit. Node count matching the paper's
implied degrees of freedom exactly confirms identical montage handling.

*Note on one paper/code discrepancy:* paper eq. 1.3 defines density as
`ΣA / (N(N−1))`; the authors' `jaccard.m` uses `N·N`. Both computed — median
expected Jaccard 0.103 vs 0.101, indistinguishable at published precision.

---

## 3. Stage 1 — EC rebuilt from raw signal

Full pipeline reimplemented from raw BrainVision: event alignment → epoching →
re-referencing → artefact handling → N1 detection → EC matrix.

| | |
|---|---|
| runs validated | 18/18 |
| independent reader vs MNE, max disagreement | 4.6 × 10⁻¹³ µV |
| channel chain (sub-01) | 133 vhdr traces → 112 analysis-type → 104 analysis nodes |
| trials | 6,654 total; 474 excluded (7.1%) = 473 artefact overlap + 1 boundary |
| sub-01 N1s detected | 893 |
| sub-01 median N1 latency | **29.3 ms** |
| sub-01 median N1 amplitude | **−307 µV** |
| agreement with `N1sChecked` on its manually checked subset | **0.982** (708 cells) |

Agreement of recomputed EC with published EC, per patient (Cohen κ):

| ECoG | 01 | 02 | 03 | 04 | 05 | | SEEG | 06 | 07 | 08 | 09 | 10 | 11 | 12 | 13 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| κ | .795 | .883 | .869 | .896 | .844 | | | .678 | .750 | .730 | .787 | .671 | .814 | .691 | .641 |

Exact agreement is not expected: the published EC is a **visually curated**
product. Rebuilding it from the curated `checked` labels with the authors' own
construction rule reproduces the published matrix **bit-identically** for sub-01,
sub-08 and sub-12, confirming curation is the source of the residual difference.

### Key detector parameters (from paper §2.5 + original code)

| | ECoG | SEEG |
|---|---|---|
| amplitude threshold | 2.6 × baseline SD | 3.5 × baseline SD |
| minimum baseline SD floor | 50 µV | 16 µV |
| peakfinder selectivity | 20 | 0 |
| accepts positive early peak | **no** | **yes** |
| N1 search window | 9.77–100.1 ms (samples +20 to +205 at 2048 Hz) | same |
| epoch | −2 to +2 s, baseline −2 to −0.1 s | same |
| saturation rejection | \|amp\| > 3000 µV | same |
| re-reference | median of the 10% lowest-variance channels, per trial, stim contacts blanked | same |

Sampling rate is treated as exactly 2048 Hz. The BrainVision header stores a
truncated `SamplingInterval` implying 2048.0002 Hz; using it would drift ~0.68
sample over a 54-minute recording. Event timing comes from the integer
`sample_start` column, verified as `onset × 2048 == sample_start` exactly across
all 18 runs.

---

## 4. Measurement quality (reported, not used as a gate)

| | |
|---|---|
| detection rate, cohort | 19.1% of 44,668 scored (stim-pair × channel) cells |
| between-polarity Cohen κ | **0.604** (33,975 units; 4,389 both+, 25,435 both−, 4,151 disagree) |
| between-polarity amplitude r | 0.730 |
| test–retest κ (sub-08, two runs 22 min apart) | 0.461 (960 units, 15 shared pairs) |
| split-half detection-rate r / amplitude r | 0.644 / 0.947 |
| within-polarity all-or-nothing (responsive units) | 17.5% |
| patient ICC after amplitude + log distance | ≈ 0.000 (singular) |

Interpretation: the automated CCEP call is about as repeatable as a human reader
(reported inter-reviewer κ ≈ 0.6). Patient identity adds essentially nothing once
amplitude and distance are accounted for — reliability is largely an SNR effect.
This bounds how small an effect the dataset can resolve.

---

## 5. Stage 2 — PRIMARY RESULT

Per-patient difference `Δ = P(EC=1|SC=1) − P(EC=1|SC=0)`, all 13 patients
(no SOZ label needed, so all 13 contribute).

| | |
|---|---|
| patients with Δ > 0 | **13 / 13** |
| median Δ | **+0.287** (IQR +0.236 to +0.484) |
| range | +0.082 to +0.597 |
| sign test | **p = 0.00024** |
| Wilcoxon | p = 0.00024 |

**A structural connection is more often electrically expressed than a
non-connection, in every single patient.**

### Distance is roughly half of it

SC=1 pairs sit a median **16.2 mm closer** than SC=0 pairs (28.0 vs 44.2 mm), and
evoked response falls off steeply with distance. Distance-matched:

| distance | P(EC=1 \| SC=1) | P(EC=1 \| SC=0) | Δ | patients positive |
|---|---|---|---|---|
| 0–15 mm | 0.855 | 0.839 | +0.016 | 8/13 |
| 15–25 mm | 0.714 | 0.579 | **+0.135** | 8/13 |
| 25–35 mm | 0.413 | 0.279 | **+0.134** | 9/12 |
| 35–50 mm | 0.221 | 0.108 | **+0.113** | 7/10 |
| 50 mm + | 0.062 | 0.042 | +0.021 | 3/10 |

The effect **survives** distance matching but shrinks to ≈ +0.13 and is confined
to 15–50 mm. Below 15 mm nearly everything responds (ceiling); above 50 mm nearly
nothing does (floor). **The defensible headline is +0.13 distance-matched, not
+0.287 raw.**

### Caveat carried with the result

Δ correlates **negatively** with how many SC=1 pairs a patient contributes
(Spearman ρ = −0.56, p = 0.046). The best-sampled patient (sub-01, 1,482 SC=1
pairs) has the smallest Δ (+0.082); the largest Δ values come from patients with
73–134 pairs. Small-sample patients inflate the median, and the sign test weights
all patients equally regardless of precision.

---

## 6. Stage 3 — Jeong's assumption, and whether the SOZ is special

Same comparison restricted to SOZ ↔ non-SOZ relationships, 11 patients with a
localised SOZ (sub-09 and sub-13 have all-`no` SOZ labels and are excluded).

| | |
|---|---|
| patients with Δ > 0 | **11 / 11** |
| median Δ | **+0.274** (IQR +0.138 to +0.438) |
| range | +0.034 to +0.643 |
| sign test | **p = 0.00098** |

Jeong's operational assumption is supported: an electrode DWI links to the SOZ is
more often electrophysiologically connected to it than one DWI does not link.

### But the SOZ boundary is not distinctive

Paired within patient, Δ at the SOZ boundary vs Δ over all pairs:

| | |
|---|---|
| median Δ, SOZ boundary | +0.274 |
| median Δ, all pairs | +0.279 |
| **median paired difference** | **+0.002** |
| patients where SOZ boundary > overall | **6 / 11** |
| sign test | **p = 1.00** |
| Wilcoxon | p = 0.90 |

**Structure predicts evoked response near the SOZ exactly as well as it does
anywhere else.** Jeong's premise holds — but as an instance of a general property
of cortex, not as something specific to the epileptogenic network. Independently
consistent with Jelsma et al. finding SOZ a non-significant predictor in their
group model (reproduced here, p = 0.32).

---

## 7. Replication on independently derived EC

Sections 5–6 use the authors' published EC. Repeating both stages on the EC this
pipeline builds from raw signal:

| | published EC | recomputed EC |
|---|---|---|
| Stage 2, patients Δ > 0 | 13/13 | **13/13** |
| Stage 2, median Δ | +0.287 | +0.246 |
| Stage 2, sign test | p = 0.00024 | p = 0.00024 |
| Stage 3, patients Δ > 0 | 11/11 | **11/11** |
| Stage 3, median Δ | +0.274 | +0.213 |
| SOZ vs rest, paired difference | +0.002 (6/11, p = 1.0) | −0.026 (5/11, p = 1.0) |

Recomputed effects are slightly smaller, as expected against a visually curated
reference. **Every conclusion replicates.**

---

## 8. Statistical approach and why

The unit of analysis is the **patient**, never the edge. Each patient contributes
one Δ; the cohort statistic is how many of 13 are positive, tested with a sign
test (Wilcoxon reported alongside).

Rationale: edges within a patient share electrodes, a brain, and a recording
session. Pooling ~20,000 edges produces p-values describing one patient, not a
population. This project's own earlier version made that error twice — pooled
analyses gave p = 0.035 and p = 5.9 × 10⁻⁷ while the clustering-respecting
versions of the same tests were null.

No GLMM, no permutation machinery, no multiple-comparison structure. With n = 13
a sign test is the appropriate instrument.

---

## 9. Limitations

1. SPES is a surrogate stimulus. Spontaneous seizure propagation is not observed.
2. About half the raw Stage 2 effect is inter-electrode distance; the
   distance-matched effect (+0.13) is the honest one.
3. Measurement repeatability is moderate (between-polarity κ = 0.604,
   test–retest κ = 0.461), bounding resolvable effect size.
4. Δ shrinks with better sampling (ρ = −0.56); small-n patients inflate the median.
5. The sign test ignores per-patient precision by construction.
6. Published EC is visually curated; a raw detector cannot match it exactly.
7. SC is thresholded streamline density (> 0.1), inheriting all tractography
   limitations (crossing fibres, gyral bias, no directionality).
8. Sleep/wake state and stimulus pair are fully confounded in this dataset —
   exactly one stimulus pair is shared across states, so state effects are
   unanswerable here.
9. Hardware low-pass 468 Hz excludes fast ripples.
10. Responses earlier than ~9.8 ms fall inside the stimulation-artefact window
    and are given up.
11. Directionality was not analysed in this version (SPES EC is directional, but
    the source unit is the stimulus *pair*, not a single contact).
12. n = 13 patients, single centre, single tractography pipeline.

---

## 10. Claim boundaries

**Supported:** *Structural connectivity is associated with a higher probability
of a SPES-evoked response, in all 13 patients; the association survives distance
matching at roughly +0.13; and it is not specific to the seizure onset zone.*

**Not supported / explicitly not claimed:**
- seizures propagate along these tracts
- DWI predicts which connections are clinically relevant
- SPES-derived effective connectivity equals spontaneous ictal propagation
- the SOZ has distinctive structure–function coupling

---

## 11. Prior superseded analysis (context, archived)

An earlier pre-registered analysis on the same data asked a *second-order*
question: whether, **among** structurally connected pairs, SOZ involvement
further raised the response rate (hypothesis A), plus a directional variant
(hypothesis C). Both were negative:

- A: spatially constrained permutation, statistic +0.058, **p = 0.152**
  (naive permutation p = 0.035; GLMM OR 2.29 [1.95, 2.69])
- C: binomial GLMM with patient random effect, 0.583, **CI95 [0.479, 0.681]**;
  within-patient permutation p = 0.656 (pooled binomial p = 5.9 × 10⁻⁷)

Two lessons carried forward:

1. **The naive versions of both tests were positive.** The permutation null for A
   sits at +0.027, not zero — spatially clustered SOZ labels alone produce a
   positive boundary-vs-non-boundary difference. C's pooled result came almost
   entirely from one patient (43% of discordant pairs, 97.5% one-directional).
2. **The hypothesis had drifted from the question.** The narrative asked whether
   structural connections are open; the model tested whether the SOZ makes
   already-open connections *more* open. The first is strongly true (13/13); the
   second is confounded with geometry and below this measurement's resolution.

That analysis also ran with a detector defect: it applied the ECoG rule
(negative peaks only) to all patients, whereas the paper and code accept a
negative **or positive** early sharp potential for SEEG (8 of 13 patients).
Correcting it raised SEEG agreement with published EC substantially (sub-11
κ 0.488 → 0.814) and cohort between-polarity κ from 0.580 to 0.604. The archived
results were deliberately **not** recomputed, since re-running a superseded
analysis to see whether its answer improves is what pre-registration exists to
prevent.

---

## 12. Reproduction

```
pip install -r requirements.txt
export STREEF_ROOT=/path/to/ds005448
pytest tests -q                                    # 102 tests
python scripts/00_reproduce_jelsma.py           # Stage 0
python scripts/01_validate_data.py                 # pipeline validation
python scripts/02_build_ccep_sub01.py                     # Stage 1 + QC figures
python scripts/03_measurement_qc.py                  # cohort + measurement QC
python scripts/04_structural_expression.py         # Stages 2 & 3
python scripts/04_structural_expression.py --ec-source recomputed   # replication
```

Environment: Python 3.13, MNE 1.12.1, NumPy 2.4, SciPy 1.17, pandas 3.0,
statsmodels 0.14, networkx 3.6.

Figures: `figures/stage0/fig1_jelsma_reproduction.png`,
`figures/stage1/fig2_raw_to_ccep.png`,
`figures/stage23/fig3_primary_published.png`,
`figures/stage23/fig4_soz_published.png`.
