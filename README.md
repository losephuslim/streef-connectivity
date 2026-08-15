# STReEF: is a structural connection electrically open?

Diffusion imaging says two brain regions are connected. Single-pulse electrical
stimulation asks the tissue directly. This repository tests whether the two
agree — and whether the agreement has a direction.

**SPES-derived EC ≠ spontaneous seizure propagation.** Nothing here licenses a
claim about how seizures actually spread; see [Claim boundaries](#claim-boundaries).

**Data:** [STReEF — OpenNeuro ds005448](https://openneuro.org/datasets/ds005448)
(UMC Utrecht RESPect; 13 patients, 5 ECoG / 8 SEEG, ages 10–50). Not
redistributed here.

---

## The scientific story

```
Jeong et al. 2026 / editorial
    defines a "seizure-associated network" as the nodes STRUCTURALLY connected to the SOZ
                    |
                    v
Question
    does structural connectivity correspond to electrophysiological expression?
                    |
                    v
STReEF (ds005448)
    the same patients with matched structural connectivity AND raw SPES/CCEP
                    |
        +-----------+-----------+
        v           v           v
       (B)         (A)         (C)
   Can the      Are SOZ-      Is directional
   measurement  boundary      response asymmetry
   itself be    structural    aligned with
   trusted?     edges more    SOZ -> non-SOZ?
                often
                expressed?
```

The operational gap Jeong et al. leave open is that structural connection is used
as *evidence of* electrophysiological communication without measuring it. That
splits into two testable propositions — openness (**A**) and direction (**C**) —
and both depend on first establishing that the measuring instrument is reliable
(**B**).

C sits in the intersection of two blind spots in prior work: Jelsma et al. 2025
(*NeuroImage: Reports*) compared against structure but symmetrised the effective
connectivity matrix and threw the direction away; van Blooijs et al. 2018 (*HBM*)
looked at direction but did not compare against structure.

---

## Motivation: why this repository looks the way it does

The analysis plan was **frozen before the data were touched**
([`docs/analysis-plan-v0.2-FROZEN.md`](docs/analysis-plan-v0.2-FROZEN.md)), after a
fatal-dependency audit ([`audit/`](audit/)) checked that the dataset could actually
kill the hypotheses. Confirmatory hypotheses A and C have not been run: the code
is implemented, tested, and validated on synthetic data, and it **stops before
computing the answer** until explicitly authorised.

The audit caught four things that would otherwise have become findings:

- Sleep/wake state and stimulus pair are completely confounded — exactly **one**
  stimulus pair is shared across states. "Sleep vs wake CCEP" is not answerable here.
- The channel-selection rule is not deterministically recoverable from public
  metadata (SEEG: 85/1,057 mismatches), so the derivative's `ch_select` is adopted
  with the provenance stated.
- Stimulation is **5 + 5 with opposite polarities**, not 10 identical repeats, so
  reliability is split into within-polarity and between-polarity components.
- The visual labels cover only 6–21% of channel × pair cells, and were concentrated
  on detector-positive cells — so they are reported as *agreement on the checked
  subset*, never as sensitivity/specificity.

---

## Signal-processing pipeline

Every stage is implemented from the raw BrainVision file. No stage takes a
derivative matrix on faith.

```
raw BrainVision (.eeg, 45 GB)          MULTIPLEXED IEEE_FLOAT_32, 2048 Hz
        |
        |  two independent readers must agree           src/streef/io.py
        v                                               src/streef/raw_reader.py
raw reader validation                  max disagreement 4.6e-13 µV over 18 runs
        |
        |  vhdr(133) -> channels.tsv -> ch_select(104)  src/streef/channel_mapping.py
        v                                               name-based, hard errors only
channel identity
        |
        |  integer sample_start, never recomputed       src/streef/events.py
        v
SPES event alignment                   112 ordered sites x 5 trials = 56 pairs (sub-01)
        |
        |  [-2, +2] s = 8192 samples                    src/streef/preprocessing.py
        v
epoching + boundary handling           474/6,654 trials excluded, each with a reason
        |
        v
signal QC                              NaN / Inf / flat / truncated / saturated
        |
        |  median of the low-variance pool              transcribed from the original
        v
adjusted CAR
        |
        |  0-9.77 ms excluded, not interpolated
        v
stimulation artefact handling
        |
        v
CCEP waveform
        |
        |  baseline SD, floored at 50 µV (ECoG)         src/streef/ccep.py
        v
N1 detection                           9.77-100.1 ms, 2.6x SD (ECoG) / 3.5x (SEEG)
        |
        |  trial -> within-polarity -> between-polarity src/streef/reliability.py
        v
trials and polarity
        |
        v
EC edge                                traceable to subject/run/trial/raw sample
        |
        v
hypotheses B -> A -> C                 src/streef/statistics.py
```

The detector, the re-referencing, and the connectivity construction are ports of
the original public pipeline
([UMCU-EpiLAB/umcuEpi_CCEP_DTI](https://github.com/UMCU-EpiLAB/umcuEpi_CCEP_DTI)),
because the frozen plan names "reimplementation of the source paper" as the
primary detector. Every deviation is recorded in
[`docs/AUTO-DECISIONS.md`](docs/AUTO-DECISIONS.md).

---

## Repository structure

```
src/streef/          io  raw_reader  channel_mapping  events  preprocessing
                     ccep  reliability  statistics  pipeline  plotting  config
scripts/             01_validate_data  02_run_sub01  03_hypothesis_B
                     04_hypothesis_A   05_hypothesis_C  run_all_preconfirmatory
tests/               reader  channel_mapping  timing  epoching  ccep  statistics
                     synth_brainvision.py  (generates the synthetic trust suite)
docs/                frozen plan  DECISIONS  AUTO-DECISIONS  methods
audit/               pre-registered GO/NO-GO audit and its results
figures/  results/
```

`src/streef/config.py` holds every frozen constant, each traced to the plan, the
original code, or the dataset's own metadata.

---

## Installation

```bash
pip install -r requirements.txt
```

Python ≥ 3.11. Developed against MNE 1.12.1, NumPy 2.4, SciPy 1.17, pandas 3.0,
statsmodels 0.14.

## Dataset setup

Download ds005448 from OpenNeuro and point `STREEF_ROOT` at its BIDS root. The
data is never copied into this repository and is treated as read-only.

```bash
export STREEF_ROOT="/path/to/07.STReEF"
```

```powershell
$env:STREEF_ROOT = "C:\path\to\07.STReEF"
```

---

## Validation

Tests split into synthetic (run anywhere) and dataset-backed (skipped without
`STREEF_ROOT`).

```bash
pytest tests -q
```

The synthetic BrainVision suite plants values encoding their own address
(`value = sample*1000 + channel`), so a misread reports *how* it is wrong. It
includes five cases, one of which — `bigendian-MUSTFAIL` — is deliberately corrupt
and **must** fail: a suite where everything passes has not shown it can fail.

| case | trap | catches |
|---|---|---|
| `clean` | none | transpose, stride, dtype, off-by-one, boundaries |
| `tsv-shuffled` | channels.tsv row order ≠ vhdr order | positional channel matching |
| `subset` | aux channels interleaved, one bad, non-contiguous `ch_select` | prefix slicing, silent dropping |
| `short` | 3×3 samples | boundary arithmetic, hand-checkable |
| `bigendian-MUSTFAIL` | byte order corrupted | proves the suite can fail |

Channel mapping is validated **separately** from reader cross-validation, because
MNE and the custom reader both take channel order from the same header — a mapping
bug moves both identically and they agree on the wrong electrode.

Current status: **93 passed, 0 failed** (70 synthetic + 23 dataset-backed).

---

## Hypotheses

**B — measurement reliability.** Within-polarity repeatability, between-polarity
agreement, split-half, and sub-08 test-retest. B also carries the **polarity
pooling gate**: A and C may average all ten trials only if between-polarity
κ ≥ 0.6.

**A — structural edge expression** *(primary confirmatory)*. Among SC=1 pairs in
the 11 subjects with a localised SOZ, are **boundary** pairs (exactly one endpoint
in the SOZ — decision D-001) more often EC=1 than 0-SOZ pairs? SOZ–SOZ pairs are a
separate descriptive category, never merged into the primary contrast. Tested by
within-subject spatially constrained permutation, because edges share electrodes
and patients and are not independent observations.

**C — directionality** *(secondary confirmatory)*. Among unilateral-SOZ pairs
measurable in both directions, when the directions disagree, is the responding
direction SOZ → non-SOZ? Direction is reconstructed from raw SPES; the published
EC matrix is symmetrised by construction and cannot answer this.

---

## Reproduction commands

```bash
pytest tests -q
```

```bash
python scripts/01_validate_data.py
```

```bash
python scripts/02_run_sub01.py
```

```bash
python scripts/03_hypothesis_B.py
```

```bash
python scripts/run_all_preconfirmatory.py --reuse
```

`run_all_preconfirmatory.py` runs validation → sub-01 → cohort → B and stops. It
does **not** invoke A or C.

```bash
python scripts/04_hypothesis_A.py
```

```bash
python scripts/05_hypothesis_C.py
```

Without `--go` these print a readiness report and stop before computing the
answer. The confirmatory runs are `--go`, and are the analyst's call, not the
tooling's.

---

## Results

### Validation and pipeline (complete)

| | |
|---|---|
| Runs validated | 18 / 18 |
| Reader disagreement (custom vs MNE) | max 4.6e-13 µV |
| Channel chain, sub-01 | 133 vhdr → 112 analysis-type → 104 nodes |
| Trials | 6,654 total, 474 excluded (7.1%), every one with a reason |
| sub-01 N1s detected | 893 (median 29.3 ms, −307 µV) |
| Agreement with `N1sChecked` on the checked subset | 0.982 (708 cells) |
| sub-01 EC vs published derivative | κ = 0.795 |

The sub-01 median latency of **29.3 ms** and 708 checked cells reproduce the
audit's independently recorded values, and the hypothesis A/C denominators
reproduce the audit's PDA-1 and purity tables exactly.

### Hypothesis B (complete)

| metric | value |
|---|---|
| Scored cells (pair × channel), cohort | 44,668 |
| N1 detection rate | 13.8% |
| Within-polarity: all-or-nothing among responsive units | 15.1% |
| Within-polarity: median k/n | 0.20 |
| Between-polarity **κ** | **0.580** |
| Between-polarity amplitude *r* | 0.730 |
| Split-half: detection-rate *r* / amplitude *r* | 0.643 / 0.940 |
| Test-retest (sub-08, 22 min apart) | κ = 0.360 |
| Subject ICC after amplitude + distance | ≈ 0.000 |

**The polarity pooling gate failed (κ = 0.580 < 0.60).** A and C may not pool ten
trials by default; the frozen fallback is polarity-agreeing cells only. Both EC
variants are computed and the choice is left to the analyst.

The near-zero subject ICC meets the pre-registered falsification criterion for B:
once amplitude and distance are accounted for, patient identity adds essentially
nothing, so reliability is largely **a shadow of SNR**.

### Hypothesis A (confirmatory run executed 2026-08-15)

Primary input: polarity-concordant EC, because the pooling gate failed. Primary
test: geometry-constrained permutation, 10,000 draws, seed 20260815.

| | statistic | p | verdict |
|---|---|---|---|
| **spatially constrained permutation (primary)** | +0.0583 | **0.152** | **not significant** |
| naive permutation (anti-conservative, reference) | +0.0583 | 0.035 | — |
| GLMM boundary vs 0-SOZ (secondary effect size) | OR 2.29 | CI95 [1.95, 2.69] | — |
| pooled-EC sensitivity | +0.0457 | 0.301 | not significant |

**A is negative under its pre-registered primary test.** Within the claim boundary
fixed before the result was seen: *SOZ involvement was not associated with the
SPES-derived electrophysiological expression of structurally connected edges.*
This is **not** a rejection of Jeong et al.'s premise — SPES response and ictal
propagation are different phenomena.

The divergence between the primary test and the two subordinate numbers is the
point of the design. The permutation null has **mean +0.027, not zero**:
spatially clustered SOZ labels generate a positive boundary-vs-0-SOZ difference on
their own, and the observed +0.058 sits ~1.1 SD above that. The naive permutation
and the GLMM both compare against zero and therefore credit spatial structure as
effect. The frozen plan demoted both in advance for exactly this reason.

Per-subject statistics are heterogeneous, and weight matters: sub-01 carries the
largest denominator (1,482 SC=1 pairs) and is slightly **negative** (−0.048),
while the two largest positive values rest on 13 and 8 boundary pairs.

Caveat carried from D-003: sub-11 and sub-12 admit a single permutation
configuration and contribute no variation to the null, so effective power comes
from 9 subjects rather than 11.

Logs preserved under `results/logs/04_hypothesis_A_*Z.log`.

### Hypothesis C (confirmatory run executed 2026-08-15)

Primary input: polarity-concordant EC. Unit: the electrode pair (i,j), whose two
directions are measured by two *different* pure stimulus pairs.

| | value | verdict |
|---|---|---|
| electrode pairs measurable in both directions | 839 | — |
| direction-discordant pairs | 184 (9 subjects) | — |
| outflow (SOZ → non-SOZ) | 126 / 184 = 0.685 | — |
| **GLMM, intercept with patient random effect (primary)** | **0.583, CI95 [0.479, 0.681]** | **does not exclude 0.5** |
| **within-patient permutation** (mean of patient proportions) | **0.532**, null 0.500 ± 0.068, **p = 0.656** | **not significant** |
| exact binomial, pairs pooled across patients (supplementary) | 0.685, p = 5.9e-07 | ignores patient clustering |

**C is negative under both of its pre-registered tests.**

The pooled binomial looks decisive and is an artefact of counting pairs instead of
patients. Per-patient outflow proportions do not agree with each other at all:

| sub | 05 | 08 | 11 | 01 | 02 | 06 | 03 | 04 | 10 |
|---|---|---|---|---|---|---|---|---|---|
| discordant pairs | 79 | 16 | 6 | 36 | 2 | 2 | 18 | 13 | 12 |
| outflow proportion | 0.98 | 0.94 | 0.83 | 0.53 | 0.50 | 0.50 | 0.28 | 0.15 | **0.08** |

Patients split between outflow-dominant and **inflow**-dominant, and **sub-05 alone
contributes 43% of all discordant pairs at 97.5% outflow**. Essentially the entire
pooled signal is one patient. Weight patients equally and the statistic falls to
0.532, indistinguishable from chance.

#### Discordance baseline (frozen plan §3-C)

| category | pairs | discordant | rate |
|---|---|---|---|
| boundary (unilateral SOZ) | 839 | 184 | 0.219 |
| 0-SOZ | 1,830 | 382 | 0.209 |
| SOZ-SOZ | 169 | 35 | 0.207 |

The two directions of an edge disagree about **21% of the time regardless of SOZ
involvement** (boundary − 0-SOZ = +0.011). Direction disagreement is therefore a
property of the measurement, not of the SOZ — consistent with what hypothesis B
found (between-polarity κ = 0.58, test-retest κ = 0.36). No outflow proportion is
defined for 0-SOZ or SOZ-SOZ pairs, so only the rate is comparable.

Within the claim boundary fixed in advance: *SPES-derived directional asymmetry was
not shown to align with the SOZ → non-SOZ orientation.* Not: *seizures flow outward
from the SOZ.*

A first C run on 2026-08-15 computed nothing (`p=nan`) due to a unit-definition
bug; it is documented as BUG-C-001 in `docs/DECISIONS.md`, its outputs and log are
preserved, and no directional result was observed before the fix.

Logs preserved under `results/logs/05_hypothesis_C_*Z.log`.

---

## Limitations

- SPES is a surrogate stimulus. Spontaneous seizure propagation is not observed here.
- State (sleep/wake) and stimulus pair are confounded; that comparison is unavailable.
- Visual labels cover 6–21% of cells and are detector-biased — not a gold standard.
- The published EC matrix is a **curated** product (rebuilding it from the visually
  checked labels reproduces it bit-identically for sub-01, sub-08, sub-12), so a
  raw detector cannot match it exactly by construction.
- Hardware low-pass at 468 Hz excludes fast ripples.
- Direction resolves to the stimulus **pair**, not the individual electrode.
- Responses earlier than ~9.8 ms are inside the artefact window and are given up.
- No DWI tract lengths, so van Blooijs 2023's developmental trajectory cannot be
  formally reproduced.
- Age-stratified transfer uses a 4-patient holdout and is not called a
  generalisation test.

## Claim boundaries

Fixed before results were seen.

If **A** is positive, the claim is at most: *SOZ involvement is associated with the
SPES-derived electrophysiological expression of structurally connected edges.*
Not: *seizures propagate along these structural tracts.*

If **C** is positive, the claim is at most: *directional effective-response
asymmetry aligns with the SOZ → non-SOZ orientation.* Not: *seizures flow outward
from the SOZ.*

A negative A does not reject Jeong et al.'s premise — SPES response and ictal
propagation are different phenomena. All four outcome combinations (A± × C±) have
pre-assigned interpretations in the frozen plan.

## Provenance

Every script writes a JSON manifest with the git commit, package versions, dataset
root, and timestamp. Confirmatory runs preserve their logs. Data is never
committed; the source is cited as OpenNeuro ds005448.
