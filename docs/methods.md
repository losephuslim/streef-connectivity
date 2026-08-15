# Methods

Implementation-level description of the pipeline. Deviations and judgement calls
are in [`AUTO-DECISIONS.md`](AUTO-DECISIONS.md); the analyst's own methodological
decisions are in [`DECISIONS.md`](DECISIONS.md).
[`analysis-plan-v0.2-FROZEN.md`](analysis-plan-v0.2-FROZEN.md) governs the earlier
analysis archived under `prior-analysis-2026-08/`; §§1–11 below still describe the
signal processing that both versions share.

Sections 15 and 16 cover the current Stage 0 / Stage 2–3 analysis.

---

## 0. Source definitions

Every signal-processing parameter is transcribed from one of:

* **Jelsma et al. 2025**, *NeuroImage: Reports* 5(3):100274 — the source paper
* the authors' code, [UMCU-EpiLAB/umcuEpi_CCEP_DTI](https://github.com/UMCU-EpiLAB/umcuEpi_CCEP_DTI)
* the dataset's own BIDS metadata

Where the paper and the code disagree, both are recorded and the discrepancy is
noted (see §12 on density conventions).

---

## 1. Raw data access

Recordings are BrainVision `BINARY` / `MULTIPLEXED` / `IEEE_FLOAT_32` at 2048 Hz —
verified for all 18 runs rather than assumed; `check_vhdr_assumptions` raises on
anything else. Files are 1.5–3.5 GB each and are opened with
`mne.io.read_raw_brainvision(..., preload=False)`; only requested spans are read.

MNE returns **volts**; the pipeline works in **microvolts** throughout, converting
at the boundary.

A second, minimal reader (`raw_reader.BrainVisionStream`) exists solely to check
MNE. `.eeg` files have no header, so byte 0 is sample 0 / channel 0, and the whole
reader is one address:

```
byte_offset = (sample_index * n_channels + channel_index) * 4
```

Both readers are asked for identical random windows across all runs; observed
maximum disagreement is **4.6 × 10⁻¹³ µV**. The custom reader also cross-checks its
own `seek`-based and memmap-based paths against each other.

Out-of-range reads raise. Nothing is ever padded or clipped.

## 2. Timing convention

`FS = 2048` exactly. The header's `SamplingInterval=4.882812e+02` µs is
488.28125 truncated, so MNE reports 2048.0002097152214 Hz — which drifts ≈0.68
sample over sub-01's 54-minute recording. Stimulation timing therefore comes from
the integer `sample_start` column, never recomputed from `onset` seconds; across
all 18 runs `onset × 2048 == sample_start` exactly.

All windows are integer sample offsets from the stimulus (see
[AUTO-DECISIONS A-002](AUTO-DECISIONS.md#a-002--window-offsets-transcribed-from-the-originals-find-calls)):

| window | offsets | milliseconds |
|---|---|---|
| epoch | −4096 … +4095 | −2000 … +1999.5 |
| baseline | −4095 … −205 | −1999.5 … −100.1 |
| peak search | +1 … +1025 | +0.49 … +500.5 |
| N1 accept | +20 … +205 | **+9.77 … +100.10** |
| re-ref variance (pre) | −1023 … −205 | −499.5 … −100.1 |
| re-ref variance (response) | +21 … +204 | +10.3 … +99.6 |

## 3. Channel identity

Three distinct index spaces, never interchangeable:

| tier | sub-01 | meaning |
|---|---|---|
| vhdr order | 133 | every trace on disk, including MKR/ECG/EMG/respiratory |
| channels.tsv, type ∈ {ECOG, SEEG} | 112 | recording metadata; the only place `status=bad` lives |
| `ch_select` | 104 | authoritative ordered analysis nodes; matches SC/EC dimensions |

Rules, all hard errors: match by **name** never position; duplicate names reject;
a `ch_select` entry missing from the recording rejects; a `ch_select` entry marked
`status=bad` rejects (a contradiction to investigate, not to silently drop); final
node count must equal both SC and EC matrix dimensions.

Analysis output is always in `ch_select` order.

## 4. Events, polarity, and trial inclusion

Polarity is encoded in the *order* of `electrical_stimulation_site`: `T01-T02` and
`T02-T01` are the same electrode pair at opposite polarity, 5 trials each. The
unordered pair is the electrode-pair identity; the ordered site is the polarity.

Exclusions, both from frozen plan D3, each recorded with a reason:

- **boundary** — the [−2, +2] s epoch would leave the recording. Real case: sub-04
  run-021359's first pulse fires ~0.1 s in. Excluded and counted; never padded.
- **artefact_overlap** — the epoch overlaps an annotated all-channel artefact.
  Channel-specific artefacts (7 of 457) instead NaN only those channels.

Cohort totals: **6,654 trials, 474 excluded (7.1%)** — 473 artefact overlap, 1
boundary. The artefact rule falls unevenly: sub-13 loses 39.6% of its trials while
five subjects lose none.

## 5. Epoching and baseline

8192 samples per epoch, stimulus at local index 4096. Each trial is baseline-
corrected by subtracting the **median** of [−2, −0.1] s (median, not mean, so one
spike in the two-second pre-stimulus stretch does not move the correction).

Each epoch retains subject, run, event index, onset sample, site, pair, polarity,
and a `trial_id` that walks back to the raw sample.

## 6. Adjusted common average reference

Transcribed from the original `rerefCCEPdata.m`. Per stimulus pair, per trial:

1. blank the two stimulating contacts (NaN)
2. compute the plain CAR and its variance over [−0.5, −0.1] s
3. mark a channel *quiet* when its variance in **both** the response window
   [+10.3, +99.6] ms and the pre-stimulus window is below the CAR's
4. if fewer than 10% of channels qualify, top up with the lowest-variance remaining
5. reference = **median** across that pool; subtract from every channel

Pool composition: eligible = all analysis nodes; always excluded = the two
stimulating contacts; never present = auxiliary traces (removed at channel
mapping); not filtered = `status=bad` (the original does not filter them, and
`ch_select` has already removed them for this dataset — see
[A-007](AUTO-DECISIONS.md#a-007--bad-channels-stay-in-the-re-reference-pool)).

Median-of-quiet-channels rather than mean-of-everything because a plain CAR mixes
the evoked response back into the reference and shrinks real CCEPs.

## 7. Stimulation artefact

Not interpolated, not subtracted, not modelled — **excluded**. The detector's
search begins at sample offset +20 (9.77 ms). Responses earlier than that are
given up, and the concession is drawn explicitly in QC figure 05.

## 8. Filtering

**None is applied.** The frozen plan specifies no filter and the original pipeline
applies none. Hardware filters in the recording chain (0.15 Hz high-pass, 468 Hz
low-pass) are the only ones present, and they are properties of the dataset.

## 9. Baseline noise and N1 detection

Per (stimulus group, response channel) waveform:

1. subtract the baseline median
2. `sd` = standard deviation of the baseline window, floored at `min_sd_uv`
3. `peakfinder(sel=...)` finds negative peaks in (0, 500] ms
4. keep peaks in the N1 window, take the largest by |amplitude|
5. reject if positive, if |amp| > 3000 µV (saturation), or if
   |amp| < `amplitude_thresh × sd`

Channels belonging to the stimulating pair are never scored.

| parameter | ECoG | SEEG |
|---|---|---|
| `amplitude_thresh` | 2.6 | 3.5 |
| `min_sd_uv` | 50 | 16 |
| `sel` | 20 | 0 |
| `bipolar` (accept a positive early peak) | no | **yes** |

Modality-specific values follow the original dispatch and the published
derivatives; see [A-003](AUTO-DECISIONS.md#a-003--detector-parameters-are-modality-specific).

The `bipolar` row matters and is easy to miss: Jelsma et al. §2.5 states that for
SEEG "the ERP had to exceed 3.5 times the baseline SD and could have a negative
**or a positive** early sharp potential", and `detect_n1peak_sEEG_ccep.m` duly
runs `peakfinder` twice and merges the two peak sets. ECoG accepts negative peaks
only. Eight of the thirteen patients are SEEG.

Every non-detection records a reason (`below_threshold`, `no_peak_in_n1_window`,
`saturated`, `peak_positive`, `nan_in_response_window`, `stimulated_channel`), so a
null is inspectable rather than a bare NaN.

`peakfinder` is a port of the vendored MATLAB routine. Its `sel` is an **amplitude**
selectivity, not a sample count, despite the original's comment
([A-006](AUTO-DECISIONS.md#a-006--peakfinders-sel-is-an-amplitude-not-a-sample-count)).

## 10. Trials and polarity

Three detection products per stimulus pair:

- **trial** — every individual trial → B-(i) k/5 repeatability
- **polarity** — average of one polarity's 5 trials → B-(ii), the κ gate
- **pooled** — average of all 10 → the original's unit; available to A and C only
  if the gate passes

The gate failed (κ = 0.580 < 0.60), so both a pooled and a polarity-concordant EC
matrix are produced. In the concordant matrix a discordant cell counts as **not
measured**, not as absent — scoring disagreement as absence would quietly convert
instability into a negative finding.

## 11. EC edges

Undirected EC follows the original `construct_connectivity.m`: a detected response
links **both** contacts of the stimulating pair to the responding channel, then the
matrix is symmetrised and binarised. That symmetrisation is exactly why the
published EC cannot answer hypothesis C.

EC is built **per subject across all runs**, matching the published derivative
([A-010](AUTO-DECISIONS.md#a-010--ec-is-built-per-subject-across-all-of-that-subjects-runs)).

Directional edges for C keep the ordered (source pair → target) relation and are
restricted to **pure** source pairs, where both stimulating contacts share a SOZ
label. Mixed pairs have no defined direction relative to the SOZ boundary and are
labelled and filtered, never silently dropped.

## 12. Statistics

**A, primary.** Within-subject spatially constrained permutation. The SOZ label is
circularly shifted within electrode blocks, preserving both the number of SOZ
contacts per block and their contiguity. Statistic: subject-weighted mean of
(boundary EC rate − 0-SOZ EC rate), weighted by each subject's SC=1 pair count.
10,000 permutations, two-sided, α = 0.05, fixed seed. The naive permutation is
reported alongside as anti-conservative reference.

Calibration was checked before use: across 200 synthetic null cohorts the
block-shift test rejected 4.0% at α = 0.05 (mean p = 0.544).

**A, effect size.** Binomial GLMM,
`EC ~ soz_category + log(distance) + current + (1|subject) + (1|electrode_i) + (1|electrode_j)`,
fitted by variational Bayes because crossed random effects are unavailable in
statsmodels' frequentist binomial mixed model. Secondary to the permutation by the
frozen plan. Confirmatory coefficient: **boundary vs 0-SOZ**.

**C.** Among unilateral-SOZ pairs measurable in both directions, restricted to
discordant ones, test whether the outflow proportion exceeds 50% — exact binomial
plus an intercept-only binomial GLMM with a subject random effect.

## 13. Blinding, enforced in code

The EC × SOZ cross-table, the directional asymmetry distribution, and the
reliability × SOZ relationship are blinded until their sanctioned analysis. Because
discipline weakens once a dry run and a real run share a code path,
`statistics.py` raises `BlindingError` if asked to compute these on real data
without an explicit unblind flag. Synthetic cohorts are exempt — there is nothing
to peek at.

`scripts/04_hypothesis_A.py` and `scripts/05_hypothesis_C.py` stop before the
answer unless given `--go`, and `run_all_preconfirmatory.py` never invokes them.

## 15. Stage 0 — network metrics (`streef.network`)

All four formulas are the paper's, cross-checked against `jaccard.m` and
`calculate_topology.m`.

| quantity | definition |
|---|---|
| Jaccard index | `|SC ∩ EC| / |SC ∪ EC|` (eq. 1.1) |
| expected Jaccard | `d_SC·d_EC / (d_SC + d_EC − d_SC·d_EC)` (eq. 1.2) |
| density | `ΣA / (N·(N−1))` (eq. 1.3) |
| ratio | `log10( (SC − SC∩EC) / (EC − SC∩EC) )` (eq. 1.4) |
| degree | `Σ_j A_ij` (eq. 1.5) |
| betweenness | `Σ σ_st(v)/σ_st`, unnormalised (eq. 1.6) |

**One paper/code discrepancy.** Eq. 1.3 divides by `N·(N−1)`; `jaccard.m` divides
by `N·N`. Both are computed. The paper convention gives median expected Jaccard
0.103 and the code convention 0.101, against a published 0.1 — so the two are
indistinguishable at the reported precision and the paper's is used as primary.

Betweenness uses `networkx` with `normalized=False`, which counts each undirected
pair once and therefore matches MATLAB's `centrality(G,'betweenness')`. Getting
this wrong silently doubles every value.

The group model puts the **structural** metric on the left, the effective metric
on the right, a patient random intercept, and node proximity (mean distance from
a node to all others) as the spatial covariate — the paper's specification. An
intercept-only fit supplies the ICC (eq. 1.7).

## 16. Stages 2–3 — structural expression (`streef.expression`)

The unit of analysis is the **patient**, not the edge. Each patient contributes
one number:

```
Δ_i = P(EC=1 | SC=1)_i − P(EC=1 | SC=0)_i
```

and the cohort statistic is how many of the 13 Δ values are positive, tested with
a sign test. Wilcoxon is reported alongside because it uses the magnitudes.

This is deliberately small machinery. Edges within a patient share electrodes, a
brain, and a recording session; pooling them yields p-values that describe one
patient rather than a population. The archived analysis made that error twice,
and both times the pooled version was significant while the clustered version was
not.

The sign test's weakness is the mirror of its strength — a patient contributing
8 pairs votes as loudly as one contributing 669 — so the Spearman correlation
between Δ and sample size is reported with it. It is **negative** (ρ = −0.56),
which is what noisy small-sample estimates look like.

**Distance stratification is a primary output, not a check.** SC=1 pairs sit a
median 16 mm closer together than SC=0 pairs and evoked response falls off
steeply with distance, so roughly half the unstratified Δ is geometry. Bands:
0–15, 15–25, 25–35, 35–50, 50+ mm.

**Stage 3 requires its comparison.** Δ restricted to SOZ ↔ non-SOZ pairs, on its
own, says only that structure predicts response near the SOZ. Whether the SOZ is
*distinctive* needs Δ_boundary compared against Δ overall, paired within patient.
Without that comparison a positive Δ_boundary reads as a statement about the SOZ
when it is a statement about cortex.

## 14. Provenance

Every script writes a JSON manifest: git commit (with a `-dirty` marker),
package versions, interpreter path, dataset root, timestamp. Per-run detections are
cached under `results/cohort/` so statistics can be re-derived without re-reading
45 GB. Confirmatory runs preserve their logs, and a result that disappoints is not
grounds for re-running.
