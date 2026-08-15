# AUTO-DECISIONS

Implementation choices that touch methodology but fall short of a HUMAN DECISION
(CLAUDE.md 개정 2). Resolution order: frozen plan → `DECISIONS.md` → original
public code ([UMCU-EpiLAB/umcuEpi_CCEP_DTI](https://github.com/UMCU-EpiLAB/umcuEpi_CCEP_DTI))
→ `audit/` evidence.

Trivia (paths, dtypes, naming, plot styling) is not recorded here.

---

## A-001 · Sampling rate is the integer 2048, not the header value

**Decision:** `FS = 2048` exactly. All windows are integer sample offsets.
`events.tsv` `sample_start` is used verbatim and never recomputed from `onset`.
MNE's `raw.info['sfreq']` is never used for time conversion.

**Reason:** the vhdr stores `SamplingInterval=4.882812e+02` µs — 488.28125 truncated
at 7 digits — so MNE reports 2048.0002097152214 Hz. Over sub-01's 6,645,504 samples
that drifts ≈0.68 sample, systematically and growing with time.

**Source:** `ieeg.json` says 2048; audit confirmed `onset × 2048 == sample_start`
with max error 0.000000 sample across all 18 runs (re-verified in `test_timing.py`).

**Possible consequence:** if a future dataset genuinely ran at the truncated rate,
this convention would be wrong. `check_vhdr_assumptions` raises if the implied rate
departs from 2048 by more than 0.01 Hz.

---

## A-002 · Window offsets transcribed from the original's `find()` calls

**Decision:** the analysis windows are fixed integers relative to the stimulus
sample: baseline `[-4095, -205]`, peak search `[+1, +1025]`, N1 accept `[+20, +205]`,
re-reference variance windows `[-1023, -205]` and `[+21, +204]`.

**Reason:** the original builds `tt = (1:8192)/2048 - 2` and indexes it with
`find(tt > x, 1)`. Those calls resolve to specific integers, and the resolution is
not the obvious one — `find(tt > 19/2048, 1)` lands on offset **20**, not 19,
because `tt(4115)` equals `19/2048` exactly and is therefore not `>` it. Writing the
integers out makes the arithmetic auditable instead of hidden in a float comparison.

**Source:** `functions/detect_n1peak_ECoG_ccep.m`, `functions/rerefCCEPdata.m`.

**Possible consequence:** the frozen plan calls the N1 window "9–100 ms"; in samples
it is 9.77–100.10 ms. Responses between 9.0 and 9.77 ms are outside it. Documented
in `test_timing.py` so nobody "corrects" the constant to 18.

---

## A-003 · Detector parameters are modality-specific

**Decision:** ECoG `thresh=2.6, minSD=50 µV, sel=20`; SEEG `thresh=3.5, minSD=16 µV,
sel=0`.

**Reason:** the frozen plan D6 says "2.6 × baseline SD — N1sChecked와 동일 정의".
Those two clauses conflict for SEEG, and the second is the operative one: the
original dispatches on channel type, and the published SEEG derivatives do carry
`amplitude_thresh = 3.5` (verified for sub-06, 09, 13). Applying 2.6 to SEEG would
match the plan's prose while contradicting the label set the plan anchors to.

**Source:** `scripts/STReEF01_preprocessCCEP.m` lines dispatching on
`tb_channels.type`; `*_N1sChecked.mat` `amplitude_thresh` field.

**Possible consequence:** 8 of 13 subjects are SEEG, so this changes their detection
rate substantially versus a literal 2.6 everywhere. Flagged in the final report as a
departure from a literal reading of the plan text.

---

## A-004 · Stimulus onset is a 0-based BIDS index

**Decision:** `t=0` sits at 0-based sample `sample_start`; the epoch is
`[sample_start-4096, sample_start+4096)`.

**Reason:** BIDS defines the `sample` column as a 0-based index. The original MATLAB
passes `sample_start` straight into a 1-based array, so its `t=0` lands one sample
earlier. Cloning a probable off-by-one is not reproduction.

**Source:** BIDS iEEG specification; `functions/preprocess_ECoG.m` epoch slicing.

**Possible consequence:** every waveform is shifted by one sample (0.49 ms) relative
to the original. Negligible against a 9–100 ms window, but it means exact
sample-level equality with `N1sChecked` latencies is not expected.

---

## A-005 · Artefact overlap is judged against the whole epoch

**Decision:** a trial is excluded when its `[-2, +2] s` epoch overlaps an annotated
all-channel artefact. Channel-specific artefacts (7 of 457 across the dataset) NaN
only the named channels for that trial.

**Reason:** the literal reading of frozen plan D3, which states the epoch and then
"artefact 겹침 trial 제외" in the same breath. The original pipeline performs no
artefact exclusion at all, so the plan is the only source, and inventing a narrower
window (response-only, say) would be choosing a rule the plan did not authorise.

**Source:** frozen plan D3; `events.tsv` `trial_type == 'artefact'`.

**Possible consequence:** this is the dominant exclusion — **473 of 6,654 trials
(7.1%)**, and it falls very unevenly: sub-13 loses 192 of 485 trials (39.6%) while
five subjects lose none. A narrower overlap window would retain most of them. Flagged
to the user; not changed unilaterally.

---

## A-006 · `peakfinder`'s `sel` is an amplitude, not a sample count

**Decision:** the Python port implements `sel` as the amplitude a peak must stand
above its surrounding minima.

**Reason:** the original repository's comment describes `sel = 20` as "how many
samples around peak not considered as another peak", but the vendored
`peakfinder.m` it calls uses `sel` purely as an amplitude threshold. The code is
what ran, so the code is what was ported.

**Source:** `external/peakfinder.m` (Nathanael Yoder, 2015);
`functions/detect_n1peak_ECoG_ccep.m` comment block.

**Possible consequence:** anyone reading only the comment would expect different
behaviour. Encoded in `test_ccep.py::test_peakfinder_selectivity_suppresses_shallow_wiggles`.

---

## A-007 · Bad channels stay in the re-reference pool

**Decision:** the adjusted-CAR pool is every analysis node except the two
stimulating contacts. Channels marked `status=bad` are not filtered out of it.

**Reason:** `rerefCCEPdata.m`'s header comment says the reference excludes bad
channels, but the code never filters on status — only the detector does, later.
Faithfulness to the executed code wins over its comment. In practice `ch_select`
has already removed bad channels for this dataset, so the pool is all-good; this
entry records the behaviour rather than leaving it as a silent assumption.

**Source:** `functions/rerefCCEPdata.m`; `functions/load_ECoGdata.m` (no status filter).

**Possible consequence:** on a dataset whose `ch_select` retained bad channels, noise
could enter the reference. `build_channel_map` raises if any analysis node is
`status=bad`, so that situation cannot arise unnoticed.

---

## A-008 · Single-trial detection extends the original detector unchanged

**Decision:** hypothesis B-(i)'s k/5 repeatability applies the same detector, with
the same parameters, to individual trials.

**Reason:** the original only ever ran on trial averages, and the frozen plan
requires per-trial detection consistency. Re-tuning the threshold for single trials
would invent a parameter the plan does not authorise.

**Source:** frozen plan §3-B(i).

**Possible consequence:** single trials are noisier, so their baseline SD is larger,
the 50 µV floor binds less often, and detection rates run below the averaged rates.
That gap is the object of study in B, not an artefact to correct.

---

## A-009 · The published EC is a curated product; ours is raw detector output

**Decision:** hypothesis A uses EC recomputed from our detector (frozen plan D6:
detector 1 is primary). Agreement with the published matrix is reported as a
pipeline check, not required to be exact.

**Reason:** rebuilding EC from the *visually checked* labels with the original's own
construction rule reproduces the published matrix **bit-identically** for sub-01,
sub-08 and sub-12 (sub-04 differs in 0.14% of pairs). Rebuilding it from raw
detector output does not. So the published EC embeds human curation, and a raw
detector cannot match it by construction.

**Source:** `functions/construct_connectivity.m`; `*_N1sChecked.mat` `checked` field;
verification script output recorded in `results/03_ec_vs_published.csv`.

**Possible consequence:** our EC is denser than the curated matrix where curation
rejected detections, and sparser where curation accepted borderline ones. This
strengthens frozen plan D9's refusal to call `N1sChecked` a gold standard.

---

## A-010 · EC is built per subject, across all of that subject's runs

**Decision:** a subject's EC matrix pools detections from every run.

**Reason:** the published derivative does exactly this — a single-run reconstruction
of sub-01 gives density 0.196 against the published 0.226, and only pooling both
runs reproduces it exactly.

**Source:** verified against the published matrices for the four two-run subjects.

**Possible consequence:** for sub-08, whose two runs share 43 stimulus pairs, a pair
measured twice contributes an OR across runs. That matches the original and is the
reason B-(iv) test-retest is reported separately.

---

## A-011 · Crossed random effects via variational Bayes

**Decision:** the hypothesis A GLMM uses
`statsmodels.BinomialBayesMixedGLM.fit_vb`.

**Reason:** the frozen plan requires crossed electrode random effects
(`(1|electrode_i) + (1|electrode_j)`) so that the ~600 edges touching one electrode
are not counted as 600 independent facts. statsmodels' frequentist `MixedLM` cannot
fit crossed effects for a binomial outcome; the variational-Bayes GLMM can. The plan
already demotes the GLMM to an effect-size estimate secondary to the permutation
test, so an approximate posterior is acceptable there.

**Source:** frozen plan change #3 (v0.1 → v0.2).

**Possible consequence:** VB intervals are typically narrower than the truth. Reported
as a credible interval and explicitly labelled secondary to the permutation p-value.

---

## A-013 · SEEG accepts a positive early peak; ECoG does not

**Decision:** the detector takes both negative and positive peaks for SEEG
(`bipolar=True`) and negative only for ECoG.

**Reason:** Jelsma et al. 2025 §2.5 — "For sEEG data, the ERP had to exceed 3.5
times the baseline SD and could have a negative **or a positive** early sharp
potential." `detect_n1peak_sEEG_ccep.m` runs `peakfinder` twice, with
`extrema=-1` and `extrema=+1`, merges the two sets in sample order, and omits the
`peak_positive` rejection that the ECoG function applies.

**Source:** paper §2.5; `functions/detect_n1peak_sEEG_ccep.m` vs
`functions/detect_n1peak_ECoG_ccep.m`.

**Possible consequence:** this was wrong in the first implementation, which
applied the ECoG rule to everyone and so discarded genuine positive-going SEEG
responses in **8 of 13 patients**. Found only when the paper was read directly;
the code alone had been read for the ECoG arm and the SEEG arm assumed to match.
The cohort was regenerated after the fix.

---

## A-014 · Network metrics follow the paper, with one convention noted

**Decision:** Stage 0 implements the paper's equations 1.1–1.7. Density uses
`N·(N−1)` (eq. 1.3) as primary; the `N·N` convention in `jaccard.m` is computed
alongside. Betweenness is unnormalised, via `networkx` with `normalized=False`.

**Reason:** the two density conventions give median expected Jaccard 0.103 and
0.101 against a published 0.1, so they cannot be distinguished at the reported
precision — but the difference should be visible rather than silently chosen.
The betweenness convention matters more: `networkx` normalises by default and
MATLAB does not, and the default would have doubled every value.

**Source:** Jelsma et al. 2025 §§2.6–2.7; `functions/jaccard.m`,
`functions/calculate_topology.m`.

**Possible consequence:** reproduction targets are met (median Jaccard 0.252 vs
0.25; expected 0.103 vs 0.1; 857 nodes vs the paper's implied 852 df + 5
parameters), so the conventions are almost certainly right.

---

## A-015 · Between-polarity κ is QC, not a gate

**Decision:** between-polarity agreement is measured and reported. It no longer
selects which EC matrix the analysis uses.

**Reason:** as a gate it turned one QC number into a branch in the science, and
when κ landed at 0.580 against a 0.60 threshold the branch had to be arbitrated
by hand. The threshold's provenance was also never recorded — the only 0.6 in the
frozen plan is the inter-reviewer agreement figure quoted for manual CCEP
labelling, which suggests but does not document the intent.

**Source:** `docs/prior-analysis-2026-08/`; frozen plan D5.

**Possible consequence:** κ = 0.580 is still reported prominently as a limit on
resolvable effect size. Nothing is hidden; it simply no longer forks the pipeline.

---

## A-012 · Permutation calibration verified before use

**Decision:** the spatially constrained permutation is used as the primary test, with
block-shift resampling inside electrode groups.

**Reason:** a confirmatory test should be shown to be calibrated before it is fired
once at real data. Across 200 synthetic null cohorts it rejected 4.0% at α = 0.05
(7.0% at 0.10, 17.5% at 0.20; mean p = 0.544) — calibrated, marginally conservative.

**Source:** `tests/test_statistics.py::test_permutation_is_calibrated_under_the_null`.

**Possible consequence:** the naive permutation was *more* conservative than the
block-shift one on these synthetic cohorts (1.5% at α = 0.05). That is because the
synthetic generator gives EC no spatial autocorrelation, which is precisely the
condition under which the plan's "naive is anti-conservative" warning does not bite.
The synthetic comparison therefore cannot confirm that warning on real data.
