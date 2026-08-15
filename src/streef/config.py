"""Frozen constants and sample-index conventions.

Every number in this module is traceable to one of:
  [PLAN]  docs/analysis-plan-v0.2-FROZEN.md
  [ORIG]  github.com/UMCU-EpiLAB/umcuEpi_CCEP_DTI (original STReEF/Jelsma pipeline)
  [BIDS]  the dataset's own metadata
Nothing here may be changed after seeing confirmatory results (CLAUDE.md 개정 2, rule 10).

--------------------------------------------------------------------------------
THE SAMPLING-RATE TRAP
--------------------------------------------------------------------------------
The BrainVision header stores ``SamplingInterval=4.882812e+02`` µs, which is
488.28125 truncated at 7 digits. Inverting it gives 2048.0002097152214 Hz, and
that is what MNE reports as ``raw.info['sfreq']``. The dataset's own
``ieeg.json`` says 2048, and ``events.tsv`` satisfies ``onset * 2048 ==
sample_start`` exactly (audit/RESULTS-2026-08-14.md, max error 0.000000 sample).

Therefore: FS = 2048 exactly, all windows are integer sample offsets, and
``sample_start`` is never recomputed from seconds. Using MNE's sfreq to convert
onsets would drift ~0.68 sample by the end of a 54-minute recording.

--------------------------------------------------------------------------------
SAMPLE-OFFSET CONVENTION
--------------------------------------------------------------------------------
``o`` = stimulus onset sample, 0-based, taken verbatim from ``events.tsv``.
An epoch is the half-open range ``[o - 4096, o + 4096)`` -> 8192 samples, with
t=0 at local index ``T0_INDEX = 4096``.

The window offsets below are transcribed from the original MATLAB, which builds
``tt = (1:8192)/2048 - 2`` and then indexes it with ``find(tt > x, 1)``. Those
``find`` calls resolve to specific integers; they are written out here so the
sample arithmetic is auditable instead of hidden inside a float comparison.
Worked example: ``n1_samples_start = find(tt > 19/2048, 1)``. ``tt(4115) =
19/2048`` exactly, which is not ``>``, so the answer is 4115+1 = 4116, i.e. 20
samples after t=0 (9.77 ms) -- not 19.
"""

from __future__ import annotations

# ---------------------------------------------------------------- sampling ---
FS = 2048                      # [BIDS] ieeg.json SamplingFrequency, exact by convention
VHDR_SFREQ_IS_TRUNCATED = True  # see module docstring

# ------------------------------------------------------------------ epochs ---
# [PLAN] D3: epoch [-2, +2] s, baseline [-2, -0.1] s
EPOCH_LENGTH_S = 4
EPOCH_PRESTIM_S = 2
EPOCH_N_SAMPLES = EPOCH_LENGTH_S * FS          # 8192
T0_INDEX = EPOCH_PRESTIM_S * FS                # 4096, local index of the stimulus

# Offsets relative to T0_INDEX, inclusive on both ends. [ORIG] transcribed.
BASELINE_OFFSETS = (-4095, -205)   # tt > -2  & tt < -0.1     (3891 samples)
PEAKFIND_OFFSETS = (1, 1025)       # find(tt>0,1) .. find(tt>0.5,1)
N1_WINDOW_OFFSETS = (20, 205)      # find(tt>19/Fs,1) .. find(tt>0.1,1)  = 9.77..100.1 ms
REREF_VARPRIO_OFFSETS = (-1023, -205)   # tt > -0.5 & tt < -0.1
REREF_VARCCEP_OFFSETS = (21, 204)       # find(tt>0.01,1) .. find(tt<0.1,1,'last')

# ---------------------------------------------------------------- detector ---
# [ORIG] scripts/STReEF01_preprocessCCEP.m dispatches on channel type. The frozen
# plan's "2.6 x baseline SD" is the ECoG arm; its qualifier "N1sChecked와 동일
# 정의" is what pins the SEEG arm, and the published SEEG derivatives do carry
# amplitude_thresh = 3.5 (verified for sub-06/09/13). See docs/AUTO-DECISIONS.md.
# ``bipolar``: SEEG accepts a negative OR positive early sharp potential;
# ECoG accepts negative only (Jelsma et al. 2025 §2.5, and the two detector
# functions in the original repository).
DETECTOR_PARAMS = {
    "ECOG": {"amplitude_thresh": 2.6, "min_sd_uv": 50.0, "sel": 20.0,
             "bipolar": False},
    "SEEG": {"amplitude_thresh": 3.5, "min_sd_uv": 16.0, "sel": 0.0,
             "bipolar": True},
}
N1_PEAK_RANGE_MS = 100          # [PLAN] D6 / [ORIG] cfg.n1_peak_range
SATURATION_UV = 3000.0          # [ORIG] peaks beyond this are amplifier saturation

# ------------------------------------------------------------ re-reference ---
# [ORIG] functions/rerefCCEPdata.m. The comment there says 5%, the code uses 10%.
REREF_MIN_POOL_FRACTION = 0.10

# --------------------------------------------------------------- protocol ----
MIN_TRIALS_PER_STIMPAIR = 5     # [ORIG] preprocess_ECoG.m minstim
N_POLARITIES = 2                # [PLAN] D5: 5 + 5, not 10 identical repeats
POLARITY_GATE_KAPPA = 0.60      # [PLAN] D5 / B-(ii)

# ---------------------------------------------------------------- cohort -----
AGES = {"01": 15, "02": 27, "03": 37, "04": 44, "05": 17, "06": 45, "07": 50,
        "08": 50, "09": 25, "10": 16, "11": 17, "12": 14, "13": 10}
ALL_SUBJECTS = tuple(f"{i:02d}" for i in range(1, 14))
PILOT_SUBJECT = "01"            # [PLAN] §1

# [PLAN] §1: 09 and 13 have all-'no' SOZ labels -> not localised, excluded from
# A and C primary; they stay in B, which is SOZ-independent.
SOZ_NOT_LOCALISED = ("09", "13")
HYPOTHESIS_A_SUBJECTS = tuple(s for s in ALL_SUBJECTS if s not in SOZ_NOT_LOCALISED)
HYPOTHESIS_B_SUBJECTS = ALL_SUBJECTS
# [PLAN] §1 / audit: 07 contributes only 6 unilateral-SOZ pairs under the purity rule.
HYPOTHESIS_C_EXCLUDED = SOZ_NOT_LOCALISED + ("07",)
HYPOTHESIS_C_SUBJECTS = tuple(s for s in ALL_SUBJECTS if s not in HYPOTHESIS_C_EXCLUDED)

# ------------------------------------------------------------- statistics ----
N_PERMUTATIONS = 10_000         # [PLAN] A confirmatory
ALPHA = 0.05                    # two-sided
PERMUTATION_SEED = 20260815     # fixed before any confirmatory run

# ------------------------------------------------------------- sensitivity ---
ARTEFACT_WINDOW_SENSITIVITY_MS = (0, 12)   # [PLAN] D4 sensitivity arm
DISTANCE_FLOOR_MM = 15.0                   # [PLAN] D8 sensitivity arm
THRESHOLD_SWEEP = (2.0, 2.2, 2.4, 2.6, 2.8, 3.0, 3.2, 3.4, 3.6, 3.8, 4.0)  # [PLAN] D7


def baseline_slice() -> slice:
    """Local-index slice of the baseline window inside an epoch."""
    lo, hi = BASELINE_OFFSETS
    return slice(T0_INDEX + lo, T0_INDEX + hi + 1)


def offsets_to_slice(offsets: tuple[int, int]) -> slice:
    lo, hi = offsets
    return slice(T0_INDEX + lo, T0_INDEX + hi + 1)


def offset_to_ms(offset: int) -> float:
    """Sample offset from stimulus -> milliseconds. Uses FS, never the vhdr value."""
    return 1000.0 * offset / FS


def ms_to_offset(ms: float) -> int:
    """Milliseconds -> sample offset, rounded half away from zero like MATLAB."""
    import math
    x = ms * FS / 1000.0
    return int(math.floor(x + 0.5)) if x >= 0 else int(math.ceil(x - 0.5))
