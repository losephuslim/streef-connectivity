"""Trust tests for the N1 detector.

The synthetic-signal principle from the working agreement applies directly: plant
a response at a known latency and amplitude, declare what the detector should
report, then check it. A detector that runs is not a detector that works.
"""

from __future__ import annotations

import numpy as np
import pytest

from conftest import requires_dataset
from streef import config
from streef.ccep import DetectorConfig, detect_n1_waveform, peakfinder


ECOG = DetectorConfig.for_modality("ECOG")


def _waveform(latency_ms=30.0, amplitude=-400.0, noise_sd=5.0, width_ms=8.0,
              seed=0, baseline_sd=None):
    """A synthetic CCEP: gaussian noise plus one negative gaussian deflection."""
    rng = np.random.default_rng(seed)
    sd = baseline_sd if baseline_sd is not None else noise_sd
    x = rng.normal(scale=sd, size=config.EPOCH_N_SAMPLES)
    t_ms = (np.arange(config.EPOCH_N_SAMPLES) - config.T0_INDEX) * 1000.0 / config.FS
    x += amplitude * np.exp(-((t_ms - latency_ms) ** 2) / (2 * width_ms ** 2))
    return x


# ------------------------------------------------------------- peakfinder -----

def test_peakfinder_finds_a_single_minimum():
    x = np.zeros(200)
    x[100] = -50.0
    locs, mags = peakfinder(x, sel=10.0, extrema=-1)
    assert 100 in locs.tolist()
    assert mags[locs.tolist().index(100)] == -50.0


def test_peakfinder_returns_negative_magnitudes_for_minima():
    x = -np.abs(np.sin(np.linspace(0, 6 * np.pi, 500))) * 100
    locs, mags = peakfinder(x, sel=10.0, extrema=-1)
    assert locs.size > 0
    assert np.all(mags <= 0)


def test_peakfinder_selectivity_suppresses_shallow_wiggles():
    """``sel`` is an amplitude, not a sample count -- a big ``sel`` drops small dips."""
    t = np.linspace(0, 4 * np.pi, 600)
    x = -100 * np.sin(t) - 5 * np.sin(20 * t)
    few = peakfinder(x, sel=50.0, extrema=-1)[0]
    many = peakfinder(x, sel=1.0, extrema=-1)[0]
    assert few.size < many.size


def test_peakfinder_handles_flat_and_empty_input():
    assert peakfinder(np.zeros(100), sel=10.0, extrema=-1)[0].size == 0
    assert peakfinder(np.array([]), sel=10.0, extrema=-1)[0].size == 0


# ---------------------------------------------------------- N1 detection ------

def test_planted_n1_is_found_at_the_planted_latency():
    """Declared first: a -400 µV response planted at 30 ms must be reported at
    30 ms +/- one sample."""
    res = detect_n1_waveform(_waveform(latency_ms=30.0, amplitude=-400.0), ECOG)
    assert res["detected"]
    assert abs(res["n1_latency_ms"] - 30.0) <= config.offset_to_ms(1) + 1e-9
    assert -460 < res["n1_amplitude_uv"] < -340


@pytest.mark.parametrize("latency", [12.0, 20.0, 45.0, 80.0, 95.0])
def test_latency_is_recovered_across_the_window(latency):
    res = detect_n1_waveform(_waveform(latency_ms=latency, amplitude=-500.0), ECOG)
    assert res["detected"], latency
    assert abs(res["n1_latency_ms"] - latency) < 1.0


def test_response_before_the_window_is_not_reported():
    """A deflection at 5 ms is inside the artefact window and must be given up.

    This is the cost the frozen plan accepts (D4): sub-9 ms responses are not
    measurable here, and the detector must not pretend otherwise.
    """
    res = detect_n1_waveform(_waveform(latency_ms=5.0, amplitude=-800.0, width_ms=1.5),
                             ECOG)
    assert not res["detected"]
    assert res["reason"] in {"no_peak_in_n1_window", "below_threshold"}


def test_response_after_100ms_is_not_reported():
    """A large deflection at 160 ms is outside the frozen window and must not be
    reported as an N1. Either rejection reason is acceptable -- what matters is
    that the late response is never credited; noise inside the window may still
    produce a sub-threshold candidate."""
    res = detect_n1_waveform(_waveform(latency_ms=160.0, amplitude=-800.0), ECOG)
    assert not res["detected"]
    assert res["reason"] in {"no_peak_in_n1_window", "below_threshold"}


def test_subthreshold_response_is_rejected():
    """Amplitude below 2.6 x baseline SD is not an N1 -- with the 50 µV floor,
    that means anything shallower than 130 µV."""
    res = detect_n1_waveform(_waveform(latency_ms=30.0, amplitude=-100.0, noise_sd=3.0),
                             ECOG)
    assert not res["detected"]
    assert res["reason"] == "below_threshold"


def test_threshold_uses_the_min_sd_floor():
    """A very quiet baseline must not make a tiny bump significant."""
    quiet = detect_n1_waveform(
        _waveform(latency_ms=30.0, amplitude=-60.0, noise_sd=0.5), ECOG)
    assert not quiet["detected"]
    assert quiet["baseline_sd_uv"] == ECOG.min_sd_uv
    assert quiet["sd_floored"]


def test_saturated_peak_is_rejected():
    res = detect_n1_waveform(_waveform(latency_ms=30.0, amplitude=-5000.0), ECOG)
    assert not res["detected"]
    assert res["reason"] == "saturated"


def test_pure_noise_rarely_produces_a_detection():
    """False-positive rate on baseline-only signal must be low."""
    hits = sum(detect_n1_waveform(_waveform(amplitude=0.0, noise_sd=20.0, seed=s),
                                  ECOG)["detected"] for s in range(60))
    assert hits <= 3, f"{hits}/60 false positives on pure noise"


def test_nan_in_response_window_is_reported_not_guessed():
    x = _waveform()
    x[config.T0_INDEX + 50] = np.nan
    res = detect_n1_waveform(x, ECOG)
    assert not res["detected"]
    assert res["reason"] == "nan_in_response_window"


def test_positive_peak_is_not_an_n1():
    x = _waveform(latency_ms=30.0, amplitude=+600.0, noise_sd=3.0)
    res = detect_n1_waveform(x, ECOG)
    assert not res["detected"]


def test_largest_peak_wins_when_several_are_present():
    x = _waveform(latency_ms=25.0, amplitude=-200.0, noise_sd=3.0)
    t_ms = (np.arange(config.EPOCH_N_SAMPLES) - config.T0_INDEX) * 1000.0 / config.FS
    x += -600.0 * np.exp(-((t_ms - 70.0) ** 2) / (2 * 8.0 ** 2))
    res = detect_n1_waveform(x, ECOG)
    assert res["detected"]
    assert abs(res["n1_latency_ms"] - 70.0) < 1.5


def test_modality_parameters_differ_as_the_original_prescribes():
    ecog = DetectorConfig.for_modality("ECOG")
    seeg = DetectorConfig.for_modality("SEEG")
    assert (ecog.amplitude_thresh, ecog.min_sd_uv, ecog.sel) == (2.6, 50.0, 20.0)
    assert (seeg.amplitude_thresh, seeg.min_sd_uv, seeg.sel) == (3.5, 16.0, 0.0)


def test_threshold_sweep_is_monotone():
    """Raising the threshold can only remove detections, never add them."""
    waves = [_waveform(latency_ms=30.0, amplitude=-a, noise_sd=25.0, seed=s)
             for s, a in enumerate(np.linspace(100, 600, 30))]
    counts = []
    for thr in config.THRESHOLD_SWEEP:
        cfg = DetectorConfig.for_modality("ECOG", amplitude_thresh=thr)
        counts.append(sum(detect_n1_waveform(w, cfg)["detected"] for w in waves))
    assert counts == sorted(counts, reverse=True)


def test_wrong_shape_raises():
    from streef.ccep import DetectionError

    with pytest.raises(DetectionError):
        detect_n1_waveform(np.zeros(100), ECOG)


# --------------------------------------------------------------- EC edge ------

def test_undirected_ec_links_both_stim_contacts():
    """[ORIG] a response links both contacts of the pair to the responder."""
    import pandas as pd

    from streef.ccep import ec_matrix_undirected

    class _CM:
        subject, run = "TT", "000"
        node_names = ["A", "B", "C", "D"]
        n_nodes = 4

        def index_of(self, n):
            return self.node_names.index(n)

    det = pd.DataFrame([
        {"source_a": "A", "source_b": "B", "target": "C", "target_index": 2,
         "detected": True, "reason": ""},
        {"source_a": "A", "source_b": "B", "target": "D", "target_index": 3,
         "detected": False, "reason": ""},
    ])
    ec = ec_matrix_undirected(det, _CM())
    assert ec[2, 0] == ec[0, 2] == 1
    assert ec[2, 1] == ec[1, 2] == 1
    assert ec[3, 0] == 0
    np.testing.assert_array_equal(ec, ec.T)


# --------------------------------------------------------------- dataset ------

@requires_dataset
def test_detector_on_real_sub01_pair_produces_plausible_n1s(sub01_run, sub01_cmap):
    """A smoke test on real data: some N1s, latencies inside the window.

    Deliberately weak assertions -- this checks the machinery runs on real signal,
    it does not test a scientific claim.
    """
    from streef.ccep import detect_n1_matrix
    from streef.events import artefact_spans, classify_trials, stim_events
    from streef.io import expected_n_samples
    from streef.preprocessing import apply_adjusted_car, average_by, extract_epochs

    events = stim_events(sub01_run, sub01_cmap)
    n = expected_n_samples(sub01_run)
    trials = classify_trials(events, n, artefact_spans(sub01_run))
    keep = trials["pair"] == trials["pair"].iloc[0]
    subset = trials[keep].copy()

    ep = extract_epochs(sub01_run, sub01_cmap, events, subset)
    reref, _ = apply_adjusted_car(ep, sub01_cmap)
    avg, groups = average_by(reref, ["site"])
    det = detect_n1_matrix(avg, groups, sub01_cmap,
                           DetectorConfig.for_modality(sub01_cmap.modality))

    hits = det[det["detected"]]
    assert len(det) == len(groups) * sub01_cmap.n_nodes
    assert hits["n1_latency_ms"].between(9.0, 101.0).all()
    assert (hits["n1_amplitude_uv"] < 0).all()
