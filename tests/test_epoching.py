"""Trust tests for epoching, boundary handling, QC, and the adjusted CAR.

The headline case is real: sub-04 run-021359 fires its first pulse about 0.1 s
into the recording, so the frozen [-2, +2] s epoch runs off the front of the
file. It must be excluded and counted -- never padded, never silently dropped.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from conftest import requires_dataset
from streef import config
from streef.events import classify_trials, epoch_bounds
from streef.preprocessing import (
    adjusted_car_single_trial,
    baseline_correct,
    PreprocessingError,
)


class _Ev:
    """Minimal stand-in for StimEvent, so boundary logic can be tested without data."""

    def __init__(self, index, onset_sample, site="A-B", polarity="A"):
        self.index = index
        self.onset_sample = onset_sample
        self.site = site
        self.pair = tuple(sorted(site.split("-")))
        self.polarity = polarity
        self.current_a = 0.008
        self.subject = "TT"
        self.run = "000"
        self.onset_s = onset_sample / config.FS

    @property
    def trial_id(self):
        return f"sub-TT/run-000/ev{self.index:05d}/{self.site}@{self.onset_sample}"


def test_trial_starting_too_early_is_excluded_not_padded():
    """The sub-04 situation, in miniature: a pulse 0.1 s into the recording."""
    early = int(0.1 * config.FS)
    events = [_Ev(0, early), _Ev(1, 500_000)]
    trials = classify_trials(events, n_samples=1_000_000, artefacts=[])

    assert not trials.loc[0, "included"]
    assert trials.loc[0, "exclusion_reason"] == "boundary_start_before_recording"
    assert trials.loc[1, "included"]
    assert epoch_bounds(early)[0] < 0


def test_trial_ending_after_recording_is_excluded():
    n = 200_000
    events = [_Ev(0, n - 100)]
    trials = classify_trials(events, n_samples=n, artefacts=[])
    assert not trials.loc[0, "included"]
    assert trials.loc[0, "exclusion_reason"] == "boundary_end_after_recording"


def test_exclusion_always_carries_a_reason():
    events = [_Ev(0, 10), _Ev(1, 500_000), _Ev(2, 999_990)]
    trials = classify_trials(events, n_samples=1_000_000, artefacts=[])
    excluded = trials[~trials["included"]]
    assert len(excluded) == 2
    assert (excluded["exclusion_reason"].str.len() > 0).all()


def test_all_channel_artefact_overlap_excludes_the_trial():
    """Overlap is judged against the whole [-2, +2] epoch (literal reading of D3)."""
    onset = 500_000
    start, stop = epoch_bounds(onset)
    artefacts = [{"index": 0, "start": stop - 10, "end": stop + 5_000, "channels": None}]
    trials = classify_trials([_Ev(0, onset)], 1_000_000, artefacts)
    assert not trials.loc[0, "included"]
    assert trials.loc[0, "exclusion_reason"] == "artefact_overlap"

    far = [{"index": 0, "start": stop + 1, "end": stop + 5_000, "channels": None}]
    trials = classify_trials([_Ev(0, onset)], 1_000_000, far)
    assert trials.loc[0, "included"]


def test_channel_specific_artefact_does_not_exclude_the_trial():
    onset = 500_000
    start, _ = epoch_bounds(onset)
    artefacts = [{"index": 0, "start": start + 10, "end": start + 20,
                  "channels": ["X1", "X2"]}]
    trials = classify_trials([_Ev(0, onset)], 1_000_000, artefacts)
    assert trials.loc[0, "included"]
    assert trials.loc[0, "artefact_channels"] == "X1,X2"


def test_baseline_correction_zeroes_the_baseline_median():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2, 3, config.EPOCH_N_SAMPLES)) + 42.0
    out = baseline_correct(x)
    med = np.median(out[..., config.baseline_slice()], axis=-1)
    np.testing.assert_allclose(med, 0.0, atol=1e-9)


def test_baseline_correction_uses_median_not_mean():
    """A single huge spike in the baseline must not move the correction much."""
    x = np.zeros((1, 1, config.EPOCH_N_SAMPLES))
    x[0, 0, 100] = 10_000.0
    out = baseline_correct(x)
    assert abs(out[0, 0, 5_000]) < 1e-9      # median unaffected by one outlier


# -------------------------------------------------------- adjusted CAR --------

def _synthetic_trial(n_ch=20, noise=5.0, seed=0):
    """Quiet channels, two noisy ones, and a clean CCEP on a target channel."""
    rng = np.random.default_rng(seed)
    x = rng.normal(scale=noise, size=(n_ch, config.EPOCH_N_SAMPLES))
    x += 30.0                                     # a common offset the CAR should remove
    x[5] += rng.normal(scale=noise * 20, size=config.EPOCH_N_SAMPLES)
    x[6] += rng.normal(scale=noise * 20, size=config.EPOCH_N_SAMPLES)
    t = np.arange(config.EPOCH_N_SAMPLES) - config.T0_INDEX
    ccep = -300.0 * np.exp(-((t - 60) ** 2) / (2 * 15.0 ** 2))
    x[9] += ccep
    return x, ccep


def test_adjusted_car_blanks_the_stimulating_contacts():
    x, _ = _synthetic_trial()
    res = adjusted_car_single_trial(x, (0, 1))
    assert np.all(np.isnan(res["data"][0]))
    assert np.all(np.isnan(res["data"][1]))
    assert 0 not in res["pool"] and 1 not in res["pool"]


def test_adjusted_car_pool_meets_the_ten_percent_floor():
    x, _ = _synthetic_trial(n_ch=40)
    res = adjusted_car_single_trial(x, (0, 1))
    assert res["n_pool"] >= res["target_pool"] >= 1
    assert res["target_pool"] == int(np.ceil(config.REREF_MIN_POOL_FRACTION * 40))


def test_adjusted_car_removes_common_offset_and_keeps_the_ccep():
    """The reference must take the shared component, not the evoked response."""
    x, ccep = _synthetic_trial()
    res = adjusted_car_single_trial(x, (0, 1))
    out = res["data"][9]
    peak_before = np.nanmin(x[9][config.offsets_to_slice((20, 205))])
    peak_after = np.nanmin(out[config.offsets_to_slice((20, 205))])
    assert peak_after < -150, "the CCEP was destroyed by re-referencing"
    assert abs(peak_after - peak_before) < 100
    quiet_after = np.nanmedian(res["data"][12][config.baseline_slice()])
    assert abs(quiet_after) < 15, "the common offset survived re-referencing"


def test_adjusted_car_prefers_quiet_channels():
    """The two deliberately noisy channels should not dominate the pool."""
    x, _ = _synthetic_trial(n_ch=40)
    res = adjusted_car_single_trial(x, (0, 1))
    assert 5 not in res["pool"][:res["target_pool"]] or 6 not in res["pool"]


def test_adjusted_car_errors_when_pool_would_be_empty():
    x = np.full((5, config.EPOCH_N_SAMPLES), np.nan)
    with pytest.raises(PreprocessingError):
        adjusted_car_single_trial(x, (0, 1))


# --------------------------------------------------------------- dataset ------

@requires_dataset
def test_sub04_early_trial_is_excluded_in_the_real_data(dataset_root):
    """The documented real boundary case, checked against the actual recording."""
    from streef.channel_mapping import build_channel_map
    from streef.events import artefact_spans, stim_events
    from streef.io import expected_n_samples, find_runs

    runs = {p.run: p for p in find_runs("04", dataset_root)}
    paths = runs.get("021359")
    if paths is None:
        pytest.skip("sub-04 run-021359 not present")

    cmap = build_channel_map(paths, dataset_root)
    events = stim_events(paths, cmap)
    n = expected_n_samples(paths)
    trials = classify_trials(events, n, artefact_spans(paths))

    first = trials.sort_values("onset_sample").iloc[0]
    assert first["onset_sample"] < config.T0_INDEX, (
        f"expected an early first pulse, got sample {first['onset_sample']}"
    )
    assert not first["included"]
    assert "boundary" in first["exclusion_reason"]


@requires_dataset
def test_epochs_have_exactly_8192_samples(sub01_run, sub01_cmap):
    from streef.events import artefact_spans, stim_events
    from streef.io import expected_n_samples
    from streef.preprocessing import extract_epochs

    events = stim_events(sub01_run, sub01_cmap)[:6]
    n = expected_n_samples(sub01_run)
    trials = classify_trials(events, n, artefact_spans(sub01_run))
    ep = extract_epochs(sub01_run, sub01_cmap, events, trials)
    assert ep.data.shape[1:] == (sub01_cmap.n_nodes, config.EPOCH_N_SAMPLES)
    assert len(ep.meta) == ep.data.shape[0]


@requires_dataset
def test_epoch_content_matches_a_direct_raw_read(sub01_run, sub01_cmap):
    """The epoch really is the samples around the stimulus, on the right channel."""
    from streef.events import artefact_spans, stim_events
    from streef.io import expected_n_samples
    from streef.preprocessing import extract_epochs
    from streef.raw_reader import BrainVisionStream

    events = stim_events(sub01_run, sub01_cmap)[:3]
    n = expected_n_samples(sub01_run)
    trials = classify_trials(events, n, artefact_spans(sub01_run))
    ep = extract_epochs(sub01_run, sub01_cmap, events, trials)

    stream = BrainVisionStream(sub01_run.vhdr)
    row = ep.meta.loc[0]
    start, stop = int(row["epoch_start"]), int(row["epoch_stop"])
    node = 7
    vhdr_idx = stream.ch_names.index(ep.node_names[node])
    direct = stream.read_segment(start, stop, channels=[vhdr_idx])[:, 0]
    direct = direct - np.median(direct[config.baseline_slice()])
    np.testing.assert_allclose(ep.data[0, node], direct, atol=1e-6)

    # t=0 sits exactly on the annotated stimulus sample.
    assert start + config.T0_INDEX == int(row["onset_sample"])
