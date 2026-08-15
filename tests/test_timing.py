"""Trust tests for event timing and the sample/second convention.

The trap this guards: the BrainVision header's truncated ``SamplingInterval``
makes MNE report 2048.0002097152214 Hz. Using that to convert onsets to samples
drifts ~0.68 sample over a 54-minute recording -- small, systematic, and growing
with time, which is the worst kind.
"""

from __future__ import annotations

import numpy as np
import pytest

from conftest import requires_dataset
from streef import config
from streef.events import epoch_bounds


def test_fs_is_the_integer_not_the_header_value():
    assert config.FS == 2048
    implied = 1e6 / 488.2812
    assert abs(implied - 2048) > 1e-4, "the truncation this guards against is real"
    assert config.FS != implied


def test_window_offsets_match_the_original_find_calls():
    """The MATLAB ``find(tt > x, 1)`` calls resolve to these integers.

    tt(k) = k/2048 - 2 for k = 1..8192, t=0 at k=4096.
    """
    fs = config.FS
    tt = (np.arange(1, config.EPOCH_N_SAMPLES + 1) / fs) - config.EPOCH_PRESTIM_S
    t0 = int(np.flatnonzero(tt == 0)[0]) + 1                # MATLAB index of t=0
    assert t0 == 4096

    first_after_stim = int(np.flatnonzero(tt > 0)[0]) + 1
    n1_start = int(np.flatnonzero(tt > 19 / fs)[0]) + 1
    n1_end = int(np.flatnonzero(tt > 0.1)[0]) + 1
    pf_end = int(np.flatnonzero(tt > 0.5)[0]) + 1
    bl_lo = 1
    bl_hi = int(np.flatnonzero(tt < -0.1)[-1]) + 1
    var_lo = int(np.flatnonzero(tt > -0.5)[0]) + 1
    ccep_lo = int(np.flatnonzero(tt > 0.01)[0]) + 1
    ccep_hi = int(np.flatnonzero(tt < 0.1)[-1]) + 1

    assert config.PEAKFIND_OFFSETS == (first_after_stim - t0, pf_end - t0)
    assert config.N1_WINDOW_OFFSETS == (n1_start - t0, n1_end - t0)
    assert config.BASELINE_OFFSETS == (bl_lo - t0, bl_hi - t0)
    assert config.REREF_VARPRIO_OFFSETS == (var_lo - t0, bl_hi - t0)
    assert config.REREF_VARCCEP_OFFSETS == (ccep_lo - t0, ccep_hi - t0)


def test_n1_window_is_not_exactly_9_to_100_ms():
    """The frozen window is "9-100 ms" in prose; in samples it is 20-205.

    9 ms would be sample 18.4 and the original's ``find(tt > 19/Fs, 1)`` lands on
    20, so the true window opens at 9.77 ms. Documenting the gap here stops
    someone from "fixing" the constant to 18.
    """
    lo, hi = config.N1_WINDOW_OFFSETS
    assert (lo, hi) == (20, 205)
    assert abs(config.offset_to_ms(lo) - 9.765625) < 1e-9
    assert abs(config.offset_to_ms(hi) - 100.09765625) < 1e-9
    assert config.offset_to_ms(lo) > 9.0


def test_baseline_slice_shape_and_exclusion_of_first_sample():
    sl = config.baseline_slice()
    assert sl.start == 1 and sl.stop == 3892
    assert (sl.stop - sl.start) == 3891       # tt > -2 excludes local index 0


def test_epoch_bounds_are_half_open_and_8192_long():
    start, stop = epoch_bounds(100_000)
    assert start == 100_000 - 4096
    assert stop == 100_000 + 4096
    assert stop - start == config.EPOCH_N_SAMPLES == 8192


def test_ms_offset_round_trip():
    for off in (-4095, -205, 1, 20, 205, 1025):
        assert config.ms_to_offset(config.offset_to_ms(off)) == off


# --------------------------------------------------------------- dataset ------

@requires_dataset
def test_onset_seconds_times_2048_equals_sample_start(dataset_root):
    """Sample-exact at 2048 across every run. This is why FS is an integer here."""
    import pandas as pd

    from streef.events import STIM_TRIAL_TYPE, load_events
    from streef.io import all_runs

    worst = 0.0
    for paths in all_runs(root=dataset_root):
        df = load_events(paths)
        stim = df[df["trial_type"] == STIM_TRIAL_TYPE]
        onset = pd.to_numeric(stim["onset"], errors="coerce")
        sample = pd.to_numeric(stim["sample_start"], errors="coerce")
        worst = max(worst, float(np.nanmax(np.abs(onset * config.FS - sample))))
    assert worst == 0.0, f"max drift {worst} samples at 2048 Hz"


@requires_dataset
def test_mne_sfreq_would_drift(sub01_run):
    """Show the size of the error the convention avoids, rather than asserting a
    belief about it."""
    from streef.io import expected_n_samples, read_raw

    raw = read_raw(sub01_run, preload=False)
    n = expected_n_samples(sub01_run)
    drift = abs(n / config.FS - n / raw.info["sfreq"]) * config.FS
    assert raw.info["sfreq"] != config.FS
    assert 0.1 < drift < 5.0, f"expected a sub-sample-to-few-sample drift, got {drift}"


@requires_dataset
def test_all_stim_onsets_inside_recording(dataset_root):
    from streef.channel_mapping import build_channel_map
    from streef.events import stim_events
    from streef.io import all_runs, expected_n_samples

    for paths in all_runs(root=dataset_root):
        cmap = build_channel_map(paths, dataset_root)
        n = expected_n_samples(paths)
        for ev in stim_events(paths, cmap):
            assert 0 <= ev.onset_sample < n, f"{ev.trial_id} outside [0, {n})"


@requires_dataset
def test_polarity_is_encoded_in_site_order(dataset_root):
    """T01-T02 and T02-T01 are one electrode pair, two polarities, 5 trials each."""
    from collections import Counter

    from streef.channel_mapping import build_channel_map
    from streef.events import stim_events
    from streef.io import find_runs

    paths = find_runs("01", dataset_root)[0]
    cmap = build_channel_map(paths, dataset_root)
    events = stim_events(paths, cmap)

    per_site = Counter(e.site for e in events)
    per_pair = Counter(e.pair for e in events)
    assert set(per_site.values()) == {5}
    assert set(per_pair.values()) == {10}
    assert len(per_site) == 2 * len(per_pair)
    assert {e.polarity for e in events} == {"A", "B"}
