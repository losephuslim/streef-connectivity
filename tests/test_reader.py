"""Trust tests for raw sample access.

The synthetic suite plants values whose sample and channel index can be read back
out of the value itself (``value = sample*1000 + channel``), so a wrong answer
says *how* it is wrong rather than just "numbers differ".

``bigendian-MUSTFAIL`` is a deliberately corrupt file. It must fail. A suite in
which everything passes has not demonstrated that it can fail.
"""

from __future__ import annotations

import numpy as np
import pytest

from conftest import requires_dataset
from streef.io import DatasetError, expected_n_samples, parse_vhdr, read_segment_uv
from streef.raw_reader import BrainVisionStream, compare_with_mne


def _expected(sample, channel):
    return float(sample * 1000 + channel)


# ------------------------------------------------------------- synthetic ------

@pytest.mark.parametrize("case", ["clean", "tsv-shuffled", "subset", "short"])
def test_custom_reader_exact_on_synthetic(synth_dir, synth_manifest, case):
    """Every planted value comes back bit-exact from the custom reader."""
    entry = next(c for c in synth_manifest["cases"] if c["case"] == case)
    stream = BrainVisionStream(synth_dir / entry["vhdr"])

    assert stream.n_samples == entry["n_samples"]
    assert stream.n_channels == entry["n_channels"]
    assert stream.ch_names == entry["vhdr_channel_order"]

    block = stream.read_segment(0, stream.n_samples)
    s = np.arange(stream.n_samples)[:, None]
    c = np.arange(stream.n_channels)[None, :]
    np.testing.assert_array_equal(block, (s * 1000 + c).astype(float))


def test_bigendian_must_fail(synth_dir, synth_manifest):
    """Negative control: the corrupt file must NOT read correctly."""
    entry = next(c for c in synth_manifest["cases"] if c["_byteorder_tag"] == "BE")
    stream = BrainVisionStream(synth_dir / entry["vhdr"])
    block = stream.read_segment(0, 10)
    expected = (np.arange(10)[:, None] * 1000
                + np.arange(stream.n_channels)[None, :]).astype(float)
    assert not np.allclose(block, expected), (
        "the big-endian control file read as if it were valid -- the trust suite "
        "cannot detect byte-order errors and is therefore not trustworthy"
    )


def test_seek_path_matches_memmap_path(synth_dir, synth_manifest):
    """Two independent address computations must agree."""
    entry = next(c for c in synth_manifest["cases"] if c["case"] == "clean")
    stream = BrainVisionStream(synth_dir / entry["vhdr"])
    rng = np.random.default_rng(0)
    for _ in range(50):
        s = int(rng.integers(0, stream.n_samples))
        c = int(rng.integers(0, stream.n_channels))
        assert stream.read_value(s, c) == _expected(s, c)
        assert stream.read_value(s, c) == float(stream.memmap[s, c])


def test_byte_offset_formula(synth_dir, synth_manifest):
    entry = next(c for c in synth_manifest["cases"] if c["case"] == "clean")
    stream = BrainVisionStream(synth_dir / entry["vhdr"])
    assert stream.byte_offset(0, 0) == 0
    assert stream.byte_offset(1, 0) == stream.n_channels * 4
    assert stream.byte_offset(0, 1) == 4
    assert stream.byte_offset(3, 5) == (3 * stream.n_channels + 5) * 4


def test_boundaries_raise_never_pad(synth_dir, synth_manifest):
    """Out-of-range reads raise. Padding a short epoch would be a silent lie."""
    entry = next(c for c in synth_manifest["cases"] if c["case"] == "short")
    stream = BrainVisionStream(synth_dir / entry["vhdr"])
    n = stream.n_samples

    np.testing.assert_array_equal(stream.read_segment(0, 1)[0],
                                  [_expected(0, c) for c in range(stream.n_channels)])
    np.testing.assert_array_equal(stream.read_segment(n - 1, n)[0],
                                  [_expected(n - 1, c) for c in range(stream.n_channels)])
    with pytest.raises(IndexError):
        stream.read_segment(-1, 2)
    with pytest.raises(IndexError):
        stream.read_segment(0, n + 1)
    with pytest.raises(ValueError):
        stream.read_segment(2, 2)
    with pytest.raises(IndexError):
        stream.byte_offset(n, 0)


def test_filesize_consistency(synth_dir, synth_manifest):
    for entry in synth_manifest["cases"]:
        stream = BrainVisionStream(synth_dir / entry["vhdr"])
        assert (stream.n_samples * stream.n_channels * 4
                == entry["expected_bytes"] == entry["actual_bytes"])


def test_unsupported_layout_is_rejected(synth_dir, synth_manifest, tmp_path):
    """A VECTORIZED header must be refused, not silently misread."""
    entry = next(c for c in synth_manifest["cases"] if c["case"] == "clean")
    text = (synth_dir / entry["vhdr"]).read_text(encoding="utf-8")
    bad = tmp_path / "bad.vhdr"
    bad.write_text(text.replace("MULTIPLEXED", "VECTORIZED"), encoding="utf-8")
    (tmp_path / entry["eeg"]).write_bytes((synth_dir / entry["eeg"]).read_bytes())
    with pytest.raises(DatasetError, match="MULTIPLEXED"):
        BrainVisionStream(bad)


# --------------------------------------------------------------- dataset ------

@requires_dataset
def test_header_assumptions_hold_for_every_run(dataset_root):
    """All 18 runs must be BINARY / MULTIPLEXED / IEEE_FLOAT_32 / ~2048 Hz."""
    from streef.io import all_runs, check_vhdr_assumptions

    runs = all_runs(root=dataset_root)
    assert len(runs) == 18
    for paths in runs:
        info = check_vhdr_assumptions(paths.vhdr)
        assert info["data_orientation"] == "MULTIPLEXED"
        assert info["binary_format"] == "IEEE_FLOAT_32"


@requires_dataset
def test_filesize_matches_header_for_every_run(dataset_root):
    from streef.io import all_runs

    for paths in all_runs(root=dataset_root):
        n = expected_n_samples(paths)           # raises if not an exact multiple
        assert n > 0


@requires_dataset
def test_custom_reader_matches_mne_random_windows(sub01_run):
    """D-002: the two readers must return the same physical signal.

    Units are reconciled first -- MNE returns volts, the custom reader µV.
    """
    result = compare_with_mne(sub01_run, n_windows=8, window=512, seed=1)
    assert result["max_abs_err_uv"] < 1e-6, result
    assert result["max_abs_err_seek_vs_memmap_uv"] == 0.0


@requires_dataset
def test_readers_agree_across_multiple_runs(dataset_root):
    from streef.io import find_runs

    for sub in ("01", "06", "12"):
        for paths in find_runs(sub, dataset_root):
            res = compare_with_mne(paths, n_windows=3, window=256, seed=7)
            assert res["max_abs_err_uv"] < 1e-6, res


@requires_dataset
def test_mne_and_vhdr_agree_on_channel_order(dataset_root):
    from streef.io import all_runs, read_raw

    for paths in all_runs(root=dataset_root):
        info = parse_vhdr(paths.vhdr)
        raw = read_raw(paths, preload=False)
        assert list(raw.ch_names) == info["ch_names"], paths.label


@requires_dataset
def test_boundary_sample_access(sub01_run):
    """First, middle, and last samples are reachable; past the end is not."""
    n = expected_n_samples(sub01_run)
    assert read_segment_uv(sub01_run, 0, 4).shape[1] == 4
    assert read_segment_uv(sub01_run, n // 2, n // 2 + 4).shape[1] == 4
    assert read_segment_uv(sub01_run, n - 4, n).shape[1] == 4
    with pytest.raises(IndexError):
        read_segment_uv(sub01_run, n - 2, n + 2)


@requires_dataset
def test_reading_does_not_preload(sub01_run):
    """A 3.5 GB recording must not be pulled into RAM to read four samples."""
    from streef.io import read_raw

    raw = read_raw(sub01_run, preload=False)
    assert raw.preload is False
