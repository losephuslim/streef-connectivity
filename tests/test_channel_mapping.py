"""Trust tests for the three-tier channel identity chain.

This is the failure mode that reader cross-validation cannot reach: MNE and the
custom reader both take channel order from the same vhdr, so a mapping bug moves
both together and they agree beautifully on the wrong electrode.

The synthetic ``subset`` case is built specifically for this -- auxiliary
channels interleaved among the analysis ones, one channel marked bad, and a
``ch_select`` list that is neither contiguous nor in vhdr order.
"""

from __future__ import annotations

import numpy as np
import pytest

from conftest import requires_dataset
from streef.channel_mapping import ChannelMappingError, _require_unique
from streef.io import parse_vhdr, read_tsv


def test_synthetic_subset_defeats_positional_matching(synth_dir, synth_manifest):
    """Name-based mapping is right; taking the first N channels is wrong.

    Encodes the trap explicitly: if anyone ever "simplifies" the mapping to a
    slice, this test says what breaks.
    """
    entry = next(c for c in synth_manifest["cases"] if c["case"] == "subset")
    vhdr_order = entry["vhdr_channel_order"]
    ch_select = entry["ch_select"]
    truth = entry["expected_name_to_vhdr_index"]

    by_name = {name: vhdr_order.index(name) for name in ch_select}
    assert by_name == truth

    naive_prefix = vhdr_order[:len(ch_select)]
    assert naive_prefix != ch_select, "the subset case must defeat prefix slicing"

    positional = {name: i for i, name in enumerate(ch_select)}
    assert positional != truth, "the subset case must defeat positional matching"

    assert sorted(truth.values()) != list(range(len(ch_select))), (
        "ch_select must be non-contiguous in vhdr space for this test to bite"
    )


def test_synthetic_tsv_order_differs_from_vhdr(synth_dir, synth_manifest):
    entry = next(c for c in synth_manifest["cases"] if c["case"] == "tsv-shuffled")
    assert entry["vhdr_channel_order"] != entry["tsv_channel_order"]
    assert set(entry["vhdr_channel_order"]) == set(entry["tsv_channel_order"])


def test_duplicate_names_are_rejected():
    with pytest.raises(ChannelMappingError, match="duplicate"):
        _require_unique(["A", "B", "A"], "test")
    _require_unique(["A", "B", "C"], "test")     # must not raise


def test_synthetic_subset_marks_bad_channel(synth_dir, synth_manifest):
    """The bad channel exists in metadata and is absent from ch_select.

    A ch_select entry that *is* marked bad would be a contradiction, and the
    real mapping raises on it rather than dropping it.
    """
    entry = next(c for c in synth_manifest["cases"] if c["case"] == "subset")
    tsv = read_tsv(synth_dir / entry["channels_tsv"])
    bad = tsv.loc[tsv["status"] == "bad", "name"].tolist()
    assert bad, "the subset case must contain a bad channel"
    assert not set(bad) & set(entry["ch_select"])


# --------------------------------------------------------------- dataset ------

@requires_dataset
def test_sub01_three_tiers_have_the_expected_sizes(sub01_cmap):
    """133 traces on disk, 112 of analysis type, 104 analysis nodes."""
    assert sub01_cmap.n_vhdr == 133
    assert sub01_cmap.notes["n_tsv_analysis_type"] == 112
    assert sub01_cmap.n_nodes == 104
    assert sub01_cmap.modality == "ECOG"


@requires_dataset
def test_auxiliary_channels_never_become_analysis_nodes(sub01_cmap):
    aux = {"MKR1+", "MKR2+", "ECG+", "emg1+", "emg2+", "thor+", "abdo+", "orb+", "xyz+"}
    assert not aux & set(sub01_cmap.node_names)
    assert aux <= set(sub01_cmap.vhdr_names)


@requires_dataset
def test_mapping_is_by_name_not_position(sub01_cmap):
    """Every node's vhdr index really holds that node's name."""
    for i, name in enumerate(sub01_cmap.node_names):
        assert sub01_cmap.vhdr_names[sub01_cmap.node_to_vhdr[i]] == name


@requires_dataset
def test_node_order_is_ch_select_order(sub01_cmap, dataset_root):
    from streef.channel_mapping import load_ch_select

    sel = load_ch_select("01", dataset_root)
    assert sub01_cmap.node_names == sel["names"]


@requires_dataset
def test_every_run_matches_connectivity_dimensions(dataset_root):
    """The last line of defence: node count == SC == EC dimension, all 18 runs."""
    from streef.channel_mapping import assert_matches_connectivity, build_channel_map
    from streef.io import all_runs

    for paths in all_runs(root=dataset_root):
        cmap = build_channel_map(paths, dataset_root)
        assert_matches_connectivity(cmap, dataset_root)


@requires_dataset
def test_no_analysis_node_is_marked_bad(dataset_root):
    """build_channel_map raises on this; assert the dataset is in fact consistent."""
    from streef.channel_mapping import build_channel_map
    from streef.io import all_runs

    for paths in all_runs(root=dataset_root):
        build_channel_map(paths, dataset_root)   # raises if any node is status=bad


@requires_dataset
def test_picks_read_the_right_traces(sub01_run, sub01_cmap):
    """End-to-end identity check: the trace fetched for node k is the trace the
    vhdr assigns to that channel name."""
    from streef.io import read_segment_uv
    from streef.raw_reader import BrainVisionStream

    stream = BrainVisionStream(sub01_run.vhdr)
    start = 100_000
    picked = read_segment_uv(sub01_run, start, start + 64, picks=sub01_cmap.picks())
    for k in (0, 17, 60, sub01_cmap.n_nodes - 1):
        name = sub01_cmap.node_names[k]
        vhdr_idx = stream.ch_names.index(name)
        direct = stream.read_segment(start, start + 64, channels=[vhdr_idx])[:, 0]
        np.testing.assert_allclose(picked[k], direct, atol=1e-6)


@requires_dataset
def test_spatial_groups_and_shafts_are_defined(sub01_cmap):
    from streef.channel_mapping import electrode_shafts, spatial_groups

    groups = spatial_groups(sub01_cmap)
    shafts = electrode_shafts(sub01_cmap)
    assert len(groups) == len(shafts) == sub01_cmap.n_nodes
    # Shafts are the finer partition; grids collapse to one 'grid' group label.
    assert len(set(shafts)) >= len(set(groups))
