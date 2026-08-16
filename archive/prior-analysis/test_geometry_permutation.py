"""Trust tests for the geometry-constrained permutation (HUMAN DECISION #2).

The permutation must translate the SOZ pattern rigidly inside each array, never
wrap around an edge, never change the number of SOZ contacts, and never land a
label on a contact that does not exist.
"""

from __future__ import annotations

import numpy as np
import pytest

from conftest import requires_dataset
from streef.channel_mapping import ElectrodeArray, parse_electrode_groups
from streef.statistics import geometry_translations, null_space_size, translate_soz


def _grid(n_rows, n_cols, present=None, offset=0):
    """A full or holed lattice, with node indices offset into a larger montage."""
    rc, nodes = [], []
    k = 0
    for r in range(n_rows):
        for c in range(n_cols):
            if present is None or (r, c) in present:
                rc.append((r, c))
                nodes.append(offset + k)
            k += 1
    return ElectrodeArray(name="G", nodes=np.asarray(nodes), rc=np.asarray(rc),
                          n_rows=n_rows, n_cols=n_cols)


# ------------------------------------------------------------ group parsing ---

def test_parse_electrode_groups_handles_multi_array_names():
    spec = "ECoG;T[4x8];P[2x8];F[4x8,4x8];strip;vT[1x8];"
    assert parse_electrode_groups(spec) == [
        ("T", 4, 8), ("P", 2, 8), ("F", 4, 8), ("F", 4, 8), ("vT", 1, 8)]


def test_parse_electrode_groups_ignores_geometryless_tokens():
    assert parse_electrode_groups("seeg;AR[1x10];strip;") == [("AR", 1, 10)]


# -------------------------------------------------------------- translation ---

def test_1d_shaft_translation_has_no_wraparound():
    """A SOZ at the end of a shaft cannot reappear at the start."""
    arr = _grid(1, 8)
    soz = np.zeros(8, dtype=bool)
    soz[6:8] = True                       # last two contacts
    shifts = geometry_translations(arr, soz)
    assert (0, 0) in shifts
    assert all(dr == 0 for dr, _ in shifts)
    # positive shifts would run off the end; only 0 and negatives survive
    assert max(dc for _, dc in shifts) == 0
    assert min(dc for _, dc in shifts) == -6


def test_2d_grid_translation_is_rigid_and_bounded():
    arr = _grid(4, 8)
    soz = np.zeros(32, dtype=bool)
    soz[[0, 1, 8, 9]] = True              # a 2x2 block at the corner
    shifts = geometry_translations(arr, soz)
    assert len(shifts) == 3 * 7           # 4-2+1 rows x 8-2+1 cols
    assert all(0 <= dr <= 2 and 0 <= dc <= 6 for dr, dc in shifts)


def test_translation_preserves_count_and_shape():
    arr = _grid(4, 8)
    rng = np.random.default_rng(0)
    soz = np.zeros(32, dtype=bool)
    soz[[10, 11, 18, 19]] = True
    for _ in range(50):
        out = translate_soz(soz.copy(), [arr], rng)
        assert out.sum() == soz.sum()
        before = np.asarray([arr.rc[i] for i in np.flatnonzero(soz)])
        after = np.asarray([arr.rc[i] for i in np.flatnonzero(out)])
        # same shape means the sorted pairwise offsets are identical
        np.testing.assert_array_equal(
            np.sort(before - before.min(0), axis=0),
            np.sort(after - after.min(0), axis=0))


def test_holes_block_translations_onto_missing_contacts():
    """A shift landing on a contact dropped by ch_select is rejected."""
    full = {(r, c) for r in range(2) for c in range(4)}
    holed = _grid(2, 4, present=full - {(1, 2)})
    soz = np.zeros(holed.n_present, dtype=bool)
    soz[0] = True                                     # contact (0,0)
    shifts = geometry_translations(holed, soz)
    assert (1, 2) not in shifts                       # would land on the hole
    assert (0, 1) in shifts


def test_empty_soz_array_is_a_noop():
    arr = _grid(2, 4)
    assert geometry_translations(arr, np.zeros(8, dtype=bool)) == [(0, 0)]


def test_arrays_translate_independently():
    """Separate implants move separately -- sub-03's two grids are not one sheet."""
    a = _grid(1, 6, offset=0)
    b = _grid(1, 6, offset=6)
    soz = np.zeros(12, dtype=bool)
    soz[0] = True     # first contact of array a
    soz[6] = True     # first contact of array b
    rng = np.random.default_rng(1)
    seen = set()
    for _ in range(200):
        out = translate_soz(soz, [a, b], rng)
        assert out.sum() == 2
        assert out[:6].sum() == 1 and out[6:].sum() == 1
        seen.add((int(np.flatnonzero(out[:6])[0]), int(np.flatnonzero(out[6:])[0])))
    assert len(seen) > 6, "arrays are not moving independently"


def test_null_space_size_reports_degeneracy():
    arr = _grid(1, 4)
    soz = np.ones(4, dtype=bool)          # fills the array -> only the identity
    info = null_space_size([arr], soz)
    assert info["total_configurations"] == 1
    assert info["per_array"]["G"]["n_translations"] == 1


# ------------------------------------------------------------------ dataset ---

@requires_dataset
def test_every_analysis_node_belongs_to_a_declared_array(dataset_root):
    from streef.channel_mapping import build_channel_map, electrode_arrays
    from streef.io import find_runs
    from streef import config

    for sub in config.HYPOTHESIS_A_SUBJECTS:
        cmap = build_channel_map(find_runs(sub, dataset_root)[0], dataset_root)
        arrays = electrode_arrays(cmap)          # raises if coverage is incomplete
        covered = np.concatenate([a.nodes for a in arrays])
        assert sorted(covered.tolist()) == list(range(cmap.n_nodes))


@requires_dataset
def test_seeg_arrays_are_all_one_dimensional(dataset_root):
    from streef.channel_mapping import build_channel_map, electrode_arrays
    from streef.io import find_runs

    for sub in ("06", "07", "08", "10", "11", "12"):
        cmap = build_channel_map(find_runs(sub, dataset_root)[0], dataset_root)
        assert cmap.modality == "SEEG"
        for arr in electrode_arrays(cmap):
            assert arr.kind == "1d", f"sub-{sub} {arr.name} is {arr.n_rows}x{arr.n_cols}"


@requires_dataset
def test_sub03_is_two_independent_grids(dataset_root):
    """Verified before implementation: 43.9 deg between surface normals."""
    from streef.channel_mapping import build_channel_map, electrode_arrays
    from streef.io import find_runs

    cmap = build_channel_map(find_runs("03", dataset_root)[0], dataset_root)
    arrays = electrode_arrays(cmap)
    assert len(arrays) == 2
    assert {a.name for a in arrays} == {"F#1", "F#2"}
    assert all(a.n_rows == 4 and a.n_cols == 8 for a in arrays)

    xyz = cmap.coordinates()
    normals = []
    for a in arrays:
        q = xyz[a.nodes] - xyz[a.nodes].mean(0)
        normals.append(np.linalg.svd(q)[2][2])
    angle = np.degrees(np.arccos(abs(float(np.dot(*normals)))))
    assert angle > 20, f"the two arrays are coplanar ({angle:.1f} deg)"


@requires_dataset
def test_real_translations_preserve_soz_count(dataset_root):
    from streef.channel_mapping import build_channel_map, electrode_arrays
    from streef.io import find_runs
    from streef import config

    rng = np.random.default_rng(0)
    for sub in config.HYPOTHESIS_A_SUBJECTS:
        cmap = build_channel_map(find_runs(sub, dataset_root)[0], dataset_root)
        arrays = electrode_arrays(cmap)
        soz = cmap.soz_mask()
        for _ in range(20):
            out = translate_soz(soz, arrays, rng)
            assert out.sum() == soz.sum(), f"sub-{sub} lost SOZ contacts"
