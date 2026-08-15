"""Trust tests for Stages 2 and 3.

The arithmetic is simple; what needs guarding is the *unit of analysis*. Every
statistic here must be a per-patient one, because the mistake this project made
before was letting edges vote as though they were patients.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from conftest import requires_dataset
from streef import expression


def _toy(n=6, seed=0, p_sc1=0.6, p_sc0=0.2, subject="S1"):
    """A patient whose SC=1 edges respond more often than its SC=0 edges."""
    rng = np.random.default_rng(seed)
    sc = (rng.random((n, n)) < 0.4).astype(int)
    sc = np.triu(sc, 1); sc = sc + sc.T
    ec = np.zeros((n, n), int)
    for i in range(n):
        for j in range(i + 1, n):
            hit = rng.random() < (p_sc1 if sc[i, j] else p_sc0)
            ec[i, j] = ec[j, i] = int(hit)
    soz = np.zeros(n, dtype=bool)
    soz[: n // 3] = True
    xyz = rng.normal(size=(n, 3)) * 20
    return expression.pair_table(sc, ec, soz, xyz, [f"C{k}" for k in range(n)],
                                 subject)


def test_pair_table_has_one_row_per_unordered_pair():
    t = _toy(n=6)
    assert len(t) == 6 * 5 // 2
    assert set(t["soz_relation"]) <= {"boundary", "zero_soz", "soz_soz"}
    assert (t["distance_mm"] >= 0).all()


def test_soz_relation_matches_the_three_way_split():
    sc = np.ones((4, 4), int)
    ec = np.zeros((4, 4), int)
    soz = np.array([True, True, False, False])
    t = expression.pair_table(sc, ec, soz, np.zeros((4, 3)), list("ABCD"), "S")
    counts = t["soz_relation"].value_counts()
    assert counts["soz_soz"] == 1      # A-B
    assert counts["boundary"] == 4     # A-C A-D B-C B-D
    assert counts["zero_soz"] == 1     # C-D


def test_patient_delta_is_a_difference_of_rates():
    sc = np.zeros((4, 4), int)
    ec = np.zeros((4, 4), int)
    sc[0, 1] = sc[1, 0] = sc[0, 2] = sc[2, 0] = 1     # two SC=1 pairs
    ec[0, 1] = ec[1, 0] = 1                            # one of them responds
    t = expression.pair_table(sc, ec, np.zeros(4, bool), np.zeros((4, 3)),
                              list("ABCD"), "S")
    d = expression.patient_delta(t).iloc[0]
    assert d["n_sc1"] == 2 and d["ec_rate_sc1"] == pytest.approx(0.5)
    assert d["n_sc0"] == 4 and d["ec_rate_sc0"] == 0.0
    assert d["delta"] == pytest.approx(0.5)


def test_patient_delta_returns_one_row_per_patient():
    pairs = pd.concat([_toy(seed=k, subject=f"S{k}") for k in range(5)],
                      ignore_index=True)
    d = expression.patient_delta(pairs)
    assert len(d) == 5
    assert set(d["subject"]) == {f"S{k}" for k in range(5)}


def test_summary_counts_patients_not_edges():
    """The guard against the failure this redesign exists to fix."""
    pairs = pd.concat([_toy(n=14, seed=k, subject=f"S{k}") for k in range(9)],
                      ignore_index=True)
    d = expression.patient_delta(pairs)
    s = expression.summarise_deltas(d)
    assert s["n_patients"] == 9, "the unit of analysis must be the patient"
    assert len(pairs) > 500, "…even though there are hundreds of edges"
    assert 0 <= s["n_positive"] <= 9


def test_sign_test_recovers_a_planted_effect():
    pairs = pd.concat([_toy(n=16, seed=k, subject=f"S{k}", p_sc1=0.7, p_sc0=0.15)
                       for k in range(12)], ignore_index=True)
    s = expression.summarise_deltas(expression.patient_delta(pairs))
    assert s["n_positive"] >= 10
    assert s["median_delta"] > 0.2
    assert s["sign_test_p"] < 0.05


def test_sign_test_is_null_when_sc_is_uninformative():
    pairs = pd.concat([_toy(n=16, seed=100 + k, subject=f"S{k}",
                            p_sc1=0.35, p_sc0=0.35) for k in range(12)],
                      ignore_index=True)
    s = expression.summarise_deltas(expression.patient_delta(pairs))
    assert s["sign_test_p"] > 0.05, f"false positive at p={s['sign_test_p']}"


def test_distance_stratification_reports_per_band():
    pairs = pd.concat([_toy(n=20, seed=k, subject=f"S{k}") for k in range(6)],
                      ignore_index=True)
    strat = expression.distance_stratified(pairs)
    assert set(strat.columns) >= {"band", "ec_rate_sc1", "ec_rate_sc0",
                                  "delta_pooled", "n_patients_positive"}
    assert (strat["n_sc1"] + strat["n_sc0"]).sum() == len(pairs)


def test_compare_subsets_is_paired_within_patient():
    pairs = pd.concat([_toy(n=18, seed=k, subject=f"S{k}") for k in range(8)],
                      ignore_index=True)
    cmp = expression.compare_subsets(pairs, a="boundary", b=None)
    assert cmp["available"]
    assert cmp["n_patients"] <= 8
    assert set(cmp["table"].columns) == {"subject", "delta_a", "delta_b"}


def test_subset_restriction_actually_restricts():
    pairs = pd.concat([_toy(n=18, seed=k, subject=f"S{k}") for k in range(4)],
                      ignore_index=True)
    all_d = expression.patient_delta(pairs)
    bnd = expression.patient_delta(pairs, subset="boundary")
    assert (bnd["n_sc1"] + bnd["n_sc0"]).sum() < (all_d["n_sc1"] + all_d["n_sc0"]).sum()


# --------------------------------------------------------------- dataset -----

@requires_dataset
def test_stage2_effect_is_present_in_every_patient(dataset_root):
    """Headline of the redesigned project, on the published EC."""
    from streef import config
    from streef.channel_mapping import build_channel_map, load_sc
    from streef.io import find_runs

    parts = []
    for sub in config.ALL_SUBJECTS:
        cmap = build_channel_map(find_runs(sub, dataset_root)[0], dataset_root)
        parts.append(expression.pair_table(
            load_sc(sub, dataset_root), np.asarray(cmap.notes["ec_published"]),
            cmap.soz_mask(), cmap.coordinates(), cmap.node_names, sub))
    pairs = pd.concat(parts, ignore_index=True)

    s = expression.summarise_deltas(expression.patient_delta(pairs))
    assert s["n_patients"] == 13
    assert s["n_positive"] == 13
    assert s["sign_test_p"] < 0.001


@requires_dataset
def test_sc1_pairs_are_closer_which_is_why_distance_matters(dataset_root):
    from streef import config
    from streef.channel_mapping import build_channel_map, load_sc
    from streef.io import find_runs

    parts = []
    for sub in config.ALL_SUBJECTS:
        cmap = build_channel_map(find_runs(sub, dataset_root)[0], dataset_root)
        parts.append(expression.pair_table(
            load_sc(sub, dataset_root), np.asarray(cmap.notes["ec_published"]),
            cmap.soz_mask(), cmap.coordinates(), cmap.node_names, sub))
    pairs = pd.concat(parts, ignore_index=True)

    d1 = pairs.loc[pairs["sc"] == 1, "distance_mm"].median()
    d0 = pairs.loc[pairs["sc"] == 0, "distance_mm"].median()
    assert d1 < d0 - 5, "the distance confound this project reports should be large"
