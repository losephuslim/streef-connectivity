"""Trust tests for the confirmatory machinery.

Two properties matter more than anything else here, and both are checked on
synthetic data where the truth is known:

**calibration** -- with no real effect, the permutation test must reject at
roughly α, not more. A test that over-rejects would manufacture a finding.

**power** -- with a planted effect, it must actually detect it. A test that
never rejects is safe and useless.

These run on synthetic cohorts only, so they can be repeated freely without
touching the confirmatory STOP or the blinding rule.
"""

from __future__ import annotations

import numpy as np
import pytest

from streef import config
from streef.statistics import (
    build_pair_table,
    categorise_pair,
    hypothesis_a_glmm,
    make_synthetic_cohort,
    spatial_permutation_test,
    _block_shift_labels,
    _subject_statistic,
)


def test_pair_categories_follow_d001():
    """D-001: boundary means EXACTLY ONE endpoint in the SOZ."""
    assert categorise_pair(True, False) == "boundary"
    assert categorise_pair(False, True) == "boundary"
    assert categorise_pair(True, True) == "soz_soz"
    assert categorise_pair(False, False) == "zero_soz"


def test_soz_soz_is_never_folded_into_boundary():
    """Guards the D-001 decision against a future 'simplification' to any-SOZ."""
    soz = np.array([True, True, False, False])
    sc = np.ones((4, 4), dtype=int)
    ec = np.zeros((4, 4), dtype=int)
    xyz = np.zeros((4, 3))
    pairs = build_pair_table(sc, ec, soz, xyz, list("ABCD"), "S", np.array(["g"] * 4))
    counts = pairs["soz_category"].value_counts()
    assert counts["soz_soz"] == 1        # A-B
    assert counts["boundary"] == 4       # A-C A-D B-C B-D
    assert counts["zero_soz"] == 1       # C-D


def test_block_shift_preserves_soz_count_and_clustering():
    """The permutation must produce plausible alternative SOZs, not confetti."""
    rng = np.random.default_rng(0)
    blocks = np.repeat(np.arange(5), 8)
    labels = np.zeros(40, dtype=bool)
    labels[0:4] = True                    # a contiguous run inside block 0
    labels[8:12] = True                   # and inside block 1

    for _ in range(50):
        perm = _block_shift_labels(labels, blocks, rng)
        assert perm.sum() == labels.sum()
        for b in np.unique(blocks):
            m = blocks == b
            assert perm[m].sum() == labels[m].sum()


def test_subject_statistic_is_a_rate_difference():
    soz = np.array([True, False, False, False])
    sc = np.ones((4, 4), dtype=int)
    ec = np.zeros((4, 4), dtype=int)
    ec[0, 1] = ec[1, 0] = 1               # one boundary pair expressed
    xyz = np.zeros((4, 3))
    pairs = build_pair_table(sc, ec, soz, xyz, list("ABCD"), "S", np.array(["g"] * 4))
    # boundary pairs: A-B A-C A-D -> 1/3 ; zero-SOZ pairs: B-C B-D C-D -> 0/3
    assert _subject_statistic(pairs) == pytest.approx(1 / 3)


def test_permutation_is_calibrated_under_the_null():
    """Rejection rate over many null cohorts must sit near α, not above it.

    Calibration is a property of the *distribution* of p, so it needs many
    cohorts. Checking one cohort against a fixed threshold tests nothing: under a
    correct null, 5% of draws are supposed to land below 0.05, and an earlier
    version of this test duly failed on its third seed for exactly that reason.

    A wider run (200 cohorts x 400 permutations) gave 0.040 / 0.070 / 0.175 at
    α = 0.05 / 0.10 / 0.20 and mean p = 0.544 -- calibrated, marginally
    conservative. The bound here is loose enough not to flake and tight enough
    to catch gross over-rejection.
    """
    n_cohorts, alpha = 60, 0.05
    rejects = 0
    for c in range(n_cohorts):
        cohort = make_synthetic_cohort(n_subjects=5, n_nodes=32, effect=0.0,
                                       seed=1000 + c)
        res = spatial_permutation_test(cohort, n_perm=200, seed=5000 + c)
        assert 0.0 < res["p_two_sided"] <= 1.0
        rejects += res["p_two_sided"] < alpha
    rate = rejects / n_cohorts
    assert rate <= 0.15, f"rejected {rate:.1%} of null cohorts at α={alpha}"


def test_permutation_null_distribution_is_centred_near_zero():
    cohort = make_synthetic_cohort(n_subjects=6, n_nodes=32, effect=0.0, seed=3)
    res = spatial_permutation_test(cohort, n_perm=400, seed=3)
    assert abs(res["null_mean"]) < 0.05
    assert res["null_sd"] > 0


def test_permutation_detects_a_planted_effect():
    """A large planted boundary effect must be found."""
    cohort = make_synthetic_cohort(n_subjects=8, n_nodes=40, effect=0.35, seed=11)
    res = spatial_permutation_test(cohort, n_perm=400, seed=11)
    assert res["observed_statistic"] > 0.15
    assert res["p_two_sided"] < 0.05, res


def test_permutation_is_reproducible_from_its_seed():
    cohort = make_synthetic_cohort(n_subjects=4, n_nodes=24, effect=0.2, seed=5)
    a = spatial_permutation_test(cohort, n_perm=200, seed=42)
    b = spatial_permutation_test(cohort, n_perm=200, seed=42)
    assert a["p_two_sided"] == b["p_two_sided"]
    assert a["observed_statistic"] == b["observed_statistic"]


def test_permutation_reports_per_subject_denominators():
    cohort = make_synthetic_cohort(n_subjects=3, n_nodes=24, effect=0.0, seed=7)
    res = spatial_permutation_test(cohort, n_perm=50, seed=7)
    assert len(res["per_subject"]) == 3
    for row in res["per_subject"]:
        assert row["n_boundary"] + row["n_zero_soz"] + row["n_soz_soz"] == row["n_sc1"]


def test_naive_permutation_is_available_for_comparison():
    """The frozen plan reports the naive test alongside, flagged anti-conservative."""
    cohort = make_synthetic_cohort(n_subjects=4, n_nodes=24, effect=0.0, seed=9)
    res = spatial_permutation_test(cohort, n_perm=100, seed=9, naive=True)
    assert res["test"] == "naive permutation"


def test_glmm_runs_and_recovers_the_sign_of_a_planted_effect():
    import pandas as pd

    cohort = make_synthetic_cohort(n_subjects=6, n_nodes=30, effect=0.30, seed=13)
    pairs = pd.concat([
        build_pair_table(d["sc"], d["ec"], d["soz"], d["xyz"], d["node_names"],
                         d["subject"], d["blocks"])
        for d in cohort
    ], ignore_index=True)
    res = hypothesis_a_glmm(pairs)
    if not res.get("fitted"):
        pytest.skip(f"GLMM did not converge on synthetic data: {res.get('reason')}")
    assert "boundary_vs_zero_soz" in res
    assert res["boundary_vs_zero_soz"]["odds_ratio"] > 1.0


def test_frozen_constants_are_what_the_plan_says():
    """A tripwire against silent drift in the numbers that define the analysis."""
    assert config.N_PERMUTATIONS == 10_000
    assert config.ALPHA == 0.05
    assert config.POLARITY_GATE_KAPPA == 0.60
    assert config.DETECTOR_PARAMS["ECOG"]["amplitude_thresh"] == 2.6
    assert config.DETECTOR_PARAMS["SEEG"]["amplitude_thresh"] == 3.5
    assert config.N1_PEAK_RANGE_MS == 100
    assert config.EPOCH_LENGTH_S == 4 and config.EPOCH_PRESTIM_S == 2
    assert config.HYPOTHESIS_A_SUBJECTS == tuple(
        s for s in config.ALL_SUBJECTS if s not in ("09", "13"))
    assert "07" in config.HYPOTHESIS_C_EXCLUDED


# ----------------------------------------------------------- hypothesis C -----

def test_hypothesis_c_finds_a_planted_outflow_bias():
    import pandas as pd

    from streef.statistics import hypothesis_c_test

    rng = np.random.default_rng(0)
    rows = []
    for s in range(5):
        for u in range(40):
            outflow_detected = rng.random() < 0.80     # planted SOZ -> non-SOZ bias
            inflow_detected = rng.random() < 0.30
            rows += [
                {"subject": f"S{s}", "pair": f"P{u}", "target": f"T{u}",
                 "source_pure": True, "source_soz": True, "target_soz": False,
                 "detected": outflow_detected},
                {"subject": f"S{s}", "pair": f"P{u}", "target": f"T{u}",
                 "source_pure": True, "source_soz": False, "target_soz": True,
                 "detected": inflow_detected},
            ]
    res = hypothesis_c_test(pd.DataFrame(rows))
    assert res["fitted"]
    assert res["n_discordant"] > 20
    assert res["proportion_outflow"] > 0.6
    assert res["binomial_p"] < 0.01


def test_hypothesis_c_is_null_under_symmetry():
    import pandas as pd

    from streef.statistics import hypothesis_c_test

    rng = np.random.default_rng(1)
    rows = []
    for s in range(5):
        for u in range(40):
            rows += [
                {"subject": f"S{s}", "pair": f"P{u}", "target": f"T{u}",
                 "source_pure": True, "source_soz": True, "target_soz": False,
                 "detected": rng.random() < 0.5},
                {"subject": f"S{s}", "pair": f"P{u}", "target": f"T{u}",
                 "source_pure": True, "source_soz": False, "target_soz": True,
                 "detected": rng.random() < 0.5},
            ]
    res = hypothesis_c_test(pd.DataFrame(rows))
    assert res["fitted"]
    assert res["binomial_p"] > 0.05
    assert 0.35 < res["proportion_outflow"] < 0.65


def test_hypothesis_c_ignores_impure_source_pairs():
    """A mixed-SOZ stimulus pair has no defined direction and must not contribute."""
    import pandas as pd

    from streef.statistics import hypothesis_c_test

    rows = [{"subject": "S0", "pair": "P0", "target": "T0", "source_pure": False,
             "source_soz": None, "target_soz": False, "detected": True}]
    res = hypothesis_c_test(pd.DataFrame(rows))
    assert not res["fitted"]
