"""Trust tests for the Stage 0 network metrics.

Every formula is checked against a hand-computable case before it is pointed at
the dataset, and against the paper's published numbers afterwards.
"""

from __future__ import annotations

import numpy as np
import pytest

from conftest import requires_dataset
from streef import network


def test_jaccard_on_a_hand_computable_case():
    #   SC edges: (0,1) (1,2)      EC edges: (1,2) (2,3)
    #   intersection = 1 edge, union = 3 edges  ->  JI = 1/3
    sc = np.zeros((4, 4), int)
    ec = np.zeros((4, 4), int)
    for i, j in [(0, 1), (1, 2)]:
        sc[i, j] = sc[j, i] = 1
    for i, j in [(1, 2), (2, 3)]:
        ec[i, j] = ec[j, i] = 1
    out = network.jaccard_index(sc, ec)
    assert out["jaccard"] == pytest.approx(1 / 3)
    assert out["intersection"] == 2      # symmetric matrix counts each edge twice
    assert out["union"] == 6


def test_jaccard_bounds():
    a = np.array([[0, 1], [1, 0]])
    assert network.jaccard_index(a, a)["jaccard"] == 1.0
    b = np.zeros((3, 3), int)
    c = np.zeros((3, 3), int)
    b[0, 1] = b[1, 0] = 1
    c[1, 2] = c[2, 1] = 1
    assert network.jaccard_index(b, c)["jaccard"] == 0.0


def test_jaccard_is_invariant_to_counting_each_edge_twice():
    """Upper-triangle and full-matrix computation must agree (they do, by ratio)."""
    rng = np.random.default_rng(0)
    a = (rng.random((12, 12)) < 0.3).astype(int)
    a = np.triu(a, 1); a = a + a.T
    b = (rng.random((12, 12)) < 0.3).astype(int)
    b = np.triu(b, 1); b = b + b.T
    iu = np.triu_indices(12, 1)
    manual = (np.sum((a[iu] == 1) & (b[iu] == 1))
              / np.sum((a[iu] == 1) | (b[iu] == 1)))
    assert network.jaccard_index(a, b)["jaccard"] == pytest.approx(manual)


def test_density_conventions_differ_as_documented():
    """The paper divides by N(N-1); jaccard.m divides by N*N."""
    a = np.zeros((10, 10), int)
    a[0, 1] = a[1, 0] = 1
    assert network.density(a) == pytest.approx(2 / 90)
    assert network.density(a, include_diagonal=True) == pytest.approx(2 / 100)


def test_expected_jaccard_formula():
    # d_sc = d_ec = 0.5  ->  0.25 / (1 - 0.25) = 1/3
    assert network.expected_jaccard(0.5, 0.5) == pytest.approx(1 / 3)
    assert network.expected_jaccard(0.0, 0.4) == 0.0
    # denser networks overlap more by chance -- the reason raw overlap is useless
    assert network.expected_jaccard(0.6, 0.6) > network.expected_jaccard(0.2, 0.2)


def test_degree_counts_neighbours():
    a = np.zeros((4, 4), int)
    for i, j in [(0, 1), (0, 2), (0, 3)]:
        a[i, j] = a[j, i] = 1
    np.testing.assert_array_equal(network.degree(a), [3, 1, 1, 1])


def test_betweenness_on_a_path_graph():
    """Path 0-1-2-3-4: node 2 lies on the most shortest paths."""
    a = np.zeros((5, 5), int)
    for i in range(4):
        a[i, i + 1] = a[i + 1, i] = 1
    bc = network.betweenness(a)
    assert bc[0] == 0 and bc[4] == 0
    assert bc[2] > bc[1] == bc[3] > 0
    assert bc[2] == pytest.approx(4.0)     # unnormalised, each pair counted once


def test_ratio_sign_follows_the_dominant_modality():
    sc = np.zeros((5, 5), int)
    ec = np.zeros((5, 5), int)
    for i, j in [(0, 1), (1, 2), (2, 3)]:
        sc[i, j] = sc[j, i] = 1
    ec[0, 1] = ec[1, 0] = 1
    assert network.ratio_sc_ec(sc, ec) == float("inf")   # no EC-only connections
    ec[3, 4] = ec[4, 3] = 1
    assert network.ratio_sc_ec(sc, ec) > 0               # SC-only dominates


def test_non_square_input_is_rejected():
    with pytest.raises(ValueError):
        network.degree(np.zeros((3, 4)))


# --------------------------------------------------------------- dataset -----

@requires_dataset
def test_reproduces_published_jaccard_median(dataset_root):
    """The paper's headline: median Jaccard 0.25 (IQR 0.20-0.29)."""
    from streef import config
    from streef.channel_mapping import build_channel_map, load_sc
    from streef.io import find_runs

    ji = []
    for sub in config.ALL_SUBJECTS:
        cmap = build_channel_map(find_runs(sub, dataset_root)[0], dataset_root)
        ji.append(network.jaccard_index(load_sc(sub, dataset_root),
                                        cmap.notes["ec_published"])["jaccard"])
    ji = np.array(ji)
    assert len(ji) == 13
    assert 0.22 <= np.median(ji) <= 0.28, f"median Jaccard {np.median(ji):.3f}"


@requires_dataset
def test_reproduces_published_expected_jaccard(dataset_root):
    """The paper's chance level: median expected Jaccard 0.1 (IQR 0.07-0.17)."""
    from streef import config
    from streef.channel_mapping import build_channel_map, load_sc
    from streef.io import find_runs

    ej = []
    for sub in config.ALL_SUBJECTS:
        cmap = build_channel_map(find_runs(sub, dataset_root)[0], dataset_root)
        ej.append(network.jaccard_index(load_sc(sub, dataset_root),
                                        cmap.notes["ec_published"])["expected_jaccard"])
    assert 0.07 <= np.median(ej) <= 0.14, f"median expected {np.median(ej):.3f}"


@requires_dataset
def test_node_count_matches_the_papers_model_df(dataset_root):
    """The paper reports t(852) for a 5-parameter model, implying 857 nodes."""
    from streef import config
    from streef.channel_mapping import build_channel_map
    from streef.io import find_runs

    total = sum(build_channel_map(find_runs(s, dataset_root)[0], dataset_root).n_nodes
                for s in config.ALL_SUBJECTS)
    assert total == 857
