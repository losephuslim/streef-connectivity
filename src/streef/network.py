"""Stage 0 — network metrics, reproducing Jelsma et al. 2025.

Every formula here is transcribed from the paper (§2.6–2.7) and cross-checked
against the authors' MATLAB (`functions/jaccard.m`, `functions/calculate_topology.m`).
The point of Stage 0 is not discovery: it is to show that this pipeline lands on
the authors' published numbers before it is trusted to compute anything new.

Published targets (Jelsma et al. 2025, *NeuroImage: Reports* 5(3):100274):

===========================================  ==========================
median Jaccard index                         0.25  (IQR 0.20–0.29)
median expected Jaccard index                0.1   (IQR 0.07–0.17)
SC–EC degree correlation positive            9 / 13 patients
group model (degree, node proximity added)   β = 0.13, CI [0.04, 0.21],
                                             t(852) = 2.79, p = 0.0054
SOZ and VEA as predictors                    not significant
===========================================  ==========================

One documented discrepancy between the paper and the authors' code: the paper
defines density over ``N*(N-1)`` (eq. 1.3) while ``jaccard.m`` divides by
``N*N``. Both are computed here; :func:`jaccard_index` reports the paper's as
primary and the code's alongside, because they give slightly different expected
Jaccard values and only one of them can match the published median.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _binary(m: np.ndarray) -> np.ndarray:
    a = np.asarray(m)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError(f"expected a square matrix, got {a.shape}")
    return (a > 0).astype(int)


def density(m: np.ndarray, include_diagonal: bool = False) -> float:
    """Network density.

    ``include_diagonal=False`` -> ``sum(A) / (N*(N-1))``, the paper's eq. 1.3.
    ``include_diagonal=True``  -> ``sum(A) / (N*N)``, what ``jaccard.m`` computes.
    """
    a = _binary(m)
    n = a.shape[0]
    denom = n * n if include_diagonal else n * (n - 1)
    return float(a.sum() / denom)


def expected_jaccard(d_sc: float, d_ec: float) -> float:
    """Jaccard expected by chance given the two densities (paper eq. 1.2).

    ``(d_sc * d_ec) / (d_sc + d_ec - d_sc * d_ec)``. This is why raw overlap
    counts cannot be compared across patients: two networks that are simply
    denser overlap more without being any more similar.
    """
    denom = d_sc + d_ec - d_sc * d_ec
    return float((d_sc * d_ec) / denom) if denom > 0 else float("nan")


def jaccard_index(sc: np.ndarray, ec: np.ndarray) -> dict:
    """Inter-modal similarity (paper eq. 1.1) plus its chance expectation.

    ``JI = |SC ∩ EC| / |SC ∪ EC|``, computed over the full symmetric matrix as
    in ``jaccard.m``. Counting each undirected edge twice cancels in the ratio,
    so the value is identical to an upper-triangle computation.
    """
    a, b = _binary(sc), _binary(ec)
    if a.shape != b.shape:
        raise ValueError(f"SC {a.shape} and EC {b.shape} differ")

    inter = int(np.sum((a == 1) & (b == 1)))
    union = int(np.sum((a == 1) | (b == 1)))
    ji = inter / union if union else float("nan")

    d_sc = density(a)
    d_ec = density(b)
    d_sc_code = density(a, include_diagonal=True)
    d_ec_code = density(b, include_diagonal=True)
    return {
        "jaccard": ji,
        "intersection": inter,
        "union": union,
        "density_sc": d_sc,
        "density_ec": d_ec,
        "expected_jaccard": expected_jaccard(d_sc, d_ec),
        "expected_jaccard_code_convention": expected_jaccard(d_sc_code, d_ec_code),
        "n_nodes": a.shape[0],
    }


def ratio_sc_ec(sc: np.ndarray, ec: np.ndarray) -> float:
    """log10 of structural-only over effective-only connections (paper eq. 1.4).

    Positive means the symmetric difference is dominated by structural
    connections that produced no evoked response; negative means the reverse.
    """
    a, b = _binary(sc), _binary(ec)
    inter = np.sum((a == 1) & (b == 1))
    only_sc = a.sum() - inter
    only_ec = b.sum() - inter
    if only_sc == 0 or only_ec == 0:
        return float("inf") if only_ec == 0 else float("-inf")
    return float(np.log10(only_sc / only_ec))


def degree(m: np.ndarray) -> np.ndarray:
    """Per-node degree (paper eq. 1.5): the number of nodes it connects to."""
    return _binary(m).sum(axis=1).astype(float)


def betweenness(m: np.ndarray) -> np.ndarray:
    """Per-node betweenness centrality (paper eq. 1.6).

    Fraction of all-pairs shortest paths passing through each node, summed and
    **not normalised** -- the paper's formula carries no normalising constant.
    ``networkx`` with ``normalized=False`` counts each undirected pair once,
    which is also MATLAB's ``centrality(G,'betweenness')`` convention, so the
    two agree.
    """
    import networkx as nx

    a = _binary(m)
    g = nx.from_numpy_array(a)
    bc = nx.betweenness_centrality(g, normalized=False)
    return np.array([bc[i] for i in range(a.shape[0])], dtype=float)


def topology_table(sc: np.ndarray, ec: np.ndarray, node_names, subject: str,
                   soz=None, xyz=None, vea=None) -> pd.DataFrame:
    """Per-node degree and betweenness for both modalities.

    ``node_proximity`` is the paper's spatial covariate: the mean distance from
    a node to all other nodes. Sparse sampling makes some contacts far from
    everything, and that alone changes how connected they can look.
    """
    rows = {
        "subject": subject,
        "node": list(node_names),
        "degree_sc": degree(sc),
        "degree_ec": degree(ec),
        "betweenness_sc": betweenness(sc),
        "betweenness_ec": betweenness(ec),
    }
    if soz is not None:
        rows["soz"] = np.asarray(soz, dtype=bool)
    if xyz is not None:
        xyz = np.asarray(xyz, dtype=float)
        d = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=2)
        np.fill_diagonal(d, np.nan)
        rows["node_proximity"] = np.nanmean(d, axis=1)
    if vea is not None:
        rows["vea"] = np.asarray(vea, dtype=float)
    return pd.DataFrame(rows)


def topology_correlation(table: pd.DataFrame, metric: str = "degree") -> dict:
    """Spearman ρ between the SC and EC values of a metric, within one patient."""
    from scipy import stats as sps

    x = table[f"{metric}_sc"].to_numpy(dtype=float)
    y = table[f"{metric}_ec"].to_numpy(dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.all(x[ok] == x[ok][0]) or np.all(y[ok] == y[ok][0]):
        return {"metric": metric, "rho": float("nan"), "p": float("nan"),
                "n": int(ok.sum())}
    rho, p = sps.spearmanr(x[ok], y[ok])
    return {"metric": metric, "rho": float(rho), "p": float(p), "n": int(ok.sum())}


def group_multilevel(tables: list[pd.DataFrame], metric: str = "degree",
                     covariates=("node_proximity",)) -> dict:
    """Group-level multilevel model, following the paper's specification.

    The **structural** metric is the dependent variable, the effective metric the
    predictor, with a patient random intercept and node proximity added as a
    spatial covariate. An intercept-only fit supplies the ICC (eq. 1.7), which is
    what justifies the multilevel form in the first place.
    """
    import statsmodels.formula.api as smf

    df = pd.concat(tables, ignore_index=True)
    dep, pred = f"{metric}_sc", f"{metric}_ec"
    cols = [dep, pred, "subject", *covariates]
    df = df[[c for c in cols if c in df.columns]].dropna()
    if df["subject"].nunique() < 3:
        return {"fitted": False, "reason": "fewer than 3 patients"}

    null = smf.mixedlm(f"{dep} ~ 1", df, groups=df["subject"]).fit(reml=True)
    var_inter = float(null.cov_re.iloc[0, 0])
    var_intra = float(null.scale)
    icc = var_inter / (var_inter + var_intra) if (var_inter + var_intra) else np.nan

    terms = [pred, *[c for c in covariates if c in df.columns]]
    res = smf.mixedlm(f"{dep} ~ " + " + ".join(terms), df,
                      groups=df["subject"]).fit(reml=True)
    beta = float(res.params[pred])
    se = float(res.bse[pred])
    return {
        "fitted": True,
        "metric": metric,
        "formula": f"{dep} ~ " + " + ".join(terms) + " + (1|subject)",
        "n_nodes": int(len(df)),
        "n_subjects": int(df["subject"].nunique()),
        "icc": icc,
        "beta": beta,
        "se": se,
        "ci95": [beta - 1.96 * se, beta + 1.96 * se],
        "t": float(res.tvalues[pred]),
        "p": float(res.pvalues[pred]),
        "params": res.params.to_dict(),
        "pvalues": res.pvalues.to_dict(),
    }
