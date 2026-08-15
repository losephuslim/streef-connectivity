"""Stages 2 and 3 — is a structural connection electrically expressed?

The question, stated as plainly as it can be:

    P(EC=1 | SC=1)  >  P(EC=1 | SC=0)  ?

If diffusion imaging says a pathway exists, does stimulating one end actually
produce a response at the other?

**Everything here is computed per patient first.** A cohort of 13 has 13
observations, not 20,000 — edges within a patient share electrodes, share a
brain, and share whatever went right or wrong that day. Pooling them produces
p-values that describe a patient, not a population. That mistake is what an
earlier version of this project made twice, and it is documented in
``docs/prior-analysis-2026-08/``.

So the statistics are deliberately small: a per-patient difference, a count of
how many patients show it, and a sign test on 13 numbers.

Two things are *not* optional:

**distance stratification** -- SC=1 pairs sit a median 16 mm closer together
than SC=0 pairs, and evoked responses fall off steeply with distance. Roughly
half the raw effect is geometry. The stratified figure is the result, not a
sanity check.

**Stage 3's comparison** -- computing the SOZ-boundary effect alone says
"structure predicts function near the SOZ". Only comparing it against the
whole-brain effect answers Jeong's question, which is whether the SOZ is
*special*.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps

DISTANCE_BINS = (0, 15, 25, 35, 50, 1000)


def pair_table(sc: np.ndarray, ec: np.ndarray, soz: np.ndarray, xyz: np.ndarray,
               node_names, subject: str) -> pd.DataFrame:
    """One row per unordered electrode pair.

    ``soz_relation`` follows the same three-way split used throughout the
    project: ``boundary`` = exactly one endpoint in the SOZ, ``soz_soz`` = both,
    ``zero_soz`` = neither.
    """
    n = len(node_names)
    for name, m in (("SC", sc), ("EC", ec)):
        if np.shape(m) != (n, n):
            raise ValueError(f"{name} is {np.shape(m)}, expected ({n}, {n})")

    iu = np.triu_indices(n, 1)
    i, j = iu
    d = np.linalg.norm(np.asarray(xyz)[i] - np.asarray(xyz)[j], axis=1)
    k = np.asarray(soz)[i].astype(int) + np.asarray(soz)[j].astype(int)
    return pd.DataFrame({
        "subject": subject,
        "node_i": [node_names[a] for a in i],
        "node_j": [node_names[b] for b in j],
        "sc": np.asarray(sc)[iu].astype(int),
        "ec": np.asarray(ec)[iu].astype(int),
        "distance_mm": d,
        "soz_relation": np.where(k == 1, "boundary",
                                 np.where(k == 0, "zero_soz", "soz_soz")),
    })


def patient_delta(pairs: pd.DataFrame, subset: str | None = None) -> pd.DataFrame:
    """Per patient: EC rate given SC=1, given SC=0, and the difference.

    ``subset`` restricts to one ``soz_relation`` -- ``"boundary"`` gives Stage 3.
    """
    df = pairs if subset is None else pairs[pairs["soz_relation"] == subset]
    rows = []
    for sub, g in df.groupby("subject", sort=True):
        n1 = int((g["sc"] == 1).sum())
        n0 = int((g["sc"] == 0).sum())
        if n1 == 0 or n0 == 0:
            rows.append({"subject": sub, "n_sc1": n1, "n_sc0": n0,
                         "ec_rate_sc1": np.nan, "ec_rate_sc0": np.nan,
                         "delta": np.nan, "ratio": np.nan})
            continue
        p1 = float(g.loc[g["sc"] == 1, "ec"].mean())
        p0 = float(g.loc[g["sc"] == 0, "ec"].mean())
        rows.append({"subject": sub, "n_sc1": n1, "n_sc0": n0,
                     "ec_rate_sc1": p1, "ec_rate_sc0": p0,
                     "delta": p1 - p0,
                     "ratio": (p1 / p0) if p0 > 0 else np.nan})
    return pd.DataFrame(rows)


def summarise_deltas(deltas: pd.DataFrame) -> dict:
    """Count how many patients show the effect, and test that count.

    A sign test on 13 patients is the honest instrument here: it asks only
    whether the direction is consistent, treats each patient as one vote, and
    makes no assumption about the size or shape of the effect. Wilcoxon is
    reported alongside because it uses the magnitudes too.

    Its weakness is the flip side of its strength -- a patient contributing 8
    pairs votes as loudly as one contributing 669 -- so ``delta_vs_n`` carries
    the correlation between effect size and sample size for inspection.
    """
    d = deltas.dropna(subset=["delta"])
    x = d["delta"].to_numpy(dtype=float)
    if x.size == 0:
        return {"n_patients": 0}

    n_pos = int((x > 0).sum())
    out = {
        "n_patients": int(x.size),
        "n_positive": n_pos,
        "median_delta": float(np.median(x)),
        "iqr_delta": [float(np.percentile(x, 25)), float(np.percentile(x, 75))],
        "min_delta": float(x.min()),
        "max_delta": float(x.max()),
        "median_ec_rate_sc1": float(d["ec_rate_sc1"].median()),
        "median_ec_rate_sc0": float(d["ec_rate_sc0"].median()),
        "sign_test_p": float(sps.binomtest(n_pos, int(x.size), 0.5).pvalue),
    }
    if x.size >= 6:
        try:
            out["wilcoxon_p"] = float(sps.wilcoxon(x).pvalue)
        except ValueError as exc:
            out["wilcoxon_p"] = float("nan")
            out["wilcoxon_note"] = str(exc)
    # Does the effect shrink as the patient is better sampled?
    if x.size >= 4:
        rho, p = sps.spearmanr(d["n_sc1"], d["delta"])
        out["delta_vs_n"] = {"spearman_rho": float(rho), "p": float(p)}
    return out


def distance_stratified(pairs: pd.DataFrame, bins=DISTANCE_BINS,
                        subset: str | None = None) -> pd.DataFrame:
    """EC rate by SC status within distance bands, pooled and per patient.

    SC=1 pairs are systematically closer than SC=0 pairs, and EC falls steeply
    with distance, so the unstratified difference is part real and part
    geometry. This table separates them.
    """
    df = pairs if subset is None else pairs[pairs["soz_relation"] == subset]
    df = df.copy()
    df["band"] = pd.cut(df["distance_mm"], bins)

    rows = []
    for band, g in df.groupby("band", observed=True):
        x = g.loc[g["sc"] == 1, "ec"]
        y = g.loc[g["sc"] == 0, "ec"]
        per_patient = []
        for _, gg in g.groupby("subject"):
            a, b = gg.loc[gg["sc"] == 1, "ec"], gg.loc[gg["sc"] == 0, "ec"]
            if len(a) >= 5 and len(b) >= 5:
                per_patient.append(a.mean() - b.mean())
        rows.append({
            "band": str(band),
            "n_sc1": int(len(x)), "n_sc0": int(len(y)),
            "ec_rate_sc1": float(x.mean()) if len(x) else np.nan,
            "ec_rate_sc0": float(y.mean()) if len(y) else np.nan,
            "delta_pooled": float(x.mean() - y.mean()) if len(x) and len(y) else np.nan,
            "n_patients_evaluable": len(per_patient),
            "n_patients_positive": int(np.sum(np.asarray(per_patient) > 0)),
            "median_patient_delta": (float(np.median(per_patient))
                                     if per_patient else np.nan),
        })
    return pd.DataFrame(rows)


def compare_subsets(pairs: pd.DataFrame, a: str = "boundary",
                    b: str | None = None) -> dict:
    """Is the structure-to-function effect stronger at the SOZ boundary?

    This is the step that connects Stage 3 to Jeong et al. Δ at the SOZ boundary
    on its own only says structure predicts function there too; the comparison
    against the rest of the brain says whether the SOZ is distinctive. Paired
    within patient, because the same patient supplies both numbers.
    """
    da = patient_delta(pairs, subset=a).set_index("subject")["delta"]
    db = (patient_delta(pairs, subset=b) if b else patient_delta(pairs)).set_index(
        "subject")["delta"]
    joined = pd.concat([da.rename("delta_a"), db.rename("delta_b")], axis=1).dropna()
    if joined.empty:
        return {"available": False}

    diff = (joined["delta_a"] - joined["delta_b"]).to_numpy(dtype=float)
    out = {
        "available": True,
        "subset_a": a, "subset_b": b or "all pairs",
        "n_patients": int(len(joined)),
        "median_delta_a": float(joined["delta_a"].median()),
        "median_delta_b": float(joined["delta_b"].median()),
        "median_difference": float(np.median(diff)),
        "n_a_greater": int((diff > 0).sum()),
        "sign_test_p": float(sps.binomtest(int((diff > 0).sum()),
                                           int(len(diff)), 0.5).pvalue),
        "table": joined.reset_index(),
    }
    if len(diff) >= 6:
        try:
            out["wilcoxon_p"] = float(sps.wilcoxon(diff).pvalue)
        except ValueError:
            out["wilcoxon_p"] = float("nan")
    return out
