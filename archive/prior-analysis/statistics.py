"""Confirmatory statistics for hypotheses A and C.

Both are frozen. Nothing in this module may be retuned after seeing a real
result (CLAUDE.md 개정 2, rule 10).

Hypothesis A
    Among structurally connected (SC=1) pairs in the 11 subjects with a localised
    SOZ, are **boundary** pairs -- exactly one endpoint in the SOZ (D-001) -- more
    often electrophysiologically expressed (EC=1) than 0-SOZ pairs?

    Primary test: within-subject **spatially constrained permutation**. Edges
    share electrodes and patients, so they are not independent; treating each
    edge as an observation would inflate n by two orders of magnitude. The SOZ
    label is instead permuted in spatial blocks, preserving the fact that SOZ
    contacts cluster on shafts and grids. A naive permutation that destroys that
    clustering is anti-conservative and is reported only alongside.

    Effect size: binomial GLMM with crossed electrode random effects. Secondary
    to the permutation, by the frozen plan.

Hypothesis C
    Among unilateral-SOZ pairs measurable from both directions, when the two
    directions disagree, does the responding direction align with SOZ -> non-SOZ?

    Test: intercept-only binomial GLMM on the disagreeing pairs, against 50%.

The functions here compute statistics from tables handed to them. They do not
read the dataset and they do not decide when to run: the confirmatory STOP is
enforced by the scripts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


class BlindingError(RuntimeError):
    """Raised when a blinded quantity is requested outside a sanctioned run.

    The blinding rule (CLAUDE.md 개정 2, rule 1) forbids computing the EC × SOZ
    confirmatory table, the directional asymmetry distribution, and the
    reliability × SOZ relationship before their official analysis -- including
    "just for debugging" or "just to plot it".

    Discipline alone is a weak guarantee once a dry run and a real run share a
    code path, so the functions that would cross EC with SOZ on real data demand
    ``unblind=True``. Synthetic data is exempt: there is nothing to peek at.
    """


def _require_unblinded(unblind: bool, what: str) -> None:
    if not unblind:
        raise BlindingError(
            f"{what} is a blinded quantity and was requested with unblind=False.\n"
            "This is the confirmatory result itself. It may only be computed in a "
            "sanctioned run authorised by the user (CLAUDE.md 개정 2, rules 1, 3, 4).\n"
            "For development, use make_synthetic_cohort(), which carries no real "
            "SOZ labels."
        )


# ------------------------------------------------------------ pair building ---

SOZ_CATEGORIES = ("zero_soz", "boundary", "soz_soz")


def categorise_pair(soz_i: bool, soz_j: bool) -> str:
    """D-001: the primary contrast is boundary vs 0-SOZ.

    SOZ-SOZ is kept as its own category and reported descriptively -- folding it
    into an "any SOZ involvement" group would blend inside-SOZ pairs with
    outflow-boundary pairs and blur where an effect came from.
    """
    if soz_i and soz_j:
        return "soz_soz"
    if soz_i or soz_j:
        return "boundary"
    return "zero_soz"


def build_pair_table(sc: np.ndarray, ec: np.ndarray, soz: np.ndarray,
                     xyz: np.ndarray, node_names: list[str], subject: str,
                     groups: np.ndarray, current_a: float = np.nan) -> pd.DataFrame:
    """One row per unordered electrode pair for a subject.

    Includes every pair, not just SC=1: the SC=0 rows are needed for descriptive
    reporting and for the sensitivity analyses. Hypothesis A filters to SC=1.
    """
    n = len(node_names)
    for name, arr in (("SC", sc), ("EC", ec)):
        if arr.shape != (n, n):
            raise ValueError(f"{name} is {arr.shape}, expected ({n}, {n})")

    iu = np.triu_indices(n, 1)
    i_idx, j_idx = iu
    d = np.linalg.norm(xyz[i_idx] - xyz[j_idx], axis=1)
    return pd.DataFrame({
        "subject": subject,
        "i": i_idx, "j": j_idx,
        "node_i": [node_names[i] for i in i_idx],
        "node_j": [node_names[j] for j in j_idx],
        "sc": sc[iu].astype(int),
        "ec": ec[iu].astype(int),
        "soz_i": soz[i_idx].astype(bool),
        "soz_j": soz[j_idx].astype(bool),
        "soz_category": [categorise_pair(soz[a], soz[b]) for a, b in zip(i_idx, j_idx)],
        "distance_mm": d,
        "log_distance": np.log(np.clip(d, 1e-3, None)),
        "group_i": groups[i_idx], "group_j": groups[j_idx],
        "current_a": current_a,
    })


# ------------------------------------------------------------- permutation ----

def _block_shift_labels(labels: np.ndarray, blocks: np.ndarray,
                        rng: np.random.Generator) -> np.ndarray:
    """Circularly shift the SOZ label within each spatial block.

    Superseded for hypothesis A by :func:`geometry_translations` (HUMAN DECISION
    #2, 2026-08-15) and kept only for the synthetic calibration cohorts, whose
    blocks are 1-D by construction.
    """
    out = labels.copy()
    for b in np.unique(blocks):
        m = np.flatnonzero(blocks == b)
        k = int(rng.integers(0, m.size)) if m.size > 1 else 0
        out[m] = np.roll(labels[m], k)
    return out


def geometry_translations(array, soz_local: np.ndarray) -> list[tuple[int, int]]:
    """Every valid rigid translation of the SOZ pattern within one array.

    A translation ``(dr, dc)`` is valid only when **every** SOZ contact lands on a
    contact that actually exists in this array. That single rule delivers all
    three constraints the analyst specified:

    * **no wrap-around** -- a shift pushing any labelled contact past the array
      edge has no destination and is rejected, so the SOZ never teleports from
      one edge to the opposite one
    * **count-preserving** -- every labelled contact keeps a destination, so the
      permuted SOZ has exactly as many contacts as the real one
    * **shape-preserving** -- a rigid translation moves the whole pattern
      together, so a contiguous SOZ stays contiguous

    Holes matter: arrays lose contacts to ``ch_select``, and a shift landing on a
    missing contact is rejected for the same reason as one landing off the edge.

    Returns the list of valid ``(dr, dc)``, always including ``(0, 0)``.
    """
    present = {(int(r), int(c)) for r, c in array.rc}
    labelled = [(int(r), int(c)) for (r, c), s in zip(array.rc, soz_local) if s]
    if not labelled:
        return [(0, 0)]

    valid = []
    for dr in range(-(array.n_rows - 1), array.n_rows):
        for dc in range(-(array.n_cols - 1), array.n_cols):
            if all((r + dr, c + dc) in present for r, c in labelled):
                valid.append((dr, dc))
    return valid or [(0, 0)]


def translate_soz(soz: np.ndarray, arrays, rng: np.random.Generator,
                  valid_cache: dict | None = None) -> np.ndarray:
    """Independently translate the SOZ pattern within every array.

    Arrays are moved independently because they are separate implants -- sub-03's
    two 4x8 grids sit on surfaces 43.9 degrees apart and share only a contact-
    numbering sequence.
    """
    out = np.zeros_like(soz, dtype=bool)
    for arr in arrays:
        soz_local = soz[arr.nodes]
        key = id(arr)
        if valid_cache is not None and key in valid_cache:
            valid = valid_cache[key]
        else:
            valid = geometry_translations(arr, soz_local)
            if valid_cache is not None:
                valid_cache[key] = valid

        dr, dc = valid[int(rng.integers(0, len(valid)))]
        pos = {(int(r), int(c)): i for i, (r, c) in enumerate(arr.rc)}
        for (r, c), s in zip(arr.rc, soz_local):
            if s:
                out[arr.nodes[pos[(int(r) + dr, int(c) + dc)]]] = True
    return out


def null_space_size(arrays, soz: np.ndarray) -> dict:
    """How many distinct label configurations the constraint actually admits.

    Worth reporting: a subject whose only valid translation is the identity
    contributes nothing to the null distribution, and that fact should be visible
    rather than buried inside a p-value.
    """
    per_array, total = {}, 1
    for arr in arrays:
        n = len(geometry_translations(arr, soz[arr.nodes]))
        per_array[arr.name] = {"n_translations": n,
                               "n_soz": int(soz[arr.nodes].sum()),
                               "shape": f"{arr.n_rows}x{arr.n_cols}",
                               "n_present": arr.n_present}
        total *= n
    return {"per_array": per_array, "total_configurations": total}


def _subject_statistic(pairs: pd.DataFrame) -> float:
    """Boundary EC-rate minus 0-SOZ EC-rate, within one subject's SC=1 pairs."""
    sc1 = pairs[pairs["sc"] == 1]
    b = sc1[sc1["soz_category"] == "boundary"]["ec"]
    z = sc1[sc1["soz_category"] == "zero_soz"]["ec"]
    if len(b) == 0 or len(z) == 0:
        return np.nan
    return float(b.mean() - z.mean())


class _SubjectPerm:
    """Precomputed SC=1 edge list for one subject.

    The permutation loop runs 10,000 times over 11 subjects; rebuilding a
    DataFrame inside it would take hours and tempt someone into cutting the
    permutation count, which is a frozen parameter. Reduced here to two index
    arrays and one EC vector, so a permutation is a few numpy ops.
    """

    __slots__ = ("subject", "i", "j", "ec", "blocks", "soz", "n_sc1", "block_slices",
                 "arrays", "_valid_cache")

    def __init__(self, d: dict):
        sc = np.asarray(d["sc"])
        ec = np.asarray(d["ec"])
        n = sc.shape[0]
        iu = np.triu_indices(n, 1)
        keep = sc[iu] == 1
        self.subject = d["subject"]
        self.i = iu[0][keep]
        self.j = iu[1][keep]
        self.ec = ec[iu][keep].astype(np.float64)
        self.soz = np.asarray(d["soz"], dtype=bool)
        self.blocks = np.asarray(d["blocks"])
        self.n_sc1 = int(keep.sum())
        self.block_slices = [np.flatnonzero(self.blocks == b)
                             for b in np.unique(self.blocks)]
        self.arrays = d.get("arrays")          # geometry-constrained path
        self._valid_cache = {}

    def statistic(self, soz: np.ndarray) -> float:
        k = soz[self.i].astype(np.int8) + soz[self.j].astype(np.int8)
        boundary = k == 1
        zero = k == 0
        nb, nz = boundary.sum(), zero.sum()
        if nb == 0 or nz == 0:
            return np.nan
        return float(self.ec[boundary].mean() - self.ec[zero].mean())

    def shuffle(self, rng: np.random.Generator, naive: bool) -> np.ndarray:
        if naive:
            return rng.permutation(self.soz)
        if self.arrays is not None:
            return translate_soz(self.soz, self.arrays, rng, self._valid_cache)
        out = self.soz.copy()
        for m in self.block_slices:
            if m.size > 1:
                out[m] = np.roll(self.soz[m], int(rng.integers(0, m.size)))
        return out


def _weighted_mean(stats: np.ndarray, weights: np.ndarray) -> float:
    ok = np.isfinite(stats)
    if not np.any(ok):
        return np.nan
    return float(np.sum(stats[ok] * weights[ok]) / np.sum(weights[ok]))


def spatial_permutation_test(subject_data: list[dict], n_perm: int = config.N_PERMUTATIONS,
                             seed: int = config.PERMUTATION_SEED,
                             naive: bool = False, unblind: bool = True) -> dict:
    """Within-subject spatially constrained permutation for hypothesis A.

    ``subject_data`` items must carry ``subject``, ``sc``, ``ec``, ``soz``,
    ``xyz``, ``node_names``, ``blocks``.

    Statistic: subject-weighted mean of (boundary EC rate - 0-SOZ EC rate);
    weights are each subject's SC=1 pair count, so a subject contributing 8
    boundary pairs does not carry the same weight as one contributing 669.
    Two-sided p by the standard ``(1 + #{|perm| >= |obs|}) / (1 + n_perm)``.
    """
    if any(d.get("real_data") for d in subject_data):
        _require_unblinded(unblind, "the hypothesis A EC x SOZ statistic")

    rng = np.random.default_rng(seed)
    subs = [_SubjectPerm(d) for d in subject_data]

    observed, weights, per_subject = [], [], []
    for s in subs:
        k = s.soz[s.i].astype(np.int8) + s.soz[s.j].astype(np.int8)
        observed.append(s.statistic(s.soz))
        weights.append(s.n_sc1)
        per_subject.append({
            "subject": s.subject, "statistic": s.statistic(s.soz), "n_sc1": s.n_sc1,
            "n_boundary": int((k == 1).sum()),
            "n_zero_soz": int((k == 0).sum()),
            "n_soz_soz": int((k == 2).sum()),
        })

    observed = np.asarray(observed, dtype=float)
    weights = np.asarray(weights, dtype=float)
    obs_stat = _weighted_mean(observed, weights)

    null = np.empty(n_perm, dtype=float)
    stats = np.empty(len(subs), dtype=float)
    for p in range(n_perm):
        for k, s in enumerate(subs):
            stats[k] = s.statistic(s.shuffle(rng, naive))
        null[p] = _weighted_mean(stats, weights)

    finite = null[np.isfinite(null)]
    p_two = (1 + int(np.sum(np.abs(finite) >= abs(obs_stat)))) / (1 + finite.size)
    return {
        "test": "naive permutation" if naive else "spatially constrained permutation",
        "observed_statistic": obs_stat,
        "n_permutations": n_perm,
        "n_valid_permutations": int(finite.size),
        "p_two_sided": p_two,
        "null_mean": float(np.mean(finite)) if finite.size else np.nan,
        "null_sd": float(np.std(finite, ddof=1)) if finite.size > 1 else np.nan,
        "per_subject": per_subject,
        "seed": seed,
        "alpha": config.ALPHA,
        "significant": bool(p_two < config.ALPHA),
    }


# -------------------------------------------------------------------- GLMM ----

def hypothesis_a_glmm(pairs: pd.DataFrame, unblind: bool = True) -> dict:
    """Effect-size estimate for A: ``EC ~ soz_category + log(distance) + current
    + (1|subject) + (1|electrode_i) + (1|electrode_j)``.

    Crossed electrode random effects are what stop the model from treating the
    ~600 edges touching one electrode as 600 independent facts. statsmodels'
    frequentist MixedLM cannot do crossed effects for a binomial outcome, so this
    uses ``BinomialBayesMixedGLM`` (variational Bayes). Reported as an effect
    size with a credible interval, secondary to the permutation test -- which is
    exactly the role the frozen plan assigns it (change #3, v0.1 -> v0.2).

    The confirmatory coefficient is **boundary vs 0-SOZ**. SOZ-SOZ is in the model
    as a third level and is reported descriptively.
    """
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

    if pairs.get("real_data", pd.Series(dtype=bool)).any():
        _require_unblinded(unblind, "the hypothesis A GLMM effect size")

    df = pairs[pairs["sc"] == 1].copy()
    df = df[df["soz_category"].isin(SOZ_CATEGORIES)]
    if df.empty:
        return {"fitted": False, "reason": "no SC=1 pairs"}

    df["soz_category"] = pd.Categorical(df["soz_category"],
                                        categories=["zero_soz", "boundary", "soz_soz"])
    df["elec_i"] = df["subject"] + ":" + df["node_i"]
    df["elec_j"] = df["subject"] + ":" + df["node_j"]

    fixed = "ec ~ C(soz_category, Treatment('zero_soz')) + log_distance"
    if df["current_a"].notna().any() and df["current_a"].nunique(dropna=True) > 1:
        fixed += " + current_a"
    vc = {"subject": "0 + C(subject)", "elec_i": "0 + C(elec_i)", "elec_j": "0 + C(elec_j)"}

    try:
        model = BinomialBayesMixedGLM.from_formula(fixed, vc, df)
        res = model.fit_vb(verbose=False)
    except Exception as exc:  # numerical failure must not be silently swallowed
        return {"fitted": False, "reason": f"{type(exc).__name__}: {exc}", "n_obs": len(df)}

    names = list(res.model.exog_names)
    key = [n for n in names if "boundary" in n]
    out = {
        "fitted": True, "n_obs": int(len(df)),
        "n_subjects": int(df["subject"].nunique()),
        "fixed_effects": fixed, "random_effects": list(vc),
        "params": dict(zip(names, np.asarray(res.params)[:len(names)])),
        "sd": dict(zip(names, np.asarray(res.fe_sd)[:len(names)])),
    }
    if key:
        beta = float(out["params"][key[0]])
        se = float(out["sd"][key[0]])
        out["boundary_vs_zero_soz"] = {
            "term": key[0], "log_odds": beta, "se": se,
            "odds_ratio": float(np.exp(beta)),
            "ci95_or": [float(np.exp(beta - 1.96 * se)), float(np.exp(beta + 1.96 * se))],
            "note": "variational Bayes interval; secondary to the permutation p",
        }
    return out


# ------------------------------------------------------------- hypothesis C ---

def build_directional_table(detections: pd.DataFrame, cmap, sc: np.ndarray,
                            soz: np.ndarray) -> pd.DataFrame:
    """Direction-resolved edges for C, one row per ordered (source pair -> target).

    Only **pure** source pairs count: both stimulating contacts must carry the
    same SOZ label, because a mixed pair has no defined direction relative to the
    SOZ boundary (frozen plan C, purity rule).
    """
    idx = {n: i for i, n in enumerate(cmap.node_names)}
    rows = []
    for _, r in detections.iterrows():
        if r["reason"] == "stimulated_channel":
            continue
        a, b = r["source_a"], r["source_b"]
        ia, ib, it = idx[a], idx[b], int(r["target_index"])
        if it in (ia, ib):
            continue
        soz_a, soz_b = bool(soz[ia]), bool(soz[ib])
        rows.append({
            "subject": r["subject"], "run": r["run"],
            "pair": r["pair"], "site": r["site"], "polarity": r["polarity"],
            "source_a": a, "source_b": b, "target": r["target"],
            "source_pure": soz_a == soz_b,
            "source_soz": soz_a if soz_a == soz_b else None,
            "target_soz": bool(soz[it]),
            "detected": bool(r["detected"]),
            "sc_a_target": int(sc[ia, it]), "sc_b_target": int(sc[ib, it]),
            "n1_amplitude_uv": r["n1_amplitude_uv"],
            "n1_latency_ms": r["n1_latency_ms"],
        })
    return pd.DataFrame(rows)


def _pair_up_directions(edges: pd.DataFrame) -> pd.DataFrame:
    """Assemble the two directions of each electrode pair into one row.

    ``edges`` carries directed measurements ``(subject, src, dst, src_soz,
    dst_soz, detected)``. An electrode pair qualifies only when **both**
    directions were measured, each by a pure stimulus pair containing the
    respective source electrode.

    Every SOZ category is returned; callers filter. ``soz_category`` reuses
    :func:`categorise_pair`, so the boundary / SOZ-SOZ / 0-SOZ split is the same
    one D-001 fixed for hypothesis A.
    """
    key = edges.set_index(["subject", "src", "dst"])
    records, seen = [], set()
    for (subject, i, j), row in key.iterrows():
        if (subject, i, j) in seen:
            continue
        try:
            back = key.loc[(subject, j, i)]
        except KeyError:
            continue                      # measurable in one direction only
        seen.add((subject, i, j))
        seen.add((subject, j, i))
        soz_i, soz_j = bool(row["src_soz"]), bool(back["src_soz"])
        records.append({
            "subject": subject, "unit": f"{min(i, j)}|{max(i, j)}",
            "forward_detected": bool(row["detected"]),
            "backward_detected": bool(back["detected"]),
            "forward_is_outflow": soz_i,
            "soz_category": categorise_pair(soz_i, soz_j),
        })
    return pd.DataFrame(records)


def _c_units(directional: pd.DataFrame) -> pd.DataFrame:
    """Directional units for every SOZ category, built exactly as C builds them."""
    df = directional[directional["source_pure"] & directional["source_soz"].notna()]
    if df.empty:
        return pd.DataFrame()
    rows = []
    for _, r in df.iterrows():
        soz_src = bool(r["source_soz"])
        for src, sc_flag in ((r["source_a"], r.get("sc_a_target", 1)),
                             (r["source_b"], r.get("sc_b_target", 1))):
            if src == r["target"] or int(sc_flag) != 1:
                continue
            rows.append({"subject": r["subject"], "src": src, "dst": r["target"],
                         "src_soz": soz_src, "dst_soz": bool(r["target_soz"]),
                         "detected": bool(r["detected"])})
    if not rows:
        return pd.DataFrame()
    edges = (pd.DataFrame(rows)
             .groupby(["subject", "src", "dst", "src_soz", "dst_soz"], dropna=False)
             ["detected"].any().reset_index())
    return _pair_up_directions(edges)


def hypothesis_c_baseline(directional: pd.DataFrame) -> dict:
    """Discordance rate by SOZ category -- the frozen plan's 0-SOZ baseline.

    "기준선: 0-SOZ 쌍 불일치율" (plan §3-C). Direction disagreement is not by
    itself evidence of anything: two directions of the same edge disagree at some
    rate even with no SOZ involved, because detection is imperfect (hypothesis B
    measured exactly how imperfect). This is the number the unilateral-SOZ
    discordance rate has to be read against.

    No outflow proportion is defined for 0-SOZ or SOZ-SOZ pairs -- neither
    endpoint, or both, is SOZ, so "outward" has no referent. Only the rate is
    comparable.
    """
    units = _c_units(directional)
    if units.empty:
        return {"available": False, "reason": "no directional units"}

    out = {"available": True, "by_category": {}}
    for cat in ("boundary", "zero_soz", "soz_soz"):
        g = units[units["soz_category"] == cat]
        if g.empty:
            out["by_category"][cat] = {"n_both_directions": 0}
            continue
        disc = g["forward_detected"] != g["backward_detected"]
        both_pos = g["forward_detected"] & g["backward_detected"]
        out["by_category"][cat] = {
            "n_both_directions": int(len(g)),
            "n_discordant": int(disc.sum()),
            "discordance_rate": float(disc.mean()),
            "n_both_detected": int(both_pos.sum()),
            "n_subjects": int(g["subject"].nunique()),
            "per_subject_discordance": {
                s: float((sg["forward_detected"] != sg["backward_detected"]).mean())
                for s, sg in g.groupby("subject")},
        }

    b = out["by_category"].get("boundary", {})
    z = out["by_category"].get("zero_soz", {})
    if b.get("n_both_directions") and z.get("n_both_directions"):
        out["boundary_minus_zero_soz"] = (b["discordance_rate"]
                                          - z["discordance_rate"])
    return out


def hypothesis_c_permutation(directional: pd.DataFrame,
                             n_perm: int = config.N_PERMUTATIONS,
                             seed: int = config.PERMUTATION_SEED) -> dict:
    """Within-patient permutation for C, reported alongside the GLMM (plan §3-C).

    Null: for a discordant pair, whichever direction responded is equally likely
    to be the outflow one. Each pair's label is flipped independently **within**
    its patient, so patients stay intact as units.

    Statistic: the **unweighted mean across patients** of each patient's outflow
    proportion. Pooling the pairs instead would let sub-01 -- roughly half the
    measurable pairs -- speak for the cohort, which is the pseudo-replication the
    GLMM's random effect exists to prevent.
    """
    units = _c_units(directional)
    if units.empty:
        return {"available": False, "reason": "no directional units"}
    units = units[units["soz_category"] == "boundary"]
    disc = units[units["forward_detected"] != units["backward_detected"]].copy()
    if disc.empty:
        return {"available": False, "reason": "no discordant pairs"}

    disc["outflow"] = np.where(disc["forward_detected"],
                               disc["forward_is_outflow"],
                               ~disc["forward_is_outflow"]).astype(int)

    groups = [g["outflow"].to_numpy() for _, g in disc.groupby("subject")]
    subjects = [s for s, _ in disc.groupby("subject")]
    observed = float(np.mean([g.mean() for g in groups]))

    rng = np.random.default_rng(seed)
    null = np.empty(n_perm, dtype=float)
    for p in range(n_perm):
        null[p] = float(np.mean([rng.integers(0, 2, size=g.size).mean()
                                 for g in groups]))

    p_two = (1 + int(np.sum(np.abs(null - 0.5) >= abs(observed - 0.5)))) / (1 + n_perm)
    return {
        "available": True,
        "statistic": observed,
        "statistic_definition": "unweighted mean across patients of outflow proportion",
        "n_permutations": n_perm,
        "seed": seed,
        "null_mean": float(null.mean()),
        "null_sd": float(null.std(ddof=1)),
        "p_two_sided": p_two,
        "significant": bool(p_two < config.ALPHA),
        "n_subjects": len(groups),
        "per_subject": {s: {"n_discordant": int(g.size),
                            "outflow_proportion": float(g.mean())}
                        for s, g in zip(subjects, groups)},
    }


def hypothesis_c_test(directional: pd.DataFrame, unblind: bool = True) -> dict:
    """C: among direction-discordant unilateral-SOZ pairs, is the responding
    direction SOZ -> non-SOZ?

    A pair contributes only when it is measurable in *both* directions and the
    two directions disagree. ``outflow`` means the responding direction runs from
    the SOZ side outward.

    Test: intercept-only binomial GLMM with a subject random effect, asking
    whether the intercept exceeds 50%.
    """
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

    if directional.get("real_data", pd.Series(dtype=bool)).any():
        _require_unblinded(unblind, "the hypothesis C directional asymmetry distribution")

    df = directional[directional["source_pure"] & directional["source_soz"].notna()]
    if df.empty:
        return {"fitted": False, "reason": "no pure-source directional measurements"}

    # ---- directed electrode-level edges -------------------------------------
    # The measured unit is "pure stim pair -> channel", but the *edge* under test
    # is the electrode pair (i, j): direction i->j is any pure pair CONTAINING i
    # responding at j, and j->i is any pure pair containing j responding at i
    # (frozen plan §3-C). Keying on the stimulus pair instead makes both
    # directions of one edge impossible, because a fixed pair carries a fixed SOZ
    # label -- the defect this structure exists to prevent.
    rows = []
    for _, r in df.iterrows():
        soz_src = bool(r["source_soz"])
        for src, sc_flag in ((r["source_a"], r.get("sc_a_target", 1)),
                             (r["source_b"], r.get("sc_b_target", 1))):
            if src == r["target"] or int(sc_flag) != 1:
                continue          # structurally unconnected links are out of scope
            rows.append({"subject": r["subject"], "src": src, "dst": r["target"],
                         "src_soz": soz_src, "dst_soz": bool(r["target_soz"]),
                         "detected": bool(r["detected"])})
    if not rows:
        return {"fitted": False, "reason": "no SC=1 pure-source directed measurements"}

    edges = (pd.DataFrame(rows)
             .groupby(["subject", "src", "dst", "src_soz", "dst_soz"], dropna=False)
             ["detected"].any().reset_index())

    units = _pair_up_directions(edges)
    units = units[units["soz_category"] == "boundary"]
    if units.empty:
        return {"fitted": False,
                "reason": "no unilateral-SOZ electrode pairs measurable in both directions",
                "n_directed_edges": int(len(edges))}

    both = units
    disc = both[both["forward_detected"] != both["backward_detected"]].copy()
    if disc.empty:
        return {"fitted": False, "reason": "no discordant pairs",
                "n_both_directions": int(len(both))}
    # The responding direction is the outflow one when the detected side is the
    # SOZ-source side.
    disc["outflow_wins"] = np.where(disc["forward_detected"],
                                    disc["forward_is_outflow"],
                                    ~disc["forward_is_outflow"]).astype(int)

    n, k = len(disc), int(disc["outflow_wins"].sum())

    from scipy import stats as sps
    binom = sps.binomtest(k, n, 0.5, alternative="two-sided")

    out = {
        "n_both_directions": int(len(both)),
        "n_discordant": n,
        "n_outflow": k,
        "proportion_outflow": k / n,
        "binomial_p": float(binom.pvalue),
        "binomial_ci95": list(binom.proportion_ci(0.95)),
        "n_subjects": int(disc["subject"].nunique()),
    }
    if disc["subject"].nunique() >= 2:
        try:
            model = BinomialBayesMixedGLM.from_formula(
                "outflow_wins ~ 1", {"subject": "0 + C(subject)"}, disc)
            res = model.fit_vb(verbose=False)
            b = float(np.asarray(res.params)[0])
            se = float(np.asarray(res.fe_sd)[0])
            out["glmm"] = {
                "intercept_log_odds": b, "se": se,
                "proportion": float(1 / (1 + np.exp(-b))),
                "ci95_proportion": [float(1 / (1 + np.exp(-(b - 1.96 * se)))),
                                    float(1 / (1 + np.exp(-(b + 1.96 * se))))],
            }
        except Exception as exc:
            out["glmm"] = {"fitted": False, "reason": f"{type(exc).__name__}: {exc}"}
    out["fitted"] = True
    return out


# ------------------------------------------------------- synthetic validation --

def make_synthetic_cohort(n_subjects: int = 6, n_nodes: int = 40,
                          effect: float = 0.0, seed: int = 0,
                          block_size: int = 8) -> list[dict]:
    """Synthetic subjects with a *known* boundary-vs-0-SOZ effect.

    Used to check that the permutation machinery is calibrated (``effect=0``
    should give a uniform p) and has power (``effect>0`` should reject). It never
    touches real data, so it can be run as often as needed.
    """
    rng = np.random.default_rng(seed)
    out = []
    for s in range(n_subjects):
        blocks = np.repeat(np.arange(n_nodes // block_size + 1), block_size)[:n_nodes]
        soz = np.zeros(n_nodes, dtype=bool)
        chosen = rng.choice(np.unique(blocks), size=max(1, len(np.unique(blocks)) // 4),
                            replace=False)
        for b in chosen:                       # SOZ is contiguous within a block
            m = np.flatnonzero(blocks == b)
            soz[m[: max(1, m.size // 2)]] = True

        xyz = rng.normal(size=(n_nodes, 3)) * 20
        sc = (rng.random((n_nodes, n_nodes)) < 0.3).astype(int)
        sc = np.triu(sc, 1); sc = sc + sc.T

        base = 0.35
        ec = np.zeros((n_nodes, n_nodes), dtype=int)
        for i in range(n_nodes):
            for j in range(i + 1, n_nodes):
                if not sc[i, j]:
                    continue
                p = base + (effect if (soz[i] != soz[j]) else 0.0)
                ec[i, j] = ec[j, i] = int(rng.random() < np.clip(p, 0, 1))

        out.append({"subject": f"S{s:02d}", "sc": sc, "ec": ec, "soz": soz,
                    "xyz": xyz, "node_names": [f"N{k:02d}" for k in range(n_nodes)],
                    "blocks": blocks})
    return out
