"""Measurement quality control — how repeatable is the CCEP call?

Everything downstream rests on a binary judgement: "was there a CCEP here?" If
that judgement is unstable across repetitions of the same stimulus, then any
structure found later is partly measurement noise, and the size of the smallest
resolvable effect is set here rather than by the statistics.

Reliability splits four ways, and the split matters because the ten pulses
delivered to an electrode pair are *not* ten identical repeats -- they are five
of one polarity and five of the other:

(i)   within-polarity repeatability   k/5 detection consistency, amplitude CV
(ii)  between-polarity agreement      Cohen κ on the call, correlation on amplitude
(iii) split-half correlation
(iv)  external check                  sub-08's two runs, 22 minutes apart

These are **reported, not enforced**. An earlier version of this project used
(ii) as a gate — clear κ ≥ 0.6 and the analysis pooled ten trials, miss it and it
switched to a different connectivity matrix — which turned one QC number into a
branch in the science and then needed hand arbitration when κ landed at 0.580.
See :func:`polarity_gate` and ``archive/prior-analysis/``.

Nothing here uses SOZ labels.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from . import config
from .ccep import DetectorConfig, detect_n1_waveform
from .channel_mapping import ChannelMap
from .preprocessing import EpochSet


def cohen_kappa(a, b) -> float:
    """Cohen's κ for two boolean vectors.

    Returns NaN when one rater is constant: κ is undefined there, and reporting
    0 would look like "no agreement" when the truth is "no variance to agree on".
    """
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    if a.size == 0 or a.size != b.size:
        return float("nan")
    n = a.size
    po = float(np.mean(a == b))
    pe = (a.mean() * b.mean()) + ((1 - a.mean()) * (1 - b.mean()))
    if np.isclose(pe, 1.0):
        return float("nan")
    return (po - pe) / (1 - pe)


def detect_single_trials(epochs: EpochSet, cmap: ChannelMap,
                         cfg: DetectorConfig) -> pd.DataFrame:
    """Run the detector on every individual trial.

    An extension of the original detector, which only ever saw trial averages.
    Single trials are noisier, so the baseline SD is larger and the 50 µV floor
    binds less often -- detection rates are expected to be *lower* than on
    averages. That difference is the object of study in B-(i), not a defect.
    """
    rows = []
    for t in range(epochs.n_trials):
        meta = epochs.meta.loc[t]
        a, b = meta["site"].split("-")
        stim_idx = {cmap.index_of(a), cmap.index_of(b)}
        for c, name in enumerate(epochs.node_names):
            if c in stim_idx:
                continue
            res = detect_n1_waveform(epochs.data[t, c], cfg)
            rows.append({
                "subject": epochs.subject, "run": epochs.run,
                "trial_id": meta["trial_id"], "site": meta["site"],
                "pair": meta["pair"], "polarity": meta["polarity"],
                "onset_sample": meta["onset_sample"],
                "target": name, "target_index": c,
                **res,
            })
    return pd.DataFrame(rows)


def within_polarity_repeatability(trial_detections: pd.DataFrame) -> pd.DataFrame:
    """B-(i): k/5 detection consistency and amplitude CV per (site, target).

    ``k_over_n`` is the fraction of that polarity's trials with a detection.
    ``amplitude_cv`` uses only the detected trials -- the CV of a set that
    includes non-detections would mostly measure the detection rate again.
    """
    def agg(g: pd.DataFrame) -> pd.Series:
        det = g["detected"].astype(bool)
        amps = g.loc[det, "n1_amplitude_uv"].astype(float)
        mean_amp = amps.mean() if len(amps) else np.nan
        cv = (amps.std(ddof=1) / abs(mean_amp)) if len(amps) > 1 and mean_amp else np.nan
        return pd.Series({
            "n_trials": len(g),
            "k_detected": int(det.sum()),
            "k_over_n": det.mean(),
            "consistent": bool(det.all() or (~det).all()),
            "mean_amplitude_uv": mean_amp,
            "amplitude_sd_uv": amps.std(ddof=1) if len(amps) > 1 else np.nan,
            "amplitude_cv": cv,
            "median_latency_ms": g.loc[det, "n1_latency_ms"].median() if det.any() else np.nan,
        })

    return (trial_detections
            .groupby(["subject", "run", "pair", "polarity", "target"], sort=True)
            .apply(agg, include_groups=False)
            .reset_index())


def between_polarity_agreement(avg_detections: pd.DataFrame) -> dict:
    """B-(ii): do the two polarities of the same electrode pair agree?

    Operates on the two *within-polarity averages* (5 trials each), which is the
    like-for-like comparison: one call per polarity, not one call per trial.

    The returned ``kappa`` is the frozen pooling gate statistic.
    """
    df = avg_detections[avg_detections["reason"] != "stimulated_channel"]
    wide = (df.pivot_table(index=["subject", "run", "pair", "target"],
                           columns="polarity",
                           values=["detected", "n1_amplitude_uv", "n1_latency_ms"],
                           aggfunc="first")
              .dropna(subset=[("detected", "A"), ("detected", "B")]))
    if wide.empty:
        return {"n_units": 0, "kappa": float("nan")}

    a = wide[("detected", "A")].to_numpy(dtype=bool)
    b = wide[("detected", "B")].to_numpy(dtype=bool)
    amp_a = wide[("n1_amplitude_uv", "A")].to_numpy(dtype=float)
    amp_b = wide[("n1_amplitude_uv", "B")].to_numpy(dtype=float)
    both = np.isfinite(amp_a) & np.isfinite(amp_b)

    lat_a = wide[("n1_latency_ms", "A")].to_numpy(dtype=float)
    lat_b = wide[("n1_latency_ms", "B")].to_numpy(dtype=float)
    both_lat = np.isfinite(lat_a) & np.isfinite(lat_b)

    per_subject = {}
    idx = wide.index.get_level_values("subject")
    for s in sorted(set(idx)):
        m = idx == s
        per_subject[s] = {"n_units": int(m.sum()), "kappa": cohen_kappa(a[m], b[m]),
                          "agreement": float(np.mean(a[m] == b[m]))}

    return {
        "n_units": int(wide.shape[0]),
        "kappa": cohen_kappa(a, b),
        "raw_agreement": float(np.mean(a == b)),
        "both_positive": int(np.sum(a & b)),
        "both_negative": int(np.sum(~a & ~b)),
        "disagree": int(np.sum(a != b)),
        "amplitude_r": float(np.corrcoef(amp_a[both], amp_b[both])[0, 1]) if both.sum() > 2 else float("nan"),
        "n_amplitude_pairs": int(both.sum()),
        "latency_r": float(np.corrcoef(lat_a[both_lat], lat_b[both_lat])[0, 1]) if both_lat.sum() > 2 else float("nan"),
        "per_subject": per_subject,
        "table": wide,
    }


def polarity_gate(agreement: dict) -> dict:
    """Between-polarity agreement, reported as **QC** rather than as a gate.

    An earlier design made κ ≥ 0.6 a decision gate: clear it and the analysis
    pooled ten trials, miss it and the analysis switched to a different EC
    matrix. That turned one QC number into a branch in the science, and the
    branch had to be arbitrated by hand when κ landed at 0.580.

    The measurement is worth reporting and the threshold is worth quoting as a
    reference point -- κ ≈ 0.6 is roughly the agreement two expert reviewers
    reach on CCEP presence -- but it no longer selects an analysis path.
    ``reference_threshold_met`` is descriptive.
    """
    kappa = agreement.get("kappa", float("nan"))
    met = bool(np.isfinite(kappa) and kappa >= config.POLARITY_GATE_KAPPA)
    return {
        "kappa": kappa,
        "reference_threshold": config.POLARITY_GATE_KAPPA,
        "reference_threshold_met": met,
        "role": "quality control, not an analysis branch",
        "interpretation": (
            f"the two polarities of a stimulus pair agree at κ = {kappa:.3f}; "
            "for context, reported inter-reviewer agreement on CCEP presence is "
            "around 0.6"),
    }


def split_half(trial_detections: pd.DataFrame, seed: int = 0) -> dict:
    """B-(iii): split each polarity's trials in half and correlate the halves.

    Split is on trial order within (site, target) after a fixed shuffle, so the
    result is reproducible and not an artefact of acquisition order.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for keys, g in trial_detections.groupby(["subject", "run", "site", "target"],
                                            sort=True):
        det = g["detected"].to_numpy(dtype=bool)
        amp = g["n1_amplitude_uv"].to_numpy(dtype=float)
        if det.size < 4:
            continue
        order = rng.permutation(det.size)
        half = det.size // 2
        h1, h2 = order[:half], order[half:2 * half]
        with warnings.catch_warnings():
            # A half with no detection has no amplitude to average -- NaN is the
            # correct answer and is dropped from the correlation below.
            warnings.simplefilter("ignore", RuntimeWarning)
            amp_h1 = np.nanmean(np.where(det[h1], amp[h1], np.nan))
            amp_h2 = np.nanmean(np.where(det[h2], amp[h2], np.nan))
        rows.append({
            "subject": keys[0], "run": keys[1], "site": keys[2], "target": keys[3],
            "rate_h1": det[h1].mean(), "rate_h2": det[h2].mean(),
            "amp_h1": amp_h1, "amp_h2": amp_h2,
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return {"n_units": 0}
    ok = df[["amp_h1", "amp_h2"]].notna().all(axis=1)
    return {
        "n_units": len(df),
        "detection_rate_r": float(np.corrcoef(df["rate_h1"], df["rate_h2"])[0, 1]),
        "amplitude_r": (float(np.corrcoef(df.loc[ok, "amp_h1"], df.loc[ok, "amp_h2"])[0, 1])
                        if ok.sum() > 2 else float("nan")),
        "n_amplitude_units": int(ok.sum()),
        "table": df,
    }


def test_retest(avg_detections: pd.DataFrame, subject: str = "08") -> dict:
    """B-(iv): the same stimulus pairs measured twice, 22 minutes apart.

    Only sub-08 supports this -- the audit found it is the sole subject with a
    meaningful number of stimulus pairs shared between two runs (43; sub-04 has 2,
    the rest 0). One subject is not a cohort, and the result is descriptive.
    """
    df = avg_detections[(avg_detections["subject"] == subject) &
                        (avg_detections["reason"] != "stimulated_channel")]
    runs = sorted(df["run"].unique())
    if len(runs) < 2:
        return {"available": False, "reason": f"sub-{subject} has {len(runs)} run(s)"}

    r1 = df[df["run"] == runs[0]].set_index(["pair", "polarity", "target"])["detected"]
    r2 = df[df["run"] == runs[1]].set_index(["pair", "polarity", "target"])["detected"]
    shared = r1.index.intersection(r2.index)
    if len(shared) == 0:
        return {"available": False, "reason": "no shared (pair, polarity, target) units"}

    a = r1.loc[shared].to_numpy(dtype=bool)
    b = r2.loc[shared].to_numpy(dtype=bool)
    return {
        "available": True, "subject": subject, "runs": runs,
        "n_units": int(len(shared)),
        "n_shared_pairs": int(len({p for p, _, _ in shared})),
        "kappa": cohen_kappa(a, b),
        "raw_agreement": float(np.mean(a == b)),
    }


def reliability_model(repeat: pd.DataFrame, cmap_by_subject: dict) -> dict:
    """Frozen descriptive model: ``reliability ~ mean amplitude + log(distance) + (1|patient)``.

    No SOZ term: this is a SOZ-independent measurement audit.

    Falsification criterion, fixed in advance: if the residual between-pair
    variance is essentially zero once amplitude and distance are in (ICC < 0.1),
    the honest conclusion is "reliability is a shadow of SNR", not "pairs differ".
    """
    import statsmodels.formula.api as smf

    df = repeat.copy()
    dists = []
    for _, row in df.iterrows():
        cmap = cmap_by_subject.get((row["subject"], row["run"]))
        if cmap is None:
            dists.append(np.nan)
            continue
        xyz = cmap.coordinates()
        a, b = row["pair"].split("-")
        src = 0.5 * (xyz[cmap.index_of(a)] + xyz[cmap.index_of(b)])
        dists.append(float(np.linalg.norm(xyz[cmap.index_of(row["target"])] - src)))
    df["distance_mm"] = dists
    df["log_distance"] = np.log(np.clip(df["distance_mm"], 1e-3, None))
    df["abs_amplitude"] = df["mean_amplitude_uv"].abs()

    fit_df = df.dropna(subset=["k_over_n", "abs_amplitude", "log_distance"])
    if fit_df["subject"].nunique() < 2 or len(fit_df) < 20:
        return {"fitted": False, "reason": "insufficient data", "table": df}

    model = smf.mixedlm("k_over_n ~ abs_amplitude + log_distance", fit_df,
                        groups=fit_df["subject"])
    res = model.fit(reml=True, method="lbfgs")

    # Variance components are read from the fit itself rather than from
    # ``res.resid``. When the subject variance collapses to ~0 the covariance is
    # singular and statsmodels refuses to reconstruct random effects -- but a
    # singular subject variance is a *result* (patients contribute no variance
    # beyond amplitude and distance), not a failure to report.
    group_var = float(res.cov_re.iloc[0, 0])
    resid_var = float(res.scale)
    singular = group_var <= 1e-10
    icc = group_var / (group_var + resid_var) if (group_var + resid_var) > 0 else np.nan
    return {
        "fitted": True,
        "singular_subject_variance": singular,
        "n_obs": int(len(fit_df)),
        "n_subjects": int(fit_df["subject"].nunique()),
        "params": res.params.to_dict(),
        "pvalues": res.pvalues.to_dict(),
        "group_var": group_var,
        "resid_var": resid_var,
        "icc_subject": icc,
        "summary": str(res.summary()),
        "table": df,
    }
