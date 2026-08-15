"""CCEP N1 detection and the EC edge.

A faithful port of the original STReEF/Jelsma detector
(``functions/detect_n1peak_ECoG_ccep.m`` plus ``external/peakfinder.m``), because
the frozen plan D6 names "원논문 재구현 ... N1sChecked와 동일 정의" as the primary
detector. Reimplementing it differently would make the comparison against the
published ``N1sChecked`` labels meaningless.

Pipeline for one (stimulus pair, response channel) waveform:

1. subtract the median of the baseline window
2. ``sd`` = standard deviation of the baseline, floored at ``min_sd_uv``
3. find negative peaks in ``(0, 500] ms`` with ``peakfinder(sel=...)``
4. keep those landing in the N1 window ``[20, 205]`` samples = 9.77-100.1 ms
5. take the largest by absolute amplitude
6. reject it if positive, if ``|amp| > 3000 µV`` (saturation), or if
   ``|amp| < amplitude_thresh * sd``

Step 6's threshold is the one the frozen plan pins: 2.6 for ECoG, 3.5 for SEEG.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config
from .channel_mapping import ChannelMap


class DetectionError(RuntimeError):
    pass


# ------------------------------------------------------------- peakfinder -----

def peakfinder(x0: np.ndarray, sel: float, extrema: int = -1,
               include_endpoints: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Port of Nathanael Yoder's ``peakfinder`` (MATLAB File Exchange), as vendored
    in the original repository.

    ``sel`` is an **amplitude** selectivity in µV -- a peak must stand ``sel``
    above the minimum to its left and come back down ``sel`` on its right. (The
    original repository's comment describes it as a sample count; the code it
    calls does not work that way. Ported behaviour follows the code.)

    Returns ``(indices, magnitudes)`` into ``x0``. With ``extrema=-1`` it finds
    minima and the returned magnitudes carry their original negative sign.
    """
    x0 = np.asarray(x0, dtype=np.float64).ravel()
    len0 = x0.size
    if len0 == 0:
        return np.empty(0, dtype=int), np.empty(0)

    x0 = extrema * x0                      # always hunt maxima internally

    dx0 = np.diff(x0)
    dx0[dx0 == 0] = -np.finfo(float).eps   # so runs of equal values yield the first
    ind = np.flatnonzero(dx0[:-1] * dx0[1:] < 0) + 1   # sign changes = extrema

    if include_endpoints:
        x = np.concatenate(([x0[0]], x0[ind], [x0[-1]]))
        ind = np.concatenate(([0], ind, [len0 - 1]))
        min_mag = float(np.min(x))
        left_min = min_mag
    else:
        x = x0[ind]
        min_mag = float(np.min(x)) if x.size else np.nan
        left_min = min(x[0], x0[0]) if x.size else np.nan

    length = x.size
    peak_loc: list[int] = []
    peak_mag: list[float] = []

    if length > 2:
        temp_mag = min_mag
        found_peak = False
        temp_loc = 0

        if include_endpoints:
            # The tacked-on first point need not alternate with the rest.
            sign_dx = np.sign(np.diff(x[:3]))
            if sign_dx[0] <= 0:
                if sign_dx[0] == sign_dx[1]:
                    x = np.delete(x, 1)
                    ind = np.delete(ind, 1)
                    length -= 1
            else:
                if sign_dx[0] == sign_dx[1]:
                    x = np.delete(x, 0)
                    ind = np.delete(ind, 0)
                    length -= 1

        ii = 0 if x[0] >= x[1] else 1

        while ii < length:
            ii += 1                        # now on a peak
            if found_peak:
                temp_mag = min_mag
                found_peak = False
            if ii - 1 < length and x[ii - 1] > temp_mag and x[ii - 1] > left_min + sel:
                temp_loc = ii - 1
                temp_mag = x[ii - 1]
            if ii == length:
                break
            ii += 1                        # now on a valley
            if not found_peak and temp_mag > sel + x[ii - 1]:
                found_peak = True
                left_min = x[ii - 1]
                peak_loc.append(temp_loc)
                peak_mag.append(temp_mag)
            elif x[ii - 1] < left_min:
                left_min = x[ii - 1]

        if include_endpoints:
            if x[-1] > temp_mag and x[-1] > left_min + sel:
                peak_loc.append(length - 1)
                peak_mag.append(x[-1])
            elif not found_peak and temp_mag > min_mag:
                peak_loc.append(temp_loc)
                peak_mag.append(temp_mag)
        else:
            if not found_peak:
                if x[-1] > temp_mag and x[-1] > left_min + sel:
                    peak_loc.append(length - 1)
                    peak_mag.append(x[-1])
                elif temp_mag > min(x0[-1], x[-1]) + sel:
                    peak_loc.append(temp_loc)
                    peak_mag.append(temp_mag)
    else:
        # Monotone: only an endpoint can be the peak.
        xi = int(np.argmax(x))
        if include_endpoints and x[xi] > min_mag + sel:
            peak_loc.append(xi)
            peak_mag.append(x[xi])

    if not peak_loc:
        return np.empty(0, dtype=int), np.empty(0)

    peak_inds = ind[np.asarray(peak_loc, dtype=int)]
    peak_mags = np.asarray(peak_mag, dtype=float)
    if extrema < 0:
        peak_mags = -peak_mags
    return peak_inds, peak_mags


# ------------------------------------------------------------ N1 detection ----

@dataclass(frozen=True)
class DetectorConfig:
    amplitude_thresh: float
    min_sd_uv: float
    sel: float
    bipolar: bool = False
    n1_offsets: tuple[int, int] = config.N1_WINDOW_OFFSETS
    saturation_uv: float = config.SATURATION_UV

    @classmethod
    def for_modality(cls, modality: str, amplitude_thresh: float | None = None
                     ) -> "DetectorConfig":
        key = modality.upper()
        if key not in config.DETECTOR_PARAMS:
            raise DetectionError(
                f"no detector parameters for modality {modality!r}; "
                f"known: {sorted(config.DETECTOR_PARAMS)}"
            )
        p = dict(config.DETECTOR_PARAMS[key])
        if amplitude_thresh is not None:
            p["amplitude_thresh"] = amplitude_thresh   # threshold sweep only (D7)
        return cls(**p)


def detect_n1_waveform(waveform: np.ndarray, cfg: DetectorConfig) -> dict:
    """Detect the N1 in a single ``(8192,)`` waveform, already re-referenced.

    Returns latency (ms and sample offset), amplitude (µV), the baseline SD that
    was used, and -- when nothing is reported -- *why*. The reason field is what
    makes a null result inspectable instead of a bare NaN.
    """
    if waveform.shape != (config.EPOCH_N_SAMPLES,):
        raise DetectionError(
            f"waveform has shape {waveform.shape}, expected ({config.EPOCH_N_SAMPLES},)"
        )

    null = {"detected": False, "n1_offset": np.nan, "n1_latency_ms": np.nan,
            "n1_amplitude_uv": np.nan, "baseline_sd_uv": np.nan,
            "sd_floored": False, "reason": ""}

    bl = waveform[config.baseline_slice()]
    if np.all(np.isnan(bl)):
        return {**null, "reason": "all_nan_baseline"}

    signal = waveform - np.nanmedian(bl)   # [ORIG] median baseline subtraction
    raw_sd = float(np.nanstd(signal[config.baseline_slice()], ddof=0))
    sd = max(raw_sd, cfg.min_sd_uv)        # [ORIG] minSD floor
    floored = raw_sd < cfg.min_sd_uv

    search = config.offsets_to_slice(config.PEAKFIND_OFFSETS)
    seg = signal[search]
    if np.any(np.isnan(seg)):
        return {**null, "baseline_sd_uv": sd, "sd_floored": floored,
                "reason": "nan_in_response_window"}

    if cfg.bipolar:
        # [ORIG] detect_n1peak_sEEG_ccep.m and Jelsma et al. 2025 §2.5: for SEEG
        # the early sharp potential may be negative OR positive, so both peak
        # sets are found and merged in sample order.
        ln, mn = peakfinder(seg, sel=cfg.sel, extrema=-1)
        lp, mp = peakfinder(seg, sel=cfg.sel, extrema=1)
        locs = np.concatenate([ln, lp])
        mags = np.concatenate([mn, mp])
        order = np.argsort(locs, kind="stable")
        locs, mags = locs[order], mags[order]
    else:
        locs, mags = peakfinder(seg, sel=cfg.sel, extrema=-1)
    if locs.size == 0:
        return {**null, "baseline_sd_uv": sd, "sd_floored": floored,
                "reason": "no_negative_peak"}

    # [ORIG] a peak at the very first sample of the search segment is an artefact
    # of starting there, not a peak.
    keep = locs != 0
    locs, mags = locs[keep], mags[keep]
    if locs.size == 0:
        return {**null, "baseline_sd_uv": sd, "sd_floored": floored,
                "reason": "only_edge_peak"}

    offsets = locs + config.PEAKFIND_OFFSETS[0]      # -> offsets from stimulus
    lo, hi = cfg.n1_offsets
    win = (offsets >= lo) & (offsets <= hi)
    if not np.any(win):
        return {**null, "baseline_sd_uv": sd, "sd_floored": floored,
                "reason": "no_peak_in_n1_window"}

    w_off, w_amp = offsets[win], mags[win]
    best = int(np.argmax(np.abs(w_amp)))
    off, amp = int(w_off[best]), float(w_amp[best])

    result = {"detected": True, "n1_offset": off,
              "n1_latency_ms": config.offset_to_ms(off),
              "n1_amplitude_uv": amp, "baseline_sd_uv": sd,
              "sd_floored": floored, "reason": ""}

    if amp > 0 and not cfg.bipolar:
        return {**result, "detected": False, "reason": "peak_positive"}
    if abs(amp) > cfg.saturation_uv:
        return {**result, "detected": False, "reason": "saturated"}
    if abs(amp) < cfg.amplitude_thresh * abs(sd):
        return {**result, "detected": False, "reason": "below_threshold"}
    return result


def detect_n1_matrix(averages: np.ndarray, groups: pd.DataFrame, cmap: ChannelMap,
                     cfg: DetectorConfig, site_column: str = "site") -> pd.DataFrame:
    """Run the detector over every (stimulus group, response channel) cell.

    ``averages`` is ``(n_groups, n_nodes, 8192)``. Channels belonging to the
    stimulating pair are skipped -- [ORIG] the amplifier does not record them
    cleanly, and a "response" there is the stimulus itself.

    The returned frame is the traceability backbone: one row per
    (subject, run, stimulus site, response channel).
    """
    rows = []
    for g in range(averages.shape[0]):
        meta = groups.iloc[g]
        site = str(meta[site_column])
        a, b = site.split("-")
        stim_idx = {cmap.index_of(a), cmap.index_of(b)}

        for c, name in enumerate(cmap.node_names):
            base = {
                "subject": cmap.subject, "run": cmap.run,
                "site": site, "pair": "-".join(sorted((a, b))),
                "polarity": meta.get("polarity", ""),
                "source_a": a, "source_b": b,
                "target": name, "target_index": c,
                "n_trials": int(meta.get("n_trials", 0)),
                "trial_ids": meta.get("trial_ids", ""),
            }
            if c in stim_idx:
                rows.append({**base, "detected": False, "n1_offset": np.nan,
                             "n1_latency_ms": np.nan, "n1_amplitude_uv": np.nan,
                             "baseline_sd_uv": np.nan, "sd_floored": False,
                             "reason": "stimulated_channel"})
                continue
            res = detect_n1_waveform(averages[g, c], cfg)
            rows.append({**base, **res})
    return pd.DataFrame(rows)


# --------------------------------------------------------------- EC edges -----

def ec_matrix_undirected(detections: pd.DataFrame, cmap: ChannelMap) -> np.ndarray:
    """Undirected EC, built the way the original does it.

    [ORIG] ``construct_connectivity.m``: a detected response links **both**
    contacts of the stimulating pair to the responding channel; the matrix is
    then symmetrised and binarised. This is exactly why the published EC cannot
    answer a directional question -- the symmetrisation throws the direction away
    (frozen plan §7). Hypothesis C therefore rebuilds direction from raw SPES via
    :func:`ec_edges_directed`.
    """
    n = cmap.n_nodes
    ec = np.zeros((n, n), dtype=int)
    hits = detections[detections["detected"]]
    for _, row in hits.iterrows():
        t = int(row["target_index"])
        for src in (row["source_a"], row["source_b"]):
            ec[t, cmap.index_of(src)] += 1
    ec = ec + ec.T
    return (ec > 0).astype(int)


def ec_matrix_polarity_concordant(polarity_detections: pd.DataFrame,
                                  cmap: ChannelMap) -> tuple[np.ndarray, dict]:
    """EC restricted to cells where both polarities agree.

    This is the frozen fallback for a failed pooling gate: "미달 시 A·C는 극성별
    판정 일치 쌍만 사용" (plan D5 / B-(ii)). A (stimulus pair, target) cell counts
    only when both polarities were measured and returned the same call; a
    discordant cell is treated as **not measured**, not as "no response" --
    scoring disagreement as absence would quietly convert measurement instability
    into a negative finding.

    Returns the matrix and a bookkeeping dict of what was dropped.
    """
    df = polarity_detections[polarity_detections["reason"] != "stimulated_channel"]
    # Index on the UNORDERED pair only. source_a/source_b are the ordered
    # contacts and therefore swap between polarity A and B, so including them
    # would split every cell into two half-empty rows and nothing would ever
    # look concordant.
    wide = df.pivot_table(index=["pair", "target", "target_index"],
                          columns="polarity", values="detected", aggfunc="first")
    if not {"A", "B"} <= set(wide.columns):
        raise DetectionError(
            "polarity-concordant EC needs both polarities; found "
            f"{sorted(wide.columns)}"
        )
    both = wide.dropna(subset=["A", "B"])
    concordant = both[both["A"] == both["B"]]
    positive = concordant[concordant["A"].astype(bool)]

    n = cmap.n_nodes
    ec = np.zeros((n, n), dtype=int)
    for (pair, _target, t_idx) in positive.index:
        for src in pair.split("-"):
            ec[int(t_idx), cmap.index_of(src)] += 1
    ec = ec + ec.T
    info = {
        "n_cells_both_polarities": int(len(both)),
        "n_concordant": int(len(concordant)),
        "n_discordant_excluded": int(len(both) - len(concordant)),
        "n_concordant_positive": int(len(positive)),
        "discordant_fraction": float(1 - len(concordant) / max(1, len(both))),
    }
    return (ec > 0).astype(int), info


def ec_edges_directed(detections: pd.DataFrame, cmap: ChannelMap,
                      soz: np.ndarray | None = None) -> pd.DataFrame:
    """Directed source-pair -> target edges, one row per (stimulus site, target).

    The measured unit is "stimulus **pair** -> channel", never "electrode ->
    channel": bipolar SPES drives two contacts at once and there is no way to
    attribute the response to one of them (frozen plan §7 caveat, audit).

    ``purity``: a pair is *pure* when both contacts carry the same SOZ label, and
    only pure pairs may serve as a directional source (frozen plan C). Mixed
    pairs are labelled here and filtered downstream, never dropped in silence.
    """
    df = detections[detections["reason"] != "stimulated_channel"].copy()
    if soz is not None:
        idx = {n: i for i, n in enumerate(cmap.node_names)}
        a_soz = df["source_a"].map(lambda n: bool(soz[idx[n]]))
        b_soz = df["source_b"].map(lambda n: bool(soz[idx[n]]))
        df["source_pure"] = a_soz == b_soz
        df["source_soz"] = np.where(df["source_pure"], a_soz, np.nan)
        df["target_soz"] = df["target_index"].map(lambda i: bool(soz[i]))
    return df


def compare_to_published_ec(ec_ours: np.ndarray, cmap: ChannelMap) -> dict:
    """Agreement between our recomputed EC and the published derivative.

    Not a hypothesis test -- a pipeline check. It involves no SOZ labels and so
    touches nothing under the blinding rule.
    """
    published = np.asarray(cmap.notes["ec_published"]).astype(int)
    ours = np.asarray(ec_ours).astype(int)
    if ours.shape != published.shape:
        raise DetectionError(
            f"EC shape mismatch: ours {ours.shape} vs published {published.shape}"
        )
    iu = np.triu_indices(ours.shape[0], 1)
    a, b = ours[iu], published[iu]
    both = int(np.sum((a == 1) & (b == 1)))
    neither = int(np.sum((a == 0) & (b == 0)))
    only_ours = int(np.sum((a == 1) & (b == 0)))
    only_pub = int(np.sum((a == 0) & (b == 1)))
    n = a.size
    po = (both + neither) / n
    pe = ((a.sum() * b.sum()) + ((n - a.sum()) * (n - b.sum()))) / (n * n)
    kappa = (po - pe) / (1 - pe) if pe < 1 else float("nan")
    return {"n_pairs": n, "agree": both + neither, "agreement": po,
            "both": both, "neither": neither,
            "only_ours": only_ours, "only_published": only_pub,
            "cohen_kappa": kappa,
            "density_ours": float(a.mean()), "density_published": float(b.mean())}


def compare_to_n1schecked(detections: pd.DataFrame, cmap: ChannelMap,
                          root, run: str) -> dict:
    """Agreement with the visually-checked subset of ``N1sChecked.mat``.

    Reported as **agreement on the manually checked subset only**. Not
    sensitivity/specificity: only 6-21% of channel x pair cells were ever
    inspected, and inspection was concentrated on detector-positive cells, so
    those words would encode verification bias (frozen plan D9).
    """
    from scipy.io import loadmat

    sub = f"sub-STREEF{cmap.subject}"
    path = (root / "derivatives" / sub /
            f"{sub}_ses-1_task-SPESclin_run-{run}_N1sChecked.mat")
    if not path.is_file():
        return {"available": False, "path": str(path)}

    mat = loadmat(path, squeeze_me=True)
    ch = [str(c).strip() for c in np.atleast_1d(mat["ch"])]
    stimchans = np.atleast_2d(mat["cc_stimchans"])
    checked = np.atleast_2d(np.asarray(mat["checked"]))
    n1_amp = np.atleast_2d(np.asarray(mat["n1_peak_amplitude"], dtype=float))

    # Ours is polarity-separated; N1sChecked is per unordered pair. Compare on
    # the pooled-pair detections, which is the like-for-like unit.
    ours = detections[detections["reason"] != "stimulated_channel"]
    key = {(r["pair"], r["target"]): bool(r["detected"]) for _, r in ours.iterrows()}

    n_checked = n_agree = n_missing = 0
    checked_pos = checked_neg = 0
    for s in range(stimchans.shape[0]):
        pair = "-".join(sorted((str(stimchans[s, 0]).strip(),
                                str(stimchans[s, 1]).strip())))
        for c, name in enumerate(ch):
            if checked[c, s] != 1:
                continue
            theirs = bool(np.isfinite(n1_amp[c, s]))
            got = key.get((pair, name))
            if got is None:
                n_missing += 1
                continue
            n_checked += 1
            n_agree += int(got == theirs)
            checked_pos += int(theirs)
            checked_neg += int(not theirs)

    return {
        "available": True,
        "n_checked_cells": n_checked,
        "n_checked_not_in_our_output": n_missing,
        "agreement_on_checked_subset": (n_agree / n_checked) if n_checked else float("nan"),
        "checked_positive": checked_pos,
        "checked_negative": checked_neg,
        "note": ("agreement on the manually checked subset only; N1sChecked is a "
                 "partial, detector-biased label set and is not a gold standard"),
    }
