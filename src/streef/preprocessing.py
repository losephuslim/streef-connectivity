"""Epoching, signal QC, and the adjusted common average reference.

The re-referencing here is a transcription of ``rerefCCEPdata.m`` from the
original pipeline, not a reinvention. Its logic in one paragraph: for each
stimulus pair and each trial, blank the two stimulating contacts, then build a
reference from the *quiet* channels only -- those whose variance during the
response window and during the pre-stimulus window are both below the variance
of the plain common average. If fewer than 10% of channels qualify, top the pool
up with the lowest-variance remaining channels. The reference is the **median**
across that pool, and it is subtracted from every channel.

Why median-of-quiet-channels rather than mean-of-everything: a plain CAR mixes
the evoked response itself back into the reference, which shrinks real CCEPs.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config
from .channel_mapping import ChannelMap
from .events import StimEvent
from .io import RunPaths, read_segment_uv


class PreprocessingError(RuntimeError):
    """Impossible or corrupt signal encountered during preprocessing."""


@dataclass
class EpochSet:
    """Epochs for one run, in analysis-node order.

    ``data`` is ``(n_trials, n_nodes, 8192)`` in µV, already baseline-corrected
    (per-trial median of [-2, -0.1] s subtracted), matching the original
    ``cc_epoch_sorted``.

    ``meta`` carries one row per trial with full provenance: subject, run,
    event index, onset sample, site, pair, polarity. Row *i* of ``meta``
    describes slice *i* of ``data``, so any waveform can be walked back to the
    raw sample it came from.
    """

    data: np.ndarray
    meta: pd.DataFrame
    node_names: list[str]
    subject: str
    run: str

    @property
    def n_trials(self) -> int:
        return self.data.shape[0]

    @property
    def n_nodes(self) -> int:
        return self.data.shape[1]

    def select(self, mask) -> "EpochSet":
        mask = np.asarray(mask)
        return EpochSet(self.data[mask], self.meta.loc[mask].reset_index(drop=True),
                        self.node_names, self.subject, self.run)

    def times_ms(self) -> np.ndarray:
        return (np.arange(config.EPOCH_N_SAMPLES) - config.T0_INDEX) * 1000.0 / config.FS


def baseline_correct(epoch: np.ndarray) -> np.ndarray:
    """Subtract the per-channel median of the baseline window.

    Median, not mean: [ORIG] ``median(singleTrial(baseline_tt))``. Robust to the
    occasional spike inside the two-second pre-stimulus stretch.
    """
    bl = epoch[..., config.baseline_slice()]
    return epoch - np.nanmedian(bl, axis=-1, keepdims=True)


def extract_epochs(paths: RunPaths, cmap: ChannelMap, events: list[StimEvent],
                   trials: pd.DataFrame) -> EpochSet:
    """Read and baseline-correct the epochs of every *included* trial.

    Only the included spans are touched on disk; a 3.5 GB recording is never
    preloaded. Channel-specific artefact annotations become NaN for those
    channels in that trial (not a whole-trial exclusion).
    """
    inc = trials[trials["included"]].reset_index(drop=True)
    by_index = {e.index: e for e in events}
    picks = cmap.picks()

    data = np.empty((len(inc), cmap.n_nodes, config.EPOCH_N_SAMPLES), dtype=np.float64)
    for i, row in inc.iterrows():
        start, stop = int(row["epoch_start"]), int(row["epoch_stop"])
        seg = read_segment_uv(paths, start, stop, picks=picks)   # (n_nodes, 8192)
        if seg.shape != (cmap.n_nodes, config.EPOCH_N_SAMPLES):
            raise PreprocessingError(
                f"{row['trial_id']}: read {seg.shape}, expected "
                f"({cmap.n_nodes}, {config.EPOCH_N_SAMPLES}). Boundary handling failed."
            )
        chans = str(row.get("artefact_channels") or "")
        if chans:
            for name in chans.split(","):
                if name in cmap.node_names:
                    seg[cmap.node_names.index(name), :] = np.nan
        data[i] = seg

        ev = by_index.get(int(row["event_index"]))
        if ev is None or ev.onset_sample != int(row["onset_sample"]):
            raise PreprocessingError(
                f"{row['trial_id']}: trial table and event list disagree"
            )

    data = baseline_correct(data)
    return EpochSet(data=data, meta=inc, node_names=list(cmap.node_names),
                    subject=paths.subject, run=paths.run)


# ------------------------------------------------------------------- QC -------

def epoch_qc(epochs: EpochSet) -> pd.DataFrame:
    """Per-trial, per-channel sanity checks. Structural problems raise; the rest
    are reported so the exclusion bookkeeping stays visible.

    No new scientific exclusion threshold is invented here. ``flat`` and
    ``extreme`` are *reported*, not acted on -- the only amplitude criterion the
    frozen plan authorises is the detector's own saturation cut at 3000 µV.
    """
    d = epochs.data
    if d.ndim != 3 or d.shape[2] != config.EPOCH_N_SAMPLES:
        raise PreprocessingError(f"epoch array has wrong shape {d.shape}")

    n_inf = int(np.isinf(d).sum())
    if n_inf:
        raise PreprocessingError(
            f"{epochs.subject}/{epochs.run}: {n_inf} non-finite (inf) samples. "
            "The recording or the reader is broken; refusing to continue."
        )

    all_nan = np.isnan(d).all(axis=2)
    any_nan = np.isnan(d).any(axis=2)
    with np.errstate(invalid="ignore"):
        sd = np.nanstd(d, axis=2)
        peak = np.nanmax(np.abs(d), axis=2)

    rows = []
    for t in range(d.shape[0]):
        rows.append({
            "trial_id": epochs.meta.loc[t, "trial_id"],
            "n_channels_all_nan": int(all_nan[t].sum()),
            "n_channels_partial_nan": int((any_nan[t] & ~all_nan[t]).sum()),
            "n_channels_flat": int(np.sum(sd[t] == 0)),
            "n_channels_over_3000uv": int(np.sum(peak[t] > config.SATURATION_UV)),
            "max_abs_uv": float(np.nanmax(peak[t])) if not np.all(np.isnan(peak[t])) else np.nan,
            "median_channel_sd_uv": float(np.nanmedian(sd[t])),
        })
    return pd.DataFrame(rows)


# -------------------------------------------------- adjusted common average ---

def _var_window(x: np.ndarray, sl: slice) -> np.ndarray:
    """Per-channel variance over a window, NaN-tolerant.

    ``ddof=1`` matches MATLAB's ``var`` default. An all-NaN channel yields NaN by
    design (blanked stimulus contacts); the warning numpy raises for that case is
    suppressed because it is the expected path, not a surprise.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanvar(x[..., sl], axis=-1, ddof=1)


def adjusted_car_single_trial(trial: np.ndarray, stim_idx: tuple[int, int]) -> dict:
    """Adjusted CAR for one trial. ``trial`` is ``(n_nodes, 8192)`` in µV.

    Returns the re-referenced signal plus the reference itself and the pool that
    produced it, so the choice is inspectable rather than implicit.

    Transcribed from [ORIG] ``rerefCCEPdata.m``.
    """
    x = trial.copy()
    i, j = stim_idx
    x[i, :] = np.nan          # [ORIG] stimulating contacts are blanked first
    x[j, :] = np.nan

    prio = config.offsets_to_slice(config.REREF_VARPRIO_OFFSETS)
    ccep = config.offsets_to_slice(config.REREF_VARCCEP_OFFSETS)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        car = np.nanmean(x, axis=0)                 # plain CAR, for its variance only
        var_car_prio = float(np.nanvar(car[prio], ddof=1))
    var_chan_prio = _var_window(x, prio)
    var_chan_ccep = _var_window(x, ccep)

    quiet = (var_chan_ccep < var_car_prio) & (var_chan_prio < var_car_prio)
    quiet = np.nan_to_num(quiet, nan=False).astype(bool)

    # [ORIG] totChan = non-NaN channels + 2 (the two blanked stimulus contacts)
    tot_chan = int(np.sum(~np.isnan(x[:, 0]))) + 2
    target = int(np.ceil(config.REREF_MIN_POOL_FRACTION * tot_chan))

    pool = list(np.flatnonzero(quiet))
    if len(pool) < target:
        order = np.argsort(var_chan_ccep, kind="stable")   # NaN sorts last
        for idx in order:
            if len(pool) >= target:
                break
            if quiet[idx] or np.isnan(var_chan_ccep[idx]):
                continue
            pool.append(int(idx))

    if not pool:
        raise PreprocessingError(
            "adjusted CAR has an empty reference pool -- every channel is NaN or "
            "noisier than the common average. Investigate this trial."
        )

    with np.errstate(invalid="ignore"):
        reference = np.nanmedian(x[pool, :], axis=0)

    return {
        "data": x - reference[None, :],
        "reference": reference,
        "pool": np.asarray(sorted(pool), dtype=int),
        "n_pool": len(pool),
        "n_quiet": int(quiet.sum()),
        "target_pool": target,
        "var_car_prio": var_car_prio,
    }


def apply_adjusted_car(epochs: EpochSet, cmap: ChannelMap) -> tuple[EpochSet, pd.DataFrame]:
    """Adjusted CAR for every trial in a run.

    Reference pool composition, stated explicitly (spec §4.7):

    * **eligible**  every analysis node (ch_select), i.e. ECOG/SEEG contacts only
    * **excluded**  the two stimulating contacts of that trial, always
    * **excluded**  auxiliary traces (MKR/ECG/EMG/resp) -- they never enter the
      pipeline at all, having been dropped at the channel-mapping stage
    * **included**  channels marked ``status=bad``: the original code's pool is
      *not* filtered by status, so bad channels can enter the reference even
      though the detector later refuses to report N1s on them. ch_select has
      already removed bad channels for this dataset, so in practice the pool is
      all-good; this note records the behaviour rather than a silent assumption.
    """
    out = np.empty_like(epochs.data)
    diag = []
    for t in range(epochs.n_trials):
        row = epochs.meta.loc[t]
        a, b = row["site"].split("-")
        stim_idx = (cmap.index_of(a), cmap.index_of(b))
        res = adjusted_car_single_trial(epochs.data[t], stim_idx)
        out[t] = res["data"]
        diag.append({
            "trial_id": row["trial_id"],
            "n_pool": res["n_pool"],
            "n_quiet": res["n_quiet"],
            "target_pool": res["target_pool"],
            "pool_fraction": res["n_pool"] / epochs.n_nodes,
            "var_car_prio": res["var_car_prio"],
        })
    reref = EpochSet(out, epochs.meta.copy(), epochs.node_names,
                     epochs.subject, epochs.run)
    return reref, pd.DataFrame(diag)


def average_by(epochs: EpochSet, keys: list[str]) -> tuple[np.ndarray, pd.DataFrame]:
    """Average trials within each group of ``keys``.

    Returns ``(n_groups, n_nodes, 8192)`` and a group table. Used two ways:
    ``keys=['site']`` gives the polarity-separated averages the frozen plan wants,
    ``keys=['pair']`` gives the pooled 10-trial average the original pipeline used.
    """
    stacks, rows = [], []
    for key, group in epochs.meta.groupby(keys, sort=True):
        idx = group.index
        pos = [epochs.meta.index.get_loc(i) for i in idx]
        with warnings.catch_warnings():
            # An all-NaN channel (artefact-flagged) averages to NaN by design.
            warnings.simplefilter("ignore", RuntimeWarning)
            stacks.append(np.nanmean(epochs.data[pos], axis=0))
        key_t = key if isinstance(key, tuple) else (key,)
        row = dict(zip(keys, key_t))
        row.update({
            "n_trials": len(pos),
            "subject": epochs.subject,
            "run": epochs.run,
            "trial_ids": ";".join(epochs.meta.loc[idx, "trial_id"]),
        })
        rows.append(row)
    return np.stack(stacks), pd.DataFrame(rows)
