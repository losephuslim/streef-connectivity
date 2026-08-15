"""End-to-end orchestration: one run in, detections out.

The same function processes sub-01 and every other subject. There is no
per-subject code path anywhere in this package -- a pipeline that needs special
handling for the pilot is a pipeline whose cohort results cannot be trusted.

Processing is **per stimulus pair**, not per run. Holding one run's epochs at
once would be ``556 trials x 104 channels x 8192 samples x 8 bytes`` = 3.8 GB;
one pair is 68 MB. The frozen 3.5 GB recording is never preloaded either.

Three detection products come out of each pair, and they answer different
questions:

``polarity``  average of the 5 trials of one polarity -> hypothesis B-(ii), the κ gate
``pooled``    average of all 10 trials -> what the original pipeline produced, and
              what A and C may use **only if** the gate passes
``trial``     every single trial -> hypothesis B-(i), k/5 repeatability
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config
from .ccep import DetectorConfig, detect_n1_matrix, ec_matrix_undirected
from .channel_mapping import ChannelMap
from .events import artefact_spans, classify_trials, stim_events
from .io import RunPaths, expected_n_samples
from .preprocessing import (
    EpochSet,
    apply_adjusted_car,
    average_by,
    epoch_qc,
    extract_epochs,
)
from .reliability import detect_single_trials


@dataclass
class RunResult:
    subject: str
    run: str
    modality: str
    trials: pd.DataFrame
    polarity_detections: pd.DataFrame
    pooled_detections: pd.DataFrame
    trial_detections: pd.DataFrame
    qc: pd.DataFrame
    reref_diagnostics: pd.DataFrame
    examples: dict = field(default_factory=dict)

    @property
    def label(self) -> str:
        return f"sub-{self.subject}_run-{self.run}"


def process_run(paths: RunPaths, cmap: ChannelMap, *,
                detector: DetectorConfig | None = None,
                with_trial_detections: bool = True,
                max_pairs: int | None = None,
                example_pair: str | None = None,
                logger=None) -> RunResult:
    """Raw file -> N1 detections for one run.

    ``example_pair`` keeps the intermediate waveforms of one stimulus pair (raw
    epochs, re-referenced epochs, the reference itself) so the QC figures can
    show the actual signal at each stage rather than a reconstruction.
    """
    cfg = detector or DetectorConfig.for_modality(cmap.modality)
    log = (logger.info if logger else (lambda *a, **k: None))

    n_samples = expected_n_samples(paths)
    events = stim_events(paths, cmap)
    trials = classify_trials(events, n_samples, artefact_spans(paths))

    included = trials[trials["included"]]
    pairs = sorted(included["pair"].unique())
    if max_pairs:
        pairs = pairs[:max_pairs]
    log("%s: %d/%d trials included, %d stimulus pairs",
        paths.label, len(included), len(trials), len(pairs))

    pol_parts, pool_parts, trial_parts, qc_parts, diag_parts = [], [], [], [], []
    examples: dict = {}

    for k, pair in enumerate(pairs, 1):
        subset = trials[trials["included"] & (trials["pair"] == pair)].copy()
        if subset.empty:
            continue

        epochs = extract_epochs(paths, cmap, events, subset)
        qc_parts.append(epoch_qc(epochs))
        reref, diag = apply_adjusted_car(epochs, cmap)
        diag_parts.append(diag)

        # Per-polarity averages, only for polarities with enough trials.
        counts = reref.meta.groupby("site").size()
        keep_sites = counts[counts >= config.MIN_TRIALS_PER_STIMPAIR].index
        if len(keep_sites):
            sub = reref.select(reref.meta["site"].isin(keep_sites).to_numpy())
            avg, groups = average_by(sub, ["site"])
            groups["polarity"] = [sub.meta.loc[sub.meta["site"] == s, "polarity"].iloc[0]
                                  for s in groups["site"]]
            pol_parts.append(detect_n1_matrix(avg, groups, cmap, cfg, "site"))

        # Pooled across polarities -- the original pipeline's unit.
        avg_p, groups_p = average_by(reref, ["pair"])
        groups_p["polarity"] = "pooled"
        pool_parts.append(detect_n1_matrix(avg_p, groups_p, cmap, cfg, "pair"))

        if with_trial_detections:
            trial_parts.append(detect_single_trials(reref, cmap, cfg))

        if example_pair and pair == example_pair:
            examples = _collect_example(epochs, reref, cmap, pair)

        if k % 10 == 0 or k == len(pairs):
            log("  %s: %d/%d pairs", paths.label, k, len(pairs))

    def _cat(parts):
        return (pd.concat(parts, ignore_index=True) if parts
                else pd.DataFrame())

    return RunResult(
        subject=paths.subject, run=paths.run, modality=cmap.modality,
        trials=trials,
        polarity_detections=_cat(pol_parts),
        pooled_detections=_cat(pool_parts),
        trial_detections=_cat(trial_parts),
        qc=_cat(qc_parts),
        reref_diagnostics=_cat(diag_parts),
        examples=examples,
    )


def _collect_example(epochs: EpochSet, reref: EpochSet, cmap: ChannelMap,
                     pair: str) -> dict:
    """Keep one pair's waveforms at every stage, for the QC figures."""
    from .preprocessing import adjusted_car_single_trial

    a, b = pair.split("-")
    stim_idx = (cmap.index_of(a), cmap.index_of(b))
    res = adjusted_car_single_trial(epochs.data[0], stim_idx)

    pol = {}
    for polarity in ("A", "B"):
        m = (reref.meta["polarity"] == polarity).to_numpy()
        if m.any():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                pol[polarity] = np.nanmean(reref.data[m], axis=0)
            pol[f"{polarity}_trials"] = reref.data[m]
    return {
        "pair": pair,
        "raw_epoch": epochs.data[0],
        "reref_epoch": reref.data[0],
        "reference": res["reference"],
        "pool_size": res["n_pool"],
        "stim_idx": stim_idx,
        "trial_id": reref.meta.loc[0, "trial_id"],
        "polarity_averages": pol,
        "meta": reref.meta,
    }


def build_ec(pooled_detections: pd.DataFrame, cmap: ChannelMap) -> np.ndarray:
    """Recompute the undirected EC matrix from our own detections."""
    return ec_matrix_undirected(pooled_detections, cmap)


def merge_runs(results: list[RunResult]) -> dict[str, pd.DataFrame]:
    """Concatenate per-run products for a subject or the whole cohort."""
    def _cat(attr):
        parts = [getattr(r, attr) for r in results if len(getattr(r, attr))]
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

    return {
        "trials": _cat("trials"),
        "polarity_detections": _cat("polarity_detections"),
        "pooled_detections": _cat("pooled_detections"),
        "trial_detections": _cat("trial_detections"),
        "qc": _cat("qc"),
        "reref_diagnostics": _cat("reref_diagnostics"),
    }
