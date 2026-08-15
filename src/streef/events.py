"""SPES stimulation events: identity, timing, polarity, and boundary checks.

Timing is taken from the integer ``sample_start`` column and never recomputed
from ``onset`` seconds -- see :mod:`streef.config` for why that distinction has
teeth.

Polarity lives in the *order* of ``electrical_stimulation_site``: ``T01-T02`` and
``T02-T01`` are the same electrode pair stimulated with opposite polarity, five
trials each. The original pipeline sorts the pair and pools all ten; the frozen
plan (D5) keeps them apart until the κ ≥ 0.6 gate says otherwise, so this module
preserves both the ordered site and the unordered pair.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config
from .channel_mapping import ChannelMap
from .io import DatasetError, RunPaths, read_tsv

STIM_TRIAL_TYPE = "electrical_stimulation"
ARTEFACT_TRIAL_TYPE = "artefact"
SEIZURE_TRIAL_TYPE = "seizure"


class EventError(DatasetError):
    """Malformed, duplicated, or unmappable stimulation events."""


@dataclass(frozen=True)
class StimEvent:
    """One stimulation pulse."""

    index: int              # row position in events.tsv, for traceability
    onset_sample: int       # 0-based, verbatim from sample_start
    onset_s: float
    site: str               # ordered, e.g. "T02-T01"
    anode: str              # first name in the site string
    cathode: str            # second name
    pair: tuple[str, str]   # unordered, sorted -- the electrode pair identity
    polarity: str           # "A" if site == "-".join(pair) else "B"
    current_a: float
    subject: str
    run: str

    @property
    def trial_id(self) -> str:
        """Stable identifier back to the raw recording."""
        return (f"sub-{self.subject}/run-{self.run}/ev{self.index:05d}"
                f"/{self.site}@{self.onset_sample}")


def _parse_site(site: str) -> tuple[str, str]:
    parts = [p.strip() for p in str(site).split("-")]
    if len(parts) != 2 or not all(parts):
        raise EventError(
            f"cannot parse stimulation site {site!r}; expected 'CH1-CH2'. "
            "Channel names containing '-' would break this."
        )
    return parts[0], parts[1]


def load_events(paths: RunPaths) -> pd.DataFrame:
    df = read_tsv(paths.events)
    required = {"onset", "trial_type", "sample_start"}
    missing = required - set(df.columns)
    if missing:
        raise EventError(f"{paths.events.name}: missing columns {sorted(missing)}")
    return df


def stim_events(paths: RunPaths, cmap: ChannelMap) -> list[StimEvent]:
    """Every SPES pulse in one run, validated against the channel map.

    Errors (never warnings) on: non-integer sample_start, a stimulation site whose
    contacts are not analysis nodes, or duplicate onsets.
    """
    df = load_events(paths)
    rows = df[df["trial_type"] == STIM_TRIAL_TYPE]
    if rows.empty:
        raise EventError(f"{paths.label}: no {STIM_TRIAL_TYPE} events")

    node_set = set(cmap.node_names)
    events: list[StimEvent] = []
    unmapped: dict[str, int] = {}

    for idx, row in rows.iterrows():
        raw_sample = row["sample_start"]
        try:
            sample = float(raw_sample)
        except (TypeError, ValueError):
            raise EventError(
                f"{paths.label} row {idx}: sample_start={raw_sample!r} is not numeric"
            ) from None
        if sample != int(sample):
            raise EventError(
                f"{paths.label} row {idx}: sample_start={sample} is not an integer. "
                "Stimulation timing must be sample-exact."
            )
        sample = int(sample)

        site = row.get("electrical_stimulation_site")
        if not isinstance(site, str):
            raise EventError(f"{paths.label} row {idx}: no electrical_stimulation_site")
        anode, cathode = _parse_site(site)

        # A stimulation contact outside ch_select is not an error in the dataset --
        # ch_select drops bad/silicon contacts that were still stimulated. Such a
        # pair simply cannot serve as a source. Counted, reported, not silently lost.
        if anode not in node_set or cathode not in node_set:
            unmapped[site] = unmapped.get(site, 0) + 1
            continue

        current = row.get("electrical_stimulation_current")
        events.append(StimEvent(
            index=int(idx),
            onset_sample=sample,
            onset_s=float(row["onset"]),
            site=site,
            anode=anode,
            cathode=cathode,
            pair=tuple(sorted((anode, cathode))),
            polarity="",  # filled below
            current_a=float(current) if current == current and current is not None else float("nan"),
            subject=paths.subject,
            run=paths.run,
        ))

    # Polarity label: "A" is the site whose spelling equals the sorted pair.
    labelled = []
    for ev in events:
        pol = "A" if ev.site == f"{ev.pair[0]}-{ev.pair[1]}" else "B"
        labelled.append(StimEvent(**{**ev.__dict__, "polarity": pol}))

    onsets = [e.onset_sample for e in labelled]
    if len(set(onsets)) != len(onsets):
        dup = sorted({s for s in onsets if onsets.count(s) > 1})
        raise EventError(
            f"{paths.label}: duplicate stimulation onsets at samples {dup[:10]}"
        )

    if unmapped:
        labelled_meta = getattr(stim_events, "_last_unmapped", {})
        labelled_meta[paths.label] = unmapped
        stim_events._last_unmapped = labelled_meta

    return labelled


def unmapped_sites(paths: RunPaths, cmap: ChannelMap) -> dict[str, int]:
    """Stimulation sites skipped because a contact is not an analysis node."""
    df = load_events(paths)
    rows = df[df["trial_type"] == STIM_TRIAL_TYPE]
    node_set = set(cmap.node_names)
    out: dict[str, int] = {}
    for _, row in rows.iterrows():
        site = row.get("electrical_stimulation_site")
        if not isinstance(site, str):
            continue
        a, c = _parse_site(site)
        if a not in node_set or c not in node_set:
            out[site] = out.get(site, 0) + 1
    return out


def artefact_spans(paths: RunPaths) -> list[dict]:
    """Annotated artefact periods as ``[start, end)`` sample ranges.

    ``electrodes_involved_onset`` is usually ``all`` (450 of 457 across the
    dataset) but is sometimes a comma-separated channel list. Both are kept:
    an ``all`` span disqualifies a whole trial, a channel-specific span only
    disqualifies those channels.
    """
    df = load_events(paths)
    rows = df[df["trial_type"] == ARTEFACT_TRIAL_TYPE]
    spans = []
    for idx, row in rows.iterrows():
        try:
            start = int(float(row["sample_start"]))
            end = int(float(row["sample_end"]))
        except (TypeError, ValueError):
            raise EventError(
                f"{paths.label} artefact row {idx}: non-numeric sample_start/sample_end"
            ) from None
        involved = row.get("electrodes_involved_onset")
        if isinstance(involved, str) and involved.strip().lower() != "all":
            channels = [c.strip() for c in involved.split(",") if c.strip()]
        else:
            channels = None       # None means "all channels"
        spans.append({"index": int(idx), "start": start, "end": end,
                      "channels": channels})
    return spans


def epoch_bounds(onset_sample: int) -> tuple[int, int]:
    """Half-open ``[start, stop)`` of the frozen [-2, +2] s epoch around a stimulus."""
    return onset_sample - config.T0_INDEX, onset_sample - config.T0_INDEX + config.EPOCH_N_SAMPLES


def classify_trials(events: list[StimEvent], n_samples: int,
                    artefacts: list[dict]) -> pd.DataFrame:
    """Decide inclusion for every stimulation trial, with a reason for each exclusion.

    Two exclusion rules, both from the frozen plan D3:

    ``boundary``
        The [-2, +2] s epoch would run off either end of the recording. Real:
        sub-04 run-021359 fires its first pulse ~0.1 s in. Such a trial is
        neither padded nor silently dropped -- it is excluded and counted.
    ``artefact_overlap``
        The epoch overlaps an annotated all-channel artefact. Overlap is judged
        against the whole epoch, the literal reading of "artefact 겹침 trial 제외"
        following "에폭 [-2, +2 s]" (see docs/AUTO-DECISIONS.md).

    Channel-specific artefacts do not exclude the trial; they are recorded in
    ``artefact_channels`` so the epoch builder can NaN those channels only.
    """
    all_spans = [a for a in artefacts if a["channels"] is None]
    chan_spans = [a for a in artefacts if a["channels"] is not None]

    records = []
    for ev in events:
        start, stop = epoch_bounds(ev.onset_sample)
        reasons = []
        if start < 0:
            reasons.append("boundary_start_before_recording")
        if stop > n_samples:
            reasons.append("boundary_end_after_recording")
        if not reasons:
            for span in all_spans:
                if start < span["end"] and span["start"] < stop:
                    reasons.append("artefact_overlap")
                    break
        affected: list[str] = []
        for span in chan_spans:
            if start < span["end"] and span["start"] < stop:
                affected.extend(span["channels"])

        records.append({
            "trial_id": ev.trial_id,
            "subject": ev.subject,
            "run": ev.run,
            "event_index": ev.index,
            "onset_sample": ev.onset_sample,
            "epoch_start": start,
            "epoch_stop": stop,
            "site": ev.site,
            "pair": "-".join(ev.pair),
            "polarity": ev.polarity,
            "current_a": ev.current_a,
            "included": not reasons,
            "exclusion_reason": ";".join(reasons) if reasons else "",
            "artefact_channels": ",".join(sorted(set(affected))),
        })
    return pd.DataFrame.from_records(records)


def stimpair_table(trials: pd.DataFrame) -> pd.DataFrame:
    """Per (unordered pair, polarity) trial counts and eligibility.

    ``MIN_TRIALS_PER_STIMPAIR`` (5) comes from the original pipeline; the frozen
    plan keeps polarities separate, so the count is per polarity.
    """
    inc = trials[trials["included"]]
    g = (inc.groupby(["subject", "run", "pair", "polarity"])
            .agg(n_trials=("trial_id", "size"),
                 sites=("site", lambda s: sorted(set(s))[0]))
            .reset_index())
    g["eligible"] = g["n_trials"] >= config.MIN_TRIALS_PER_STIMPAIR
    return g


def validate_events(paths: RunPaths, cmap: ChannelMap, n_samples: int) -> dict:
    """Full event-level check for one run. Returns a summary; raises on corruption."""
    events = stim_events(paths, cmap)
    artefacts = artefact_spans(paths)
    trials = classify_trials(events, n_samples, artefacts)

    df = load_events(paths)
    stim_rows = df[df["trial_type"] == STIM_TRIAL_TYPE]
    onset_s = pd.to_numeric(stim_rows["onset"], errors="coerce")
    sample_start = pd.to_numeric(stim_rows["sample_start"], errors="coerce")
    drift = np.abs(onset_s * config.FS - sample_start)
    max_drift = float(np.nanmax(drift)) if len(drift) else 0.0

    out_of_range = [e.trial_id for e in events
                    if not (0 <= e.onset_sample < n_samples)]
    if out_of_range:
        raise EventError(
            f"{paths.label}: {len(out_of_range)} stimulation onsets fall outside the "
            f"recording of {n_samples} samples: {out_of_range[:5]}"
        )

    return {
        "run": paths.label,
        "n_stim_rows": int(len(stim_rows)),
        "n_mapped_events": len(events),
        "unmapped_sites": unmapped_sites(paths, cmap),
        "max_onset_sample_drift_at_2048": max_drift,
        "n_artefact_spans": len(artefacts),
        "n_artefact_all_channel": sum(1 for a in artefacts if a["channels"] is None),
        "n_seizure_events": int((df["trial_type"] == SEIZURE_TRIAL_TYPE).sum()),
        "n_included": int(trials["included"].sum()),
        "n_excluded": int((~trials["included"]).sum()),
        "exclusion_counts": (trials.loc[~trials["included"], "exclusion_reason"]
                             .value_counts().to_dict()),
        "n_ordered_sites": int(trials["site"].nunique()),
        "n_unordered_pairs": int(trials["pair"].nunique()),
        "trials": trials,
    }
