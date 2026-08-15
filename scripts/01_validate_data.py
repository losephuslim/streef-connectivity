#!/usr/bin/env python
"""Validate the dataset and the pipeline's foundations. Run this first.

Checks, in the order the evidence chain needs them:

1. every run's header matches the one layout the pipeline supports
2. file size, header, and sidecar agree on how many samples exist
3. the custom reader and MNE return the same signal on random windows
4. the three-tier channel identity chain resolves, and its node count equals the
   SC/EC matrix dimensions
5. stimulation timing is sample-exact at 2048 Hz and every onset is in range
6. trial inclusion/exclusion, with counts and reasons

Nothing here touches SOZ labels, so none of it is under the blinding rule.

Usage::

    python scripts/01_validate_data.py [--subjects 01 02 ...] [--quick]
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from _bootstrap import RESULTS, provenance, setup_logging, write_json, write_table

from streef import config
from streef.channel_mapping import assert_matches_connectivity, build_channel_map
from streef.events import artefact_spans, classify_trials, stim_events, validate_events
from streef.io import all_runs, dataset_root, expected_n_samples, raw_summary
from streef.raw_reader import compare_with_mne

LOG = setup_logging("01_validate_data")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--subjects", nargs="*", default=list(config.ALL_SUBJECTS))
    ap.add_argument("--quick", action="store_true",
                    help="fewer reader cross-check windows")
    args = ap.parse_args()

    root = dataset_root()
    LOG.info("dataset root: %s", root)
    runs = all_runs(subjects=tuple(args.subjects), root=root)
    LOG.info("found %d runs across %d subjects", len(runs), len(args.subjects))

    n_windows = 2 if args.quick else 6
    rows, problems = [], []

    for paths in runs:
        LOG.info("--- %s ---", paths.label)

        # 1-2. header and size consistency
        summary = raw_summary(paths)
        n_samples = summary["n_samples_from_filesize"]
        if summary["n_times_mne"] != n_samples:
            problems.append(f"{paths.label}: MNE n_times {summary['n_times_mne']} != "
                            f"filesize-implied {n_samples}")
        dur_sidecar = summary["duration_s_sidecar"]
        if dur_sidecar is not None and abs(summary["duration_s_at_2048"] - float(dur_sidecar)) > 1e-6:
            problems.append(f"{paths.label}: duration {summary['duration_s_at_2048']} "
                            f"!= sidecar {dur_sidecar}")
        if not summary["ch_names_match"]:
            problems.append(f"{paths.label}: MNE and vhdr channel order differ")

        # 3. reader cross-validation
        cross = compare_with_mne(paths, n_windows=n_windows, window=512, seed=17)
        if cross["max_abs_err_uv"] > 1e-6:
            problems.append(f"{paths.label}: readers disagree by "
                            f"{cross['max_abs_err_uv']:.3g} µV")

        # 4. channel identity
        cmap = build_channel_map(paths, root)
        assert_matches_connectivity(cmap, root)

        # 5-6. events and trials
        ev = validate_events(paths, cmap, n_samples)
        if ev["max_onset_sample_drift_at_2048"] != 0.0:
            problems.append(f"{paths.label}: onset*2048 != sample_start "
                            f"(max {ev['max_onset_sample_drift_at_2048']})")

        trials = ev.pop("trials")
        write_table(trials, RESULTS / "trials" / f"{paths.label}_trials.csv")

        rows.append({
            "subject": paths.subject, "run": paths.run,
            "modality": cmap.modality,
            "n_channels_vhdr": cmap.n_vhdr,
            "n_channels_analysis_type": cmap.notes["n_tsv_analysis_type"],
            "n_analysis_nodes": cmap.n_nodes,
            "tsv_order_matches_vhdr": cmap.notes["tsv_order_matches_vhdr"],
            "n_samples": n_samples,
            "duration_s": summary["duration_s_at_2048"],
            "sfreq_mne": summary["sfreq_mne"],
            "reader_max_abs_err_uv": cross["max_abs_err_uv"],
            "n_stim_events": ev["n_mapped_events"],
            "n_unmapped_stim_sites": len(ev["unmapped_sites"]),
            "n_ordered_sites": ev["n_ordered_sites"],
            "n_unordered_pairs": ev["n_unordered_pairs"],
            "n_artefact_spans": ev["n_artefact_spans"],
            "n_trials_included": ev["n_included"],
            "n_trials_excluded": ev["n_excluded"],
            "exclusion_reasons": ";".join(f"{k}={v}" for k, v in
                                          ev["exclusion_counts"].items()),
            "n_soz_nodes": int(cmap.soz_mask().sum()),
        })
        LOG.info("  %s | %d vhdr -> %d analysis nodes | %d trials (%d excluded) | "
                 "reader Δ %.2g µV", cmap.modality, cmap.n_vhdr, cmap.n_nodes,
                 ev["n_included"] + ev["n_excluded"], ev["n_excluded"],
                 cross["max_abs_err_uv"])

    table = pd.DataFrame(rows)
    write_table(table, RESULTS / "01_validation_summary.csv")

    total_excl = int(table["n_trials_excluded"].sum())
    LOG.info("")
    LOG.info("=== VALIDATION SUMMARY ===")
    LOG.info("runs validated       : %d", len(table))
    LOG.info("subjects             : %d", table["subject"].nunique())
    LOG.info("total stim trials    : %d", int(table["n_trials_included"].sum()) + total_excl)
    LOG.info("excluded trials      : %d", total_excl)
    for reason, n in _reason_totals(table).items():
        LOG.info("   %-34s %d", reason, n)
    LOG.info("max reader disagreement: %.3g µV", table["reader_max_abs_err_uv"].max())

    payload = {
        "provenance": provenance({"script": "01_validate_data"}),
        "n_runs": len(table),
        "problems": problems,
        "passed": not problems,
        "exclusion_totals": _reason_totals(table),
        "max_reader_disagreement_uv": float(table["reader_max_abs_err_uv"].max()),
        "summary_table": RESULTS / "01_validation_summary.csv",
    }
    write_json(payload, RESULTS / "01_validation.json")

    if problems:
        LOG.error("VALIDATION FAILED with %d problem(s):", len(problems))
        for p in problems:
            LOG.error("  %s", p)
        return 1
    LOG.info("VALIDATION PASSED")
    return 0


def _reason_totals(table: pd.DataFrame) -> dict:
    totals: dict[str, int] = {}
    for s in table["exclusion_reasons"]:
        if not s:
            continue
        for item in s.split(";"):
            k, _, v = item.partition("=")
            totals[k] = totals.get(k, 0) + int(v)
    return totals


if __name__ == "__main__":
    raise SystemExit(main())
