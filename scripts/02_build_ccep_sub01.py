#!/usr/bin/env python
"""End-to-end pipeline on the pilot subject, with the QC figures.

Runs the full evidence chain on sub-01 -- raw file to EC edge -- and draws the
ten figures that let a reader follow an electrical pulse all the way to a
measured N1. The point is that every step is *visible*: if the adjusted CAR were
eating the response, or the artefact window were letting the stimulus through,
these pictures would show it and no summary statistic would.

sub-01 is the pilot (frozen plan §1). It is still included in the confirmatory
analyses, with a mandatory leave-sub-01-out sensitivity arm.

Usage::

    python scripts/02_build_ccep_sub01.py [--subject 01] [--max-pairs N]
"""

from __future__ import annotations

import argparse

import numpy as np

from _bootstrap import FIGURES, RESULTS, provenance, setup_logging, write_json, write_table

from streef import plotting
from streef.ccep import DetectorConfig, compare_to_n1schecked, compare_to_published_ec
from streef.channel_mapping import build_channel_map
from streef.io import dataset_root, find_runs, read_segment_uv
from streef.pipeline import build_ec, process_run

LOG = setup_logging("02_build_ccep_sub01")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--subject", default="01")
    ap.add_argument("--max-pairs", type=int, default=None)
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()

    root = dataset_root()
    paths = find_runs(args.subject, root)[0]
    cmap = build_channel_map(paths, root)
    cfg = DetectorConfig.for_modality(cmap.modality)
    figdir = FIGURES / f"sub-{args.subject}"

    LOG.info("=== sub-%s %s (%s) ===", args.subject, paths.run, cmap.modality)
    LOG.info("channel chain: %d vhdr -> %d analysis-type -> %d analysis nodes",
             cmap.n_vhdr, cmap.notes["n_tsv_analysis_type"], cmap.n_nodes)
    LOG.info("detector: thresh=%.1f x SD, minSD=%.0f µV, sel=%.0f, window %d-%d samples",
             cfg.amplitude_thresh, cfg.min_sd_uv, cfg.sel, *cfg.n1_offsets)

    # A pair that is stimulated in both polarities, for the example figures.
    from streef.events import artefact_spans, classify_trials, stim_events
    from streef.io import expected_n_samples

    events = stim_events(paths, cmap)
    n_samples = expected_n_samples(paths)
    trials_pre = classify_trials(events, n_samples, artefact_spans(paths))
    inc = trials_pre[trials_pre["included"]]
    both_pol = (inc.groupby("pair")["polarity"].nunique() == 2)
    example_pair = sorted(both_pol[both_pol].index)[0] if both_pol.any() else None
    LOG.info("example pair for figures: %s", example_pair)

    result = process_run(paths, cmap, detector=cfg, with_trial_detections=True,
                         max_pairs=args.max_pairs, example_pair=example_pair,
                         logger=LOG)

    # ---------------------------------------------------------------- outputs --
    write_table(result.pooled_detections,
                RESULTS / f"sub-{args.subject}" / "pooled_detections.csv")
    write_table(result.polarity_detections,
                RESULTS / f"sub-{args.subject}" / "polarity_detections.csv")
    write_table(result.trial_detections,
                RESULTS / f"sub-{args.subject}" / "trial_detections.csv")
    write_table(result.qc, RESULTS / f"sub-{args.subject}" / "epoch_qc.csv")
    write_table(result.reref_diagnostics,
                RESULTS / f"sub-{args.subject}" / "reref_diagnostics.csv")

    ec = build_ec(result.pooled_detections, cmap)
    np.savetxt(RESULTS / f"sub-{args.subject}" / "ec_recomputed.csv", ec,
               fmt="%d", delimiter=",")

    ec_cmp = compare_to_published_ec(ec, cmap)
    n1_cmp = compare_to_n1schecked(result.pooled_detections, cmap, root, paths.run)

    pooled = result.pooled_detections
    scored = pooled[pooled["reason"] != "stimulated_channel"]
    hits = scored[scored["detected"]]

    LOG.info("")
    LOG.info("=== DETECTION ===")
    LOG.info("scored cells (pair x channel) : %d", len(scored))
    LOG.info("N1 detected                   : %d (%.1f%%)",
             len(hits), 100 * len(hits) / max(1, len(scored)))
    LOG.info("median latency                : %.1f ms", hits["n1_latency_ms"].median())
    LOG.info("median amplitude              : %.0f µV", hits["n1_amplitude_uv"].median())
    LOG.info("baseline SD floored at %.0f µV : %.1f%% of cells",
             cfg.min_sd_uv, 100 * scored["sd_floored"].mean())
    LOG.info("")
    LOG.info("=== EC vs PUBLISHED DERIVATIVE ===")
    LOG.info("agreement %.3f (κ=%.3f) | density ours %.3f vs published %.3f",
             ec_cmp["agreement"], ec_cmp["cohen_kappa"],
             ec_cmp["density_ours"], ec_cmp["density_published"])
    LOG.info("only ours %d | only published %d", ec_cmp["only_ours"],
             ec_cmp["only_published"])
    if n1_cmp.get("available"):
        LOG.info("")
        LOG.info("=== vs N1sChecked (manually checked subset only) ===")
        LOG.info("checked cells %d | agreement %.3f",
                 n1_cmp["n_checked_cells"], n1_cmp["agreement_on_checked_subset"])

    # ---------------------------------------------------------------- figures --
    figures = []
    if not args.no_figures and result.examples:
        figures = _draw(result, cmap, paths, figdir, cfg, example_pair)
        LOG.info("")
        LOG.info("wrote %d QC figures to %s", len(figures), figdir)

    payload = {
        "provenance": provenance({"script": "02_build_ccep_sub01", "subject": args.subject}),
        "run": paths.label,
        "modality": cmap.modality,
        "channel_chain": {"vhdr": cmap.n_vhdr,
                          "analysis_type": cmap.notes["n_tsv_analysis_type"],
                          "analysis_nodes": cmap.n_nodes},
        "detector": cfg.__dict__,
        "n_trials_total": int(len(result.trials)),
        "n_trials_included": int(result.trials["included"].sum()),
        "exclusion_counts": (result.trials.loc[~result.trials["included"],
                                               "exclusion_reason"]
                             .value_counts().to_dict()),
        "n_scored_cells": int(len(scored)),
        "n_detected": int(len(hits)),
        "detection_rate": float(len(hits) / max(1, len(scored))),
        "median_latency_ms": float(hits["n1_latency_ms"].median()),
        "median_amplitude_uv": float(hits["n1_amplitude_uv"].median()),
        "ec_vs_published": ec_cmp,
        "vs_n1schecked": n1_cmp,
        "reref_pool_median": float(result.reref_diagnostics["n_pool"].median()),
        "figures": [str(f) for f in figures],
    }
    write_json(payload, RESULTS / f"02_sub-{args.subject}_summary.json")
    LOG.info("SUB-%s END-TO-END: PASS", args.subject)
    return 0


def _draw(result, cmap, paths, figdir, cfg, example_pair) -> list:
    """The ten QC figures, all from the pipeline's own intermediates."""
    from streef.ccep import detect_n1_waveform

    ex = result.examples
    figs = []
    show = [i for i in range(min(12, cmap.n_nodes)) if i not in ex["stim_idx"]]

    # 1-2. raw continuous signal, with stimulation marks
    first = result.trials[result.trials["included"]].iloc[0]
    start = int(first["onset_sample"]) - 2 * 2048
    seg = read_segment_uv(paths, start, start + 8 * 2048,
                          picks=[cmap.picks()[i] for i in show])
    stim_in_window = [int(s) for s in result.trials["onset_sample"]
                      if start <= s < start + 8 * 2048]
    figs.append(plotting.plot_raw_segment(
        seg, [cmap.node_names[i] for i in show], start, figdir,
        "01_raw_segment.png", title=f"sub-{cmap.subject} raw iEEG (analysis nodes)"))
    figs.append(plotting.plot_raw_segment(
        seg, [cmap.node_names[i] for i in show], start, figdir,
        "02_raw_with_stimulation.png", stim_samples=stim_in_window,
        title="raw iEEG with SPES pulses marked"))

    # 3. one stimulus-aligned epoch
    figs.append(plotting.plot_stim_aligned_epoch(
        ex["raw_epoch"][show], [cmap.node_names[i] for i in show], figdir,
        "03_stim_aligned_epoch.png",
        title=f"stimulus-aligned epoch, {ex['pair']} ({ex['trial_id']})"))

    # 4. adjusted CAR before/after + the reference
    figs.append(plotting.plot_reref_before_after(
        ex["raw_epoch"][show], ex["reref_epoch"][show], ex["reference"],
        [cmap.node_names[i] for i in show], figdir, "04_adjusted_car.png",
        title=f"before adjusted CAR (pool = {ex['pool_size']} channels)"))

    # 5. stimulation artefact window -- pick the channel with the largest response
    pooled = result.pooled_detections
    cand = pooled[(pooled["pair"] == ex["pair"]) & pooled["detected"]]
    target_idx = (int(cand.sort_values("n1_amplitude_uv").iloc[0]["target_index"])
                  if len(cand) else show[0])
    pol_avg = ex["polarity_averages"]
    best_wave = next(iter(pol_avg.values()))[target_idx]
    figs.append(plotting.plot_artifact_window(
        best_wave, figdir, "05_stim_artifact.png",
        title=f"artefact window, {ex['pair']} -> {cmap.node_names[target_idx]}"))

    # 6. five same-polarity trials
    if "A_trials" in pol_avg:
        figs.append(plotting.plot_trial_overlay(
            pol_avg["A_trials"][:, target_idx, :], figdir,
            "06_trials_same_polarity.png",
            title=f"polarity A trials, {ex['pair']} -> {cmap.node_names[target_idx]}"))

    # 7. opposite polarities
    if "A" in pol_avg and "B" in pol_avg:
        figs.append(plotting.plot_polarity_comparison(
            pol_avg["A"][target_idx], pol_avg["B"][target_idx], figdir,
            "07_polarity_comparison.png",
            title=f"{ex['pair']} -> {cmap.node_names[target_idx]}"))

    # 8. the detector's decision, drawn
    det = detect_n1_waveform(best_wave, cfg)
    det["threshold_uv"] = cfg.amplitude_thresh * det.get("baseline_sd_uv", np.nan)
    figs.append(plotting.plot_n1_detection(
        best_wave, det, figdir, "08_n1_detection.png",
        title=f"N1 detection, {ex['pair']} -> {cmap.node_names[target_idx]}"))

    # 9-10. distributions and exclusions
    scored = pooled[pooled["reason"] != "stimulated_channel"]
    figs.append(plotting.plot_n1_distributions(scored, figdir))
    figs.append(plotting.plot_exclusions(result.trials, result.qc, figdir))

    # Figure 2 of the four headline figures: the whole chain in one row.
    figs.append(plotting.plot_stage1_summary(
        raw_uv=seg[0], raw_start=start, stim_samples=stim_in_window,
        epoch_uv=ex["raw_epoch"][target_idx], reref_uv=ex["reref_epoch"][target_idx],
        reference=ex["reference"], waveform=best_wave, detection=det,
        detections=scored, outdir=figdir.parent / "stage1",
        ch_label=(f"sub-{cmap.subject} · {ex['pair']} → "
                  f"{cmap.node_names[target_idx]} · {cmap.modality}")))
    return figs


if __name__ == "__main__":
    raise SystemExit(main())
