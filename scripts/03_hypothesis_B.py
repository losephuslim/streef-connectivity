#!/usr/bin/env python
"""Cohort preprocessing and Hypothesis B — can the measurement be trusted?

B comes first because A and C stand on it. If the binary "was there a CCEP" call
is unstable across repetitions of the same stimulus, structure found later is
partly measurement noise.

Four frozen components (plan §3-B):

  (i)   within-polarity repeatability   k/5 consistency, amplitude CV
  (ii)  between-polarity agreement      Cohen κ  <- this is the pooling gate
  (iii) split-half correlation
  (iv)  test-retest                     sub-08's two runs, 22 minutes apart

**No SOZ labels are used here.** The reliability × SOZ relationship is under the
blinding rule and is not computed.

Per-run detections are cached under ``results/cohort/``; ``--reuse`` skips
reprocessing so the B statistics can be re-derived without re-reading 45 GB.

Usage::

    python scripts/03_hypothesis_B.py [--subjects 01 ...] [--reuse]
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from _bootstrap import FIGURES, RESULTS, provenance, setup_logging, write_json, write_table

from streef import config, plotting
from streef.ccep import (
    DetectorConfig,
    compare_to_published_ec,
    ec_matrix_polarity_concordant,
    ec_matrix_undirected,
)
from streef.channel_mapping import build_channel_map
from streef.io import dataset_root, find_runs
from streef.pipeline import process_run
from streef.reliability import (
    between_polarity_agreement,
    polarity_gate,
    reliability_model,
    split_half,
    test_retest,
    within_polarity_repeatability,
)

LOG = setup_logging("03_hypothesis_B")
COHORT = RESULTS / "cohort"


def _cache(label: str, kind: str):
    return COHORT / f"{label}_{kind}.csv"


def process_cohort(subjects, root, reuse: bool):
    """Run the pipeline over every run of every subject, caching per run."""
    products = {"polarity": [], "pooled": [], "trial": [], "trials": []}
    cmaps: dict[tuple[str, str], object] = {}
    ec_rows = []

    for sub in subjects:
        runs = find_runs(sub, root)
        per_subject_pooled = []
        cmap = None
        for paths in runs:
            cmap = build_channel_map(paths, root)
            cmaps[(sub, paths.run)] = cmap
            cached = all(_cache(paths.label, k).is_file()
                         for k in ("polarity", "pooled", "trial", "trials"))
            if reuse and cached:
                LOG.info("%s: reusing cache", paths.label)
                # subject and run are zero-padded identifiers, not numbers.
                # Without dtype=str, "08" returns as 8 and every subject lookup
                # downstream silently misses.
                ids = {"subject": str, "run": str}
                pol = pd.read_csv(_cache(paths.label, "polarity"), dtype=ids)
                pool = pd.read_csv(_cache(paths.label, "pooled"), dtype=ids)
                tri = pd.read_csv(_cache(paths.label, "trial"), dtype=ids)
                trials = pd.read_csv(_cache(paths.label, "trials"), dtype=ids)
            else:
                res = process_run(paths, cmap,
                                  detector=DetectorConfig.for_modality(cmap.modality),
                                  with_trial_detections=True, logger=LOG)
                pol, pool, tri, trials = (res.polarity_detections, res.pooled_detections,
                                          res.trial_detections, res.trials)
                for kind, df in (("polarity", pol), ("pooled", pool),
                                 ("trial", tri), ("trials", trials)):
                    write_table(df, _cache(paths.label, kind))

            for key, df in (("polarity", pol), ("pooled", pool),
                            ("trial", tri), ("trials", trials)):
                df["subject"] = df.get("subject", sub)
                products[key].append(df)
            per_subject_pooled.append(pool)

        # EC is a per-SUBJECT object: the published derivative combines every run,
        # so ours must too or the comparison is not like-for-like.
        #
        # Two variants are produced because the pooling gate decides which one A
        # and C may use, and that decision is not ours to make:
        #   pooled     -- 10-trial average, the original pipeline's unit
        #   concordant -- polarity-agreeing cells only, the frozen fallback
        if cmap is not None and per_subject_pooled:
            combined = pd.concat(per_subject_pooled, ignore_index=True)
            ec = ec_matrix_undirected(combined, cmap)
            np.savetxt(COHORT / f"sub-{sub}_ec_recomputed.csv", ec, fmt="%d",
                       delimiter=",")
            cmp = compare_to_published_ec(ec, cmap)
            cmp["subject"] = sub
            cmp["n_runs"] = len(runs)

            sub_pol = pd.concat([d for d in products["polarity"]
                                 if len(d) and str(d["subject"].iloc[0]) == sub],
                                ignore_index=True)
            try:
                ec_conc, info = ec_matrix_polarity_concordant(sub_pol, cmap)
                np.savetxt(COHORT / f"sub-{sub}_ec_concordant.csv", ec_conc,
                           fmt="%d", delimiter=",")
                iu = np.triu_indices(cmap.n_nodes, 1)
                cmp["density_concordant"] = float(ec_conc[iu].mean())
                cmp.update({f"concordant_{k}": v for k, v in info.items()})
            except Exception as exc:
                LOG.warning("sub-%s concordant EC unavailable: %s", sub, exc)

            ec_rows.append(cmp)
            LOG.info("sub-%s EC: density pooled %.3f | concordant %.3f | "
                     "published %.3f (κ=%.3f, %d runs)",
                     sub, cmp["density_ours"], cmp.get("density_concordant", float("nan")),
                     cmp["density_published"], cmp["cohen_kappa"], len(runs))

    merged = {k: (pd.concat(v, ignore_index=True) if v else pd.DataFrame())
              for k, v in products.items()}
    return merged, cmaps, pd.DataFrame(ec_rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--subjects", nargs="*", default=list(config.HYPOTHESIS_B_SUBJECTS))
    ap.add_argument("--reuse", action="store_true", help="reuse cached per-run CSVs")
    args = ap.parse_args()

    root = dataset_root()
    COHORT.mkdir(parents=True, exist_ok=True)
    LOG.info("=== COHORT PREPROCESSING (%d subjects) ===", len(args.subjects))

    merged, cmaps, ec_table = process_cohort(args.subjects, root, args.reuse)
    write_table(ec_table, RESULTS / "03_ec_vs_published.csv")

    pol, pooled, trial = merged["polarity"], merged["pooled"], merged["trial"]
    scored = pooled[pooled["reason"] != "stimulated_channel"]
    LOG.info("")
    LOG.info("cohort: %d scored cells, %d detected (%.1f%%), %d single-trial cells",
             len(scored), int(scored["detected"].sum()),
             100 * scored["detected"].mean(), len(trial))

    # ------------------------------------------------------------ B (i) --------
    LOG.info("")
    LOG.info("=== B(i) WITHIN-POLARITY REPEATABILITY ===")
    repeat = within_polarity_repeatability(trial)
    write_table(repeat, RESULTS / "03_within_polarity_repeatability.csv")
    responsive = repeat[repeat["k_detected"] > 0]
    LOG.info("units (pair x polarity x target)   : %d", len(repeat))
    LOG.info("units with >=1 detection           : %d", len(responsive))
    LOG.info("all-or-nothing among responsive    : %.1f%%",
             100 * responsive["consistent"].mean())
    LOG.info("median k/n among responsive        : %.2f", responsive["k_over_n"].median())
    LOG.info("median amplitude CV                : %.3f",
             responsive["amplitude_cv"].median())

    # ------------------------------------------------------------ B (ii) -------
    LOG.info("")
    LOG.info("=== B(ii) BETWEEN-POLARITY AGREEMENT (the pooling gate) ===")
    agreement = between_polarity_agreement(pol)
    gate = polarity_gate(agreement)
    LOG.info("units compared      : %d", agreement["n_units"])
    LOG.info("both + / both - / disagree : %d / %d / %d",
             agreement["both_positive"], agreement["both_negative"],
             agreement["disagree"])
    LOG.info("raw agreement       : %.3f", agreement["raw_agreement"])
    LOG.info("Cohen kappa         : %.3f  (gate %.2f)", agreement["kappa"],
             config.POLARITY_GATE_KAPPA)
    LOG.info("amplitude r         : %.3f (n=%d)", agreement["amplitude_r"],
             agreement["n_amplitude_pairs"])
    LOG.info("GATE                : %s", "PASS" if gate["passed"] else "FAIL")
    LOG.info("  -> %s", gate["decision"])

    per_sub = pd.DataFrame(agreement["per_subject"]).T.rename_axis("subject").reset_index()
    write_table(per_sub, RESULTS / "03_polarity_agreement_per_subject.csv")

    # ------------------------------------------------------------ B (iii) ------
    LOG.info("")
    LOG.info("=== B(iii) SPLIT-HALF ===")
    sh = split_half(trial, seed=config.PERMUTATION_SEED)
    if sh.get("n_units"):
        LOG.info("units %d | detection-rate r %.3f | amplitude r %.3f (n=%d)",
                 sh["n_units"], sh["detection_rate_r"], sh["amplitude_r"],
                 sh["n_amplitude_units"])

    # ------------------------------------------------------------ B (iv) -------
    LOG.info("")
    LOG.info("=== B(iv) TEST-RETEST (sub-08, two runs) ===")
    tr = test_retest(pol, subject="08")
    if tr.get("available"):
        LOG.info("shared units %d across %d pairs | κ %.3f | agreement %.3f",
                 tr["n_units"], tr["n_shared_pairs"], tr["kappa"], tr["raw_agreement"])
    else:
        LOG.info("unavailable: %s", tr.get("reason"))

    # ------------------------------------------------------------ model --------
    LOG.info("")
    LOG.info("=== B MODEL: reliability ~ amplitude + log(distance) + (1|patient) ===")
    model = reliability_model(responsive, cmaps)
    if model.get("fitted"):
        LOG.info("n=%d obs, %d subjects", model["n_obs"], model["n_subjects"])
        for k, v in model["params"].items():
            LOG.info("  %-22s %+.4f", k, v)
        LOG.info("subject ICC %.3f (falsification: ICC < 0.1 => 'reliability is a "
                 "shadow of SNR')", model["icc_subject"])
        write_table(model["table"], RESULTS / "03_reliability_model_table.csv")
    else:
        LOG.info("not fitted: %s", model.get("reason"))

    figdir = FIGURES / "hypothesis_B"
    fig = plotting.plot_reliability(responsive, agreement, figdir)

    payload = {
        "provenance": provenance({"script": "03_hypothesis_B"}),
        "subjects": args.subjects,
        "n_scored_cells": int(len(scored)),
        "n_detected": int(scored["detected"].sum()),
        "detection_rate": float(scored["detected"].mean()),
        "B_i_within_polarity": {
            "n_units": int(len(repeat)),
            "n_responsive": int(len(responsive)),
            "all_or_nothing_fraction": float(responsive["consistent"].mean()),
            "median_k_over_n": float(responsive["k_over_n"].median()),
            "median_amplitude_cv": float(responsive["amplitude_cv"].median()),
        },
        "B_ii_between_polarity": {k: v for k, v in agreement.items()
                                  if k not in ("table",)},
        "polarity_gate": gate,
        "B_iii_split_half": {k: v for k, v in sh.items() if k != "table"},
        "B_iv_test_retest": tr,
        "B_model": {k: v for k, v in (model or {}).items()
                    if k not in ("table", "summary")},
        "ec_vs_published": RESULTS / "03_ec_vs_published.csv",
        "figure": str(fig),
    }
    write_json(payload, RESULTS / "03_hypothesis_B.json")

    LOG.info("")
    LOG.info("HYPOTHESIS B COMPLETE. Polarity gate: %s (κ=%.3f)",
             "PASS" if gate["passed"] else "FAIL", agreement["kappa"])
    if not gate["passed"]:
        LOG.warning("κ < %.2f -- A and C must NOT pool 10 trials. The frozen "
                    "fallback is polarity-agreeing pairs only; any other rule is "
                    "HUMAN DECISION #4.", config.POLARITY_GATE_KAPPA)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
