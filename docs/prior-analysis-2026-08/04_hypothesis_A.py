#!/usr/bin/env python
"""Hypothesis A — are SOZ-boundary structural edges more often expressed?

    Among SC=1 pairs in the 11 subjects with a localised SOZ, is a **boundary**
    pair (exactly one endpoint in the SOZ, D-001) more often EC=1 than a 0-SOZ
    pair?

Primary test: within-subject spatially constrained permutation, 10,000 draws,
two-sided α = 0.05. Effect size: binomial GLMM with crossed electrode random
effects, secondary by the frozen plan.

--------------------------------------------------------------------------------
THIS SCRIPT STOPS BEFORE THE CONFIRMATORY RUN
--------------------------------------------------------------------------------
By default it performs everything *except* computing the answer:

  * loads and checks every input the test needs
  * reports the denominators (SC x SOZ only -- already public in the audit)
  * validates the machinery on synthetic cohorts with known effects
  * confirms determinism from the fixed seed

then reports ``READY FOR HYPOTHESIS A CONFIRMATORY RUN`` and exits.

The EC x SOZ cross-table is a blinded quantity. It is not computed here, not for
debugging and not for plotting, and :mod:`streef.statistics` refuses to compute
it on real data unless explicitly unblinded.

``--go`` performs the single sanctioned confirmatory run. Only the user may
invoke it (CLAUDE.md 개정 2, rule 3). Results and log are preserved; a result
that disappoints is not a reason to run again.

Usage::

    python scripts/04_hypothesis_A.py           # dry run, stops before the answer
    python scripts/04_hypothesis_A.py --go      # confirmatory run (user only)
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from _bootstrap import RESULTS, provenance, setup_logging, write_json, write_table

from streef import config
from streef.channel_mapping import (
    build_channel_map,
    electrode_arrays,
    electrode_shafts,
    load_sc,
    spatial_groups,
)
from streef.io import dataset_root, find_runs
from streef.statistics import (
    build_pair_table,
    hypothesis_a_glmm,
    make_synthetic_cohort,
    null_space_size,
    spatial_permutation_test,
)

LOG = setup_logging("04_hypothesis_A", preserve="--go" in sys.argv)
COHORT = RESULTS / "cohort"

# HUMAN DECISION #2, resolved 2026-08-15: geometry-specific constrained
# permutation. "geometry" is the decided default; the other two are kept only as
# reference arms, since both distort the structure they claim to preserve.
BLOCK_CHOICES = {"group": spatial_groups, "shaft": electrode_shafts}
DEFAULT_SCHEME = "geometry"


EC_SOURCES = {
    "pooled": ("sub-{sub}_ec_recomputed.csv",
               "10-trial average across both polarities (original pipeline's unit)"),
    "concordant": ("sub-{sub}_ec_concordant.csv",
                   "polarity-agreeing cells only (frozen fallback for a failed gate)"),
}


def load_subject_inputs(subjects, root, block: str, ec_source: str = "pooled") -> list[dict]:
    """Assemble the per-subject arrays the test consumes.

    Loads SC, SOZ, coordinates, blocks, and our recomputed EC. Assembling them is
    not the same as crossing them: no statistic is computed here.
    """
    if block not in BLOCK_CHOICES and block != DEFAULT_SCHEME:
        raise SystemExit(
            f"--block must be {DEFAULT_SCHEME} or one of {sorted(BLOCK_CHOICES)}")

    data = []
    for sub in subjects:
        paths = find_runs(sub, root)[0]
        cmap = build_channel_map(paths, root)
        arrays = electrode_arrays(cmap) if block == DEFAULT_SCHEME else None
        ec_path = COHORT / EC_SOURCES[ec_source][0].format(sub=sub)
        if not ec_path.is_file():
            raise SystemExit(
                f"missing {ec_path}. Run scripts/03_hypothesis_B.py first -- it "
                "produces the recomputed EC matrices for the whole cohort."
            )
        ec = np.loadtxt(ec_path, delimiter=",", dtype=int)
        ec = np.atleast_2d(ec)
        sc = load_sc(sub, root)
        soz = cmap.soz_mask()
        blocks = (electrode_shafts(cmap) if block == DEFAULT_SCHEME
                  else BLOCK_CHOICES[block](cmap))
        if not (ec.shape == sc.shape == (cmap.n_nodes, cmap.n_nodes)):
            raise SystemExit(f"sub-{sub}: shape mismatch EC{ec.shape} SC{sc.shape} "
                             f"nodes={cmap.n_nodes}")
        data.append({
            "subject": sub, "sc": sc, "ec": ec, "soz": soz,
            "xyz": cmap.coordinates(), "node_names": cmap.node_names,
            "blocks": blocks, "arrays": arrays, "modality": cmap.modality,
            "real_data": True,
        })
    return data


def _polarity_gate_status() -> dict | None:
    """Read the gate result produced by Hypothesis B, if it has been run."""
    import json

    path = RESULTS / "03_hypothesis_B.json"
    if not path.is_file():
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh).get("polarity_gate")


def _block_counts(subjects, root) -> dict[str, list[int]]:
    """Blocks per subject under each scheme, so HUMAN DECISION #2 is informed."""
    out: dict[str, list[int]] = {k: [] for k in BLOCK_CHOICES}
    for sub in subjects:
        cmap = build_channel_map(find_runs(sub, root)[0], root)
        for name, fn in BLOCK_CHOICES.items():
            out[name].append(int(len(set(fn(cmap)))))
    return out


def denominators(data) -> pd.DataFrame:
    """SC x SOZ counts only. Uses no EC, so nothing here is blinded.

    These numbers are already public in ``audit/RESULTS-2026-08-14.md`` (the PDA-1
    table); recomputing them confirms the pipeline reproduces the audit.
    """
    rows = []
    for d in data:
        n = len(d["node_names"])
        iu = np.triu_indices(n, 1)
        sc1 = d["sc"][iu] == 1
        k = d["soz"][iu[0]].astype(int) + d["soz"][iu[1]].astype(int)
        rows.append({
            "subject": d["subject"], "n_nodes": n,
            "n_sc1": int(sc1.sum()),
            "n_boundary": int((sc1 & (k == 1)).sum()),
            "n_soz_soz": int((sc1 & (k == 2)).sum()),
            "n_zero_soz": int((sc1 & (k == 0)).sum()),
            "n_soz_nodes": int(d["soz"].sum()),
            "n_blocks": int(len(set(d["blocks"]))),
        })
    return pd.DataFrame(rows)


def validate_machinery(seed: int) -> dict:
    """Synthetic calibration and power checks. No real data involved."""
    LOG.info("--- synthetic validation ---")

    null_ps = []
    for c in range(30):
        cohort = make_synthetic_cohort(n_subjects=6, n_nodes=32, effect=0.0,
                                       seed=2000 + c)
        null_ps.append(spatial_permutation_test(cohort, n_perm=200,
                                                seed=7000 + c)["p_two_sided"])
    null_ps = np.asarray(null_ps)
    false_positive = float(np.mean(null_ps < config.ALPHA))
    LOG.info("null cohorts (n=30): reject at α=%.2f -> %.1f%% (want ~%.0f%%)",
             config.ALPHA, 100 * false_positive, 100 * config.ALPHA)

    powered = make_synthetic_cohort(n_subjects=8, n_nodes=40, effect=0.30, seed=99)
    pw = spatial_permutation_test(powered, n_perm=500, seed=99)
    LOG.info("planted effect 0.30: observed %.3f, p=%.4f",
             pw["observed_statistic"], pw["p_two_sided"])

    det_a = spatial_permutation_test(powered, n_perm=200, seed=seed)
    det_b = spatial_permutation_test(powered, n_perm=200, seed=seed)
    deterministic = det_a["p_two_sided"] == det_b["p_two_sided"]
    LOG.info("determinism from seed %d: %s", seed, "OK" if deterministic else "FAILED")

    glmm = hypothesis_a_glmm(pd.concat(
        [build_pair_table(d["sc"], d["ec"], d["soz"], d["xyz"], d["node_names"],
                          d["subject"], d["blocks"]) for d in powered],
        ignore_index=True))
    LOG.info("GLMM on synthetic: fitted=%s OR=%.2f", glmm.get("fitted"),
             glmm.get("boundary_vs_zero_soz", {}).get("odds_ratio", float("nan")))

    return {
        "null_false_positive_rate": false_positive,
        "null_p_mean": float(null_ps.mean()),
        "powered_statistic": pw["observed_statistic"],
        "powered_p": pw["p_two_sided"],
        "deterministic": deterministic,
        "glmm_fitted": bool(glmm.get("fitted")),
        "glmm_synthetic_or": glmm.get("boundary_vs_zero_soz", {}).get("odds_ratio"),
        "passed": (false_positive <= 0.15 and pw["p_two_sided"] < 0.05
                   and deterministic),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--subjects", nargs="*", default=list(config.HYPOTHESIS_A_SUBJECTS))
    ap.add_argument("--block", default=DEFAULT_SCHEME,
                    choices=[DEFAULT_SCHEME, *sorted(BLOCK_CHOICES)],
                    help="spatial permutation scheme; 'geometry' is the decided "
                         "default (HUMAN DECISION #2), the others are reference arms")
    ap.add_argument("--n-perm", type=int, default=config.N_PERMUTATIONS)
    ap.add_argument("--ec-source", default="pooled", choices=sorted(EC_SOURCES),
                    help="which EC matrix feeds the test (HUMAN DECISION #4 when "
                         "the polarity gate failed)")
    ap.add_argument("--go", action="store_true",
                    help="perform the single sanctioned confirmatory run")
    args = ap.parse_args()

    root = dataset_root()
    gate = _polarity_gate_status()
    LOG.info("=== HYPOTHESIS A ===")
    LOG.info("contrast   : boundary (exactly one SOZ endpoint) vs 0-SOZ, among SC=1")
    LOG.info("subjects   : %d (%s excluded: SOZ not localised)",
             len(args.subjects), ", ".join(config.SOZ_NOT_LOCALISED))
    LOG.info("test       : spatially constrained permutation, %d draws, α=%.2f",
             args.n_perm, config.ALPHA)
    LOG.info("block unit : %s", args.block)
    LOG.info("seed       : %d", config.PERMUTATION_SEED)
    LOG.info("EC source  : %s -- %s", args.ec_source, EC_SOURCES[args.ec_source][1])

    if gate is not None and not gate["passed"]:
        LOG.warning("")
        LOG.warning("!! POLARITY GATE FAILED (κ = %.3f < %.2f) -- HUMAN DECISION #4 !!",
                    gate["kappa"], gate["threshold"])
        LOG.warning("   The frozen plan's fallback is polarity-agreeing pairs only,")
        LOG.warning("   i.e. --ec-source concordant. Pooling 10 trials (--ec-source")
        LOG.warning("   pooled) is what the gate just refused to authorise.")
        LOG.warning("   This choice must be made by the user before any GO.")

    data = load_subject_inputs(args.subjects, root, args.block, args.ec_source)
    dens = denominators(data)
    write_table(dens, RESULTS / "04_hypothesis_A_denominators.csv")

    LOG.info("")
    LOG.info("=== DENOMINATORS (SC x SOZ only -- not blinded) ===")
    LOG.info("%-8s %8s %10s %9s %9s %8s", "subject", "SC=1", "boundary",
             "SOZ-SOZ", "0-SOZ", "blocks")
    for _, r in dens.iterrows():
        LOG.info("%-8s %8d %10d %9d %9d %8d", r["subject"], r["n_sc1"],
                 r["n_boundary"], r["n_soz_soz"], r["n_zero_soz"], r["n_blocks"])
    LOG.info("%-8s %8d %10d %9d %9d", "TOTAL", dens["n_sc1"].sum(),
             dens["n_boundary"].sum(), dens["n_soz_soz"].sum(),
             dens["n_zero_soz"].sum())

    contributing = int(((dens["n_boundary"] > 0) & (dens["n_zero_soz"] > 0)).sum())
    LOG.info("subjects contributing both categories: %d/%d", contributing, len(dens))

    validation = validate_machinery(config.PERMUTATION_SEED)

    if not args.go:
        LOG.info("")
        LOG.info("=" * 68)
        LOG.info("READY FOR HYPOTHESIS A CONFIRMATORY RUN")
        LOG.info("=" * 68)
        LOG.info("inputs loaded and checked      : %d subjects", len(data))
        LOG.info("machinery validated on synthetic: %s",
                 "PASS" if validation["passed"] else "FAIL")
        LOG.info("EC x SOZ cross-table           : NOT COMPUTED (blinded)")
        if gate is not None and not gate["passed"]:
            LOG.info("")
            LOG.info("BLOCKING -- HUMAN DECISION #4: the polarity gate failed")
            LOG.info("  (κ = %.3f, threshold %.2f). Choose the EC source:",
                     gate["kappa"], gate["threshold"])
            LOG.info("    --ec-source concordant : frozen fallback, polarity-agreeing")
            LOG.info("                             cells only; discordant cells count")
            LOG.info("                             as NOT MEASURED, not as absent")
            LOG.info("    --ec-source pooled     : 10-trial average -- the option the")
            LOG.info("                             gate declined to authorise")
        if args.block == DEFAULT_SCHEME:
            LOG.info("")
            LOG.info("=== NULL SPACE under the geometry-constrained permutation ===")
            LOG.info("(rigid translation per array; no wrap-around; count-preserving)")
            LOG.info("%-8s %-6s %8s %10s %14s", "subject", "mod", "arrays",
                     "SOZ nodes", "configurations")
            weak = []
            null_spaces = {}
            joint = 1
            for d in data:
                ns = null_space_size(d["arrays"], d["soz"])
                total = ns["total_configurations"]
                null_spaces[d["subject"]] = ns
                joint *= max(total, 1)
                LOG.info("%-8s %-6s %8d %10d %14s", d["subject"], d["modality"],
                         len(d["arrays"]), int(d["soz"].sum()),
                         f"{total:,}" if total < 10 ** 12 else f"{total:.2e}")
                if total < 20:
                    weak.append((d["subject"], total, ns["per_array"]))
            LOG.info("joint null space across subjects: %.2e", joint)
            if weak:
                LOG.warning("  subjects with a nearly degenerate null space:")
                for sub, total, per in weak:
                    tight = {k: v for k, v in per.items()
                             if v["n_translations"] <= 2 and v["n_soz"] > 0}
                    LOG.warning("    sub-%s: %d configuration(s); constrained arrays "
                                "%s", sub, total, tight)
            zero_var = [d["subject"] for d in data
                        if null_spaces[d["subject"]]["total_configurations"] == 1]
            if zero_var:
                LOG.warning("  ACCEPTED LIMITATION (D-003 개정 1): sub-%s contribute no "
                            "permutation variation.", ", sub-".join(zero_var))
                LOG.warning("  They remain in the observed effect-size analysis; the "
                            "null draws its variance from the other %d subjects.",
                            len(data) - len(zero_var))
        LOG.info("")
        LOG.info("To execute the confirmatory run:")
        LOG.info("    python scripts/04_hypothesis_A.py --go --block <group|shaft>")
        write_json({"provenance": provenance({"script": "04_hypothesis_A",
                                              "mode": "dry_run"}),
                    "status": "READY FOR HYPOTHESIS A CONFIRMATORY RUN",
                    "subjects": args.subjects, "block_unit": args.block,
                    "ec_source": args.ec_source,
                    "polarity_gate": gate,
                    "blocks_per_subject": _block_counts(args.subjects, root),
                    "null_space": {
                        s: {"total_configurations": v["total_configurations"],
                            "per_array": v["per_array"]}
                        for s, v in (null_spaces.items()
                                     if args.block == DEFAULT_SCHEME else {}.items())},
                    "zero_variation_subjects": (
                        zero_var if args.block == DEFAULT_SCHEME else []),
                    "denominators": dens.to_dict("records"),
                    "synthetic_validation": validation,
                    "confirmatory_executed": False,
                    "human_decisions_pending": (
                        ["#2 spatial permutation block unit"]
                        + ([f"#4 polarity gate failed (κ={gate['kappa']:.3f}): "
                            "choose EC source"]
                           if gate is not None and not gate["passed"] else []))},
                   RESULTS / "04_hypothesis_A_readiness.json")
        return 0

    # ---------------------------------------------------------- CONFIRMATORY --
    LOG.warning("")
    LOG.warning("*** CONFIRMATORY RUN -- executing once, result is final ***")
    primary = spatial_permutation_test(data, n_perm=args.n_perm,
                                       seed=config.PERMUTATION_SEED, unblind=True)
    naive = spatial_permutation_test(data, n_perm=args.n_perm,
                                     seed=config.PERMUTATION_SEED, naive=True,
                                     unblind=True)
    pairs = pd.concat([build_pair_table(d["sc"], d["ec"], d["soz"], d["xyz"],
                                        d["node_names"], d["subject"], d["blocks"])
                       for d in data], ignore_index=True)
    pairs["real_data"] = True
    glmm = hypothesis_a_glmm(pairs, unblind=True)

    LOG.warning("primary p = %.5f (statistic %.4f)", primary["p_two_sided"],
                primary["observed_statistic"])
    LOG.warning("naive   p = %.5f (anti-conservative, reference only)",
                naive["p_two_sided"])

    # Output names carry the EC source so a sensitivity run cannot overwrite the
    # confirmatory record it is a sensitivity to.
    tag = args.ec_source
    write_table(pairs, RESULTS / f"04_hypothesis_A_pairs_{tag}.csv")
    write_json({"provenance": provenance({"script": "04_hypothesis_A",
                                          "mode": "CONFIRMATORY"}),
                "role": ("PRIMARY CONFIRMATORY" if tag == "concordant"
                         else "SENSITIVITY (pooled EC; the polarity gate declined "
                              "to authorise pooling)"),
                "ec_source": tag,
                "polarity_gate": gate,
                "null_space_note": (
                    "sub-11 and sub-12 admit a single configuration and contribute "
                    "no permutation variation; they remain in the observed "
                    "effect-size analysis (DECISIONS.md D-003 개정 1)"),
                "primary_permutation": primary, "naive_permutation": naive,
                "glmm": glmm, "block_unit": args.block,
                "confirmatory_executed": True,
                "interpretation_boundary": (
                    "Positive means: SOZ involvement is associated with the "
                    "SPES-derived electrophysiological expression of structurally "
                    "connected edges. It does NOT mean seizures propagate along "
                    "these tracts.")},
               RESULTS / f"04_hypothesis_A_CONFIRMATORY_{tag}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
