#!/usr/bin/env python
"""Hypothesis C — is the response asymmetry aligned with SOZ -> non-SOZ?

    Among SC=1, unilateral-SOZ pairs measurable from both directions, when the
    two directions disagree, does the responding direction run outward from the
    SOZ?

SC is undirected; a SPES response is not. A -> B and B -> A are two different
measurements, and only the raw SPES recordings carry that distinction -- the
published EC matrix is symmetrised by construction (frozen plan §7, confirmed
directly in ``construct_connectivity.m``), so direction must be rebuilt here.

The measured source is the **stimulus pair**, never a single electrode: bipolar
SPES drives two contacts at once. Only *pure* pairs (both contacts carrying the
same SOZ label) can define a direction relative to the SOZ boundary.

--------------------------------------------------------------------------------
THIS SCRIPT STOPS BEFORE THE CONFIRMATORY RUN
--------------------------------------------------------------------------------
The directional asymmetry distribution is a blinded quantity. The dry run checks
inputs, reports denominators (protocol x SOZ only), validates the machinery on
synthetic data, then reports ``READY FOR HYPOTHESIS C CONFIRMATORY RUN``.

Usage::

    python scripts/05_hypothesis_C.py           # dry run
    python scripts/05_hypothesis_C.py --go      # confirmatory run (user only)
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from _bootstrap import RESULTS, provenance, setup_logging, write_json, write_table

from streef import config
from streef.channel_mapping import build_channel_map, load_sc
from streef.io import dataset_root, find_runs
from streef.statistics import hypothesis_c_test

LOG = setup_logging("05_hypothesis_C", preserve="--go" in sys.argv)
COHORT = RESULTS / "cohort"


IDS = {"subject": str, "run": str}


def load_pooled(sub: str) -> pd.DataFrame:
    parts = sorted(COHORT.glob(f"sub-{sub}_run-*_pooled.csv"))
    if not parts:
        raise SystemExit(
            f"no cached detections for sub-{sub}. Run scripts/03_hypothesis_B.py first."
        )
    return pd.concat([pd.read_csv(p, dtype=IDS) for p in parts], ignore_index=True)


def load_concordant(sub: str) -> pd.DataFrame:
    """Detections restricted to cells where both polarities agree.

    Polarity is not direction: ``T01-T02`` and ``T02-T01`` are the same source
    pair driven with opposite current, so both belong to the same directional
    measurement. The concordance rule therefore applies *within* a source pair,
    exactly as it does for the undirected EC matrix, and direction still comes
    from which pair was stimulated versus which channel responded.

    A discordant cell is dropped as **not measured**, never recorded as absent --
    scoring polarity instability as "no response" would manufacture directional
    asymmetry out of measurement noise, which is precisely what C is testing for.
    """
    parts = sorted(COHORT.glob(f"sub-{sub}_run-*_polarity.csv"))
    if not parts:
        raise SystemExit(
            f"no cached polarity detections for sub-{sub}. "
            "Run scripts/03_hypothesis_B.py first."
        )
    df = pd.concat([pd.read_csv(p, dtype=IDS) for p in parts], ignore_index=True)
    df = df[df["reason"] != "stimulated_channel"]

    wide = df.pivot_table(index=["subject", "run", "pair", "target", "target_index"],
                          columns="polarity", values="detected", aggfunc="first")
    if not {"A", "B"} <= set(wide.columns):
        raise SystemExit(f"sub-{sub}: both polarities are required for concordant EC")
    both = wide.dropna(subset=["A", "B"])
    concordant = both[both["A"] == both["B"]].reset_index()

    amps = (df.groupby(["subject", "run", "pair", "target", "target_index"])
              .agg(n1_amplitude_uv=("n1_amplitude_uv", "mean"),
                   n1_latency_ms=("n1_latency_ms", "mean")).reset_index())
    out = concordant.merge(amps, on=["subject", "run", "pair", "target",
                                     "target_index"], how="left")
    out["detected"] = out["A"].astype(bool)
    out["source_a"] = out["pair"].str.split("-").str[0]
    out["source_b"] = out["pair"].str.split("-").str[1]
    out["site"] = out["pair"]
    out["polarity"] = "concordant"
    out["reason"] = ""
    return out.drop(columns=["A", "B"])


def source_purity_table(subjects, root) -> pd.DataFrame:
    """Stimulus-pair purity and bidirectional coverage. Uses no EC -- not blinded.

    Reproduces the audit's hypothesis-C denominators from the pipeline rather
    than trusting the audit script, so the two are cross-checked.
    """
    rows = []
    for sub in subjects:
        paths = find_runs(sub, root)[0]
        cmap = build_channel_map(paths, root)
        soz = cmap.soz_mask()
        sc = load_sc(sub, root)
        idx = {n: i for i, n in enumerate(cmap.node_names)}

        pooled = load_pooled(sub)
        pairs = sorted(pooled["pair"].unique())
        pure = impure = 0
        for pair in pairs:
            a, b = pair.split("-")
            if a not in idx or b not in idx:
                continue
            if bool(soz[idx[a]]) == bool(soz[idx[b]]):
                pure += 1
            else:
                impure += 1

        # Unilateral-SOZ measurable links: pure source pair -> target with the
        # opposite SOZ label, restricted to SC=1.
        uni = ctrl = 0
        for pair in pairs:
            a, b = pair.split("-")
            if a not in idx or b not in idx:
                continue
            ia, ib = idx[a], idx[b]
            if bool(soz[ia]) != bool(soz[ib]):
                continue
            src_soz = bool(soz[ia])
            for t, name in enumerate(cmap.node_names):
                if t in (ia, ib):
                    continue
                if not (sc[ia, t] == 1 or sc[ib, t] == 1):
                    continue
                if src_soz != bool(soz[t]):
                    uni += 1
                elif not src_soz and not soz[t]:
                    ctrl += 1

        rows.append({
            "subject": sub, "n_nodes": cmap.n_nodes,
            "n_stim_pairs": len(pairs), "n_pure_pairs": pure,
            "n_mixed_pairs": impure,
            "n_unilateral_soz_links": uni, "n_zero_soz_links": ctrl,
            "n_soz_nodes": int(soz.sum()),
        })
    return pd.DataFrame(rows)


def validate_machinery() -> dict:
    """Synthetic checks: recover a planted outflow bias, stay null under symmetry."""
    LOG.info("--- synthetic validation ---")
    rng = np.random.default_rng(0)

    def cohort(p_out, p_in, seed):
        r = np.random.default_rng(seed)
        rows = []
        for s in range(6):
            for u in range(40):
                rows += [
                    {"subject": f"S{s}", "pair": f"P{u}", "target": f"T{u}",
                     "source_pure": True, "source_soz": True, "target_soz": False,
                     "detected": r.random() < p_out},
                    {"subject": f"S{s}", "pair": f"P{u}", "target": f"T{u}",
                     "source_pure": True, "source_soz": False, "target_soz": True,
                     "detected": r.random() < p_in},
                ]
        return pd.DataFrame(rows)

    planted = hypothesis_c_test(cohort(0.80, 0.30, 1))
    null = hypothesis_c_test(cohort(0.50, 0.50, 2))
    LOG.info("planted outflow bias: proportion %.3f, p=%.2e (n=%d discordant)",
             planted["proportion_outflow"], planted["binomial_p"],
             planted["n_discordant"])
    LOG.info("symmetric null      : proportion %.3f, p=%.3f",
             null["proportion_outflow"], null["binomial_p"])

    impure = hypothesis_c_test(pd.DataFrame([
        {"subject": "S0", "pair": "P0", "target": "T0", "source_pure": False,
         "source_soz": None, "target_soz": False, "detected": True}]))
    LOG.info("mixed-source pairs excluded: %s", not impure.get("fitted"))

    return {
        "planted_proportion": planted["proportion_outflow"],
        "planted_p": planted["binomial_p"],
        "null_proportion": null["proportion_outflow"],
        "null_p": null["binomial_p"],
        "purity_rule_enforced": not impure.get("fitted"),
        "passed": (planted["binomial_p"] < 0.01 and null["binomial_p"] > 0.05
                   and not impure.get("fitted")),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--subjects", nargs="*", default=list(config.HYPOTHESIS_C_SUBJECTS))
    ap.add_argument("--ec-source", default="concordant",
                    choices=("concordant", "pooled"),
                    help="concordant is primary (the polarity gate failed); "
                         "pooled is sensitivity only")
    ap.add_argument("--go", action="store_true",
                    help="perform the single sanctioned confirmatory run")
    args = ap.parse_args()
    loader = load_concordant if args.ec_source == "concordant" else load_pooled

    root = dataset_root()
    LOG.info("=== HYPOTHESIS C ===")
    LOG.info("question  : does response asymmetry align with SOZ -> non-SOZ?")
    LOG.info("subjects  : %d (excluded: %s)", len(args.subjects),
             ", ".join(config.HYPOTHESIS_C_EXCLUDED))
    LOG.info("source    : stimulus PAIR, pure pairs only (both contacts same SOZ label)")
    LOG.info("EC source : %s, recomputed from raw SPES -- the published EC is "
             "symmetrised and cannot answer this", args.ec_source)

    purity = source_purity_table(args.subjects, root)
    write_table(purity, RESULTS / "05_hypothesis_C_denominators.csv")

    LOG.info("")
    LOG.info("=== DENOMINATORS (protocol x SOZ only -- not blinded) ===")
    LOG.info("%-8s %10s %7s %7s %14s %12s", "subject", "stim pairs", "pure",
             "mixed", "unilat. links", "0-SOZ links")
    for _, r in purity.iterrows():
        LOG.info("%-8s %10d %7d %7d %14d %12d", r["subject"], r["n_stim_pairs"],
                 r["n_pure_pairs"], r["n_mixed_pairs"],
                 r["n_unilateral_soz_links"], r["n_zero_soz_links"])
    LOG.info("%-8s %10d %7d %7d %14d %12d", "TOTAL", purity["n_stim_pairs"].sum(),
             purity["n_pure_pairs"].sum(), purity["n_mixed_pairs"].sum(),
             purity["n_unilateral_soz_links"].sum(),
             purity["n_zero_soz_links"].sum())

    validation = validate_machinery()

    if not args.go:
        LOG.info("")
        LOG.info("=" * 68)
        LOG.info("READY FOR HYPOTHESIS C CONFIRMATORY RUN")
        LOG.info("=" * 68)
        LOG.info("inputs loaded and checked       : %d subjects", len(purity))
        LOG.info("machinery validated on synthetic: %s",
                 "PASS" if validation["passed"] else "FAIL")
        LOG.info("directional asymmetry           : NOT COMPUTED (blinded)")
        LOG.info("")
        LOG.info("Hypothesis C is downstream of A. To execute:")
        LOG.info("    python scripts/05_hypothesis_C.py --go")
        write_json({"provenance": provenance({"script": "05_hypothesis_C",
                                              "mode": "dry_run"}),
                    "status": "READY FOR HYPOTHESIS C CONFIRMATORY RUN",
                    "subjects": args.subjects,
                    "denominators": purity.to_dict("records"),
                    "synthetic_validation": validation,
                    "confirmatory_executed": False},
                   RESULTS / "05_hypothesis_C_readiness.json")
        return 0

    # ---------------------------------------------------------- CONFIRMATORY --
    LOG.warning("")
    LOG.warning("*** CONFIRMATORY RUN -- executing once, result is final ***")
    from streef.statistics import build_directional_table

    parts = []
    for sub in args.subjects:
        paths = find_runs(sub, root)[0]
        cmap = build_channel_map(paths, root)
        parts.append(build_directional_table(loader(sub), cmap,
                                             load_sc(sub, root), cmap.soz_mask()))
    directional = pd.concat(parts, ignore_index=True)
    directional["real_data"] = True

    result = hypothesis_c_test(directional, unblind=True)
    LOG.warning("discordant pairs %d | outflow %d (%.3f) | p=%.5f",
                result.get("n_discordant", 0), result.get("n_outflow", 0),
                result.get("proportion_outflow", float("nan")),
                result.get("binomial_p", float("nan")))

    tag = args.ec_source
    write_table(directional, RESULTS / f"05_hypothesis_C_directional_{tag}.csv")
    write_json({"provenance": provenance({"script": "05_hypothesis_C",
                                          "mode": "CONFIRMATORY"}),
                "role": ("PRIMARY CONFIRMATORY" if tag == "concordant"
                         else "SENSITIVITY (pooled EC)"),
                "ec_source": tag,
                "result": result, "confirmatory_executed": True,
                "interpretation_boundary": (
                    "Positive means: SPES-derived directional response asymmetry "
                    "aligns with the SOZ -> non-SOZ orientation. It does NOT mean "
                    "seizures flow outward from the SOZ.")},
               RESULTS / f"05_hypothesis_C_CONFIRMATORY_{tag}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
