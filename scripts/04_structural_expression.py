#!/usr/bin/env python
"""Stages 2 and 3 — is a structural connection electrically expressed?

**Stage 2 (primary).** ``P(EC=1 | SC=1) > P(EC=1 | SC=0)?`` Computed per patient,
then counted across patients. 13 patients, so 13 observations and a sign test --
no SOZ label is needed, which is why all 13 contribute rather than 11.

**Stage 3 (Jeong-focused).** The same comparison restricted to SOZ ↔ non-SOZ
relationships: *is an electrode that DWI links to the SOZ more often
electrophysiologically connected to it than one DWI does not link?* That is the
operational assumption behind defining a seizure network structurally.

Then the step that makes Stage 3 mean something: **compare Δ at the SOZ boundary
against Δ everywhere else.** Δ_SOZ alone says structure predicts function near
the SOZ; only the comparison says whether the SOZ is special.

Distance is not a footnote here. SC=1 pairs sit closer together than SC=0 pairs
and evoked responses fall off steeply with distance, so the stratified table is
reported as a primary result.

Usage::

    python scripts/04_structural_expression.py [--ec-source published|recomputed]
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from _bootstrap import FIGURES, RESULTS, provenance, setup_logging, write_json, write_table

from streef import config, expression
from streef.channel_mapping import build_channel_map, load_sc
from streef.io import dataset_root, find_runs

LOG = setup_logging("04_structural_expression")
COHORT = RESULTS / "cohort"


def load_pairs(subjects, root, ec_source: str) -> pd.DataFrame:
    """Assemble the per-pair table for every subject.

    ``published`` uses the authors' curated EC -- the same input Stage 0
    reproduces, so Stages 0 and 2 rest on identical data. ``recomputed`` uses the
    EC our own raw pipeline derived, which is the independent replication.
    """
    parts = []
    for sub in subjects:
        cmap = build_channel_map(find_runs(sub, root)[0], root)
        sc = load_sc(sub, root)
        if ec_source == "published":
            ec = np.asarray(cmap.notes["ec_published"])
        else:
            path = COHORT / f"sub-{sub}_ec_concordant.csv"
            if not path.is_file():
                raise SystemExit(f"missing {path}; run scripts/03_measurement_qc.py")
            ec = np.atleast_2d(np.loadtxt(path, delimiter=",", dtype=int))
        parts.append(expression.pair_table(sc, ec, cmap.soz_mask(),
                                           cmap.coordinates(), cmap.node_names, sub))
    return pd.concat(parts, ignore_index=True)


def _report(name: str, deltas: pd.DataFrame, summary: dict) -> None:
    LOG.info("")
    LOG.info("=== %s ===", name)
    LOG.info("%-5s %8s %8s %10s %10s %9s", "sub", "n SC=0", "n SC=1",
             "EC|SC=0", "EC|SC=1", "delta")
    for _, r in deltas.iterrows():
        if np.isnan(r["delta"]):
            LOG.info("%-5s %8d %8d %10s %10s %9s", r["subject"], r["n_sc0"],
                     r["n_sc1"], "-", "-", "n/a")
            continue
        LOG.info("%-5s %8d %8d %10.3f %10.3f %+9.3f", r["subject"], r["n_sc0"],
                 r["n_sc1"], r["ec_rate_sc0"], r["ec_rate_sc1"], r["delta"])
    LOG.info("")
    LOG.info("patients with delta > 0 : %d/%d", summary["n_positive"],
             summary["n_patients"])
    LOG.info("median delta            : %+.3f  (IQR %+.3f to %+.3f)",
             summary["median_delta"], *summary["iqr_delta"])
    LOG.info("range                   : %+.3f to %+.3f", summary["min_delta"],
             summary["max_delta"])
    LOG.info("sign test               : p = %.5f", summary["sign_test_p"])
    if "wilcoxon_p" in summary:
        LOG.info("Wilcoxon                : p = %.5f", summary["wilcoxon_p"])
    if "delta_vs_n" in summary:
        LOG.info("delta vs n(SC=1)        : Spearman rho = %+.3f (p = %.3f)",
                 summary["delta_vs_n"]["spearman_rho"], summary["delta_vs_n"]["p"])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ec-source", default="published",
                    choices=("published", "recomputed"))
    ap.add_argument("--subjects", nargs="*", default=list(config.ALL_SUBJECTS))
    args = ap.parse_args()
    root = dataset_root()

    LOG.info("=== STAGES 2 & 3: structural connection -> evoked response ===")
    LOG.info("EC source: %s", args.ec_source)

    pairs = load_pairs(args.subjects, root, args.ec_source)
    write_table(pairs, RESULTS / f"06_pairs_{args.ec_source}.csv")
    LOG.info("pairs: %d across %d patients", len(pairs), pairs["subject"].nunique())

    # ------------------------------------------------------------- STAGE 2 --
    d2 = expression.patient_delta(pairs)
    s2 = expression.summarise_deltas(d2)
    _report("STAGE 2  P(EC=1|SC=1) vs P(EC=1|SC=0)   all pairs", d2, s2)
    write_table(d2, RESULTS / f"06_stage2_patient_delta_{args.ec_source}.csv")

    LOG.info("")
    LOG.info("--- distance stratification (the other half of the story) ---")
    strat = expression.distance_stratified(pairs)
    LOG.info("%-14s %8s %8s %10s %10s %10s %14s", "band (mm)", "n SC=1", "n SC=0",
             "EC|SC=1", "EC|SC=0", "delta", "patients +/n")
    for _, r in strat.iterrows():
        LOG.info("%-14s %8d %8d %10.3f %10.3f %+10.3f %14s", r["band"],
                 r["n_sc1"], r["n_sc0"], r["ec_rate_sc1"], r["ec_rate_sc0"],
                 r["delta_pooled"],
                 f"{r['n_patients_positive']}/{r['n_patients_evaluable']}")
    write_table(strat, RESULTS / f"06_stage2_distance_{args.ec_source}.csv")

    med1 = pairs.loc[pairs["sc"] == 1, "distance_mm"].median()
    med0 = pairs.loc[pairs["sc"] == 0, "distance_mm"].median()
    LOG.info("median distance: SC=1 %.1f mm vs SC=0 %.1f mm (%+.1f mm)",
             med1, med0, med1 - med0)

    # ------------------------------------------------------------- STAGE 3 --
    soz_subjects = [s for s in args.subjects if s not in config.SOZ_NOT_LOCALISED]
    soz_pairs = pairs[pairs["subject"].isin(soz_subjects)]
    d3 = expression.patient_delta(soz_pairs, subset="boundary")
    s3 = expression.summarise_deltas(d3)
    _report("STAGE 3  same comparison within SOZ <-> non-SOZ relationships", d3, s3)
    write_table(d3, RESULTS / f"06_stage3_patient_delta_{args.ec_source}.csv")

    strat3 = expression.distance_stratified(soz_pairs, subset="boundary")
    LOG.info("")
    LOG.info("--- distance stratification, SOZ boundary only ---")
    for _, r in strat3.iterrows():
        LOG.info("%-14s %8d %8d %10.3f %10.3f %+10.3f", r["band"], r["n_sc1"],
                 r["n_sc0"], r["ec_rate_sc1"], r["ec_rate_sc0"], r["delta_pooled"])
    write_table(strat3, RESULTS / f"06_stage3_distance_{args.ec_source}.csv")

    # ------------------------------------ is the SOZ boundary special? ------
    cmp = expression.compare_subsets(soz_pairs, a="boundary", b=None)
    LOG.info("")
    LOG.info("=== IS THE SOZ BOUNDARY SPECIAL?  (the Jeong question) ===")
    if cmp.get("available"):
        LOG.info("median delta at SOZ boundary : %+.3f", cmp["median_delta_a"])
        LOG.info("median delta over all pairs  : %+.3f", cmp["median_delta_b"])
        LOG.info("median paired difference     : %+.3f", cmp["median_difference"])
        LOG.info("patients where SOZ > overall : %d/%d", cmp["n_a_greater"],
                 cmp["n_patients"])
        LOG.info("sign test                    : p = %.4f", cmp["sign_test_p"])
        if "wilcoxon_p" in cmp:
            LOG.info("Wilcoxon                     : p = %.4f", cmp["wilcoxon_p"])
        write_table(cmp["table"], RESULTS / f"06_stage3_vs_all_{args.ec_source}.csv")

    figs = _figures(d2, strat, d3, cmp, pairs, FIGURES / "stage23", args.ec_source)
    LOG.info("")
    for f in figs:
        LOG.info("figure: %s", f)

    write_json({"provenance": provenance({"script": "04_structural_expression",
                                          "ec_source": args.ec_source}),
                "stage2": {"summary": s2,
                           "median_distance_sc1_mm": float(med1),
                           "median_distance_sc0_mm": float(med0),
                           "distance_bands": strat.to_dict("records")},
                "stage3": {"summary": s3,
                           "distance_bands": strat3.to_dict("records")},
                "soz_vs_overall": {k: v for k, v in cmp.items() if k != "table"},
                "figures": [str(f) for f in figs]},
               RESULTS / f"04_structural_expression_{args.ec_source}.json")
    return 0


def _figures(d2, strat, d3, cmp, pairs, outdir, tag):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir.mkdir(parents=True, exist_ok=True)
    out = []

    # ---- Figure 3: the primary result -------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))

    d = d2.dropna(subset=["delta"]).sort_values("delta")
    for _, r in d.iterrows():
        axes[0].plot([0, 1], [r["ec_rate_sc0"], r["ec_rate_sc1"]], "-o", ms=4,
                     lw=1.1, color="#2980b9" if r["delta"] > 0 else "#c0392b",
                     alpha=0.8)
        axes[0].annotate(r["subject"], (1.02, r["ec_rate_sc1"]), fontsize=6,
                         va="center")
    axes[0].set_xticks([0, 1])
    axes[0].set_xticklabels(["SC = 0", "SC = 1"])
    axes[0].set_xlim(-0.15, 1.25)
    axes[0].set_ylabel("P(EC = 1)")
    axes[0].set_title(f"每 patient: {int((d['delta']>0).sum())}/{len(d)} increase"
                      .replace("每", "per"))

    bands = strat.dropna(subset=["delta_pooled"])
    xb = np.arange(len(bands))
    axes[1].bar(xb - 0.2, bands["ec_rate_sc1"], 0.4, label="SC = 1", color="#2980b9")
    axes[1].bar(xb + 0.2, bands["ec_rate_sc0"], 0.4, label="SC = 0", color="#bdc3c7")
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels([b.replace("(", "").replace("]", "").replace(", ", "-")
                             for b in bands["band"]], fontsize=7, rotation=20)
    axes[1].set_xlabel("inter-electrode distance (mm)")
    axes[1].set_ylabel("P(EC = 1)")
    axes[1].set_title("distance-matched")
    axes[1].legend(fontsize=8, frameon=False)

    axes[2].scatter(d2["n_sc1"], d2["delta"], s=45, color="#8e44ad")
    for _, r in d2.dropna(subset=["delta"]).iterrows():
        axes[2].annotate(r["subject"], (r["n_sc1"], r["delta"]), fontsize=6,
                         xytext=(3, 3), textcoords="offset points")
    axes[2].axhline(0, color="k", lw=0.8)
    axes[2].set_xscale("log")
    axes[2].set_xlabel("number of SC = 1 pairs (log)")
    axes[2].set_ylabel("delta")
    axes[2].set_title("effect size vs sampling")

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    p = outdir / f"fig3_primary_{tag}.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    out.append(p)

    # ---- Figure 4: the Jeong-focused result -------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))

    d = d3.dropna(subset=["delta"]).sort_values("delta")
    for _, r in d.iterrows():
        axes[0].plot([0, 1], [r["ec_rate_sc0"], r["ec_rate_sc1"]], "-o", ms=4,
                     lw=1.1, color="#e67e22", alpha=0.85)
        axes[0].annotate(r["subject"], (1.02, r["ec_rate_sc1"]), fontsize=6,
                         va="center")
    axes[0].set_xticks([0, 1])
    axes[0].set_xticklabels(["SC = 0", "SC = 1"])
    axes[0].set_xlim(-0.15, 1.25)
    axes[0].set_ylabel("P(EC = 1)")
    axes[0].set_title(f"SOZ ↔ non-SOZ only: {int((d['delta']>0).sum())}/{len(d)}")

    if cmp.get("available"):
        t = cmp["table"]
        axes[1].scatter(t["delta_b"], t["delta_a"], s=55, color="#16a085")
        for _, r in t.iterrows():
            axes[1].annotate(r["subject"], (r["delta_b"], r["delta_a"]), fontsize=6,
                             xytext=(3, 3), textcoords="offset points")
        lim = [min(t["delta_a"].min(), t["delta_b"].min()) - 0.05,
               max(t["delta_a"].max(), t["delta_b"].max()) + 0.05]
        axes[1].plot(lim, lim, "--", color="#7f8c8d", lw=1,
                     label="SOZ boundary = rest of brain")
        axes[1].set_xlim(lim)
        axes[1].set_ylim(lim)
        axes[1].set_xlabel("delta, all pairs")
        axes[1].set_ylabel("delta, SOZ boundary")
        axes[1].set_title("is the SOZ special?")
        axes[1].legend(fontsize=7, frameon=False)

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    p = outdir / f"fig4_soz_{tag}.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    out.append(p)
    return out


if __name__ == "__main__":
    raise SystemExit(main())
