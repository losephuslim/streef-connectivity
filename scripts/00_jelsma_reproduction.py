#!/usr/bin/env python
"""Stage 0 — reproduce Jelsma et al. 2025 from the published derivatives.

No raw signal is touched. This reads the SC and EC matrices the authors
published and recomputes their headline numbers. If these do not land, nothing
downstream is trustworthy, so this runs first and its targets are explicit:

===========================================  ==========================
median Jaccard index                         0.25  (IQR 0.20–0.29)
median expected Jaccard index                0.1   (IQR 0.07–0.17)
SC–EC degree correlation positive            9 / 13 patients
group model (degree + node proximity)        β = 0.13, CI [0.04, 0.21],
                                             t(852) = 2.79, p = 0.0054
SOZ and VEA as predictors                    not significant
===========================================  ==========================

Source: Jelsma, Zijlmans, Heijink, Hoefnagels, Raemaekers, Otte, van Klink &
van Blooijs (2025), *NeuroImage: Reports* 5(3):100274.

Usage::

    python scripts/00_jelsma_reproduction.py
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from _bootstrap import FIGURES, RESULTS, provenance, setup_logging, write_json, write_table

from streef import config, network
from streef.channel_mapping import build_channel_map, load_sc
from streef.io import dataset_root, find_runs

LOG = setup_logging("00_jelsma_reproduction")

TARGETS = {
    "median_jaccard": 0.25,
    "median_jaccard_iqr": [0.20, 0.29],
    "median_expected_jaccard": 0.1,
    "median_expected_jaccard_iqr": [0.07, 0.17],
    "n_degree_positive": 9,
    "n_patients": 13,
    "group_beta": 0.13,
    "group_ci95": [0.04, 0.21],
    "group_t": 2.79,
    "group_df": 852,
    "group_p": 0.0054,
}


def load_vea(subject: str, root) -> np.ndarray | None:
    """Volume of the electrode contact area, a covariate in the paper's model."""
    from scipy.io import loadmat

    sub = f"sub-STREEF{subject}"
    path = root / "derivatives" / sub / f"{sub}_ses-1_Structural_Connectivity.mat"
    mat = loadmat(path, squeeze_me=True)
    return np.atleast_1d(np.asarray(mat["VEA"], dtype=float)) if "VEA" in mat else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--subjects", nargs="*", default=list(config.ALL_SUBJECTS))
    args = ap.parse_args()
    root = dataset_root()

    LOG.info("=== STAGE 0: reproducing Jelsma et al. 2025 ===")
    LOG.info("input: published SC/EC derivatives only -- no raw signal")

    sim_rows, tables, corr_rows = [], [], []
    for sub in args.subjects:
        cmap = build_channel_map(find_runs(sub, root)[0], root)
        sc = load_sc(sub, root)
        ec = np.asarray(cmap.notes["ec_published"])

        sim = network.jaccard_index(sc, ec)
        sim.update({"subject": sub, "modality": cmap.modality,
                    "ratio_sc_ec": network.ratio_sc_ec(sc, ec)})
        sim_rows.append(sim)

        t = network.topology_table(sc, ec, cmap.node_names, sub,
                                   soz=cmap.soz_mask(), xyz=cmap.coordinates(),
                                   vea=load_vea(sub, root))
        tables.append(t)
        for metric in ("degree", "betweenness"):
            c = network.topology_correlation(t, metric)
            c["subject"] = sub
            corr_rows.append(c)

    sim = pd.DataFrame(sim_rows)
    corr = pd.DataFrame(corr_rows)
    topo = pd.concat(tables, ignore_index=True)
    write_table(sim, RESULTS / "00_intermodal_similarity.csv")
    write_table(corr, RESULTS / "00_topology_correlations.csv")
    write_table(topo, RESULTS / "00_topology_nodes.csv")

    # ------------------------------------------------------ inter-modal ------
    LOG.info("")
    LOG.info("=== INTER-MODAL SIMILARITY ===")
    LOG.info("%-5s %-6s %7s %9s %9s %10s %8s", "sub", "mod", "nodes", "d(SC)",
             "d(EC)", "Jaccard", "expected")
    for _, r in sim.iterrows():
        LOG.info("%-5s %-6s %7d %9.3f %9.3f %10.3f %8.3f", r["subject"],
                 r["modality"], r["n_nodes"], r["density_sc"], r["density_ec"],
                 r["jaccard"], r["expected_jaccard"])

    ji = sim["jaccard"]
    ej = sim["expected_jaccard"]
    ej_code = sim["expected_jaccard_code_convention"]
    LOG.info("")
    LOG.info("median Jaccard          %.3f  (IQR %.3f-%.3f)   target %.2f (%.2f-%.2f)",
             ji.median(), ji.quantile(.25), ji.quantile(.75),
             TARGETS["median_jaccard"], *TARGETS["median_jaccard_iqr"])
    LOG.info("median expected [paper] %.3f  (IQR %.3f-%.3f)   target %.2f (%.2f-%.2f)",
             ej.median(), ej.quantile(.25), ej.quantile(.75),
             TARGETS["median_expected_jaccard"], *TARGETS["median_expected_jaccard_iqr"])
    LOG.info("median expected [code]  %.3f  (N*N density convention)", ej_code.median())
    LOG.info("Jaccard exceeds chance in %d/%d patients", int((ji > ej).sum()), len(ji))

    # -------------------------------------------------------- topology ------
    LOG.info("")
    LOG.info("=== NETWORK TOPOLOGY (Spearman, per patient) ===")
    LOG.info("%-5s %10s %10s %12s %10s", "sub", "rho(deg)", "p", "rho(betw)", "p")
    for sub in args.subjects:
        d = corr[(corr["subject"] == sub) & (corr["metric"] == "degree")].iloc[0]
        b = corr[(corr["subject"] == sub) & (corr["metric"] == "betweenness")].iloc[0]
        LOG.info("%-5s %10.3f %10.4f %12.3f %10.4f", sub, d["rho"], d["p"],
                 b["rho"], b["p"])

    deg = corr[corr["metric"] == "degree"]
    bet = corr[corr["metric"] == "betweenness"]
    n_deg_pos = int(((deg["rho"] > 0) & (deg["p"] < 0.05)).sum())
    n_bet_pos = int(((bet["rho"] > 0) & (bet["p"] < 0.05)).sum())
    LOG.info("")
    LOG.info("degree      : significant positive in %d/%d   target %d/%d",
             n_deg_pos, len(deg), TARGETS["n_degree_positive"], TARGETS["n_patients"])
    LOG.info("betweenness : significant positive in %d/%d   (paper: not consistent)",
             n_bet_pos, len(bet))

    # ----------------------------------------------------- group model ------
    LOG.info("")
    LOG.info("=== GROUP MULTILEVEL MODEL (degree ~ EC degree + proximity) ===")
    model = network.group_multilevel(tables, "degree", ("node_proximity",))
    if model.get("fitted"):
        LOG.info("nodes %d, patients %d, ICC %.3f", model["n_nodes"],
                 model["n_subjects"], model["icc"])
        LOG.info("beta(degree_ec) %.4f  CI95 [%.4f, %.4f]  t=%.3f  p=%.4f",
                 model["beta"], *model["ci95"], model["t"], model["p"])
        LOG.info("target          %.2f  CI95 [%.2f, %.2f]  t=%.2f  p=%.4f  (df %d)",
                 TARGETS["group_beta"], *TARGETS["group_ci95"], TARGETS["group_t"],
                 TARGETS["group_p"], TARGETS["group_df"])

    LOG.info("")
    LOG.info("=== SOZ AND VEA AS PREDICTORS (paper: neither significant) ===")
    extended = network.group_multilevel(tables, "degree",
                                        ("node_proximity", "soz", "vea"))
    if extended.get("fitted"):
        for term in ("degree_ec", "node_proximity", "soz[T.True]", "soz", "vea"):
            if term in extended["params"]:
                LOG.info("  %-16s beta %+.4f   p = %.4f", term,
                         extended["params"][term], extended["pvalues"][term])

    fig = _figure(sim, corr, topo, FIGURES / "stage0")
    LOG.info("")
    LOG.info("figure: %s", fig)

    write_json({"provenance": provenance({"script": "00_jelsma_reproduction"}),
                "targets": TARGETS,
                "observed": {
                    "median_jaccard": float(ji.median()),
                    "iqr_jaccard": [float(ji.quantile(.25)), float(ji.quantile(.75))],
                    "median_expected_jaccard_paper": float(ej.median()),
                    "median_expected_jaccard_code": float(ej_code.median()),
                    "n_jaccard_above_chance": int((ji > ej).sum()),
                    "n_degree_positive_significant": n_deg_pos,
                    "n_betweenness_positive_significant": n_bet_pos,
                    "group_model": {k: v for k, v in model.items()
                                    if k not in ("params", "pvalues")},
                    "group_model_with_soz_vea": {
                        k: v for k, v in extended.items() if k in
                        ("fitted", "params", "pvalues", "n_nodes", "n_subjects")},
                },
                "figure": str(fig)},
               RESULTS / "00_jelsma_reproduction.json")
    return 0


def _figure(sim, corr, topo, outdir):
    """Figure 1 — SC/EC overlap and topology agreement."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))

    x = np.arange(len(sim))
    axes[0].scatter(x, sim["jaccard"], s=70, color="#e67e22", label="observed")
    axes[0].scatter(x, sim["expected_jaccard"], s=90, marker="_",
                    color="#7f8c8d", label="expected by chance")
    axes[0].axhline(0.25, ls="--", lw=0.9, color="#2980b9",
                    label="paper median 0.25")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(sim["subject"], fontsize=7)
    axes[0].set_ylim(0, 1)
    axes[0].set_xlabel("patient")
    axes[0].set_ylabel("Jaccard index")
    axes[0].set_title("SC ∩ EC overlap vs chance")
    axes[0].legend(fontsize=7, frameon=False)

    deg = corr[corr["metric"] == "degree"]
    bet = corr[corr["metric"] == "betweenness"]
    w = 0.4
    axes[1].bar(x - w / 2, deg["rho"], w, label="degree", color="#2980b9")
    axes[1].bar(x + w / 2, bet["rho"], w, label="betweenness", color="#95a5a6")
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(deg["subject"], fontsize=7)
    axes[1].set_ylabel("Spearman ρ (SC vs EC)")
    axes[1].set_title("topology agreement")
    axes[1].legend(fontsize=7, frameon=False)

    axes[2].scatter(topo["degree_ec"], topo["degree_sc"], s=6, alpha=0.25,
                    color="#8e44ad")
    axes[2].set_xlabel("EC degree (node)")
    axes[2].set_ylabel("SC degree (node)")
    axes[2].set_title(f"all nodes (n={len(topo)})")

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path = outdir / "fig1_jelsma_reproduction.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


if __name__ == "__main__":
    raise SystemExit(main())
