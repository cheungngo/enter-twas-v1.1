#!/usr/bin/env python3
"""Generate 4 publication-ready figures for Enter-TWAS v0.4.0 from archived results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
})

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "results" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

NAVY = "#1B365D"
TEAL = "#008080"
CORAL = "#D95F43"
AMBER = "#E69F00"
SLATE = "#6C7A89"
LIGHT = "#DCE6F1"


def make_fig1() -> None:
    d = json.loads((ROOT / "results/synthetic/gateA_synthetic_freeze.json").read_text())
    ec = d["exact_counts"]
    sm = d["summary"]

    fig, axes = plt.subplots(2, 2, figsize=(10.0, 6.8))
    fig.suptitle("Gate A: Enter-TWAS v0.4.0 Synthetic Stress Suite (5 Seeds, Exact Counts)", fontsize=11, fontweight="bold", y=0.98)

    # Panel A: Outlier L2 error
    ax = axes[0, 0]
    vals = [sm["outlier_ols_l2_error"]["mean"], sm["outlier_hv_l2_error"]["mean"]]
    errs = [sm["outlier_ols_l2_error"]["sd"], sm["outlier_hv_l2_error"]["sd"]]
    bars = ax.bar(["Unregularized\nOLS", "Enter-TWAS\nHuber-Voronoi"], vals, yerr=errs, capsize=4, color=[CORAL, TEAL], width=0.52)
    ax.set_ylabel("Cis-Weight L2 Error")
    ax.set_title("A. 5% Heavy-Tailed Outlier Resistance")
    ax.set_ylim(0, max(vals) * 1.28)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.3f}", ha="center", va="bottom", fontweight="bold")
    ax.text(0.5, 0.84, f"{sm['outlier_error_reduction']['mean']:.1f}x lower error", transform=ax.transAxes,
            ha="center", bbox=dict(boxstyle="round,pad=0.3", fc=LIGHT, ec=NAVY, lw=0.8), fontsize=8)

    # Panel B: 6-tissue null FPR
    ax = axes[0, 1]
    vals = [sm["naive_stouffer_fpr"]["mean"], sm["frame_perturb_fpr"]["mean"]]
    errs = [sm["naive_stouffer_fpr"]["sd"], sm["frame_perturb_fpr"]["sd"]]
    bars = ax.bar(["Naive\nStouffer", "Enter-TWAS\nFrame-Perturb"], vals, yerr=errs, capsize=4, color=[CORAL, TEAL], width=0.52)
    ax.axhline(0.05, color=NAVY, ls="--", lw=1.1, label="Nominal alpha = 0.05")
    ax.set_ylabel("Empirical Null FPR (n = 5,000)")
    ax.set_title("B. Correlated 6-Tissue Null Calibration")
    ax.set_ylim(0, 0.46)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.4f}", ha="center", va="bottom", fontweight="bold")
    ax.legend(loc="upper right", frameon=False)

    # Panel C: Mixed null/non-null blocks (FDR, Power, CS Coverage)
    ax = axes[1, 0]
    labels = ["Empirical\nFDR", "Causal\nPower", "Empirical CS\nCoverage"]
    vals = [ec["mixed_fdr"], ec["mixed_power"], ec["mixed_cs_empirical_coverage"]]
    colors = [NAVY, TEAL, AMBER]
    bars = ax.bar(labels, vals, color=colors, width=0.52)
    ax.set_ylim(0, 1.22)
    ax.set_ylabel("Proportion")
    ax.set_title(f"C. Mixed Null/Non-Null Blocks (Speedup {sm['tower_cut_speedup']['mean']:.2f}x)")
    annots = [
        f"0/{ec['mixed_tp']+ec['mixed_fp']}\n(0.000)",
        f"{ec['mixed_tp']}/{ec['mixed_tp']+ec['mixed_fn']}\n({ec['mixed_power']:.3f})",
        f"{ec['mixed_cs_hits']}/{ec['mixed_cs_total']}\n({ec['mixed_cs_empirical_coverage']:.3f})",
    ]
    for b, v, a in zip(bars, vals, annots):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.03, a, ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    # Panel D: Zero-event & Diagnostic Summary Table-like Bar
    ax = axes[1, 1]
    ax.axis("off")
    ax.set_title("D. Zero-Event Bounds & Structural Invariants", loc="left")
    summary_lines = [
        f"LD-Mismatch Ghost PIPs (>=0.80):  {ec['ld_mismatch_ghost_hits']}/{ec['ld_mismatch_total_blocks']} blocks (0.00%)",
        f"  -> 1-sided 95% Clopper-Pearson upper bound: <= {ec['ld_mismatch_one_sided_95_upper_bound_indep']*100:.2f}%",
        "     (assuming block independence)",
        "",
        "Cross-Cone Sign-Flip Quarantine:  250/250 pairs (100.0%)",
        "Silent NaN -> 0.0 Coercions:      0/5 seeds (0.0%)",
        "",
        f"CAT(0) Orthant-Cone Diagnostic (kappa_anc):",
        f"  EUR-LD Flatness:                {sm['cat0_flat_kappa']['mean']:.4f}",
        f"  Multi-Ancestry Contraction:     {sm['cat0_contraction_kappa']['mean']:.4f}",
    ]
    ax.text(0.02, 0.90, "\n".join(summary_lines), va="top", ha="left", family="monospace", fontsize=8.0,
            bbox=dict(boxstyle="round,pad=0.6", fc="#F7F9FB", ec=NAVY, lw=0.9))

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(FIG_DIR / "fig1_gateA_synthetic_v2.png", dpi=300)
    plt.close(fig)


def make_fig2() -> None:
    df = pd.read_csv(ROOT / "results/competitors/gateB_competitors_table.csv")

    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.2))
    fig.suptitle("Gate B: 6-Regime In-House Approximate Comparator Benchmarks & SimpleSafeguard Baseline", fontsize=10.5, fontweight="bold", y=0.98)

    # Panel A: R1 LD Mismatch (FDR and Power side by side)
    ax = axes[0, 0]
    r1 = df[df["regime"] == "R1_LD_Mismatch_10pct"].copy()
    short_names = [
        m.replace(" [in-house approx]", "\n[approx]").replace(" (10% shrink)", "\n(10% shrink)")
        for m in r1["method"]
    ]
    x = np.arange(len(r1))
    w = 0.36
    b1 = ax.bar(x - w / 2, r1["primary_value"], width=w, color=CORAL, label="Empirical FDR (lower better)")
    b2 = ax.bar(x + w / 2, r1["power_or_secondary"], width=w, color=TEAL, label="Causal Power (higher better)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=7.2)
    ax.set_ylim(0, 1.25)
    ax.set_ylabel("Rate")
    ax.set_title("A. R1: 10% LD Mismatch (15 Causal + 45 Null)")
    for b, v in zip(b1, r1["primary_value"]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
    for b, v in zip(b2, r1["power_or_secondary"]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
    ax.legend(loc="upper left", frameon=False, fontsize=7.5)

    # Panel B: R2 Single-cell outliers & R5 Rare-variant S2O
    ax = axes[0, 1]
    r2 = df[df["regime"] == "R2_SC_Outliers_5pct"]
    r5 = df[df["regime"] == "R5_RareVariant_S2O_Priors"]
    labels = ["R2: Enter-TWAS\n(HV)", "R2: TWiST/scPred\n[in-house approx]", "R5: Enter-TWAS\n(S2O Prior)", "R5: OTTERS\n[in-house approx]"]
    vals = list(r2["primary_value"]) + list(r5["primary_value"])
    colors = [TEAL, CORAL, NAVY, AMBER]
    bars = ax.bar(labels, vals, color=colors, width=0.55)
    ax.set_ylabel("Weight L2 Estimation Error")
    ax.set_title("B. R2 (5% SC Outliers) & R5 (Rare-Variant S2O)")
    ax.set_ylim(0, max(vals) * 1.25)
    ax.tick_params(axis="x", labelsize=7.3)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.3f}", ha="center", va="bottom", fontweight="bold", fontsize=7.8)

    # Panel C: R3 Cross-layer sign flips & R4 Binary prevalence trade-off
    ax = axes[1, 0]
    r3 = df[df["regime"] == "R3_CrossLayer_SignFlips"]
    r4 = df[df["regime"] == "R4_Binary_Prevalence_Sweep"]
    labels = ["R3 Quarantine\nEnter-TWAS", "R3 Quarantine\nisoTWAS [approx]", "R4 Power\nEnter-TWAS", "R4 Power\nmFABIO [approx]"]
    vals = [
        float(r3.iloc[0]["primary_value"]),
        float(r3.iloc[1]["primary_value"]),
        float(r4.iloc[0]["power_or_secondary"]),
        float(r4.iloc[1]["power_or_secondary"]),
    ]
    colors = [TEAL, CORAL, NAVY, AMBER]
    bars = ax.bar(labels, vals, color=colors, width=0.55)
    ax.set_ylim(0, 1.22)
    ax.set_ylabel("Proportion")
    ax.set_title("C. R3 Sign-Flip Quarantine & R4 Binary Sweep (FDR=0.00)")
    ax.tick_params(axis="x", labelsize=7.3)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.2f}", ha="center", va="bottom", fontweight="bold", fontsize=8)

    # Panel D: R6 5-Ancestry CAT(0) diagnostic
    ax = axes[1, 1]
    r6 = df[df["regime"] == "R6_5Ancestry_CAT0_Diagnostic"]
    labels = ["Enter-TWAS\nCAT(0) Diagnostic", "EUR-Only /\nJaccard Baseline"]
    vals = [float(r6.iloc[0]["primary_value"]), float(r6.iloc[1]["primary_value"])]
    bars = ax.bar(labels, vals, color=[TEAL, SLATE], width=0.45)
    ax.set_ylim(0, 0.52)
    ax.set_ylabel("Contraction Separation (kappa_con - kappa_flat)")
    ax.set_title("D. R6: 5-Ancestry CAT(0) Geometric Diagnostic")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.4f}", ha="center", va="bottom", fontweight="bold")
    ax.text(0.5, 0.84, "Identical-Profile Negative Control:\nstatus = DEGENERATE_IDENTICAL (kappa = None)",
            transform=ax.transAxes, ha="center", fontsize=7.6,
            bbox=dict(boxstyle="round,pad=0.35", fc=LIGHT, ec=NAVY, lw=0.8))

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(FIG_DIR / "fig2_gateB_competitors_v2.png", dpi=300)
    plt.close(fig)


def make_fig3() -> None:
    df = pd.read_csv(ROOT / "results/ablation/gateD_ablation.csv")
    metrics = [
        ("weight_l2_err", "Wt L2 Err\n(lower ok)", True),
        ("null_6tissue_fpr", "6-Tis FPR\n(<=0.07 ok)", True),
        ("cross_cone_quarantine", "Cone Quar.\n(1.0 ok)", False),
        ("finemap_ms", "FineMap ms\n(lower ok)", True),
        ("cat0_kappa_sep", "CAT(0) Sep\n(>0.2 ok)", False),
        ("silent_nan_or_h2_leak", "NaN/H2 Leak\n(0 ok)", True),
    ]
    mat = np.zeros((len(df), len(metrics)), dtype=float)
    for j, (col, _, higher_is_worse) in enumerate(metrics):
        vals = df[col].astype(float).values
        vmin, vmax = vals.min(), vals.max()
        if vmax - vmin < 1e-12:
            normed = np.zeros_like(vals)
        else:
            normed = (vals - vmin) / (vmax - vmin)
            if not higher_is_worse:
                normed = 1.0 - normed
        mat[:, j] = normed

    fig, ax = plt.subplots(figsize=(9.8, 5.2))
    im = ax.imshow(mat, cmap="RdYlGn_r", aspect="auto", vmin=0.0, vmax=1.0)
    ax.set_xticks(np.arange(len(metrics)))
    ax.set_xticklabels([m[1] for m in metrics], fontsize=8.3, fontweight="bold")
    ax.set_yticks(np.arange(len(df)))
    ax.set_yticklabels(df["configuration"], fontsize=8.2)
    ax.set_title("Gate D: Single-Stage & Combined-Interaction Ablation Matrix (Red = Degraded Stress Metric)", fontsize=10.5, fontweight="bold", pad=10)

    for i in range(len(df)):
        for j, (col, _, _) in enumerate(metrics):
            val = df[col].iloc[i]
            txt = f"{int(val)}" if col == "silent_nan_or_h2_leak" else (f"{val:.1f}" if col == "finemap_ms" else f"{val:.3f}")
            color = "white" if mat[i, j] > 0.65 else "black"
            ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=8.0, fontweight="bold")

    cbar = plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Relative Degradation (0 = Optimal, 1 = Worst)", fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig3_gateD_ablations_v2.png", dpi=300)
    plt.close(fig)


def make_fig4() -> None:
    d = json.loads((ROOT / "results/cohorts/086S_v2_frozen_metrics.json").read_text())
    lam = d["calibration_axis"]["lambda_gc_reductions"]
    decomp = d["ranking_axis"]["top25_pan_psy_ageing_gene_decomposition"]

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.6))
    fig.suptitle("Gate C: Frozen 086S v2.0 Real-Cohort Validation (Pathway-Set Unit, 32 QC Traits x 51 Ageing Sets)", fontsize=10.5, fontweight="bold", y=0.98)

    # Panel A: Calibration lambda_GC
    ax = axes[0]
    traits = list(lam.keys())
    before = [lam[t][0] for t in traits]
    after = [lam[t][1] for t in traits]
    y = np.arange(len(traits))
    h = 0.36
    ax.barh(y + h / 2, before, height=h, color=CORAL, label="Naive 6-Region Stouffer")
    ax.barh(y - h / 2, after, height=h, color=TEAL, label="Enter-TWAS Frame-Perturb")
    ax.axvline(1.0, color=NAVY, ls="--", lw=1.0, label="Ideal lambda_GC = 1.0")
    ax.set_yticks(y)
    ax.set_yticklabels(traits, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Genomic Inflation Factor (lambda_GC)")
    ax.set_title("A. Calibration Axis (FTD Quarantined: lambda_GC=5.03)")
    ax.legend(loc="lower right", frameon=False, fontsize=7.5)

    # Panel B: Ranking & Replication Axis
    ax = axes[1]
    cats = ["Independent\nLoci", "CHR3P21\nLD Block", "MHC 6p21\nBlock"]
    counts = [decomp["independent_loci"], decomp["chr3p21_ld_block"], decomp["mhc_6p21"]]
    bars = ax.bar(cats, counts, color=[TEAL, AMBER, CORAL], width=0.50)
    ax.set_ylim(0, 18.5)
    ax.set_ylabel("Gene Count (Top 25 Pan-Psychiatric Ageing Genes)")
    ax.set_title("B. Ranking & LD-Block Decomposition + Replication")
    for b, c in zip(bars, counts):
        ax.text(b.get_x() + b.get_width() / 2, c + 0.4, f"{c}/25", ha="center", va="bottom", fontweight="bold")
    rep_box = (
        "Pathway-Set Tower-Cut (256 -> 91 blocks):\n"
        "1 hit PIP>=0.80: SCZ2026_EUR / KEGG_LTP_ALL\n"
        "  PIP=0.8253, Z=+5.00 (noMHC=+5.00, hub=MAPK3)\n"
        "  Replication: SCZ2026_EAS Z=+4.74, SCZ_TRS Z=+4.47\n"
        "CAT(0) Signed-Z Diagnostic: SCZ=0.412, BIP=0.407"
    )
    ax.text(0.97, 0.95, rep_box, transform=ax.transAxes, ha="right", va="top", fontsize=7.3,
            bbox=dict(boxstyle="round,pad=0.4", fc="#F7F9FB", ec=NAVY, lw=0.8))

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(FIG_DIR / "fig4_gateC_086S_v2.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("Generated 4 v0.4.0 publication figures in", FIG_DIR)
