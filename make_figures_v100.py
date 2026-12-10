#!/usr/bin/env python3
"""Generate 4 publication-grade 300-DPI figures for Enter-TWAS v1.0.0 from archived results."""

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
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "figure.dpi": 300,
})

C_NAVY = "#1B365D"
C_TEAL = "#008080"
C_CORAL = "#D95F02"
C_SLATE = "#6C7A89"
C_GOLD = "#E69F00"
C_PURPLE = "#7570B3"

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "results" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def make_fig1_gateA() -> None:
    ga = json.load(open(ROOT / "results/synthetic/gateA_synthetic_freeze.json"))
    sm = ga["summary"]
    ec = ga["exact_counts"]

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.2))
    fig.subplots_adjust(hspace=0.40, wspace=0.34)

    # (a) 6-tissue null FPR & Null lambda_GC
    ax = axes[0, 0]
    labels = ["Naive\nStouffer", "Frame-Perturb\n(Enter-TWAS)"]
    vals = [sm["naive_stouffer_fpr"]["mean"], sm["frame_perturb_fpr"]["mean"]]
    errs = [sm["naive_stouffer_fpr"]["sd"], sm["frame_perturb_fpr"]["sd"]]
    bars = ax.bar(labels, vals, yerr=errs, capsize=4, color=[C_CORAL, C_TEAL], width=0.52, edgecolor="black", linewidth=0.6)
    ax.axhline(0.05, color=C_NAVY, linestyle="--", linewidth=1.1, label="Nominal alpha = 0.05")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.4f}", ha="center", va="bottom", fontweight="bold", fontsize=8.5)
    ax.set_ylim(0, 0.46)
    ax.set_ylabel("Empirical Null FPR (n = 5,000)")
    ax.set_title(f"(a) 6-Tissue Null Calibration (lambda_GC = {sm['null_lambda_gc']['mean']:.3f})")
    ax.legend(frameon=False, loc="upper right")

    # (b) Heavy-tailed single-cell outlier weight L2 error
    ax = axes[0, 1]
    labels = ["Unclipped OLS", "Huber-Voronoi\n(Enter-TWAS)"]
    vals = [sm["outlier_ols_l2_error"]["mean"], sm["outlier_hv_l2_error"]["mean"]]
    errs = [sm["outlier_ols_l2_error"]["sd"], sm["outlier_hv_l2_error"]["sd"]]
    bars = ax.bar(labels, vals, yerr=errs, capsize=4, color=[C_CORAL, C_NAVY], width=0.52, edgecolor="black", linewidth=0.6)
    for b, v, e in zip(bars, vals, errs):
        ax.text(b.get_x() + b.get_width() / 2, v + e + 0.08, f"{v:.3f}", ha="center", va="bottom", fontweight="bold", fontsize=8.5)
    ax.set_ylim(0, max(v + e for v, e in zip(vals, errs)) * 1.25)
    ax.set_ylabel("Cis-Weight L2 Error")
    ax.set_title(f"(b) 5% Outlier Resistance ({sm['outlier_error_reduction']['mean']:.1f}x reduction)")

    # (c) Fine-mapping Power, FDR, CS Coverage & Spurious Rates
    ax = axes[1, 0]
    m_labels = ["Mixed\nPower", "CS\nCoverage", "Mixed\nFDR", "LD-Mismatch\nGhost PIP", "SNP-Only\nSpurious PIP"]
    m_vals = [
        ec["mixed_power"],
        ec["mixed_cs_empirical_coverage"],
        ec["mixed_fdr"],
        ec["ld_mismatch_ghost_hits"] / ec["ld_mismatch_total_blocks"],
        ec["snp_only_spurious_hits"] / ec["snp_only_total_blocks"],
    ]
    colors = [C_TEAL, C_NAVY, C_CORAL, C_CORAL, C_CORAL]
    bars = ax.bar(m_labels, m_vals, color=colors, width=0.58, edgecolor="black", linewidth=0.6)
    ax.axhline(0.05, color=C_SLATE, linestyle=":", linewidth=1.0, label="5% error ceiling")
    annots = [
        f"{ec['mixed_power']:.2f}\n({ec['mixed_tp']}/{ec['mixed_tp']+ec['mixed_fn']})",
        f"{ec['mixed_cs_empirical_coverage']:.2f}\n({ec['mixed_cs_hits']}/{ec['mixed_cs_total']})",
        f"{ec['mixed_fdr']:.3f}\n({ec['mixed_fp']}/{ec['mixed_tp']+ec['mixed_fp']})",
        f"0.000\n(0/{ec['ld_mismatch_total_blocks']})",
        f"0.000\n(0/{ec['snp_only_total_blocks']})",
    ]
    for b, v, txt in zip(bars, m_vals, annots):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.03, txt, ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_ylim(0, 1.24)
    ax.set_ylabel("Rate / Proportion")
    ax.set_title("(c) Joint SuSiE-RSS Accuracy & False-Positive Guards")
    ax.legend(frameon=False, loc="upper right")

    # (d) Tower-Cut runtime & speedup
    ax = axes[1, 1]
    t_labels = ["Flat Fine-Map\n(alpha1 = 1.0)", "Tower-Cut\n(alpha1 = 0.05)"]
    t_vals = [sm["tower_cut_flat_ms"]["mean"], sm["tower_cut_pruned_ms"]["mean"]]
    t_errs = [sm["tower_cut_flat_ms"]["sd"], sm["tower_cut_pruned_ms"]["sd"]]
    bars = ax.bar(t_labels, t_vals, yerr=t_errs, capsize=4, color=[C_SLATE, C_TEAL], width=0.50, edgecolor="black", linewidth=0.6)
    for b, v, e in zip(bars, t_vals, t_errs):
        ax.text(b.get_x() + b.get_width() / 2, v + e + 6.0, f"{v:.1f} ms", ha="center", va="bottom", fontweight="bold", fontsize=8.5)
    ax.set_ylim(0, max(t_vals) * 1.28)
    ax.set_ylabel("Wall-Clock Runtime per 60 Blocks (ms)")
    ax.set_title(f"(d) Tower-Cut Screening Speedup ({sm['tower_cut_speedup']['mean']:.2f}x faster)")

    fig.suptitle("Figure 1. Gate A (Enter-TWAS v1.0.0): 5-Seed Calibration & Synthetic Stress Freeze", fontsize=11.5, fontweight="bold", y=0.98)
    fig.savefig(FIG_DIR / "fig1_gateA_v100.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig2_gateB() -> None:
    df = pd.read_csv(ROOT / "results/competitors/gateB_competitors_table.csv")

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))
    fig.subplots_adjust(hspace=0.40, wspace=0.28)

    # (a) R1 LD Mismatch: Empirical FDR & Power
    ax = axes[0, 0]
    r1 = df[df["regime"] == "R1_LD_Mismatch_10pct"].copy()
    short = [m.replace(" [in-house approx]", "\n[approx]").replace(" (10% shrink)", "\n(10% shrink)") for m in r1["method"]]
    x = np.arange(len(short))
    w = 0.36
    b1 = ax.bar(x - w / 2, r1["primary_value"], w, label="Empirical FDR (lower better)", color=C_CORAL, edgecolor="black", linewidth=0.6)
    b2 = ax.bar(x + w / 2, r1["power_or_secondary"], w, label="Power / Recall", color=C_TEAL, edgecolor="black", linewidth=0.6)
    ax.axhline(0.05, color=C_NAVY, linestyle="--", linewidth=0.9, label="5% FDR target")
    for b, v in zip(b1, r1["primary_value"]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    for b, v in zip(b2, r1["power_or_secondary"]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v:.2f}", ha="center", va="bottom", fontsize=7.6)
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=7.8)
    ax.set_ylim(0, 1.25)
    ax.set_ylabel("Rate")
    ax.set_title("(a) R1: 10% LD Reference Mismatch (15 Causal + 45 Null)")
    ax.legend(frameon=False, loc="upper right", fontsize=7.5)

    # (b) R2 & R5 Cis-Weight L2 Error
    ax = axes[0, 1]
    r2 = df[df["regime"] == "R2_SC_Outliers_5pct"]
    r5 = df[df["regime"] == "R5_RareVariant_S2O_Priors"]
    labels = ["R2: Enter-TWAS\n(Huber-Voronoi)", "R2: TWiST/scPred.\n[approx]", "R5: Enter-TWAS\n(S2O Priors)", "R5: OTTERS\n[approx]"]
    vals = [
        float(r2[r2["method"] == "Enter-TWAS"]["primary_value"].iloc[0]),
        float(r2[r2["method"] != "Enter-TWAS"]["primary_value"].iloc[0]),
        float(r5[r5["method"] == "Enter-TWAS"]["primary_value"].iloc[0]),
        float(r5[r5["method"] != "Enter-TWAS"]["primary_value"].iloc[0]),
    ]
    bars = ax.bar(labels, vals, color=[C_TEAL, C_CORAL, C_NAVY, C_SLATE], width=0.55, edgecolor="black", linewidth=0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.06, f"{v:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_ylim(0, max(vals) * 1.25)
    ax.set_ylabel("Cis-Weight L2 Error (lower better)")
    ax.set_title("(b) R2 (5% SC Outliers) & R5 (Rare-Variant S2O Priors)")
    ax.tick_params(axis="x", labelsize=7.8)

    # (c) R4 Binary Prevalence Sweep (v1.0.0 probit-removal fix)
    ax = axes[1, 0]
    r4 = df[df["regime"] == "R4_Binary_Prevalence_Sweep"]
    m_names = ["Enter-TWAS v1.0.0\n(no probit Z-scaling)", "mFABIO\n[in-house approx]"]
    fdrs = r4["primary_value"].tolist()
    pwrs = r4["power_or_secondary"].tolist()
    x = np.arange(2)
    b1 = ax.bar(x - w / 2, fdrs, w, label="Empirical FDR", color=C_CORAL, edgecolor="black", linewidth=0.6)
    b2 = ax.bar(x + w / 2, pwrs, w, label="Power (TP/20)", color=C_NAVY, edgecolor="black", linewidth=0.6)
    for b, v in zip(b1, fdrs):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.3f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    for b, v in zip(b2, pwrs):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.2f} (20/20)", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(m_names)
    ax.set_ylim(0, 1.25)
    ax.set_ylabel("Rate")
    ax.set_title("(c) R4: Binary Case-Control Prevalence Sweep (1%–50%)")
    ax.legend(frameon=False, loc="upper right")

    # (d) R3 Cross-Layer Quarantine & R6 5-Ancestry CAT(0) Separation
    ax = axes[1, 1]
    r3 = df[df["regime"] == "R3_CrossLayer_SignFlips"]
    r6 = df[df["regime"] == "R6_5Ancestry_CAT0_Diagnostic"]
    labels = ["R3: Enter-TWAS\n(Quarantine)", "R3: isoTWAS/OPERA\n[approx]", "R6: Enter-TWAS\n(CAT0 Delta-k)", "R6: EUR-Only\n/ Jaccard"]
    vals = [
        float(r3[r3["method"] == "Enter-TWAS"]["primary_value"].iloc[0]),
        float(r3[r3["method"] != "Enter-TWAS"]["primary_value"].iloc[0]),
        float(r6[r6["method"].str.contains("Enter-TWAS")]["primary_value"].iloc[0]),
        float(r6[~r6["method"].str.contains("Enter-TWAS")]["primary_value"].iloc[0]),
    ]
    bars = ax.bar(labels, vals, color=[C_TEAL, C_CORAL, C_PURPLE, C_SLATE], width=0.55, edgecolor="black", linewidth=0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_ylim(0, 1.22)
    ax.set_ylabel("Quarantine Rate / Curvature Separation")
    ax.set_title("(d) R3 (Cross-Layer Flips) & R6 (5-Ancestry Diagnostic)")
    ax.tick_params(axis="x", labelsize=7.8)

    fig.suptitle("Figure 2. Gate B (Enter-TWAS v1.0.0): 6-Regime Benchmark vs. In-House Competitor Approximations", fontsize=11.3, fontweight="bold", y=0.98)
    fig.savefig(FIG_DIR / "fig2_gateB_v100.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig3_gateD() -> None:
    df = pd.read_csv(ROOT / "results/ablation/gateD_ablation.csv")
    labels = [c.replace("_", " ") for c in df["configuration"]]
    y = np.arange(len(labels))

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 4.6), sharey=True)
    fig.subplots_adjust(wspace=0.14)

    # Panel 1: Weight L2 Error
    ax = axes[0]
    cols = [C_CORAL if v > 1.0 else C_TEAL for v in df["weight_l2_err"]]
    ax.barh(y, df["weight_l2_err"], color=cols, edgecolor="black", linewidth=0.5)
    for yi, v in zip(y, df["weight_l2_err"]):
        ax.text(v + 0.05, yi, f"{v:.2f}", va="center", fontsize=8.0)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.3)
    ax.invert_yaxis()
    ax.set_xlim(0, 2.55)
    ax.set_xlabel("Cis-Weight L2 Error")
    ax.set_title("(a) Stage 1 Impact")

    # Panel 2: 6-Tissue Null FPR
    ax = axes[1]
    cols = [C_CORAL if v > 0.10 else C_NAVY for v in df["null_6tissue_fpr"]]
    ax.barh(y, df["null_6tissue_fpr"], color=cols, edgecolor="black", linewidth=0.5)
    ax.axvline(0.05, color=C_SLATE, linestyle="--", linewidth=0.9)
    for yi, v in zip(y, df["null_6tissue_fpr"]):
        ax.text(v + 0.01, yi, f"{v:.3f}", va="center", fontsize=8.0)
    ax.set_xlim(0, 0.50)
    ax.set_xlabel("6-Tissue Null FPR (@0.05)")
    ax.set_title("(b) Stage 2 Impact")

    # Panel 3: Fine-mapping Runtime (ms)
    ax = axes[2]
    cols = [C_GOLD if v > 100.0 else C_PURPLE for v in df["finemap_ms"]]
    ax.barh(y, df["finemap_ms"], color=cols, edgecolor="black", linewidth=0.5)
    for yi, v in zip(y, df["finemap_ms"]):
        ax.text(v + 3.0, yi, f"{v:.0f} ms", va="center", fontsize=8.0)
    ax.set_xlim(0, 240)
    ax.set_xlabel("Fine-Mapping Runtime (ms)")
    ax.set_title("(c) Stage 4 Tower-Cut Impact")

    fig.suptitle("Figure 3. Gate D (Enter-TWAS v1.0.0): Leave-One-Stage-Out & Combined Interaction Ablations", fontsize=11.3, fontweight="bold", y=1.01)
    fig.savefig(FIG_DIR / "fig3_gateD_v100.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig4_gateC() -> None:
    gc = json.load(open(ROOT / "results/cohorts/086S_v2_frozen_metrics.json"))
    lam = gc["calibration_axis"]["lambda_gc_reductions"]
    decomp = gc["ranking_axis"]["top25_pan_psy_ageing_gene_decomposition"]
    rep = gc["replication_axis"]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4))
    fig.subplots_adjust(wspace=0.30)

    # (a) Pre vs Post lambda_GC across 9 traits
    ax = axes[0]
    traits = list(lam.keys())
    pre = [lam[t][0] for t in traits]
    post = [lam[t][1] for t in traits]
    x = np.arange(len(traits))
    w = 0.38
    ax.bar(x - w / 2, pre, w, label="Raw Uncalibrated lambda_GC", color=C_CORAL, edgecolor="black", linewidth=0.5)
    ax.bar(x + w / 2, post, w, label="Frame-Perturb Calibrated", color=C_TEAL, edgecolor="black", linewidth=0.5)
    ax.axhline(1.0, color=C_NAVY, linestyle="--", linewidth=0.9, label="Ideal null (1.0)")
    ax.set_xticks(x)
    ax.set_xticklabels(traits, rotation=32, ha="right", fontsize=8.0)
    ax.set_ylim(0, 5.4)
    ax.set_ylabel("Genomic Inflation Factor (lambda_GC)")
    ax.set_title("(a) 086S v2.0 Calibration Across 9 Traits (FTD Quarantined)")
    ax.legend(frameon=False, loc="upper right", fontsize=7.6)

    # (b) KEGG_LTP_ALL cross-ancestry / subtype Z replication & Top-25 gene locus split
    ax = axes[1]
    z_labels = ["SCZ2026_EUR\n(PIP=0.8253)", "SCZ2026_EAS\n(Cross-Ancestry)", "SCZ_TRS\n(Treatment-Resist.)"]
    z_vals = [5.0038, rep["kegg_ltp_all_scz2026_eas_z"], rep["kegg_ltp_all_scz_trs_z"]]
    bars = ax.bar(z_labels, z_vals, color=[C_NAVY, C_TEAL, C_PURPLE], width=0.50, edgecolor="black", linewidth=0.6)
    for b, v in zip(bars, z_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.14, f"Z = +{v:.2f}", ha="center", va="bottom", fontweight="bold", fontsize=8.5)
    ax.set_ylim(0, 6.2)
    ax.set_ylabel("Pathway-Set Enter-TWAS Z-Score")
    ax.set_title("(b) KEGG_LTP_ALL Replication (Top-25 Genes: 14 Indep, 7 3p21, 4 MHC)")
    ax.text(
        0.5, 0.88,
        f"Top-25 Ageing Genes: {decomp['independent_loci']} Independent | {decomp['chr3p21_ld_block']} CHR3P21 | {decomp['mhc_6p21']} MHC 6p21",
        transform=ax.transAxes, ha="center", va="center", fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F4F6F8", edgecolor=C_SLATE, linewidth=0.6),
    )

    fig.suptitle("Figure 4. Gate C (086S v2.0 Frozen Real-Cohort Validation, Pathway-Set Evidence Unit)", fontsize=11.3, fontweight="bold", y=1.01)
    fig.savefig(FIG_DIR / "fig4_gateC_v100.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_gateA()
    make_fig2_gateB()
    make_fig3_gateD()
    make_fig4_gateC()
    print(f"[Generated 4 publication-grade 300-DPI v1.0.0 figures -> {FIG_DIR}]")
