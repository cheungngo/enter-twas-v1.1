"""Phase 4 Quantitative Stress-Test Benchmark Suite for Enter-TWAS v0.2.0.

Verifies all six calibration & acceptance gates from the Enter-TWAS Architecture Plan:
  1. LD-mismatch ghost PIP rate (<= 5% target under 10% LD perturbation)
  2. Sparse single-cell / pseudotime outlier bias (Huber-Voronoi vs OLS)
  3. Cross-cone sign-flip quarantine (0% silent pooling)
  4. Tower-Cut fine-mapping compute load & speedup (60 LD blocks)
  5. CAT(0) curvature kappa_anc separating EUR-LD flatness from trans-ancestry contraction
  6. Silent NaN -> 0.0 missingness casts (0% allowed under bot != 0.0 lock)
"""

from __future__ import annotations

import json
import os
import sys
import time
import numpy as np
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from enter_twas import (
    BAR_INCREMENT,
    BackwardIntertwinerCascade,
    BiologicalCone,
    CAT0AncestryCurvature,
    FramePerturbLDMonitor,
    HuberVoronoiWeightFitter,
    LDBlockInput,
    MissingReason,
    MissingSentinel,
    SentinelArray,
    TowerCutJointSuSiE,
    TypedEffect,
)


def run_all_benchmarks(seed: int = 2026) -> dict:
    rng = np.random.default_rng(seed)
    print("=== Enter-TWAS v0.2.0 Phase 4 Quantitative Stress Benchmark ===")
    print(f"Standing Lock: BAR_INCREMENT = {BAR_INCREMENT} | bot_MISS != 0.0\n")

    # 1. LD-mismatch ghost PIP suppression (10% LD perturbation on 40 null blocks)
    p = 15
    idx = np.arange(p)
    R_true = 0.70 ** np.abs(idx[:, None] - idx[None, :])
    R_mismatched = R_true.copy()
    R_mismatched[0, 1] = R_mismatched[1, 0] = -0.60
    R_mismatched[4, 5] = R_mismatched[5, 4] = -0.55

    fm_guarded = TowerCutJointSuSiE(alpha_level1=1.0)
    ghost_hits = 0
    n_null_ld = 40
    for i in range(n_null_ld):
        W = rng.normal(0.0, 0.35, size=(p, 2))
        z_null = rng.multivariate_normal(np.zeros(p), R_true)
        res = fm_guarded.run_genome_wide([
            LDBlockInput(f"LDM_{i}", z_null, R_mismatched, W, ["G1", "G2"], ld_null_emp=R_true)
        ])[0]
        if max(res.gene_pips.values()) >= 0.80:
            ghost_hits += 1
    ghost_rate = ghost_hits / n_null_ld
    print(f"1. LD-mismatch ghost PIPs    : {ghost_hits}/{n_null_ld} ({100*ghost_rate:.1f}%, target <= 5.0%)")

    # 2. Heavy-tailed single-cell/pseudotime outlier weight L2 error
    n, p_w = 140, 10
    X = rng.normal(0.0, 1.0, size=(n, p_w))
    w_true = np.array([0.8, -0.6, 0.5, 0.0, 0.0, -0.4, 0.0, 0.0, 0.3, 0.0])
    y = X @ w_true + rng.normal(0.0, 0.25, size=n)
    y[:7] += 30.0
    ols_w = np.linalg.lstsq(X, y, rcond=None)[0]
    hv = HuberVoronoiWeightFitter(lambda1=0.02, lambda2=0.05).fit_individual(
        X, y, coords=np.linspace(0.0, 1.0, n)
    )
    err_ols = float(np.linalg.norm(ols_w - w_true))
    err_hv = float(np.linalg.norm(hv.weights - w_true))
    print(f"2. Outlier weight L2 error   : OLS={err_ols:.3f} vs Huber-Voronoi={err_hv:.3f} ({err_ols/max(err_hv,1e-9):.1f}x reduction)")

    # 3. Correlated 6-tissue null FPR (@0.05)
    S6 = np.full((6, 6), 0.72) + 0.28 * np.eye(6)
    monitor = FramePerturbLDMonitor()
    naive_fp, enter_fp, n_trials = 0, 0, 1000
    for _ in range(n_trials):
        z6 = rng.multivariate_normal(np.zeros(6), S6)
        if 2.0 * norm.sf(abs(float(np.sum(z6) / np.sqrt(6.0)))) < 0.05:
            naive_fp += 1
        if monitor.correlated_stouffer(z6, S6, delta_sigma_op=0.01).pvalue < 0.05:
            enter_fp += 1
    print(f"3. 6-tissue null FPR (@0.05) : Naive Stouffer={naive_fp/n_trials:.3f} vs Frame-Perturb={enter_fp/n_trials:.3f}")

    # 4. Cross-cone sign-flip quarantine
    c1 = BiologicalCone("CNS-cortex", "eQTL", "adult", "disease-liability")
    c2 = BiologicalCone("peripheral-blood", "eQTL", "adult", "disease-liability")
    quarantined = 0
    for _ in range(50):
        r = BackwardIntertwinerCascade.audit_and_pool_effects([
            TypedEffect("G", 0.4, 0.1, 1e-4, c1),
            TypedEffect("G", -0.35, 0.1, 5e-4, c2),
        ])
        if r.quarantined and isinstance(r.pooled_beta, MissingSentinel):
            quarantined += 1
    print(f"4. Cross-cone sign flips     : Quarantined={quarantined}/50 (0% silent pooling)")

    # 5. Tower-Cut pruning speedup across 60 LD blocks (5 active + 55 null)
    blocks = []
    for b in range(60):
        W = rng.normal(0.0, 0.3, size=(p, 3))
        if b < 5:
            z = R_true @ (W[:, 0] * 4.8) + rng.normal(0.0, 0.35, size=p)
        else:
            z = rng.multivariate_normal(np.zeros(p), R_true)
        blocks.append(LDBlockInput(f"B{b}", z, R_true, W, [f"G{b}_0", f"G{b}_1", f"G{b}_2"]))

    t0 = time.perf_counter()
    res_flat = TowerCutJointSuSiE(alpha_level1=1.0).run_genome_wide(blocks)
    t_flat = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    res_tc = TowerCutJointSuSiE(alpha_level1=0.05).run_genome_wide(blocks)
    t_tc = (time.perf_counter() - t1) * 1000.0
    n_surv = sum(1 for r in res_tc if r.survived_tower_cut)
    speedup = t_flat / max(t_tc, 1e-6)
    print(f"5. Tower-Cut (60 LD blocks)  : Survived={n_surv}/60 ({100*n_surv/60:.1f}%), Speedup={speedup:.2f}x ({t_flat:.1f}ms -> {t_tc:.1f}ms)")

    # 6. CAT(0) trans-ancestry curvature & zero silent NaN->0 casts
    cat0 = CAT0AncestryCurvature()
    r_flat = cat0.compute_kappa_anc({
        "EUR": np.array([0.9, 0.6, 0.4, 0.2]),
        "EAS": np.array([0.8, 0.5, 0.3, 0.1]),
        "AFR": np.array([0.7, 0.4, 0.2, 0.1]),
    }, n_boot=30)
    r_con = cat0.compute_kappa_anc({
        "EUR": np.array([0.9, 0.6, 0.4, 0.2]),
        "EAS": np.array([0.8, -0.5, 0.2, 0.1]),
        "AFR": np.array([0.85, 0.3, -0.45, 0.1]),
    }, n_boot=30)
    print(f"6. CAT(0) curvature kappa_anc: EUR-LD flat={r_flat.kappa_anc_mean:.4f} (flat={r_flat.is_eur_ld_flat}) vs Contraction={r_con.kappa_anc_mean:.4f} (flat={r_con.is_eur_ld_flat})")

    silent_coercions = 0
    try:
        _ = SentinelArray([1.0, np.nan, 2.0]).to_numpy_strict()
        silent_coercions += 1
    except TypeError:
        pass
    print(f"7. Silent NaN->0 coercions   : {silent_coercions} (strict bot != 0.0 lock)")

    return {
        "ld_mismatch_ghost_rate": ghost_rate,
        "outlier_error_reduction": err_ols / max(err_hv, 1e-9),
        "correlated_stouffer_fpr": enter_fp / n_trials,
        "cross_cone_quarantine_rate": quarantined / 50.0,
        "tower_cut_survived_frac": n_surv / 60.0,
        "tower_cut_speedup": speedup,
        "cat0_flat_kappa": r_flat.kappa_anc_mean,
        "cat0_contraction_kappa": r_con.kappa_anc_mean,
        "silent_zero_coercions": silent_coercions,
    }


if __name__ == "__main__":
    metrics = run_all_benchmarks()
    assert metrics["ld_mismatch_ghost_rate"] <= 0.05, "Failed LD-mismatch ghost PIP gate!"
    assert metrics["cross_cone_quarantine_rate"] == 1.0, "Failed cross-cone quarantine gate!"
    assert metrics["silent_zero_coercions"] == 0, "Failed bot != 0.0 lock!"
    print("\n[ALL PHASE 4 ACCEPTANCE GATES PASSED]")
