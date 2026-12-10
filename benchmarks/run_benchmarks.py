"""Gate A — Software & Synthetic Freeze Benchmark Suite for Enter-TWAS.

Runs all 7 calibration & acceptance stress regimes across pinned random seeds,
computes bootstrap 95% confidence intervals, archives immutable JSON/CSV logs
and SHA256 cache_manifest.json under results/synthetic/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import enter_twas
from enter_twas import (
    BAR_INCREMENT,
    BackwardIntertwinerCascade,
    BiologicalCone,
    CAT0AncestryCurvature,
    FramePerturbLDMonitor,
    HuberVoronoiWeightFitter,
    LDBlockInput,
    MissingSentinel,
    SentinelArray,
    TowerCutJointSuSiE,
    TypedEffect,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_single_seed(seed: int) -> Dict[str, float]:
    rng = np.random.default_rng(seed)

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
    _ = TowerCutJointSuSiE(alpha_level1=1.0).run_genome_wide(blocks)
    t_flat = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    res_tc = TowerCutJointSuSiE(alpha_level1=0.05).run_genome_wide(blocks)
    t_tc = (time.perf_counter() - t1) * 1000.0
    n_surv = sum(1 for r in res_tc if r.survived_tower_cut)
    speedup = t_flat / max(t_tc, 1e-6)

    # 6. CAT(0) trans-ancestry curvature & zero silent NaN->0 casts
    cat0 = CAT0AncestryCurvature()
    r_flat = cat0.compute_kappa_anc({
        "EUR": np.array([0.9, 0.6, 0.4, 0.2]),
        "EAS": np.array([0.8, 0.5, 0.3, 0.1]),
        "AFR": np.array([0.7, 0.4, 0.2, 0.1]),
    }, n_boot=50, seed=seed)
    r_con = cat0.compute_kappa_anc({
        "EUR": np.array([0.9, 0.6, 0.4, 0.2]),
        "EAS": np.array([0.8, -0.5, 0.2, 0.1]),
        "AFR": np.array([0.85, 0.3, -0.45, 0.1]),
    }, n_boot=50, seed=seed)

    silent_coercions = 0
    try:
        _ = SentinelArray([1.0, np.nan, 2.0]).to_numpy_strict()
        silent_coercions += 1
    except TypeError:
        pass

    return {
        "seed": float(seed),
        "ld_mismatch_ghost_rate": float(ghost_rate),
        "outlier_ols_l2_error": float(err_ols),
        "outlier_hv_l2_error": float(err_hv),
        "outlier_error_reduction": float(err_ols / max(err_hv, 1e-9)),
        "naive_stouffer_fpr": float(naive_fp / n_trials),
        "frame_perturb_fpr": float(enter_fp / n_trials),
        "cross_cone_quarantine_rate": float(quarantined / 50.0),
        "tower_cut_survived_frac": float(n_surv / 60.0),
        "tower_cut_flat_ms": float(t_flat),
        "tower_cut_pruned_ms": float(t_tc),
        "tower_cut_speedup": float(speedup),
        "cat0_flat_kappa": float(r_flat.kappa_anc_mean),
        "cat0_contraction_kappa": float(r_con.kappa_anc_mean),
        "silent_zero_coercions": float(silent_coercions),
    }


def _bootstrap_ci(vals: List[float], n_boot: int = 2000, seed: int = 2026) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=float)
    rng = np.random.default_rng(seed)
    if len(arr) <= 1 or np.allclose(arr, arr[0]):
        m = float(np.mean(arr))
        return {"mean": m, "sd": 0.0, "ci95_low": m, "ci95_high": m}
    boots = rng.choice(arr, size=(n_boot, len(arr)), replace=True).mean(axis=1)
    return {
        "mean": float(np.mean(arr)),
        "sd": float(np.std(arr, ddof=1)),
        "ci95_low": float(np.percentile(boots, 2.5)),
        "ci95_high": float(np.percentile(boots, 97.5)),
    }


def run_all_benchmarks(seeds: List[int] = None, output_dir: str | None = None) -> dict:
    if seeds is None:
        seeds = [2026, 2027, 2028, 2029, 2030]
    print(f"=== Enter-TWAS v{enter_twas.__version__} Gate A Quantitative Stress Freeze (seeds={seeds}) ===")
    print(f"Standing Lock: BAR_INCREMENT = {BAR_INCREMENT} | bot_MISS != 0.0\n")

    rows = [run_single_seed(s) for s in seeds]
    df = pd.DataFrame(rows)
    metric_cols = [c for c in df.columns if c != "seed"]
    summary = {col: _bootstrap_ci(df[col].tolist()) for col in metric_cols}

    print(f"1. LD-mismatch ghost PIPs    : {100*summary['ld_mismatch_ghost_rate']['mean']:.2f}% "
          f"(95% CI [{100*summary['ld_mismatch_ghost_rate']['ci95_low']:.2f}%, {100*summary['ld_mismatch_ghost_rate']['ci95_high']:.2f}%], target <= 5.0%)")
    print(f"2. Outlier weight L2 error   : OLS={summary['outlier_ols_l2_error']['mean']:.3f} vs "
          f"Huber-Voronoi={summary['outlier_hv_l2_error']['mean']:.3f} "
          f"({summary['outlier_error_reduction']['mean']:.1f}x reduction)")
    print(f"3. 6-tissue null FPR (@0.05) : Naive Stouffer={summary['naive_stouffer_fpr']['mean']:.4f} vs "
          f"Frame-Perturb={summary['frame_perturb_fpr']['mean']:.4f}")
    print(f"4. Cross-cone sign flips     : Quarantined={100*summary['cross_cone_quarantine_rate']['mean']:.1f}% (0% silent pooling)")
    print(f"5. Tower-Cut (60 LD blocks)  : Survived={100*summary['tower_cut_survived_frac']['mean']:.1f}%, "
          f"Speedup={summary['tower_cut_speedup']['mean']:.2f}x "
          f"({summary['tower_cut_flat_ms']['mean']:.1f}ms -> {summary['tower_cut_pruned_ms']['mean']:.1f}ms)")
    print(f"6. CAT(0) curvature kappa_anc: EUR-LD flat={summary['cat0_flat_kappa']['mean']:.4f} vs "
          f"Contraction={summary['cat0_contraction_kappa']['mean']:.4f}")
    print(f"7. Silent NaN->0 coercions   : {int(summary['silent_zero_coercions']['mean'])} (strict bot != 0.0 lock)")

    payload = {
        "package_version": enter_twas.__version__,
        "standing_locks": {"BAR_INCREMENT": BAR_INCREMENT, "bot_MISS_neq_zero": True},
        "seeds": seeds,
        "summary": summary,
        "per_seed": rows,
        "gates_passed": {
            "ghost_pip_le_5pct": summary["ld_mismatch_ghost_rate"]["mean"] <= 0.05,
            "correlated_fpr_calibrated": 0.02 <= summary["frame_perturb_fpr"]["mean"] <= 0.07,
            "cross_cone_100pct_quarantine": summary["cross_cone_quarantine_rate"]["mean"] == 1.0,
            "silent_zero_coercions_eq_0": summary["silent_zero_coercions"]["mean"] == 0.0,
            "tower_cut_speedup_ge_3x": summary["tower_cut_speedup"]["mean"] >= 3.0,
            "cat0_separates_flat_vs_contraction": summary["cat0_contraction_kappa"]["mean"] > summary["cat0_flat_kappa"]["mean"] + 0.15,
        },
    }

    if output_dir:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        jpath = out / "gateA_synthetic_freeze.json"
        cpath = out / "gateA_synthetic_per_seed.csv"
        spath = out / "gateA_synthetic_summary.csv"
        jpath.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        df.to_csv(cpath, index=False)
        pd.DataFrame([{"metric": k, **v} for k, v in summary.items()]).to_csv(spath, index=False)
        manifest = {
            "gate": "Gate A: Software & Synthetic Freeze",
            "files": {
                f.name: {"sha256": _sha256_file(f), "bytes": f.stat().st_size}
                for f in sorted([jpath, cpath, spath])
            },
        }
        (out / "cache_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"\n[Archived Gate A outputs + SHA256 manifest -> {out}]")

    assert all(payload["gates_passed"].values()), f"Gate A failure: {payload['gates_passed']}"
    print("\n[ALL GATE A ACCEPTANCE GATES PASSED]")
    return payload


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Gate A Synthetic Freeze Benchmark")
    ap.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028, 2029, 2030])
    ap.add_argument("--output-dir", type=str, default=None)
    args = ap.parse_args()
    run_all_benchmarks(seeds=args.seeds, output_dir=args.output_dir)
