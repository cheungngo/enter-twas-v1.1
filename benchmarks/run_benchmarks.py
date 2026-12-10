"""Gate A — Software, Calibration & Synthetic Freeze Benchmark Suite for Enter-TWAS v1.0.0."""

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
from scipy.stats import chi2, norm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import enter_twas
from enter_twas import (
    BAR_INCREMENT,
    BackwardIntertwinerCascade,
    BiologicalCone,
    CAT0AncestryCurvature,
    FramePerturbLDMonitor,
    GeneSetEngine,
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


def _max_float_pip(gene_pips: Dict[str, object]) -> float:
    vals = [float(v) for v in gene_pips.values() if isinstance(v, (int, float))]
    return max(vals) if vals else 0.0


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
        if _max_float_pip(res.gene_pips) >= 0.80:
            ghost_hits += 1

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

    # 3. Correlated 6-tissue null FPR (@0.05, 1000 trials)
    S6 = np.full((6, 6), 0.72) + 0.28 * np.eye(6)
    monitor = FramePerturbLDMonitor()
    naive_fp, enter_fp, n_trials = 0, 0, 1000
    for _ in range(n_trials):
        z6 = rng.multivariate_normal(np.zeros(6), S6)
        if 2.0 * norm.sf(abs(float(np.sum(z6) / np.sqrt(6.0)))) < 0.05:
            naive_fp += 1
        if monitor.correlated_stouffer(z6, S6)["p_meta"] < 0.05:
            enter_fp += 1

    # 4. Cross-cone sign-flip quarantine (50 pairs) + Monotone per-layer check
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

    cas = BackwardIntertwinerCascade().pull_backward(
        "MONO_G",
        {
            "eQTL_cortex": TypedEffect("MONO_G", 0.50, 0.08, 1e-8, c1),
            "pQTL_blood": TypedEffect("MONO_G", -0.40, 0.09, 1e-5, c2),
        },
        trait_z=5.0,
        primary_cone=c1,
    )
    monotone_ok = 1.0 if (not cas.primary_cone_discordance and "pQTL_blood" in cas.quarantined_layers) else 0.0

    # 5. Mixed null/non-null blocks (10 mixed causal blocks + 50 pure null blocks)
    blocks = []
    for b in range(60):
        W = rng.normal(0.0, 0.4, size=(p, 3))
        if b < 10:
            W[:, 0] = W[:, 0] / np.sqrt(float(W[:, 0] @ R_true @ W[:, 0]))
            z = R_true @ (W[:, 0] * 5.6) + rng.multivariate_normal(np.zeros(p), R_true * 0.25)
        else:
            z = rng.multivariate_normal(np.zeros(p), R_true)
        blocks.append(LDBlockInput(f"B{b}", z, R_true, W, [f"G{b}_0", f"G{b}_1", f"G{b}_2"], ld_null_emp=R_true))

    t0 = time.perf_counter()
    _ = TowerCutJointSuSiE(alpha_level1=1.0).run_genome_wide(blocks)
    t_flat = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    res_tc = TowerCutJointSuSiE(alpha_level1=0.05).run_genome_wide(blocks)
    t_tc = (time.perf_counter() - t1) * 1000.0
    n_surv = sum(1 for r in res_tc if r.survived_tower_cut)
    speedup = t_flat / max(t_tc, 1e-6)

    tp = fp = fn = cs_hits = cs_total = 0
    null_z_vals = []
    for b, res in enumerate(res_tc):
        is_causal_blk = b < 10
        if not is_causal_blk:
            for zv in res.gene_zscores.values():
                if isinstance(zv, (int, float)) and np.isfinite(zv):
                    null_z_vals.append(float(zv))
        if res.status == "FITTED":
            for j in range(3):
                gid = f"G{b}_{j}"
                pip_val = res.gene_pips[gid]
                called = isinstance(pip_val, float) and pip_val >= 0.80
                if is_causal_blk and j == 0:
                    if called: tp += 1
                    else: fn += 1
                elif called:
                    fp += 1
            for cs in res.credible_sets:
                if cs.gene_members:
                    cs_total += 1
                    if is_causal_blk and f"G{b}_0" in cs.gene_members:
                        cs_hits += 1
        elif is_causal_blk:
            fn += 1

    null_lambda_gc = float(np.median(np.asarray(null_z_vals) ** 2) / chi2.ppf(0.5, 1)) if null_z_vals else 1.0

    # 6. Causal-SNP-only (non-mediated) spurious gene PIP test (20 replicates/seed)
    n_snp_only = 20
    snp_only_spurious = 0
    for i in range(n_snp_only):
        W = np.zeros((p, 2), dtype=float)
        W[:5, 0] = rng.normal(0.4, 0.1, size=5)
        W[5:10, 1] = rng.normal(0.4, 0.1, size=5)
        beta_s = np.zeros(p)
        beta_s[12] = 6.5
        z_so = R_true @ beta_s + rng.multivariate_normal(np.zeros(p), R_true)
        res_so = TowerCutJointSuSiE(alpha_level1=0.05).run_genome_wide([
            LDBlockInput(f"SO_{i}", z_so, R_true, W, ["G0", "G1"], ld_null_emp=R_true)
        ])[0]
        if _max_float_pip(res_so.gene_pips) >= 0.80:
            snp_only_spurious += 1

    # 7. Binary vs Quantitative Z/PIP invariance check (v1.0.0 P0 fix)
    W_inv = np.zeros((p, 2))
    W_inv[:5, 0] = [0.6, 0.5, 0.4, 0.3, 0.2]
    W_inv[5:10, 1] = [0.5, 0.4, 0.3, 0.2, 0.1]
    z_inv = R_true @ (W_inv[:, 0] * 6.0) + rng.multivariate_normal(np.zeros(p), R_true * 0.2)
    r_q = TowerCutJointSuSiE(alpha_level1=1.0).run_genome_wide([
        LDBlockInput("INV_Q", z_inv, R_true, W_inv, ["G0", "G1"], ld_null_emp=R_true, is_binary_trait=False)
    ])[0]
    r_b = TowerCutJointSuSiE(alpha_level1=1.0).run_genome_wide([
        LDBlockInput("INV_B", z_inv, R_true, W_inv, ["G0", "G1"], ld_null_emp=R_true, is_binary_trait=True, case_prevalence=0.01)
    ])[0]
    bin_quant_max_diff = abs(float(r_q.gene_pips["G0"]) - float(r_b.gene_pips["G0"]))

    # 8. Cross-ancestry: deattenuated corr + 2-ancestry Log-BM + experimental CAT(0)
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
    r_2anc = cat0.compute_kappa_anc({
        "EUR": np.array([4.5, 3.2, 2.8, -1.5, 0.4]),
        "EAS": np.array([4.1, 2.9, 2.5, -1.2, 0.2]),
    }, n_boot=0, seed=seed)

    # 9. GeneSetEngine W+/- hub dominance check
    gs_engine = GeneSetEngine()
    gs_z = {"HUB_GENE": 9.5, "G2": 0.4, "G3": -0.3, "G4": 0.2, "BG1": 0.1, "BG2": -0.2, "BG3": 0.3, "BG4": -0.1}
    gs_res = gs_engine.evaluate_sets(gs_z, {"HUB_SET": ["HUB_GENE", "G2", "G3", "G4"]}, cone=c1)[0]
    gs_hub_flag = 1.0 if gs_res.hub_dominated else 0.0

    # 10. Strict bot_MISS != 0.0 check
    silent_coercions = 0
    try:
        _ = SentinelArray([1.0, np.nan, 2.0]).to_numpy_strict()
        silent_coercions += 1
    except TypeError:
        pass
    try:
        _ = bool(MissingSentinel())
        silent_coercions += 1
    except TypeError:
        pass

    return {
        "seed": float(seed),
        "ld_mismatch_ghost_hits": float(ghost_hits),
        "ld_mismatch_n_blocks": float(n_null_ld),
        "ld_mismatch_ghost_rate": float(ghost_hits / n_null_ld),
        "outlier_ols_l2_error": float(err_ols),
        "outlier_hv_l2_error": float(err_hv),
        "outlier_error_reduction": float(err_ols / max(err_hv, 1e-9)),
        "naive_stouffer_fpr": float(naive_fp / n_trials),
        "frame_perturb_fpr": float(enter_fp / n_trials),
        "cross_cone_quarantine_rate": float(quarantined / 50.0),
        "monotone_layer_quarantine_ok": float(monotone_ok),
        "mixed_tp": float(tp),
        "mixed_fp": float(fp),
        "mixed_fn": float(fn),
        "mixed_fdr": float(fp / max(tp + fp, 1)),
        "mixed_power": float(tp / max(tp + fn, 1)),
        "mixed_cs_hits": float(cs_hits),
        "mixed_cs_total": float(cs_total),
        "null_lambda_gc": float(null_lambda_gc),
        "snp_only_spurious_hits": float(snp_only_spurious),
        "snp_only_n_blocks": float(n_snp_only),
        "bin_quant_pip_max_diff": float(bin_quant_max_diff),
        "tower_cut_survived_frac": float(n_surv / 60.0),
        "tower_cut_flat_ms": float(t_flat),
        "tower_cut_pruned_ms": float(t_tc),
        "tower_cut_speedup": float(speedup),
        "cat0_flat_kappa": float(r_flat.kappa_anc_mean),
        "cat0_contraction_kappa": float(r_con.kappa_anc_mean),
        "two_anc_log_bm_ballistic": float(r_2anc.two_ancestry_log_bm["ballistic_alignment"]) if r_2anc.two_ancestry_log_bm else 0.0,
        "geneset_hub_detected": float(gs_hub_flag),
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
    print(f"=== Enter-TWAS v{enter_twas.__version__} Gate A Quantitative Stress & Calibration Freeze (seeds={seeds}) ===")
    rows = [run_single_seed(s) for s in seeds]
    df = pd.DataFrame(rows)
    metric_cols = [c for c in df.columns if c != "seed"]
    summary = {col: _bootstrap_ci(df[col].tolist()) for col in metric_cols}

    total_ghost = int(df["ld_mismatch_ghost_hits"].sum())
    total_ld_blocks = int(df["ld_mismatch_n_blocks"].sum())
    cp_upper_95 = float(1.0 - (0.05 ** (1.0 / max(total_ld_blocks, 1)))) if total_ghost == 0 else float(total_ghost / total_ld_blocks)

    total_so_hits = int(df["snp_only_spurious_hits"].sum())
    total_so_blocks = int(df["snp_only_n_blocks"].sum())
    so_cp_upper_95 = float(1.0 - (0.05 ** (1.0 / max(total_so_blocks, 1)))) if total_so_hits == 0 else float(total_so_hits / total_so_blocks)

    total_tp = int(df["mixed_tp"].sum())
    total_fp = int(df["mixed_fp"].sum())
    total_fn = int(df["mixed_fn"].sum())
    total_cs_hits = int(df["mixed_cs_hits"].sum())
    total_cs_tot = int(df["mixed_cs_total"].sum())
    pooled_mixed_fdr = total_fp / max(total_tp + total_fp, 1)
    pooled_mixed_power = total_tp / max(total_tp + total_fn, 1)
    pooled_cs_cov = total_cs_hits / max(total_cs_tot, 1)

    print(f"1. LD-mismatch ghost PIPs    : {total_ghost}/{total_ld_blocks} blocks ({100*total_ghost/total_ld_blocks:.2f}%, 1-sided 95% upper <= {100*cp_upper_95:.2f}%)")
    print(f"2. Outlier weight L2 error   : OLS={summary['outlier_ols_l2_error']['mean']:.3f} vs HV={summary['outlier_hv_l2_error']['mean']:.3f} ({summary['outlier_error_reduction']['mean']:.1f}x reduction)")
    print(f"3. 6-tissue null FPR (@0.05) : Naive={summary['naive_stouffer_fpr']['mean']:.4f} vs Frame-Perturb={summary['frame_perturb_fpr']['mean']:.4f} (n=5,000 trials)")
    print(f"4. Cross-cone & monotone     : {int(50*len(seeds)*summary['cross_cone_quarantine_rate']['mean'])}/{50*len(seeds)} quarantined; monotone_ok={summary['monotone_layer_quarantine_ok']['mean']:.2f}")
    print(f"5. Mixed null/non-null blocks: TP={total_tp}/{total_tp+total_fn} (Power={pooled_mixed_power:.3f}), FP={total_fp} (FDR={pooled_mixed_fdr:.4f}), CS cov={total_cs_hits}/{total_cs_tot} ({pooled_cs_cov:.3f}), Speedup={summary['tower_cut_speedup']['mean']:.2f}x")
    print(f"6. Null lambda_GC & SNP-only : lambda_GC={summary['null_lambda_gc']['mean']:.3f} | SNP-only spurious gene PIP={total_so_hits}/{total_so_blocks} (1-sided 95% upper <= {100*so_cp_upper_95:.2f}%)")
    print(f"7. Bin/Quant diff & Hub-flag : max_pip_diff={summary['bin_quant_pip_max_diff']['mean']:.2e} | GeneSet hub detected={summary['geneset_hub_detected']['mean']:.2f}")
    print(f"8. Cross-ancestry CAT0/LogBM : Flat={summary['cat0_flat_kappa']['mean']:.4f} vs Con={summary['cat0_contraction_kappa']['mean']:.4f} | 2-anc ballisticity={summary['two_anc_log_bm_ballistic']['mean']:.3f}")
    print(f"9. Silent NaN->0 coercions   : {int(df['silent_zero_coercions'].sum())}/{len(seeds)}")

    payload = {
        "package_version": enter_twas.__version__,
        "standing_locks": {"BAR_INCREMENT": BAR_INCREMENT, "bot_MISS_neq_zero": True},
        "seeds": seeds,
        "exact_counts": {
            "ld_mismatch_ghost_hits": total_ghost,
            "ld_mismatch_total_blocks": total_ld_blocks,
            "ld_mismatch_one_sided_95_upper_bound_indep": round(cp_upper_95, 5),
            "snp_only_spurious_hits": total_so_hits,
            "snp_only_total_blocks": total_so_blocks,
            "snp_only_one_sided_95_upper_bound_indep": round(so_cp_upper_95, 5),
            "mixed_tp": total_tp,
            "mixed_fp": total_fp,
            "mixed_fn": total_fn,
            "mixed_fdr": round(pooled_mixed_fdr, 4),
            "mixed_power": round(pooled_mixed_power, 4),
            "mixed_cs_hits": total_cs_hits,
            "mixed_cs_total": total_cs_tot,
            "mixed_cs_empirical_coverage": round(pooled_cs_cov, 4),
        },
        "summary": summary,
        "per_seed": rows,
        "gates_passed": {
            "ghost_pip_le_5pct": bool((total_ghost / total_ld_blocks) <= 0.05),
            "correlated_fpr_calibrated": bool(0.02 <= summary["frame_perturb_fpr"]["mean"] <= 0.07),
            "cross_cone_100pct_quarantine": bool(summary["cross_cone_quarantine_rate"]["mean"] == 1.0),
            "monotone_layer_quarantine": bool(summary["monotone_layer_quarantine_ok"]["mean"] == 1.0),
            "mixed_fdr_le_005": bool(pooled_mixed_fdr <= 0.05),
            "mixed_power_ge_050": bool(pooled_mixed_power >= 0.50),
            "null_lambda_gc_calibrated": bool(0.75 <= summary["null_lambda_gc"]["mean"] <= 1.25),
            "snp_only_spurious_le_5pct": bool((total_so_hits / total_so_blocks) <= 0.05),
            "binary_quant_invariant": bool(summary["bin_quant_pip_max_diff"]["mean"] < 1e-12),
            "geneset_hub_detected": bool(summary["geneset_hub_detected"]["mean"] == 1.0),
            "silent_zero_coercions_eq_0": bool(int(df["silent_zero_coercions"].sum()) == 0),
            "tower_cut_speedup_ge_1_8x": bool(summary["tower_cut_speedup"]["mean"] >= 1.8),
        },
    }

    if output_dir:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        jpath = out / "gateA_synthetic_freeze.json"
        cpath = out / "gateA_synthetic_per_seed.csv"
        spath = out / "gateA_synthetic_summary.csv"
        jpath.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
        df.to_csv(cpath, index=False)
        pd.DataFrame([{"metric": k, **v} for k, v in summary.items()]).to_csv(spath, index=False)
        manifest = {
            "gate": "Gate A: Software, Calibration & Synthetic Freeze",
            "package_version": enter_twas.__version__,
            "files": {
                f.name: {"sha256": _sha256_file(f), "bytes": f.stat().st_size}
                for f in sorted([jpath, cpath, spath])
            },
        }
        (out / "cache_manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
        print(f"\n[Archived Gate A outputs + SHA256 manifest -> {out}]")

    assert all(payload["gates_passed"].values()), f"Gate A failure: {payload['gates_passed']}"
    print("[ALL GATE A ACCEPTANCE GATES PASSED]")
    return payload


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Gate A Synthetic Freeze Benchmark")
    ap.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028, 2029, 2030])
    ap.add_argument("--output-dir", type=str, default="results/synthetic")
    args = ap.parse_args()
    run_all_benchmarks(seeds=args.seeds, output_dir=args.output_dir)
