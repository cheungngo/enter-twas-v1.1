"""Comprehensive unit and integration test suite for Enter-TWAS v0.2.0."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
import numpy as np
import pandas as pd

from enter_twas import (
    BAR_INCREMENT,
    BackwardIntertwinerCascade,
    BiologicalCone,
    CAT0AncestryCurvature,
    DualLedgerExporter,
    EnterTWASPipeline,
    FramePerturbLDMonitor,
    H3ClinicalEvidence,
    HuberVoronoiWeightFitter,
    LDBlockInput,
    LedgerTier,
    MissingReason,
    MissingSentinel,
    SentinelArray,
    TowerCutJointSuSiE,
    TypedEffect,
    compute_voronoi_weights,
    harmonize_alleles,
    is_missing,
    liji_effective_tests,
    load_gwas_sumstats,
    load_ld_matrix,
    load_s2o_priors,
)
from enter_twas.cli import run_demo


class TestEnterTWASv020(unittest.TestCase):
    def test_01_standing_bar_increment_and_missing_sentinel(self) -> None:
        self.assertEqual(BAR_INCREMENT, 0)
        s = MissingSentinel(MissingReason.MISSING_INSTRUMENT, "uninstrumented")
        self.assertTrue(is_missing(s))
        self.assertTrue(is_missing(float("nan")))
        with self.assertRaises(TypeError):
            _ = float(s)
        with self.assertRaises(TypeError):
            _ = int(s)
        self.assertIsInstance(s + 1.0, MissingSentinel)
        self.assertIsInstance(2.0 * s, MissingSentinel)

    def test_02_sentinel_array_blocks_silent_zero_imputation(self) -> None:
        sa = SentinelArray([1.5, np.nan, None, 2.5], default_reason=MissingReason.MISSING_S2O_PRIOR)
        self.assertAlmostEqual(sa.coverage, 0.50)
        mean_val, cov = sa.lifted_mean()
        self.assertAlmostEqual(float(mean_val), 2.0)
        self.assertAlmostEqual(cov, 0.50)
        with self.assertRaises(TypeError):
            _ = sa.to_numpy_strict()

        empty_sa = SentinelArray([np.nan, None])
        m_empty, cov_empty = empty_sa.lifted_mean()
        self.assertIsInstance(m_empty, MissingSentinel)
        self.assertEqual(cov_empty, 0.0)

    def test_03_stage1_huber_voronoi_individual_and_spatial_weights(self) -> None:
        rng = np.random.default_rng(7)
        n, p = 120, 8
        X = rng.normal(0.0, 1.0, size=(n, p))
        w_true = np.array([0.8, -0.5, 0.0, 0.4, 0.0, 0.0, -0.3, 0.0])
        y = X @ w_true + rng.normal(0.0, 0.2, size=n)
        # Inject 6 severe single-cell/pseudotime outliers
        y[:6] += 25.0
        coords_1d = np.linspace(0.0, 1.0, n)
        coords_2d = rng.uniform(0.0, 10.0, size=(n, 2))
        vw_2d = compute_voronoi_weights(coords_2d, n)
        self.assertAlmostEqual(float(np.sum(vw_2d)), 1.0, places=6)

        s2o = [0.7, -0.4, None, 0.3, np.nan, 0.0, -0.2, 0.0]
        dists = np.array([10, 50, 180, 300, 450, 620, 800, 950], dtype=float)
        fitter = HuberVoronoiWeightFitter(lambda1=0.02, lambda2=0.05, gamma_s2o=0.20)
        res = fitter.fit_individual(X, y, coords=coords_1d, s2o_prior=s2o, snp_distances_kb=dists)

        ols_w = np.linalg.lstsq(X, y, rcond=None)[0]
        err_hv = float(np.linalg.norm(res.weights - w_true))
        err_ols = float(np.linalg.norm(ols_w - w_true))
        self.assertLess(err_hv, 0.25 * err_ols)
        self.assertAlmostEqual(res.s2o_coverage, 0.75)
        self.assertGreaterEqual(res.rvw_cutoff_residual, 0.0)

    def test_04_stage1_summary_fista_with_missing_snps_and_l1000(self) -> None:
        p = 10
        idx = np.arange(p)
        R = 0.5 ** np.abs(idx[:, None] - idx[None, :])
        z_xqtl = [4.5, 3.2, np.nan, -2.8, 0.2, 0.1, 120.0, -0.3, 0.4, None]
        s2o = [0.6, 0.4, 0.0, -0.3, None, 0.0, 0.1, 0.0, 0.0, 0.0]
        fitter = HuberVoronoiWeightFitter(lambda1=0.02, lambda2=0.10, gamma_s2o=0.15)
        res = fitter.fit_summary(z_xqtl, R, n_eqtl=400, s2o_prior=s2o)
        self.assertAlmostEqual(res.coverage, 0.80)
        self.assertAlmostEqual(res.s2o_coverage, 0.90)
        # Missing SNP indices stay 0.0 in weight vector while coverage records 0.80
        self.assertEqual(res.weights[2], 0.0)
        self.assertEqual(res.weights[9], 0.0)
        # Extreme outlier Z=120 clipped by Huber delta
        self.assertLess(abs(res.weights[6]), 1.0)

        l1000_score, cov = fitter.score_l1000_reversal([-2.5, -1.8, None, 3.0], [1, 1, -1, -1])
        self.assertAlmostEqual(cov, 0.75)
        self.assertLess(float(l1000_score), 0.0)

    def test_05_stage2_ld_audit_kriging_paving_stouffer_and_wpm(self) -> None:
        monitor = FramePerturbLDMonitor(kappa_max=20.0, epsilon_max=0.20, polygenic_eta_max=0.25)
        p = 12
        idx = np.arange(p)
        R = 0.85 ** np.abs(idx[:, None] - idx[None, :])
        # Perturbed LD panel triggers high epsilon_op & ACAT guard
        R_bad = R.copy()
        R_bad[0, 1] = R_bad[1, 0] = -0.75
        audit = monitor.audit_and_shrink_ld(R, ld_null_emp=R_bad)
        self.assertTrue(audit.use_acat_fallback)
        self.assertGreater(audit.epsilon_op, 0.20)

        # Correlated 6-tissue Stouffer vs singular matrix ACAT fallback
        S6 = np.full((6, 6), 0.70) + 0.30 * np.eye(6)
        meta_ok = monitor.correlated_stouffer(np.full(6, 2.0), S6, delta_sigma_op=0.01)
        self.assertEqual(meta_ok.method_used, "correlated_stouffer")
        self.assertLess(meta_ok.z_corr, 3.0)

        S_sing = np.ones((4, 4))
        meta_fb = monitor.correlated_stouffer(np.array([3.5, 3.2, 3.4, 3.1]), S_sing)
        self.assertEqual(meta_fb.method_used, "cauchy_acat_fallback")

        # W+/- leverage audit: polygenic vs single-hub spike
        M_poly = np.diag([2.0, 1.9, 1.8, 1.7, 1.6, 1.5, 1.4, 1.3])
        M_hub = np.diag([25.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        self.assertTrue(monitor.w_plus_minus_leverage_audit(M_poly).is_polygenic)
        self.assertFalse(monitor.w_plus_minus_leverage_audit(M_hub).is_polygenic)

    def test_06_stage3_cascade_commutant_isoforms_and_cone_quarantine(self) -> None:
        cascade = BackwardIntertwinerCascade()
        c_brain = BiologicalCone("CNS-cortex", "eQTL", "adult", "disease-liability")
        c_blood = BiologicalCone("peripheral-blood", "eQTL", "adult", "disease-liability")

        # Cross-cone sign flip MUST be quarantined
        e1 = TypedEffect("G1", 0.45, 0.10, 1e-5, c_brain)
        e2 = TypedEffect("G1", -0.40, 0.10, 6e-5, c_blood)
        pool_res = cascade.audit_and_pool_effects([e1, e2])
        self.assertTrue(pool_res.quarantined)
        self.assertEqual(pool_res.reason, MissingReason.CONE_DISCORDANCE)
        self.assertIsInstance(pool_res.pooled_beta, MissingSentinel)

        # Family 293-02 transitive commutant check
        A = np.array([[0.8, 0.1], [0.0, 0.7]])
        B = np.array([[0.9, 0.0], [0.2, 0.8]])
        self.assertAlmostEqual(cascade.check_transitive_commutant(A, B, A @ B), 0.0, places=10)

        # Multi-isoform ACAT with opposite-sign isoform switch flag
        c_iso = BiologicalCone("CNS-cortex", "isoform", "adult", "disease-liability")
        iso_res = cascade.aggregate_isoforms(
            "GENE_ISO",
            [
                TypedEffect("TX_1", 0.50, 0.10, 1e-6, c_iso),
                TypedEffect("TX_2", -0.40, 0.10, 6e-5, c_iso),
            ],
        )
        self.assertTrue(iso_res.isoform_sign_switch)
        self.assertLess(float(iso_res.acat_pvalue), 1e-4)

    def test_07_stage4_tower_cut_joint_susie_and_credible_sets(self) -> None:
        rng = np.random.default_rng(123)
        p = 18
        idx = np.arange(p)
        R = 0.6 ** np.abs(idx[:, None] - idx[None, :])
        self.assertGreater(liji_effective_tests(R), 1.0)

        W = np.zeros((p, 2))
        W[2:6, 0] = 0.6
        W[11:15, 1] = 0.5
        z_causal = R @ (W[:, 0] * 5.2) + rng.normal(0.0, 0.3, size=p)

        blocks = [
            LDBlockInput("BLK_CAUSAL", z_causal, R, W, ["CAUSAL_G", "BYSTANDER_G"], is_binary_trait=True, case_prevalence=0.25)
        ]
        for i in range(9):
            blocks.append(
                LDBlockInput(
                    f"BLK_NULL_{i}",
                    rng.multivariate_normal(np.zeros(p), R),
                    R,
                    rng.normal(0.0, 0.2, size=(p, 2)),
                    [f"N{i}_1", f"N{i}_2"],
                )
            )

        fm = TowerCutJointSuSiE()
        res = fm.run_genome_wide(blocks)
        causal_res = res[0]
        self.assertTrue(causal_res.survived_tower_cut)
        self.assertGreater(causal_res.gene_pips["CAUSAL_G"], 0.80)
        self.assertLess(causal_res.gene_pips["BYSTANDER_G"], 0.25)
        self.assertGreater(abs(causal_res.gene_zscores["CAUSAL_G"]), 3.5)
        self.assertTrue(causal_res.gene_selective_pass["CAUSAL_G"])
        self.assertIn("CAUSAL_G", causal_res.credible_set_genes)
        self.assertGreaterEqual(len(causal_res.credible_sets), 1)

    def test_08_stage5_cat0_flatness_contraction_and_trajectory(self) -> None:
        cat0 = CAT0AncestryCurvature(flatness_threshold=0.05)
        flat_profiles = {
            "EUR": np.array([0.9, 0.6, 0.4, 0.2]),
            "EAS": np.array([0.8, 0.5, 0.3, 0.2]),
            "AFR": np.array([0.7, 0.4, 0.2, 0.1]),
        }
        r_flat = cat0.compute_kappa_anc(flat_profiles, n_boot=40)
        self.assertTrue(r_flat.is_eur_ld_flat)
        self.assertAlmostEqual(r_flat.kappa_anc_mean, 0.0, places=6)

        contract_profiles = {
            "EUR": np.array([0.9, 0.6, 0.4, 0.2]),
            "EAS": np.array([0.8, -0.5, 0.2, 0.1]),
            "AFR": np.array([0.85, 0.3, -0.45, 0.1]),
        }
        r_con = cat0.compute_kappa_anc(contract_profiles, n_boot=40)
        self.assertFalse(r_con.is_eur_ld_flat)
        self.assertGreater(r_con.kappa_anc_mean, 0.15)
        self.assertLessEqual(r_con.kappa_anc_ci95[0], r_con.kappa_anc_ci95[1])

        traj_res = cat0.compute_trajectory_curvature(
            {"early": np.array([0.9, 0.4, 0.2]), "mid": np.array([0.7, -0.4, 0.2]), "late": np.array([0.6, 0.2, -0.5])},
            origin_state="early",
        )
        self.assertGreater(traj_res.kappa_anc_mean, 0.10)

    def test_09_io_loaders_and_allele_harmonization(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            gwas_path = os.path.join(tmp, "gwas.tsv")
            pd.DataFrame({
                "SNP": ["rs1", "rs2", "rs3", "rs4"],
                "A1": ["A", "C", "A", "G"],
                "A2": ["G", "T", "T", "A"],
                "BETA": [0.20, 0.30, 0.15, 0.10],
                "SE": [0.05, 0.10, 0.05, 0.05],
            }).to_csv(gwas_path, sep="\t", index=False)

            gwas = load_gwas_sumstats(gwas_path)
            ref = pd.DataFrame({
                "SNP": ["rs1", "rs2", "rs3", "rs5"],
                "A1": ["A", "T", "A", "C"],
                "A2": ["G", "C", "T", "G"],
            })
            aligned, stats = harmonize_alleles(ref, gwas, value_col="Z")
            self.assertAlmostEqual(float(aligned[0]), 4.0)   # exact match
            self.assertAlmostEqual(float(aligned[1]), -3.0)  # allele flip
            self.assertIsInstance(aligned[2], MissingSentinel)  # palindromic A/T dropped
            self.assertIsInstance(aligned[3], MissingSentinel)  # missing SNP
            self.assertEqual(stats["flipped"], 1)
            self.assertEqual(stats["ambiguous_dropped"], 1)

            s2o_path = os.path.join(tmp, "s2o.csv")
            pd.DataFrame({"SNP": ["rs1", "rs2"], "BORZOI_SCORE": [0.75, -0.25]}).to_csv(s2o_path, index=False)
            priors = load_s2o_priors(s2o_path, ["rs1", "rs2", "rs3"])
            self.assertAlmostEqual(float(priors[0]), 0.75)
            self.assertIsInstance(priors[2], MissingSentinel)

            ld_path = os.path.join(tmp, "ld.npy")
            np.save(ld_path, np.eye(3))
            R = load_ld_matrix(ld_path)
            self.assertEqual(R.shape, (3, 3))

    def test_10_end_to_end_pipeline_and_cli_demo_exports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rc = run_demo(tmp, seed=42)
            self.assertEqual(rc, 0)
            for fname in ["ledger.json", "ledger_genes.csv", "cache_manifest.json", "DEVIATIONS.md", "MASTER_summary.txt"]:
                self.assertTrue(os.path.exists(os.path.join(tmp, fname)), f"Missing {fname}")
            with open(os.path.join(tmp, "ledger.json"), "r", encoding="utf-8") as fh:
                payload = json.load(fh)
            self.assertEqual(payload["bar_increment"], 0)
            recs = {r["gene_id"]: r for r in payload["records"]}
            self.assertEqual(recs["SLC38A3"]["tier"], LedgerTier.H2_CAUSAL_COLOC.value)
            self.assertEqual(recs["BYSTANDER_A"]["tier"], LedgerTier.H1_ASSOCIATION.value)
            self.assertTrue(recs["BYSTANDER_A"]["cone_discordance"])
            self.assertEqual(len(recs["SLC38A3"]["h3_clinical"]), 1)


if __name__ == "__main__":
    unittest.main()
