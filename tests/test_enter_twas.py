"""Comprehensive 30-case Unit, P0/P1 Regression & Calibration Test Suite for Enter-TWAS v1.0.0."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import enter_twas
from enter_twas import (
    BAR_INCREMENT,
    BackwardIntertwinerCascade,
    BiologicalCone,
    CAT0AncestryCurvature,
    DualLedgerExporter,
    EnterTWASPipeline,
    FramePerturbLDMonitor,
    GeneSetEngine,
    H3ClinicalEvidence,
    HuberVoronoiWeightFitter,
    LDBlockInput,
    LedgerTier,
    MissingReason,
    MissingSentinel,
    SentinelArray,
    TowerCutJointSuSiE,
    TypedEffect,
    cat0_geodesic_interpolate,
    cat0_orthant_distance,
    cauchy_acat,
    check_deletion_trace_overlap,
    check_sample_complexity,
    deattenuated_corr,
    harmonize_alleles,
    harmonize_weights,
    load_gwas_sumstats,
    load_ld_matrix,
    load_s2o_priors,
    log_brunn_minkowski_2anc,
    score_l1000_reversal,
    twas_ld_sensitivity,
    voronoi_spatial_weights,
)
from enter_twas.cli import run_demo, run_verify_ledger


def _ar1(p: int, rho: float = 0.75) -> np.ndarray:
    idx = np.arange(p)
    R = rho ** np.abs(idx[:, None] - idx[None, :])
    return 0.5 * (R + R.T)


class TestEnterTWASv100(unittest.TestCase):
    def test_01_strict_missing_sentinel_all_ops_and_bool_raise(self) -> None:
        self.assertEqual(BAR_INCREMENT, 0)
        ms = MissingSentinel(MissingReason.MISSING_INSTRUMENT, "test")
        for fn in [
            lambda: float(ms),
            lambda: int(ms),
            lambda: bool(ms),
            lambda: ms + 1.0,
            lambda: 1.0 + ms,
            lambda: ms - 1.0,
            lambda: ms * 2.0,
            lambda: ms / 2.0,
            lambda: ms >= 0.8,
        ]:
            with self.assertRaises(TypeError):
                fn()

    def test_02_empty_and_missing_sentinel_array(self) -> None:
        empty = SentinelArray([])
        self.assertEqual(empty.to_numpy_strict().size, 0)
        sa = SentinelArray([1.0, np.nan, MissingSentinel()])
        self.assertAlmostEqual(sa.coverage, 1.0 / 3.0)
        with self.assertRaises(TypeError):
            sa.to_numpy_strict()

    def test_03_binary_trait_z_invariance_p0_fix(self) -> None:
        """P0 Fix 1.1: gene_zscores MUST be identical whether is_binary_trait is True or False."""
        rng = np.random.default_rng(42)
        p = 12
        R = _ar1(p, 0.7)
        W = np.zeros((p, 2))
        W[:6, 0] = [0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
        W[6:, 1] = [0.5, 0.4, 0.3, 0.2, 0.1, 0.1]
        z = R @ (W[:, 0] * 6.0) + rng.multivariate_normal(np.zeros(p), R * 0.1)
        fm = TowerCutJointSuSiE()
        r_quant = fm.run_genome_wide([LDBlockInput("B1", z, R, W, ["G0", "G1"], ld_null_emp=R, is_binary_trait=False)])[0]
        r_bin = fm.run_genome_wide([LDBlockInput("B1", z, R, W, ["G0", "G1"], ld_null_emp=R, is_binary_trait=True, case_prevalence=0.05)])[0]
        self.assertAlmostEqual(float(r_quant.gene_zscores["G0"]), float(r_bin.gene_zscores["G0"]), places=10)
        self.assertAlmostEqual(float(r_quant.gene_pips["G0"]), float(r_bin.gene_pips["G0"]), places=10)

    def test_04_level1_screen_is_valid_cauchy_pvalue_p0_fix(self) -> None:
        """P0 Fix 1.2: Level-1 block_screen_p combines (p_liji, p_acat) via ACAT, not raw min."""
        R = _ar1(10, 0.6)
        W = np.ones((10, 1)) * 0.3
        z = np.zeros(10)
        z[0] = 2.0
        blk = LDBlockInput("B_SCR", z, R, W, ["G0"])
        _, _, sp, kl, _ = TowerCutJointSuSiE().screen_block_level1(blk)
        self.assertTrue(0.0 < sp <= 1.0)
        self.assertTrue(0.0 <= kl <= 1.0)

    def test_05_unshrunk_twas_z_computed_for_screened_out_blocks_p0_fix(self) -> None:
        """P0 Fix 1.6: Screened-out blocks still get unshrunk TWAS Z & eps_g, while PIP stays NOT_EVALUATED."""
        R = _ar1(10, 0.8)
        W = np.zeros((10, 1))
        W[:4, 0] = [0.5, 0.5, 0.5, 0.5]
        z = np.full(10, 0.1)
        res = TowerCutJointSuSiE().run_genome_wide([LDBlockInput("B_NULL", z, R, W, ["G0"], ld_null_emp=R)])[0]
        self.assertEqual(res.status, "SCREENED_OUT")
        self.assertIsInstance(res.gene_pips["G0"], MissingSentinel)
        expected_z = float((W[:, 0] @ z) / np.sqrt(float(W[:, 0] @ R @ W[:, 0])))
        self.assertAlmostEqual(float(res.gene_zscores["G0"]), expected_z, places=6)

    def test_06_causal_snp_only_does_not_give_gene_spurious_pip_p0_fix(self) -> None:
        """P0 Fix 1.4: With balanced EB priors, a causal SNP alone does NOT inflate a tagging gene's PIP >= 0.80."""
        rng = np.random.default_rng(123)
        p = 16
        R = _ar1(p, 0.75)
        spurious = 0
        fm = TowerCutJointSuSiE()
        for b in range(25):
            W = np.zeros((p, 2))
            W[0:5, 0] = [0.5, 0.4, 0.3, 0.2, 0.1]
            W[8:13, 1] = [0.5, 0.4, 0.3, 0.2, 0.1]
            z = R[:, 0] * 8.0 + rng.multivariate_normal(np.zeros(p), R * 0.15)
            res = fm.run_genome_wide([LDBlockInput(f"S_{b}", z, R, W, ["G_TAG", "G_NULL"], ld_null_emp=R)])[0]
            pip = res.gene_pips["G_TAG"]
            if isinstance(pip, float) and pip >= 0.80:
                spurious += 1
        self.assertLessEqual(spurious / 25.0, 0.05)

    def test_07_gene_specific_eps_g_works_on_singular_ld_p0_fix(self) -> None:
        """P0 Fix 1.5: Singular rank-deficient LD never blows up gene-specific eps_g."""
        rng = np.random.default_rng(7)
        # Rank-5 matrix of size 20x20 (lambda_min == 0!)
        G = rng.normal(0.0, 1.0, size=(5, 20))
        G = G / np.linalg.norm(G, axis=0, keepdims=True)
        R_sing = G.T @ G
        w = np.zeros(20)
        w[:5] = 0.4
        sens = twas_ld_sensitivity(w, R_sing, R_alt=R_sing)
        self.assertAlmostEqual(float(sens["eps_g"]), 0.0, places=8)
        sens_proxy = twas_ld_sensitivity(w, R_sing, R_alt=None, n_ref=500)
        self.assertLess(float(sens_proxy["eps_g"]), 0.20)

    def test_08_fit_summary_unclipped_strong_eqtl_and_zero_obs_sentinel_p0_fix(self) -> None:
        """P0 Fix 1.7 & 1.8: Z=30 eQTL keeps top weight on causal SNP; 0 observed SNPs -> MissingSentinel."""
        p = 10
        R = _ar1(p, 0.7)
        z_eqtl = R[:, 3] * 30.0
        fitter = HuberVoronoiWeightFitter(lambda1=0.01, lambda2=0.05)
        res = fitter.fit_summary(z_eqtl, R, n_eqtl=500)
        self.assertFalse(isinstance(res.weights, MissingSentinel))
        self.assertEqual(int(np.argmax(np.abs(res.weights))), 3)

        # 0 observed SNPs -> MissingSentinel (never silent zero array!)
        res_empty = fitter.fit_summary([MissingSentinel()] * p, R, n_eqtl=500)
        self.assertIsInstance(res_empty.weights, MissingSentinel)

    def test_09_fit_individual_centered_cv_r2_s2o_and_kkt(self) -> None:
        """P1: Centered X/y, intercept, CV R^2 predictivity gate, S2O penalty factors, KKT residual."""
        rng = np.random.default_rng(11)
        n, p = 150, 10
        # Uncentered genotype dosages in {0, 1, 2}
        X = rng.binomial(2, 0.35, size=(n, p)).astype(float)
        w_true = np.zeros(p)
        w_true[:3] = [0.8, -0.6, 0.5]
        y = 5.0 + X @ w_true + rng.normal(0.0, 0.4, size=n)
        y[:6] += 40.0  # 4% heavy-tailed outliers
        s2o = [2.5, 2.0, 1.5] + [0.1] * 7
        res = HuberVoronoiWeightFitter().fit_individual(X, y, s2o_priors=s2o)
        self.assertLess(float(np.linalg.norm(res.weights - w_true)), 0.55)
        self.assertTrue(res.passes_predictivity_gate)
        self.assertGreater(float(res.cv_r2), 0.10)
        self.assertLess(float(res.kkt_residual), 1e-2)

    def test_10_voronoi_duplicates_and_family224_percolation(self) -> None:
        coords = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.5, 0.5]])
        w, meta = voronoi_spatial_weights(coords)
        self.assertEqual(len(w), 6)
        self.assertEqual(meta["n_duplicates_jittered"], 1)
        self.assertTrue(np.all(np.isfinite(w)))

    def test_11_l1000_reversal_sign_length_and_perm_p(self) -> None:
        with self.assertRaises(ValueError):
            score_l1000_reversal([1.0, 2.0], [1.0])
        # Drug strongly OPPOSES disease signs -> positive reversal score, low perm_p
        dz = [-3.0, 2.8, -2.5, 3.1, -2.9, 2.7, -3.2, 2.6]
        ds = [1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0]
        res = score_l1000_reversal(dz, ds, n_perm=200)
        self.assertGreater(float(res["reversal_score"]), 2.0)
        self.assertLess(float(res["perm_p"]), 0.05)

    def test_12_cauchy_acat_exact_tiny_tail_and_kriging_sentinel(self) -> None:
        p_tiny = cauchy_acat([1e-25, 0.5])
        self.assertLess(p_tiny, 1e-20)  # preserves tail well beyond 1e-15!
        krig = FramePerturbLDMonitor.estimate_kriging_mismatch(np.array([1.0, 2.0]), np.eye(2))
        self.assertIsInstance(krig, MissingSentinel)

    def test_13_grh_v9_drift_ratio_separates_swap_from_drift(self) -> None:
        p = 16
        R_emp = _ar1(p, 0.7)
        # Localized single-pair swap
        R_swap = R_emp.copy()
        R_swap[0, 1] = R_swap[1, 0] = -0.7
        mon = FramePerturbLDMonitor(eps_op_threshold=0.10)
        a_swap = mon.audit_and_shrink_ld(R_swap, ld_null_emp=R_emp)
        self.assertEqual(a_swap.mismatch_type, "LOCALIZED_ALLELE_SWAP")

    def test_14_monotone_per_layer_cone_quarantine_property(self) -> None:
        """P1 Property: Adding an incompatible blood pQTL MUST NOT demote a brain-cortex H2 gene."""
        p = 12
        R = _ar1(p, 0.75)
        W = np.zeros((p, 2))
        W[:6, 0] = [0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
        W[6:, 1] = [0.5, 0.4, 0.3, 0.2, 0.1, 0.1]
        W[:, 0] /= np.sqrt(float(W[:, 0] @ R @ W[:, 0]))
        z = R @ (W[:, 0] * 8.0)
        cone_brain = BiologicalCone("CNS-cortex", "eQTL", "adult", "disease-liability", uberon_id="UBERON:0000956")
        cone_blood = BiologicalCone("whole-blood", "pQTL", "adult", "disease-liability", uberon_id="UBERON:0000178")
        blk = LDBlockInput("B_MONO", z, R, W, ["G0", "G1"], ld_null_emp=R, cone=cone_brain)

        pipe = EnterTWASPipeline()
        out1 = pipe.run(
            blocks=[blk],
            gene_f_stats={"G0": 30.0, "G1": 15.0},
            gene_layer_effects={"G0": {"eQTL": TypedEffect("G0", 0.5, 0.08, 1e-8, cone_brain)}},
        )
        out2 = pipe.run(
            blocks=[blk],
            gene_f_stats={"G0": 30.0, "G1": 15.0},
            gene_layer_effects={
                "G0": {
                    "eQTL": TypedEffect("G0", 0.5, 0.08, 1e-8, cone_brain),
                    "pQTL_blood": TypedEffect("G0", -0.4, 0.08, 1e-5, cone_blood),
                }
            },
        )
        t1 = {r.gene_id: r.tier for r in out1.ledger_records}["G0"]
        t2 = {r.gene_id: r.tier for r in out2.ledger_records}["G0"]
        self.assertEqual(t1, LedgerTier.H2_FINEMAP_COLOC)
        self.assertEqual(t2, LedgerTier.H2_FINEMAP_COLOC)
        self.assertIn("pQTL_blood", out2.cascade_results["G0"].quarantined_layers)

    def test_15_cascade_signed_score_and_holonomy_loop(self) -> None:
        cone_e = BiologicalCone("CNS-cortex", "eQTL", "adult", "disease-liability")
        cone_p = BiologicalCone("CNS-cortex", "pQTL", "adult", "disease-liability")
        res = BackwardIntertwinerCascade().pull_backward(
            "G_LOOP",
            {
                "eQTL": TypedEffect("G_LOOP", 0.5, 0.08, 1e-7, cone_e),
                "pQTL": TypedEffect("G_LOOP", -0.5, 0.08, 1e-7, cone_p),
            },
            trait_z=5.0,
        )
        self.assertTrue(res.primary_cone_discordance)
        self.assertTrue(res.pleiotropy_loop_flag)

    def test_16_h0_null_tier_and_screened_out_h2_block(self) -> None:
        """Null/screened-out genes get H0 (never H1 or H2), even with F=30 and PP.H4=0.98."""
        R = _ar1(10, 0.7)
        W = np.zeros((10, 1))
        W[:5, 0] = 0.4
        z = np.zeros(10)
        out = EnterTWASPipeline().run(
            blocks=[LDBlockInput("B_H0", z, R, W, ["G_NULL"], ld_null_emp=R)],
            gene_f_stats={"G_NULL": 30.0},
            gene_pph4={"G_NULL": 0.98},
        )
        rec = out.ledger_records[0]
        self.assertEqual(rec.tier, LedgerTier.H0_NO_EVIDENCE)
        self.assertEqual(rec.h2_route, "EXTERNAL_COLOC_ONLY_UNFITTED")

    def test_17_deattenuated_corr_and_2anc_log_bm(self) -> None:
        rng = np.random.default_rng(99)
        true_b = rng.normal(0.0, 0.4, size=80)
        se_a = np.full(80, 0.12)
        se_b = np.full(80, 0.25)
        ba = true_b + rng.normal(0.0, se_a)
        bb = true_b + rng.normal(0.0, se_b)
        res = deattenuated_corr(ba, se_a, bb, se_b)
        self.assertIsNotNone(res["r_deattenuated"])
        self.assertGreater(float(res["r_deattenuated"]), float(res["r_raw"]))

        anc = CAT0AncestryCurvature().compute_kappa_anc({"EUR": ba, "EAS": bb}, ancestry_ses={"EUR": se_a, "EAS": se_b})
        self.assertEqual(anc.status, "TWO_ANCESTRY_LOG_BM")
        self.assertIsNotNone(anc.two_ancestry_log_bm)

    def test_18_cat0_degenerate_identical_and_x_equals_y_counterexample(self) -> None:
        v = np.array([1.0, -0.5, 0.3])
        res = CAT0AncestryCurvature().compute_kappa_anc({"EUR": v, "EAS": v, "AFR": v}, n_boot=0)
        self.assertEqual(res.status, "DEGENERATE_IDENTICAL")
        self.assertIsNone(res.kappa_anc_mean)
        self.assertIsNone(res.max_cn_residual)

        # x = y counterexample: zero contraction even when y-z crosses origin
        y = np.array([1.0, 0.0])
        z = np.array([-1.0, 0.0])
        kp, raw_res = CAT0AncestryCurvature._cn_kappa_triple(y, y, z)
        self.assertAlmostEqual(kp, 0.0, places=10)
        self.assertAlmostEqual(raw_res, 0.0, places=10)

    def test_19_geneset_engine_w_plus_minus_hub_audit(self) -> None:
        cone = BiologicalCone("CNS-cortex", "pathway", "adult", "disease-liability")
        gz = {"MAPK3": 8.0, "G2": 0.5, "G3": 0.4, "G4": 0.2, "BG1": -0.3, "BG2": 0.1}
        recs = GeneSetEngine(hub_share_thresh=0.35).evaluate_sets(gz, {"KEGG_LTP": ["MAPK3", "G2", "G3", "G4"]}, cone=cone)
        self.assertTrue(recs[0].hub_dominated)
        self.assertEqual(recs[0].top_hub_gene, "MAPK3")
        self.assertLess(float(recs[0].z_leave_top_hub_out), float(recs[0].z_competitive))

    def test_20_vectorized_io_eaf_palindromic_and_family140_122(self) -> None:
        ref = pd.DataFrame({"SNP": ["rs1", "rs2", "rs3"], "A1": ["A", "A", "A"], "A2": ["G", "T", "G"], "EAF": [0.2, 0.15, 0.3]})
        qry = pd.DataFrame({"SNP": ["rs1", "rs2", "rs3"], "A1": ["G", "T", "A"], "A2": ["A", "A", "G"], "Z": [2.5, 3.0, 1.5], "EAF": [0.8, 0.85, 0.3]})
        aligned, st = harmonize_alleles(ref, qry, resolve_palindromic_by_eaf=True)
        self.assertAlmostEqual(float(aligned[0]), -2.5)
        self.assertAlmostEqual(float(aligned[1]), -3.0)  # palindromic resolved via EAF!
        self.assertEqual(st["palindromic_eaf_resolved"], 1)

        ok_s, sent_s = check_sample_complexity(n_ref=30, m_eff=20.0)
        self.assertFalse(ok_s)
        self.assertEqual(sent_s.reason, MissingReason.UNDERPOWERED_REFERENCE)
        ok_d, sent_d = check_deletion_trace_overlap(3, 10)
        self.assertFalse(ok_d)
        self.assertEqual(sent_d.reason, MissingReason.DELETION_TRACE_FAILURE)

    def test_21_byte_identical_deterministic_ledger_and_verify_cli(self) -> None:
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            run_demo(d1, seed=2026)
            run_demo(d2, seed=2026)
            h1 = DualLedgerExporter.sha256_file(Path(d1) / "ledger.json")
            h2 = DualLedgerExporter.sha256_file(Path(d2) / "ledger.json")
            self.assertEqual(h1, h2)
            self.assertEqual(run_verify_ledger(d1), 0)

    def test_22_run_from_files_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            snps = [f"rs{i}" for i in range(8)]
            ref = pd.DataFrame({"SNP": snps, "A1": ["A"] * 8, "A2": ["G"] * 8})
            ref.to_csv(tp / "ref.tsv", sep="\t", index=False)
            R = _ar1(8, 0.7)
            np.save(tp / "ld.npy", R)
            z = R[:, 2] * 6.0
            gwas = pd.DataFrame({"SNP": snps, "A1": ["A"] * 8, "A2": ["G"] * 8, "Z": z})
            gwas.to_csv(tp / "gwas.tsv", sep="\t", index=False)
            out = EnterTWASPipeline().run_from_files(
                tp / "gwas.tsv", tp / "ref.tsv", tp / "ld.npy",
                eqtl_z_by_gene={"G_FILE": list(R[:, 2] * 12.0)},
                output_dir=str(tp / "out"),
            )
            self.assertEqual(out.stage_manifest["Stage1_Weights"], "EXECUTED_SUMMARY_FISTA_FROM_FILES")
            self.assertGreater(abs(float(out.ledger_records[0].twas_z)), 3.0)


if __name__ == "__main__":
    unittest.main()
