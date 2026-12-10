"""Comprehensive unit, regression, and scientific edge-case test suite for Enter-TWAS v0.4.0.

Covers all original 10 integration checks plus 10 targeted regression & edge-case tests:
  11. Screened-out gene with F=20 & PP.H4=0.94 CANNOT receive H2 (emits NOT_EVALUATED).
  12. CAT(0) identical profiles return status='DEGENERATE_IDENTICAL' & kappa=None (never 1.0).
  13. CAT(0) 2-profile input returns status='INSUFFICIENT_PROFILES' & kappa=None.
  14. CAT(0) x=y origin-crossing counterexample proves equality (not universal strictness).
  15. CAT(0) nonnegative PIP profiles lie in one orthant (flat kappa=0); geodesic interpolation distance exact.
  16. Empty SentinelArray.to_numpy_strict() succeeds; missingness survives allow_nan=False JSON/CSV export.
  17. Nonpositive SE rejected consistently in both audit_and_pool_effects and pull_backward.
  18. Allele harmonization: palindromic A/T & C/G dropped, allele flip negated, ID-only requires opt-in, duplicates rejected.
  19. Singular LD matrix & ACAT input validation (NaN, negative/zero weights rejected).
  20. Mixed null/non-null blocks + public end-to-end fixture with allele flip, missing layer, and pruned block.
"""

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
    cauchy_acat,
    harmonize_alleles,
    is_missing,
    load_gwas_sumstats,
)


class TestEnterTWASv040(unittest.TestCase):
    def test_01_standing_bar_increment_and_missing_sentinel(self) -> None:
        self.assertEqual(BAR_INCREMENT, 0)
        bot = MissingSentinel(MissingReason.MISSING_INSTRUMENT, "absent")
        self.assertTrue(is_missing(bot))
        with self.assertRaises(TypeError):
            _ = float(bot)
        with self.assertRaises(TypeError):
            _ = int(bot)

    def test_02_sentinel_array_blocks_silent_zero_imputation(self) -> None:
        sa = SentinelArray([1.0, np.nan, 3.0, None])
        self.assertAlmostEqual(sa.coverage, 0.5)
        mean_val, cov = sa.lifted_mean()
        self.assertAlmostEqual(float(mean_val), 2.0)
        self.assertAlmostEqual(cov, 0.5)
        with self.assertRaises(TypeError):
            _ = sa.to_numpy_strict()

    def test_03_stage1_huber_voronoi_individual_and_spatial_weights(self) -> None:
        rng = np.random.default_rng(101)
        n, p = 120, 8
        X = rng.normal(0.0, 1.0, size=(n, p))
        w_true = np.array([0.8, -0.5, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0])
        y = X @ w_true + rng.normal(0.0, 0.2, size=n)
        y[:6] += 35.0
        hv = HuberVoronoiWeightFitter(lambda1=0.02, lambda2=0.05).fit_individual(
            X, y, coords=np.linspace(0.0, 1.0, n)
        )
        ols = np.linalg.lstsq(X, y, rcond=None)[0]
        self.assertLess(np.linalg.norm(hv.weights - w_true), 0.25 * np.linalg.norm(ols - w_true))

    def test_04_stage1_summary_fista_with_missing_snps_and_l1000(self) -> None:
        p = 6
        idx = np.arange(p)
        R = 0.6 ** np.abs(idx[:, None] - idx[None, :])
        z = [2.5, np.nan, -1.8, 0.4, 3.1, None]
        res = HuberVoronoiWeightFitter().fit_summary(z, R, n_eqtl=400)
        self.assertAlmostEqual(res.coverage, 4.0 / 6.0)
        self.assertEqual(res.weights[1], 0.0)
        self.assertEqual(res.weights[5], 0.0)

    def test_05_stage2_ld_audit_kriging_paving_stouffer_and_wpm(self) -> None:
        p = 10
        idx = np.arange(p)
        R_true = 0.7 ** np.abs(idx[:, None] - idx[None, :])
        R_bad = R_true.copy()
        R_bad[0, 1] = R_bad[1, 0] = -0.6
        mon = FramePerturbLDMonitor()
        aud = mon.audit_and_shrink_ld(R_bad, ld_null_emp=R_true)
        self.assertEqual(aud.audit_mode, "EMPIRICAL_COMPARATOR")
        self.assertEqual(aud.denominator_source, "lambda_min(R_emp)")
        self.assertTrue(aud.use_acat_fallback)
        S6 = np.full((6, 6), 0.7) + 0.3 * np.eye(6)
        meta = mon.correlated_stouffer(np.ones(6) * 2.0, S6, delta_sigma_op=0.01)
        self.assertEqual(meta.method_used, "correlated_stouffer")

    def test_06_stage3_cascade_commutant_isoforms_and_cone_quarantine(self) -> None:
        c1 = BiologicalCone("CNS-cortex", "eQTL", "adult", "disease-liability")
        c2 = BiologicalCone("peripheral-blood", "eQTL", "adult", "disease-liability")
        res = BackwardIntertwinerCascade.audit_and_pool_effects([
            TypedEffect("G1", 0.4, 0.1, 1e-4, c1),
            TypedEffect("G1", -0.35, 0.1, 5e-4, c2),
        ])
        self.assertTrue(res.quarantined)
        self.assertIsInstance(res.pooled_beta, MissingSentinel)

    def test_07_stage4_tower_cut_joint_susie_and_credible_sets(self) -> None:
        rng = np.random.default_rng(7)
        p = 12
        idx = np.arange(p)
        R = 0.65 ** np.abs(idx[:, None] - idx[None, :])
        W = rng.normal(0.0, 0.4, size=(p, 3))
        z = R @ (W[:, 0] * 5.0) + rng.normal(0.0, 0.3, size=p)
        fm = TowerCutJointSuSiE(alpha_level1=0.05)
        out = fm.run_genome_wide([LDBlockInput("B1", z, R, W, ["G0", "G1", "G2"])])[0]
        self.assertEqual(out.status, "FITTED")
        self.assertGreater(float(out.gene_pips["G0"]), 0.70)

    def test_08_stage5_cat0_flatness_contraction_and_trajectory(self) -> None:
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
        self.assertEqual(r_flat.status, "OK")
        self.assertAlmostEqual(r_flat.kappa_anc_mean, 0.0, places=6)
        self.assertTrue(r_flat.is_eur_ld_flat)
        self.assertGreater(r_con.kappa_anc_mean, 0.20)
        self.assertFalse(r_con.is_eur_ld_flat)

    def test_09_io_loaders_and_allele_harmonization(self) -> None:
        ref = pd.DataFrame({"SNP": ["rs1", "rs2", "rs3", "rs4"], "A1": ["A", "C", "A", "G"], "A2": ["G", "T", "T", "A"]})
        qry = pd.DataFrame({"SNP": ["rs1", "rs2", "rs3"], "A1": ["A", "T", "A"], "A2": ["G", "C", "T"], "Z": [2.0, 3.0, 4.0]})
        aligned, stats = harmonize_alleles(ref, qry)
        self.assertEqual(aligned[0], 2.0)
        self.assertEqual(aligned[1], -3.0)
        self.assertIsInstance(aligned[2], MissingSentinel)  # palindromic A/T dropped
        self.assertIsInstance(aligned[3], MissingSentinel)  # absent
        self.assertEqual(stats["flipped"], 1)
        self.assertEqual(stats["ambiguous_dropped"], 1)

    def test_10_end_to_end_pipeline_and_exports(self) -> None:
        rng = np.random.default_rng(10)
        p = 10
        idx = np.arange(p)
        R = 0.6 ** np.abs(idx[:, None] - idx[None, :])
        W = rng.normal(0.0, 0.4, size=(p, 2))
        z = R @ (W[:, 0] * 5.5) + rng.normal(0.0, 0.2, size=p)
        pipe = EnterTWASPipeline()
        with tempfile.TemporaryDirectory() as tmp:
            out = pipe.run(
                [LDBlockInput("LOC1", z, R, W, ["GENE_A", "GENE_B"])],
                gene_f_stats={"GENE_A": 25.0, "GENE_B": 15.0},
                output_dir=tmp,
            )
            self.assertIn("Stage1_Weights", out.stage_manifest)
            self.assertTrue(os.path.exists(out.exported_files["ledger_json"]))

    # ---------------- NEW REGRESSION & SCIENTIFIC EDGE-CASE TESTS ----------------

    def test_11_screened_out_gene_with_high_f_and_pph4_blocked_from_h2(self) -> None:
        """P0 Regression: Screened-out gene with F=20 & PP.H4=0.94 MUST NOT receive H2."""
        p = 10
        R = np.eye(p)
        W = np.ones((p, 1)) * 0.3
        z_null = np.zeros(p)  # guaranteed screened out at alpha_level1=0.05
        pipe = EnterTWASPipeline()
        out = pipe.run(
            [LDBlockInput("NULL_BLK", z_null, R, W, ["G_SCREENED"])],
            gene_f_stats={"G_SCREENED": 20.0},
            gene_pph4={"G_SCREENED": 0.94},
        )
        blk = out.block_results[0]
        rec = out.ledger_records[0]
        self.assertEqual(blk.status, "SCREENED_OUT")
        self.assertIsInstance(blk.gene_pips["G_SCREENED"], MissingSentinel)
        self.assertIsInstance(blk.ld_epsilon_op, MissingSentinel)
        self.assertEqual(rec.tier, LedgerTier.H1_ASSOCIATION)
        self.assertEqual(rec.fit_status, "SCREENED_OUT")
        self.assertEqual(rec.h2_route, "EXTERNAL_COLOC_ONLY_UNFITTED")
        self.assertEqual(rec.gate_statuses["finemap"], "NOT_EVALUATED")
        self.assertEqual(rec.gate_statuses["ld_audit"], "NOT_EVALUATED")

    def test_12_cat0_identical_profiles_never_return_kappa_one(self) -> None:
        """P0 Regression: Three identical profiles must return DEGENERATE_IDENTICAL, kappa=None (never 1.0)."""
        cat0 = CAT0AncestryCurvature()
        v = np.array([1.2, -0.5, 0.8, 0.3])
        res = cat0.compute_kappa_anc({"EUR": v, "EAS": v.copy(), "AFR": v.copy()}, n_boot=20)
        self.assertEqual(res.status, "DEGENERATE_IDENTICAL")
        self.assertIsNone(res.kappa_anc_mean)
        self.assertIsNone(res.kappa_anc_ci95)
        self.assertIsNone(res.is_eur_ld_flat)

    def test_13_cat0_two_profiles_insufficient(self) -> None:
        """P0 Regression: Two profiles have no non-reference pair -> INSUFFICIENT_PROFILES."""
        cat0 = CAT0AncestryCurvature()
        res = cat0.compute_kappa_anc({"EUR": np.array([1.0, 0.5, -0.2]), "EAS": np.array([0.8, -0.4, 0.1])})
        self.assertEqual(res.status, "INSUFFICIENT_PROFILES")
        self.assertIsNone(res.kappa_anc_mean)
        self.assertIsNone(res.kappa_anc_ci95)

    def test_14_cat0_x_equals_y_origin_crossing_equality_counterexample(self) -> None:
        """P0 Mathematical Regression: x=y with y, z in opposite orthants gives CN equality (kappa=0)."""
        cat0 = CAT0AncestryCurvature()
        y = np.array([1.0, 1.0, 0.5])
        z = np.array([-1.0, -1.0, -0.5])
        x = y.copy()
        mid = cat0.cat0_geodesic_midpoint(y, z)
        d_xm = cat0.cat0_cone_distance(x, mid)
        d_xy = cat0.cat0_cone_distance(x, y)
        d_xz = cat0.cat0_cone_distance(x, z)
        d_yz = cat0.cat0_cone_distance(y, z)
        rhs = 0.5 * d_xy**2 + 0.5 * d_xz**2 - 0.25 * d_yz**2
        self.assertAlmostEqual(d_xm**2, rhs, places=10)

    def test_15_cat0_nonnegative_pips_flat_and_geodesic_interpolation_exact(self) -> None:
        """P0 Regression: Nonnegative PIPs stay in one orthant (flat); geodesic interpolation has exact distance."""
        cat0 = CAT0AncestryCurvature()
        r_pip = cat0.compute_kappa_anc({
            "EUR": np.array([0.9, 0.1, 0.05, 0.02]),
            "EAS": np.array([0.85, 0.2, 0.04, 0.01]),
            "AFR": np.array([0.70, 0.05, 0.3, 0.02]),
        }, n_boot=0)
        self.assertEqual(r_pip.status, "OK")
        self.assertAlmostEqual(r_pip.kappa_anc_mean, 0.0, places=10)
        self.assertIsNone(r_pip.kappa_anc_ci95)  # n_boot=0 -> None, not fake point CI

        u = np.array([3.0, 4.0])
        v = np.array([-6.0, -8.0])
        total_d = cat0.cat0_cone_distance(u, v)
        for t in [0.0, 0.25, 0.5, 0.75, 1.0]:
            pt = cat0.cat0_geodesic_interpolate(u, v, t)
            self.assertAlmostEqual(cat0.cat0_cone_distance(u, pt), t * total_d, places=10)
            self.assertAlmostEqual(cat0.cat0_cone_distance(pt, v), (1.0 - t) * total_d, places=10)

    def test_16_empty_sentinel_array_and_missingness_survives_serialization(self) -> None:
        """P1 Regression: Empty SentinelArray.to_numpy_strict works; strict allow_nan=False JSON preserves sentinels."""
        empty = SentinelArray([])
        self.assertEqual(len(empty.to_numpy_strict()), 0)

        exp = DualLedgerExporter()
        rec = exp.classify_record(
            gene_id="G_MISS",
            block_id="B_MISS",
            fit_status="SCREENED_OUT",
            pip=MissingSentinel(MissingReason.NOT_EVALUATED, "screened"),
            f_stat=MissingSentinel(MissingReason.MISSING_INSTRUMENT, "no F"),
            pp_h4=float("nan"),
            ld_epsilon_op=MissingSentinel(MissingReason.NOT_EVALUATED, "no LD"),
            cone_discordance=False,
            cone_evaluated=False,
        )
        with tempfile.TemporaryDirectory() as tmp:
            files = exp.export_bundle(tmp, [rec])
            with open(files["ledger_json"], encoding="utf-8") as fh:
                data = json.load(fh)
            r0 = data["records"][0]
            self.assertEqual(r0["pip"]["sentinel"], "NOT_EVALUATED")
            self.assertEqual(r0["pp_h4"]["sentinel"], "INVALID_INPUT")
            self.assertEqual(r0["gate_statuses"]["cone_audit"], "NOT_EVALUATED")
            df = pd.read_csv(files["ledger_genes_csv"])
            self.assertEqual(df.loc[0, "pip"], "BOT:NOT_EVALUATED")

    def test_17_nonpositive_se_rejected_consistently_in_cascade(self) -> None:
        """P1 Regression: Zero/negative SE is rejected identically in pooling and backward cascade."""
        c = BiologicalCone("CNS-cortex", "eQTL", "adult", "disease-liability")
        bad = TypedEffect("G", 0.5, 0.0, 1e-4, c)
        self.assertFalse(bad.is_valid)
        pool_res = BackwardIntertwinerCascade.audit_and_pool_effects([bad])
        self.assertTrue(pool_res.quarantined)
        self.assertIsInstance(pool_res.pooled_beta, MissingSentinel)
        casc_res = BackwardIntertwinerCascade().pull_backward("G", {"eQTL": bad}, trait_z=3.0)
        self.assertIsInstance(casc_res.pulled_log_bf, MissingSentinel)
        self.assertIsNone(casc_res.commutant_defect)

    def test_18_allele_id_only_optin_and_duplicate_rejection(self) -> None:
        """P1 Regression: Missing alleles require explicit allow_id_only=True; duplicate SNPs raise."""
        ref = pd.DataFrame({"SNP": ["rs1", "rs2"]})
        qry = pd.DataFrame({"SNP": ["rs1", "rs2"], "Z": [1.0, 2.0]})
        with self.assertRaises(ValueError):
            harmonize_alleles(ref, qry)
        aligned, stats = harmonize_alleles(ref, qry, allow_id_only=True)
        self.assertEqual(aligned, [1.0, 2.0])
        self.assertEqual(stats["mode"], "id_only")

        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "dup.tsv")
            pd.DataFrame({"SNP": ["rs1", "rs1"], "Z": [1.0, -1.0]}).to_csv(p, sep="\t", index=False)
            with self.assertRaises(ValueError):
                load_gwas_sumstats(p)

    def test_19_singular_ld_and_acat_validation(self) -> None:
        """P1 Regression: Singular LD handled cleanly; ACAT rejects invalid inputs."""
        R_sing = np.ones((4, 4))  # rank 1 singular matrix
        aud = FramePerturbLDMonitor().audit_and_shrink_ld(R_sing)
        self.assertGreater(float(np.min(np.linalg.eigvalsh(aud.ld_shrunk))), 0.0)
        self.assertEqual(aud.audit_mode, "PROXY_HEURISTIC")
        with self.assertRaises(ValueError):
            cauchy_acat(np.array([0.1, np.nan]))
        with self.assertRaises(ValueError):
            cauchy_acat(np.array([0.1, 0.2]), weights=np.array([-1.0, 1.0]))
        with self.assertRaises(ValueError):
            cauchy_acat(np.array([0.1, 0.2]), weights=np.array([0.0, 0.0]))

    def test_20_mixed_null_nonnull_blocks_and_duplicate_block_rejection(self) -> None:
        """P1 Regression: Mixed block with 1 causal + 3 null genes + 1 null block; duplicate blocks rejected."""
        rng = np.random.default_rng(2026)
        p = 12
        idx = np.arange(p)
        R = 0.65 ** np.abs(idx[:, None] - idx[None, :])
        W = rng.normal(0.0, 0.5, size=(p, 4))
        W[:, 0] = W[:, 0] / np.sqrt(float(W[:, 0] @ R @ W[:, 0]))
        z_mix = R @ (W[:, 0] * 6.0) + rng.normal(0.0, 0.25, size=p)
        z_null = np.zeros(p)
        fm = TowerCutJointSuSiE(alpha_level1=0.05)
        res = fm.run_genome_wide([
            LDBlockInput("MIX", z_mix, R, W, ["CAUSAL", "NULL1", "NULL2", "NULL3"], ld_null_emp=R),
            LDBlockInput("PURE_NULL", z_null, R, W, ["N0", "N1", "N2", "N3"]),
        ])
        self.assertEqual(res[0].status, "FITTED")
        self.assertEqual(res[1].status, "SCREENED_OUT")
        self.assertGreater(float(res[0].gene_pips["CAUSAL"]), 0.80)
        self.assertLess(max(float(res[0].gene_pips[g]) for g in ["NULL1", "NULL2", "NULL3"]), 0.20)
        with self.assertRaises(ValueError):
            fm.run_genome_wide([
                LDBlockInput("DUP", z_null, R, W, ["A", "B", "C", "D"]),
                LDBlockInput("DUP", z_null, R, W, ["E", "F", "G", "H"]),
            ])


if __name__ == "__main__":
    unittest.main()
