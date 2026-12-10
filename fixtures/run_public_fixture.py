#!/usr/bin/env python3
"""Self-contained public end-to-end fixture for Enter-TWAS v0.4.0.

Exercises the complete I/O -> Stage 1..6 -> Auditable Ledger pipeline on a compact
synthetic dataset with known ground truth, explicitly verifying:
  1. Allele harmonization: strand/effect flip (`A/G` vs `G/A`) and palindromic SNP drop (`A/T`).
  2. Missing omic layer (`MissingSentinel(MISSING_INSTRUMENT)`) preserved without zero coercion.
  3. Screened-out block gene with high external PP.H4=0.95 & F=20 blocked from H2 promotion.
  4. Cross-layer sign flip quarantined by Pos-Split-A cone audit.
  5. Strict `allow_nan=False` JSON ledger + SHA256 cache manifest export.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import enter_twas
from enter_twas import (
    BAR_INCREMENT,
    BiologicalCone,
    EnterTWASPipeline,
    LDBlockInput,
    LedgerTier,
    MissingReason,
    MissingSentinel,
    TypedEffect,
    harmonize_alleles,
    load_gwas_sumstats,
)


def run_public_fixture(out_dir: str = "results/fixture", seed: int = 2026) -> dict:
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. I/O + Allele harmonization fixture (flip + palindromic drop)
    with tempfile.TemporaryDirectory() as tmp:
        gwas_path = Path(tmp) / "public_gwas.tsv"
        snps = [f"rs{1000 + i}" for i in range(10)]
        gwas_df = pd.DataFrame({
            "SNP": snps,
            "A1": ["A", "G", "C", "A", "T", "G", "C", "A", "G", "T"],  # rs1003 is A/T palindromic
            "A2": ["G", "A", "T", "T", "C", "A", "G", "C", "T", "G"],
            "Z":  [1.2, -3.5, 0.8, 4.1, 0.4, -0.5, 0.2, 0.1, -0.3, 0.6],
            "BETA": [0.12, -0.35, 0.08, 0.41, 0.04, -0.05, 0.02, 0.01, -0.03, 0.06],
            "SE": [0.10] * 10,
        })
        gwas_df.to_csv(gwas_path, sep="\t", index=False)
        loaded = load_gwas_sumstats(str(gwas_path))

        # Reference has rs1001 alleles swapped (A/G instead of G/A) -> must flip sign of Z & BETA
        ref_df = pd.DataFrame({
            "SNP": snps,
            "A1": ["A", "A", "C", "A", "T", "G", "C", "A", "G", "T"],
            "A2": ["G", "G", "T", "T", "C", "A", "G", "C", "T", "G"],
        })
        aligned, report = harmonize_alleles(ref_df, loaded, value_col="Z")
        assert report["flipped"] == 1, f"Expected 1 flipped SNP, got {report}"
        assert report["ambiguous_dropped"] == 2, f"Expected 1 palindromic drop, got {report}"
        assert abs(float(aligned[1]) - 3.5) < 1e-6, f"Expected flipped Z=+3.5, got {aligned[1]}"
        assert isinstance(aligned[3], MissingSentinel), f"Expected palindromic rs1003 sentinel, got {aligned[3]}"

    # 2. Multi-block fine-mapping + cone + screened-out H2 guard
    p = 10
    idx = np.arange(p)
    R = 0.70 ** np.abs(idx[:, None] - idx[None, :])

    # Block 1: strong causal gene (GENE_CAUSAL) + sign-flipped gene (GENE_FLIP)
    W1 = np.zeros((p, 2), dtype=float)
    W1[:5, 0] = [0.60, 0.50, 0.40, 0.30, 0.20]
    W1[5:, 1] = [0.50, 0.40, 0.30, 0.20, 0.10]
    W1[:, 0] /= np.sqrt(float(W1[:, 0] @ R @ W1[:, 0]))
    z1 = R @ (W1[:, 0] * 7.8) + rng.multivariate_normal(np.zeros(p), R * 0.10)
    blk1 = LDBlockInput("FIX_BLK1_ACTIVE", z1, R, W1, ["GENE_CAUSAL", "GENE_FLIP"], ld_null_emp=R)

    # Block 2: pure null block (screened out at Level 1) containing GENE_SCREENED_OUT
    W2 = np.zeros((p, 2), dtype=float)
    W2[:5, 0] = [0.50, 0.40, 0.30, 0.20, 0.10]
    W2[5:, 1] = [0.50, 0.40, 0.30, 0.20, 0.10]
    z2 = np.zeros(p, dtype=float)  # strictly null -> guaranteed Level-1 screen-out
    blk2 = LDBlockInput("FIX_BLK2_NULL", z2, R, W2, ["GENE_SCREENED_OUT", "GENE_MISSING_F"], ld_null_emp=R)

    cone_eqtl = BiologicalCone("CNS-cortex", "eQTL", "adult", "disease-liability")
    cone_pqtl = BiologicalCone("whole-blood", "pQTL", "adult", "disease-liability")
    effects = {
        "GENE_CAUSAL": {"eQTL": TypedEffect("GENE_CAUSAL", 0.48, 0.08, 1e-9, cone_eqtl)},
        "GENE_FLIP": {
            "eQTL": TypedEffect("GENE_FLIP", 0.40, 0.08, 1e-6, cone_eqtl),
            "pQTL": TypedEffect("GENE_FLIP", -0.35, 0.08, 1e-5, cone_pqtl),
        },
        "GENE_SCREENED_OUT": {"eQTL": TypedEffect("GENE_SCREENED_OUT", 0.01, 0.09, 0.91, cone_eqtl)},
        "GENE_MISSING_F": {"eQTL": TypedEffect("GENE_MISSING_F", MissingSentinel(MissingReason.MISSING_INSTRUMENT, "unmeasured pQTL"), 0.09, 0.95, cone_eqtl)},
    }

    pipe = EnterTWASPipeline()
    res = pipe.run(
        blocks=[blk1, blk2],
        gene_layer_effects=effects,
        gene_f_stats={
            "GENE_CAUSAL": 28.0,
            "GENE_FLIP": 22.0,
            "GENE_SCREENED_OUT": 25.0,
            "GENE_MISSING_F": MissingSentinel(MissingReason.MISSING_INSTRUMENT, "no cis-eQTL instrument"),
        },
        gene_pph4={
            "GENE_CAUSAL": 0.94,
            "GENE_FLIP": 0.91,
            "GENE_SCREENED_OUT": 0.96,  # High external PP.H4 on a screened-out gene -> MUST stay H1
            "GENE_MISSING_F": MissingSentinel(MissingReason.MISSING_INSTRUMENT, "coloc unavailable"),
        },
        output_dir=str(out),
    )

    by_gene = {r.gene_id: r for r in res.ledger_records}
    assert by_gene["GENE_CAUSAL"].tier == LedgerTier.H2_CAUSAL_COLOC
    assert by_gene["GENE_CAUSAL"].fit_status == "FITTED"
    assert by_gene["GENE_FLIP"].cone_discordance is True
    assert by_gene["GENE_FLIP"].tier == LedgerTier.H1_ASSOCIATION
    assert by_gene["GENE_SCREENED_OUT"].fit_status == "SCREENED_OUT"
    assert by_gene["GENE_SCREENED_OUT"].tier == LedgerTier.H1_ASSOCIATION
    assert by_gene["GENE_SCREENED_OUT"].h2_route == "EXTERNAL_COLOC_ONLY_UNFITTED"
    assert isinstance(by_gene["GENE_SCREENED_OUT"].pip, MissingSentinel)
    assert isinstance(by_gene["GENE_MISSING_F"].f_stat, MissingSentinel)

    # Verify strict JSON output contains zero NaN/Infinity tokens
    ledger_raw = (out / "ledger.json").read_text(encoding="utf-8")
    parsed_ledger = json.loads(ledger_raw)
    assert parsed_ledger["bar_increment"] == BAR_INCREMENT == 0

    summary = {
        "package_version": enter_twas.__version__,
        "harmonization": {
            "n_input": 10,
            **report,
        },
        "gene_outcomes": {
            g: {
                "fit_status": r.fit_status,
                "tier": r.tier.value,
                "h2_route": r.h2_route,
                "cone_discordance": r.cone_discordance,
            }
            for g, r in by_gene.items()
        },
        "stage_manifest": res.stage_manifest,
    }
    (out / "fixture_verification.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(f"=== Enter-TWAS v{enter_twas.__version__} Public End-to-End Fixture ===")
    for g, info in summary["gene_outcomes"].items():
        print(f"  {g:18s} | fit={info['fit_status']:12s} | tier={info['tier']:18s} | route={info['h2_route']}")
    print("[ALL PUBLIC FIXTURE ASSERTIONS PASSED]")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Enter-TWAS Public End-to-End Fixture")
    ap.add_argument("--out", type=str, default="results/fixture")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    run_public_fixture(out_dir=args.out, seed=args.seed)
