"""Command-line interface for Enter-TWAS (demo, benchmark, test)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import numpy as np

from .finemap import LDBlockInput
from .pipeline import EnterTWASPipeline
from .types import BiologicalCone, H3ClinicalEvidence, LedgerTier, TypedEffect


def run_demo(output_dir: str, seed: int = 42) -> int:
    """Run a self-contained 6-stage Enter-TWAS demo and export all Stage 6 governance artifacts."""
    rng = np.random.default_rng(seed)
    p = 20
    idx = np.arange(p)
    R = 0.65 ** np.abs(idx[:, None] - idx[None, :])

    # Active causal block + 4 null blocks
    W_act = np.zeros((p, 2))
    W_act[4:8, 0] = 0.55
    W_act[12:16, 1] = 0.45
    z_act = R @ (W_act[:, 0] * 5.0) + rng.normal(0.0, 0.35, size=p)

    blocks = [
        LDBlockInput(
            block_id="chr3_49Mb_SLC38A3_demo",
            z_gwas=z_act,
            ld_ref=R,
            grex_weights=W_act,
            gene_ids=["SLC38A3", "BYSTANDER_A"],
            is_binary_trait=True,
            case_prevalence=0.20,
        )
    ]
    for b in range(4):
        W_null = rng.normal(0.0, 0.25, size=(p, 2))
        z_null = rng.multivariate_normal(np.zeros(p), R)
        blocks.append(
            LDBlockInput(
                block_id=f"null_block_{b+1}",
                z_gwas=z_null,
                ld_ref=R,
                grex_weights=W_null,
                gene_ids=[f"NULL_G{b}_1", f"NULL_G{b}_2"],
            )
        )

    c_eqtl = BiologicalCone("CNS-cortex", "eQTL", "adult", "disease-liability")
    c_pqtl = BiologicalCone("CNS-cortex", "pQTL", "adult", "disease-liability")
    c_blood = BiologicalCone("peripheral-blood", "eQTL", "adult", "disease-liability")

    layer_map = {
        "SLC38A3": {
            "eQTL": TypedEffect("SLC38A3_e", 0.42, 0.08, 1e-7, c_eqtl),
            "pQTL": TypedEffect("SLC38A3_p", 0.35, 0.09, 1e-4, c_pqtl),
        },
        "BYSTANDER_A": {
            "eQTL": TypedEffect("BYS_e", 0.30, 0.09, 1e-3, c_eqtl),
            "pQTL": TypedEffect("BYS_p", -0.25, 0.09, 5e-3, c_blood),
        },
    }
    h3_map = {
        "SLC38A3": [
            H3ClinicalEvidence(
                gene_id="SLC38A3",
                drug_or_intervention="Glutamine-transport modulator (demo)",
                source="FAERS",
                safety_gate_passed=True,
                effect_summary="No disproportionality signal in demo safety audit",
                disproportionality_ror=0.92,
            )
        ]
    }
    ancestry_profiles = {
        "EUR": np.array([0.85, 0.45, 0.25, 0.15, 0.10]),
        "EAS": np.array([0.80, -0.35, 0.15, 0.10, 0.05]),
        "AFR": np.array([0.78, 0.20, -0.30, 0.05, 0.08]),
    }

    pipe = EnterTWASPipeline()
    out = pipe.run(
        blocks=blocks,
        gene_f_stats={"SLC38A3": 36.5, "BYSTANDER_A": 22.0},
        gene_pph4={"SLC38A3": 0.94, "BYSTANDER_A": 0.88},
        gene_layer_effects=layer_map,
        gene_h3_clinical=h3_map,
        ancestry_profiles=ancestry_profiles,
        output_dir=output_dir,
        study_name="Enter-TWAS-Demo",
    )
    print(f"[enter-twas demo] Audited {len(out.ledger_records)} genes -> {output_dir}")
    for k, v in (out.exported_files or {}).items():
        print(f"  - {k}: {v}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="enter-twas",
        description="Enter-TWAS: Operator-bounded, cone-typed, multi-omic & cross-ancestry TWAS",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_demo = sub.add_parser("demo", help="Run end-to-end 6-stage Enter-TWAS synthetic demo")
    p_demo.add_argument("--out", default="enter_twas_demo_out", help="Output directory")
    p_demo.add_argument("--seed", type=int, default=42, help="Random seed")

    args = parser.parse_args(argv)
    if args.cmd == "demo":
        return run_demo(args.out, seed=args.seed)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
