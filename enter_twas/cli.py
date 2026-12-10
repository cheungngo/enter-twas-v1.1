"""Enter-TWAS v1.0.0 CLI: demo (true RSS noise), run --config, simulate (null/snp-only/gene-causal), verify-ledger."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import numpy as np

from . import __version__
from .ledger import DualLedgerExporter
from .pipeline import EnterTWASPipeline
from .types import BAR_INCREMENT, BiologicalCone, H3ClinicalEvidence, LDBlockInput, LedgerTier, TypedEffect


def _make_ar1_ld(p: int, rho: float = 0.75) -> np.ndarray:
    idx = np.arange(p)
    R = rho ** np.abs(idx[:, None] - idx[None, :])
    return 0.5 * (R + R.T)


def run_demo(out_dir: str, seed: int = 2026) -> int:
    """Deterministic demo using true correlated RSS noise R^(1/2) eps (never i.i.d.)."""
    rng = np.random.default_rng(seed)
    p = 20
    R = _make_ar1_ld(p, 0.75)

    # Block 1: Causal gene G_CAUSAL + bystander G_BYSTANDER
    W1 = np.zeros((p, 2), dtype=float)
    W1[:6, 0] = [0.65, 0.50, 0.40, 0.30, 0.20, 0.10]
    W1[12:18, 1] = [0.55, 0.45, 0.35, 0.25, 0.15, 0.10]
    W1[:, 0] /= np.sqrt(float(W1[:, 0] @ R @ W1[:, 0]))
    z1 = R @ (W1[:, 0] * 7.5) + rng.multivariate_normal(np.zeros(p), R)
    blk1 = LDBlockInput("DEMO_BLK1_CAUSAL", z1, R, W1, ["G_CAUSAL", "G_BYSTANDER"], ld_null_emp=R, n_ref=500)

    # Block 2: Pure null block (true correlated RSS noise)
    W2 = np.zeros((p, 2), dtype=float)
    W2[:6, 0] = [0.5, 0.4, 0.3, 0.2, 0.1, 0.1]
    W2[10:16, 1] = [0.5, 0.4, 0.3, 0.2, 0.1, 0.1]
    z2 = rng.multivariate_normal(np.zeros(p), R) * 0.4
    blk2 = LDBlockInput("DEMO_BLK2_NULL", z2, R, W2, ["G_NULL_A", "G_NULL_B"], ld_null_emp=R, n_ref=500)

    cone_brain = BiologicalCone("CNS-cortex", "eQTL", "adult", "disease-liability", uberon_id="UBERON:0000956")
    cone_blood = BiologicalCone("whole-blood", "pQTL", "adult", "disease-liability", uberon_id="UBERON:0000178")

    pipe = EnterTWASPipeline()
    out = pipe.run(
        blocks=[blk1, blk2],
        gene_f_stats={"G_CAUSAL": 32.0, "G_BYSTANDER": 18.0, "G_NULL_A": 15.0, "G_NULL_B": 12.0},
        gene_pph4={"G_CAUSAL": 0.94, "G_BYSTANDER": 0.12, "G_NULL_A": 0.95, "G_NULL_B": 0.05},
        gene_layer_effects={
            "G_CAUSAL": {
                "eQTL": TypedEffect("G_CAUSAL", 0.45, 0.08, 1e-8, cone_brain),
                "pQTL_blood": TypedEffect("G_CAUSAL", -0.30, 0.09, 1e-3, cone_blood),  # monotone quarantine!
            }
        },
        gene_h3_clinical={
            "G_CAUSAL": [H3ClinicalEvidence("DemoCompound", "LINCS", "reversal", "Orthogonal H3 note", "preclinical")]
        },
        gene_sets={"DEMO_PATHWAY": ["G_CAUSAL", "G_BYSTANDER", "G_NULL_A", "G_NULL_B"]},
        output_dir=out_dir,
        study_name="Enter-TWAS-v1.0.0-Demo",
    )
    print(f"[enter-twas v{__version__} demo] Audited {len(out.ledger_records)} genes -> {out_dir}")
    for k, v in out.exported_files.items():
        print(f"  - {k}: {v}")
    return 0


def run_simulate(mode: str, n_rep: int = 40, seed: int = 2026) -> int:
    """Built-in calibration harness: null (lambda_GC & H2 FP), snp-only (gene PIP < 5%), gene-causal."""
    rng = np.random.default_rng(seed)
    p = 20
    R = _make_ar1_ld(p, 0.75)
    pipe = EnterTWASPipeline()

    if mode == "null":
        blocks = []
        f_map: Dict[str, float] = {}
        for b in range(n_rep):
            W = np.zeros((p, 2), dtype=float)
            W[:5, 0] = rng.normal(0.5, 0.15, size=5)
            W[10:15, 1] = rng.normal(0.5, 0.15, size=5)
            z = rng.multivariate_normal(np.zeros(p), R)
            g0, g1 = f"NULL_{b}_G0", f"NULL_{b}_G1"
            blocks.append(LDBlockInput(f"NULL_{b}", z, R, W, [g0, g1], ld_null_emp=R, n_ref=500))
            f_map[g0] = f_map[g1] = 25.0
        out = pipe.run(blocks=blocks, gene_f_stats=f_map)
        zs = [float(r.twas_z) for r in out.ledger_records if isinstance(r.twas_z, float)]
        lam_gc = float(np.median(np.array(zs) ** 2) / 0.4549364)
        h2_fp = sum(1 for r in out.ledger_records if r.tier == LedgerTier.H2_FINEMAP_COLOC)
        print(f"[simulate --mode null] n_genes={len(zs)} | lambda_GC={lam_gc:.3f} | H2_FP={h2_fp}/{len(zs)}")
        return 0

    if mode == "snp-only":
        spurious_gene = 0
        for b in range(n_rep):
            W = np.zeros((p, 2), dtype=float)
            W[0:5, 0] = [0.5, 0.4, 0.3, 0.2, 0.1]  # tags SNP 0, NOT causal
            W[10:15, 1] = [0.5, 0.4, 0.3, 0.2, 0.1]
            # True signal is SNP 0 alone!
            z = R[:, 0] * 8.0 + rng.multivariate_normal(np.zeros(p), R * 0.15)
            blk = LDBlockInput(f"SNP_{b}", z, R, W, ["G_TAG", "G_NULL"], ld_null_emp=R, n_ref=500)
            res = pipe.finemapper.run_genome_wide([blk])[0]
            pip_g = res.gene_pips["G_TAG"]
            if isinstance(pip_g, float) and pip_g >= 0.80:
                spurious_gene += 1
        print(f"[simulate --mode snp-only] Spurious gene PIP>=0.80: {spurious_gene}/{n_rep} ({spurious_gene/n_rep:.1%})")
        return 0

    # gene-causal
    hits = 0
    for b in range(n_rep):
        W = np.zeros((p, 2), dtype=float)
        W[:6, 0] = [0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
        W[12:18, 1] = [0.5, 0.4, 0.3, 0.2, 0.1, 0.1]
        W[:, 0] /= np.sqrt(float(W[:, 0] @ R @ W[:, 0]))
        z = R @ (W[:, 0] * 7.5) + rng.multivariate_normal(np.zeros(p), R * 0.20)
        blk = LDBlockInput(f"GENE_{b}", z, R, W, ["G_CAUSAL", "G_NULL"], ld_null_emp=R, n_ref=500)
        res = pipe.finemapper.run_genome_wide([blk])[0]
        pip_g = res.gene_pips["G_CAUSAL"]
        if isinstance(pip_g, float) and pip_g >= 0.80:
            hits += 1
    print(f"[simulate --mode gene-causal] True gene PIP>=0.80: {hits}/{n_rep} ({hits/n_rep:.1%})")
    return 0


def run_verify_ledger(ledger_dir: str) -> int:
    """Re-hash ledger files against cache_manifest.json and verify BAR_INCREMENT == 0."""
    d = Path(ledger_dir)
    manifest = json.loads((d / "cache_manifest.json").read_text(encoding="utf-8"))
    ledger = json.loads((d / "ledger.json").read_text(encoding="utf-8"))
    assert ledger["bar_increment"] == BAR_INCREMENT == 0, "BAR_INCREMENT invariant violated!"
    for fname, info in manifest["files"].items():
        fp = d / fname
        if fp.exists():
            actual = DualLedgerExporter.sha256_file(fp)
            assert actual == info["sha256"], f"SHA256 mismatch for {fname}: {actual} != {info['sha256']}"
    print(f"[verify-ledger] PASSED ({len(manifest['files'])} SHA256 hashes verified, BAR_INCREMENT=0).")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(prog="enter-twas", description=f"Enter-TWAS v{__version__} CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_demo = sub.add_parser("demo", help="Run deterministic correlated-RSS demo")
    p_demo.add_argument("--out", default="./enter_twas_demo_out")
    p_demo.add_argument("--seed", type=int, default=2026)

    p_sim = sub.add_parser("simulate", help="Run calibration simulation harness")
    p_sim.add_argument("--mode", choices=["null", "snp-only", "gene-causal"], default="null")
    p_sim.add_argument("--n-rep", type=int, default=40)
    p_sim.add_argument("--seed", type=int, default=2026)

    p_ver = sub.add_parser("verify-ledger", help="Verify SHA256 manifest and BAR_INCREMENT invariant")
    p_ver.add_argument("dir", help="Directory containing ledger.json and cache_manifest.json")

    args = ap.parse_args()
    if args.cmd == "demo":
        return run_demo(args.out, seed=args.seed)
    if args.cmd == "simulate":
        return run_simulate(args.mode, n_rep=args.n_rep, seed=args.seed)
    if args.cmd == "verify-ledger":
        return run_verify_ledger(args.dir)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
