# Enter-TWAS (`v0.4.0`)

**Enter-TWAS** is a zero-imputation, auditable multi-omic Transcriptome-Wide Association Study (TWAS) framework for Python (`>=3.10`). It combines outlier-resistant cis-weight estimation, operator-norm LD mismatch auditing, cross-omic directional discordance quarantine, two-stage block screening with joint gene-SNP SuSiE-RSS fine-mapping, CAT(0) orthant-cone cross-ancestry geometric diagnostics, and strict evidence-tier auditing (`H1` / `H2` / `H3`).

## Installation

```bash
pip install git+https://github.com/cheungngo/enter-twas.git@v0.4.0
```

For local development and running the benchmark / reproduction suite:

```bash
git clone https://github.com/cheungngo/enter-twas.git
cd enter-twas
pip install -e .
```

## Quick Start

Run the built-in deterministic demo:

```bash
python -m enter_twas.cli demo --out ./demo_out
```

Run the self-contained public end-to-end fixture (allele flipping, palindromic SNP drop, missing omic layer, screened-out block H2 protection, and strict `allow_nan=False` JSON export):

```bash
python fixtures/run_public_fixture.py --out ./fixture_out
```

Minimal Python API example:

```python
import numpy as np
from enter_twas import (
    BiologicalCone,
    EnterTWASPipeline,
    LDBlockInput,
    TypedEffect,
)

p = 12
idx = np.arange(p)
R = 0.75 ** np.abs(idx[:, None] - idx[None, :])
W = np.zeros((p, 2))
W[:6, 0] = [0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
W[6:, 1] = [0.5, -0.4, 0.3, -0.2, 0.2, -0.1]
W[:, 0] /= np.sqrt(W[:, 0] @ R @ W[:, 0])
z_gwas = R @ (W[:, 0] * 7.5)

block = LDBlockInput(
    block_id="chr1_block1",
    z_gwas=z_gwas,
    ld_ref=R,
    grex_weights=W,
    gene_ids=["GENE_A", "GENE_B"],
    ld_null_emp=R,
)
cone = BiologicalCone("CNS-cortex", "eQTL", "adult", "disease-liability")
effects = {
    "GENE_A": {"eQTL": TypedEffect("GENE_A", 0.45, 0.08, 1e-8, cone)},
    "GENE_B": {"eQTL": TypedEffect("GENE_B", 0.02, 0.09, 0.82, cone)},
}

pipe = EnterTWASPipeline()
out = pipe.run(
    blocks=[block],
    gene_layer_effects=effects,
    gene_f_stats={"GENE_A": 25.0, "GENE_B": 14.0},
    gene_pph4={"GENE_A": 0.92, "GENE_B": 0.10},
)
for rec in out.ledger_records:
    print(rec.gene_id, rec.fit_status, rec.tier.value, rec.pip, rec.h2_route)
```

## Runtime Invariants & Evidence Rules

- **Zero-Imputation Invariant ($\perp_{\text{MISS}} \neq 0.0$):** Missing instruments, unmeasured omic layers, and screened-out blocks are represented as `MissingSentinel` objects (`MISSING_INSTRUMENT`, `NOT_EVALUATED`, `CONE_DISCORDANCE`, `DEGENERATE_GEOMETRY`, `INVALID_INPUT`). Calling `float()` raises `TypeError`, and JSON exports enforce `allow_nan=False`.
- **Evidence-Tier Separation (`BAR_INCREMENT = 0`):** `BAR_INCREMENT = 0` is enforced as a runtime invariant in the evidence ledger. Genes meeting prespecified statistical criteria (`fit_status == "FITTED"`, `F >= 10`, `PIP >= 0.80`, `LD eps_op < 0.25`, no cone discordance) are classified under Tier `H2` (prespecified evidence criteria), while `H3` clinical/pharmacological evidence is stored in an orthogonal field and never alters `H1`/`H2` classification. Screened-out or unfitted genes can never be promoted to `H2` via external `PP.H4` alone.

## Verification & Reproduction

Run the 20-case unit and regression test suite:

```bash
python -m unittest discover -s tests -v
```

See [`docs/REPRODUCTION.md`](docs/REPRODUCTION.md) for the exact command-to-table and command-to-figure map reproducing all Gates A–D results archived in `results/`.

## Architecture Reference

Enter-TWAS is organized into six modular stages (with internal design cross-references to the Enter Calculus Companion notation):

1. **Stage 1 (`weights.py`) — Robust Cis-Weight Estimation:** Huber-Voronoi regularized regression for individual-level, spatial, and summary-level (FISTA) cis-eQTL weights.
2. **Stage 2 (`ld_audit.py`) — LD & Multi-Tissue Audit:** Operator-norm LD mismatch auditing (`EMPIRICAL_COMPARATOR` when target null LD is available; `PROXY_HEURISTIC` otherwise), diagonal shrinkage, and correlated multi-tissue meta-Z calibration (`Frame-Perturb` / ACAT).
3. **Stage 3 (`cascade.py`) — Cross-Omic Polarity & Cascade Audit:** Typed biological cone checks (`Pos-Split-A`) that quarantine sign-flipping cross-layer effects without coercing them to zero.
4. **Stage 4 (`finemap.py`) — Two-Stage Block Screening & Joint SuSiE-RSS:** Level-1 `min(p_LiJi, p_ACAT)` block screening (`VPVNP-Tower-Cut-A`) followed by joint gene-SNP SuSiE-RSS with an explicit null-effect component and infinitesimal background variance.
5. **Stage 5 (`cat0.py`) — CAT(0) Cross-Ancestry Diagnostic:** Origin-glued orthant-cone geodesic geometry on signed effect/Z profiles (with explicit `DEGENERATE_IDENTICAL` and `INSUFFICIENT_PROFILES` guards). Treated as a geometric diagnostic, not a standalone causal proof.
6. **Stage 6 (`ledger.py`, `pipeline.py`, `io.py`) — Auditable Ledger & Allele-Harmonizing I/O:** Explicit allele harmonization (strict opt-in `allow_id_only=True` when alleles are absent; duplicate SNP rejection) and SHA256-manifested exports.

## License

MIT License. See [`LICENSE`](LICENSE).
