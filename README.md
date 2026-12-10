# Enter-TWAS (`enter_twas` v0.2.0)

Operator-bounded, cone-typed, multi-omic, and cross-ancestry TWAS framework uniting all five 2025–2026 TWAS frontiers (`cTWAS`/`TGVIS`/`mFABIO`, `scPrediXcan`/`MOD-scTWAS`/`TWiST`/`SAIGE-QTL`, `OTTERS`/`EXPRESSO`, `isoTWAS`/`3'aTWAS`/`ASTWAS`/`OPERA`, and `Borzoi`/`AlphaGenome` S2O priors) with the mathematical engines of the Enter Calculus Companion (`https://enter.grok.me/`).

Standing evidentiary lock: **`BAR_INCREMENT = 0`** (`bot_MISS != 0.0`).

## Six-Stage Package Architecture
- `enter_twas.types`: `BiologicalCone`, `MissingSentinel` (`bot != 0.0`), `SentinelArray` (lifted mean/sum with coverage tracking), `LedgerTier` (`H1`/`H2`/`H3`), `H3ClinicalEvidence`, and `BAR_INCREMENT = 0`.
- `enter_twas.weights`: Stage 1 `HuberVoronoiWeightFitter` (`Enter-Voronoi-Cone-A` Huber–Voronoi `L2/L1` IRLS + FISTA summary-level xQTL trainer with `Borzoi`/`AlphaGenome` S2O prior anchoring, `SAIGE-QTL` count dispersion weights, `X-Cutoff-B` cis-window `RVW` sweep, and Huber-clipped L1000 reversal).
- `enter_twas.ld_audit`: Stage 2 `FramePerturbLDMonitor` (`Enter-Frame-Perturb-A` operator-norm LD mismatch + Kriging null-Z residual diagnostic, `Oai300-Paving-Audit-A` spectral paving, correlated multi-tissue Stouffer + Cauchy-ACAT fallback, and projection-free `W+/-` polygenicity split).
- `enter_twas.cascade`: Stage 3 `BackwardIntertwinerCascade` (Family `293-02` backward intertwiners + transitive commutant check, `isoTWAS`/`ASTWAS` multi-isoform ACAT with sign-switch flag, and `Pos-Split-A` cone quarantine).
- `enter_twas.finemap`: Stage 4 `TowerCutJointSuSiE` (`VPVNP-Tower-Cut-A` Li–Ji `M_eff` + dyadic Chebyshev survival pruning + Benjamini–Bogomolov selective FDR + joint probit/linear SuSiE with `TGVIS` infinitesimal background and 95% purity-filtered credible sets).
- `enter_twas.cat0`: Stage 5 `CAT0AncestryCurvature` (`VPVNP-CAT0-Price-A` BHV orthant cone metric `kappa_anc` with bootstrap 95% CI, pseudotime trajectory curvature, and unique Sturm Fréchet mean).
- `enter_twas.ledger`: Stage 6 `DualLedgerExporter` (`H1`/`H2`/`H3` promotion gates, orthogonal `H3` clinical attachment, `ledger.json`, `ledger_genes.csv`, `SHA256` `cache_manifest.json`, `DEVIATIONS.md`, and `MASTER_summary.txt`).
- `enter_twas.io`: Summary GWAS/xQTL/S2O/LD loaders with strand-safe allele harmonization (`bot != 0.0`).
- `enter_twas.pipeline` & `enter_twas.cli`: End-to-end `EnterTWASPipeline` and `enter-twas demo` CLI.

## Installation & Verification
```bash
pip install -e .
python3 -m unittest discover -s tests -v
python3 benchmarks/run_benchmarks.py
python3 -m enter_twas.cli demo --out demo_out
```
