# Reproduction Guide (`enter-twas` v0.4.0)

This document maps every verification check, table, and figure in the accompanying manuscript (*Enter-TWAS: An Auditable, Zero-Imputation Multi-Omic TWAS Framework*) to exact, deterministic commands in `enter-twas` v0.4.0.

## Environment

- Python `>= 3.10` (`numpy`, `scipy`, `pandas`, `sympy`, `matplotlib`)
- All commands below are run from the repository root with `PYTHONPATH=.` (or after `pip install -e .`).

## 1. Unit, Regression & Public Fixture Verification

| Check | Command | Expected Output |
|---|---|---|
| 20-case unit & P0/P1 regression suite | `python -m unittest discover -s tests -v` | `Ran 20 tests ... OK` |
| Public end-to-end fixture (allele flip, palindromic drop, missing omic layer, screened-out H2 guard) | `python fixtures/run_public_fixture.py --out results/fixture` | `ALL PUBLIC FIXTURE ASSERTIONS PASSED` + SHA256 manifest |
| Built-in CLI demo | `python -m enter_twas.cli demo --out results/synthetic/demo` | `ledger.json`, `ledger_genes.csv`, `DEVIATIONS.md`, `MASTER_summary.txt`, `cache_manifest.json` |

## 2. Manuscript Evidence Gates (Tables & Figures)

| Gate | Manuscript Artifacts | Command | Archived Output Directory |
|---|---|---|---|
| **Gate A** (Synthetic Stress Freeze, 5 seeds) | Table 1, Figure 1 | `python benchmarks/run_benchmarks.py --output-dir results/synthetic` | `results/synthetic/gateA_synthetic_freeze.json` (+ CSVs & `cache_manifest.json`) |
| **Gate B** (6-Regime In-House Approximate Comparator Benchmarks + `SimpleSafeguardBaseline`) | Table 2, Figure 2 | `python benchmarks/run_competitor_benchmarks.py --output-dir results/competitors` | `results/competitors/gateB_competitors.json` (+ CSV & `cache_manifest.json`) |
| **Gate C** (Real-Cohort Frozen Validation: `086S_EnterTWAS_v2`, pathway-set level) | Table 3, Figure 4 | `python cohorts/run_cohort_suite.py --output-dir results/cohorts --local-086s-summary <path-to-086S_summary.txt>` | `results/cohorts/gateC_cohort_manifest.json` & `086S_v2_frozen_metrics.json` |
| **Gate D** (Single + Combined Stage Ablations & Formal/Numerical Theorem Checks) | Table 4, Figure 3, Supp. Note | `python benchmarks/run_ablation_and_proofs.py --output-dir results` | `results/ablation/gateD_ablation.csv` & `results/proofs/gateD_proof_verification.json` |

## 3. Scope Notes

- **In-house comparator baselines (Gate B):** External methods (`cTWAS`, `TGVIS`, `mFABIO`, `TWiST/scPrediXcan`, `isoTWAS/OPERA`, `OTTERS`) are evaluated via documented in-house algorithmic approximations (`benchmarks/competitors.py`, explicitly labeled `[in-house approx]`) alongside a familiar `SimpleSafeguard (10% shrink)` baseline. They are not native R/Python binary executions of external packages.
- **Real-cohort scope (Gate C):** Only `086S_EnterTWAS_v2` (32 QC-passing traits x 51 standardized ageing gene sets, pathway-set evidence unit) is counted as a completed frozen validation. Six additional Drive-mounted cohort templates (`102AVD`, `097AvC`, `080JvF`, `105AvA_E`, `096AvAxA`, `074DvB_F`) are explicitly tagged `PENDING_DRIVE_TEMPLATE` and excluded from completed validation counts.
