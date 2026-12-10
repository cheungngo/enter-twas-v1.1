# Reproducing Enter-TWAS v1.0.0 Results

All tables, figures, and SHA-256 archived manifests in the `Enter-TWAS v1.0.0` manuscript can be reproduced deterministically from the repository root with Python 3.10+ (`numpy`, `scipy`, `pandas`, `sympy`, `matplotlib`).

## 1. Unit, P0/P1 Regression & Calibration Tests

```bash
python3 -m unittest discover -s tests -v
python3 -m enter_twas.cli simulate --mode null --n-rep 250
python3 -m enter_twas.cli simulate --mode snp-only --n-rep 40
python3 -m enter_twas.cli simulate --mode gene-causal --n-rep 40
```

## 2. Public End-to-End Fixture & Deterministic Ledger Verification

```bash
python3 fixtures/run_public_fixture.py --out results/fixture
python3 -m enter_twas.cli verify-ledger results/fixture
python3 -m enter_twas.cli demo --out results/synthetic/demo_output
python3 -m enter_twas.cli verify-ledger results/synthetic/demo_output
```

## 3. Gates A, B, C, and D Benchmark Suites

```bash
# Gate A: 5-seed synthetic stress & calibration freeze
python3 benchmarks/run_benchmarks.py --output-dir results/synthetic

# Gate B: 6-regime competitor benchmark suite ([in-house approx] + SimpleSafeguard)
python3 benchmarks/run_competitor_benchmarks.py --output-dir results/competitors

# Gate C: Real-cohort validation manifest (pass local 086S summary if Drive is unmounted)
python3 cohorts/run_cohort_suite.py --output-dir results/cohorts \
    --local-086s-summary /path/to/086S_EnterTWAS_v2_MASTER_summary.txt

# Gate D: Leave-one-stage-out + combined ablations & 6 formal/numerical checks
python3 benchmarks/run_ablation_and_proofs.py --output-dir results
```

## 4. Regenerating Publication Figures & Manuscript PDF

```bash
python3 make_figures_v100.py
cd docs
pdflatex -interaction=nonstopmode Enter_TWAS_v1.0.0_Manuscript_and_SuppNote.tex
pdflatex -interaction=nonstopmode Enter_TWAS_v1.0.0_Manuscript_and_SuppNote.tex
```
