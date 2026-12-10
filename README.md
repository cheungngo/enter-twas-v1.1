# Enter-TWAS (`v1.0.0`)

**Operator-Bounded, Cone-Typed, Auditable Transcriptome-Wide Association Study Framework**

[![Version](https://img.shields.io/badge/version-1.0.0-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![BAR_INCREMENT](https://img.shields.io/badge/BAR__INCREMENT-0-critical.svg)](#standing-runtime-invariants)

**Enter-TWAS** is a pure-Python (`NumPy` / `SciPy` / `pandas`) 6-stage TWAS, multi-omic fine-mapping, pathway-set auditing, and cross-ancestry framework grounded in the [Enter Calculus Companion](https://enter.grok.me/browse) (`Enter-BioInfo-Methods-A`, `O.1`–`P2` companions, and 16 OpenAI mathematical modules from [enter.grok.me/openai](https://enter.grok.me/openai)).

---

## Standing Runtime Invariants

1. **`BAR_INCREMENT = 0` (Epistemic Lock):** Observational association (`H1`), fine-mapped colocalization (`H2`), and clinical/pharmacovigilance evidence (`has_h3_evidence`, an orthogonal flag) are strictly separated by prespecified runtime gates. Null or screened-out genes receive `H0` (`H0_NO_EVIDENCE`) and can never be promoted to `H2` by external colocalization alone.
2. **$\perp_{\text{MISS}} \neq 0.0$ (`MissingSentinel`):** Missing instruments, palindromic SNPs, unmeasured omic layers, or screened-out PIPs are represented by an explicit `MissingSentinel` object that raises `TypeError` on all arithmetic (`+`, `-`, `*`, `/`), `float()`, `int()`, and `bool()` coercions, and serializes cleanly under strict `allow_nan=False` JSON.
3. **Byte-Identical Deterministic Ledgers:** `ledger.json` and `ledger_genes.csv` are byte-identical across repeated runs (timestamps are isolated in `run_meta.json`), with SHA-256 verification via `enter-twas verify-ledger`.

---

## Architecture (6 Stages + Cone-Typed Gene-Set Engine)

| Stage | Module | Standard Statistical Function & Enter / OpenAI Components |
|---|---|---|
| **I/O** | `enter_twas/io.py` | Vectorized allele harmonization (optional EAF palindromic resolution), strict LD validation, `Family 140` reference sample floor, `Family 122` deletion-trace check |
| **1. Weights** | `enter_twas/weights.py` | Centered proximal Huber + elastic-net FISTA with restart & KKT check, outlier-robust Spearman CV $R^2$ predictivity gate, PolyFun-style S2O penalty factors, unclipped summary FISTA + optional DENTIST filter, duplicate-safe Voronoi weights (`Family 224` percolation, `Family 093/101` log-Sobolev tail), signed L1000 reversal + permutation $p$-value |
| **2. LD Audit** | `enter_twas/ld_audit.py` | Gene-specific TWAS LD sensitivity $\varepsilon_g = \|w^\top \Delta R w\|/(w^\top R_{\text{ref}} w)$, GRH-v9 HS-vs-op drift classifier (`LOCALIZED_ALLELE_SWAP` vs `DIFFUSE_ANCESTRY_DRIFT`), `Family 239/219` spectral-edge check, bounded shrinkage ($\le 0.25$), exact Liu & Xie `cauchy_acat`, $W^\pm$ leverage audit |
| **3. Cascade** | `enter_twas/cascade.py` | **Monotone per-layer cone quarantine** (`Pos-Split-A`: an incompatible peripheral layer quarantines only that layer without demoting a primary brain-cortex H2 gene), signed permutation-calibrated cascade score, `Oai119-A` Hellinger info-capacity weights, `P2-Holonomy-ST` / `Oai282-A` triangle holonomy curl, Cochran $Q$ / $I^2$ / DL random-effects pooling |
| **4. Fine-Map** | `enter_twas/finemap.py` | Valid Level-1 Cauchy screen `ACAT(p_LiJi, p_ACAT)`, unshrunk TWAS $Z$ & $\varepsilon_g$ for every gene in every block, binary-vs-quantitative Z invariance (no probit Z-scaling), corrected SuSiE-RSS with balanced gene/SNP priors & EB variance updates, `Oai227-A/234/222` TAP spin-glass jamming check, KL-Chernoff tail, true Benjamini-Bogomolov within-block BH & genome-wide BH FDR |
| **5. Ancestry** | `enter_twas/cat0.py` | Primary measurement-error-aware **deattenuated correlation** + concordant sign test, **2-ancestry Log-Brunn-Minkowski (`Family 091`) & ballistic alignment (`Family 220`)**, plus symmetric experimental CAT(0) orthant-cone diagnostic |
| **6. Ledger** | `enter_twas/ledger.py` | `H0`/`H1`/`H2` classification + orthogonal `has_h3_evidence`, dual-ledger `observed_signature` / `mechanistic_claim` / `sector_certificate` (`Oai280-A`/`Oai290-A`), deterministic `ledger.json`, `run_meta.json`, `DEVIATIONS.md`, `MASTER_summary.txt`, SHA-256 `cache_manifest.json` |
| **Pathways** | `enter_twas/genesets.py` | Cone-typed `GeneSetEngine`: competitive $Z$, ACAT, $W^\pm$ hub-dominance audit, and leave-top-hub-out $Z$ |

See [`docs/GLOSSARY.md`](docs/GLOSSARY.md) for a 1-to-1 crosswalk between Enter/OpenAI terminology and standard statistical terms.

---

## Quickstart & CLI

```bash
pip install -e .

# 1. Run all 22 unit, P0/P1 regression, and determinism tests
python3 -m unittest discover -s tests -v

# 2. Run deterministic end-to-end demo and verify SHA-256 ledger integrity
python3 -m enter_twas.cli demo --out results/synthetic/demo_output
python3 -m enter_twas.cli verify-ledger results/synthetic/demo_output

# 3. Run built-in calibration checks (null, causal-SNP-only, gene-causal)
python3 -m enter_twas.cli simulate --mode null --n-rep 250
python3 -m enter_twas.cli simulate --mode snp-only --n-rep 40
python3 -m enter_twas.cli simulate --mode gene-causal --n-rep 40
```

---

## Verified v1.0.0 Benchmark & Validation Gates

All results are archived with SHA-256 manifests under `results/` (see [`docs/REPRODUCTION.md`](docs/REPRODUCTION.md)):

- **Unit & Calibration Suite:** `22/22` tests passing (`0.15s`); CLI null calibration $\lambda_{\text{GC}} = 0.937$ (`0/500` H2 FPs); causal-SNP-only spurious gene PIP `0/40 (0.0%)`; gene-causal power `40/40 (100.0%)`.
- **Gate A (5-Seed Stress & Calibration Freeze):** `0/200` LD-mismatch ghost PIPs (1-sided 95% upper $\le 1.49\%$); `6.7x` outlier L2 error reduction (`OLS 1.860` vs `HV 0.278`); 6-tissue null FPR `0.0512` vs naive `0.3628`; `250/250` cross-cone quarantines + `1.00` monotone per-layer isolation; mixed-block `Power = 0.900 (45/50)`, `FDR = 0.000`, `CS coverage = 1.000 (45/45)`, `3.35x` Tower-Cut speedup; null $\lambda_{\text{GC}} = 0.914$; causal-SNP-only `0/100` spurious gene PIPs; binary/quantitative max PIP diff `0.00`.
- **Gate B (6-Regime Competitor Suite, `[in-house approx]` + `SimpleSafeguard`):** R1 10% LD mismatch: Enter-TWAS `FDR = 0.000 (15/15 TP, 0 FP)` vs `cTWAS/TGVIS/mFABIO/SimpleSafeguard` `FDR = 0.250 (15/15 TP, 5 FP)`; R2 5% SC outliers: `13.6x` L2 error reduction vs `TWiST/scPrediXcan`; R3 cross-layer sign flips: `100%` vs `0%` quarantine; R4 binary prevalence sweep: `FDR = 0.000, Power = 1.000 (20/20 TP)`; R5 rare-variant S2O priors beats `OTTERS`; R6 5-ancestry CAT(0) separation `+0.6667` with `DEGENERATE_IDENTICAL` negative control.
- **Gate C (Real-Cohort Translational Validation, `cgr-v2.grok.me`):** `1` completed frozen pathway-set validation (`086S_EnterTWAS_v2`: `32` QC-pass traits, `1` quarantined sparse trait `FTD`, `ANX_STROM_2026` deduplicated at $r = 0.998731$, median $\lambda_{\text{GC}}$ calibration `4.64 -> 1.57` in `SCZ2026_EUR`, `1` high-PIP pathway `KEGG_LTP_ALL` `PIP = 0.8253` replicating in `SCZ2026_EAS` and `SCZ_TRS`) + `6` uncounted pending Google Drive cohort templates (`102AVD`, `097AvC`, `080JvF`, `105AvA_E`, `096AvAxA`, `074DvB_F`).
- **Gate D (Ablations & Formal Checks):** `9` single/combined ablation configs + `6/6` verified formal/numerical checks (Neumann LD + $\varepsilon_g$, paving condition monotonicity, BB selective avg-FDP, CAT(0) CN inequality + $x=y$ counterexample, TAP spin-glass jamming, holonomy curl + monotone quarantine).

---

## Citation

See [`CITATION.cff`](CITATION.cff) and [`docs/Enter_TWAS_v1.0.0_Manuscript_and_SuppNote.pdf`](docs/Enter_TWAS_v1.0.0_Manuscript_and_SuppNote.pdf).
