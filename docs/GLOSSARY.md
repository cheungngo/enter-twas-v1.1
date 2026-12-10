# Enter-TWAS v1.0.0 Terminology Glossary

This glossary maps every **Enter Calculus Companion** (`enter.grok.me/browse`) and **OpenAI Mathematical Component** (`enter.grok.me/openai`) name used in `enter-twas v1.0.0` to its exact standard statistical genetics or numerical analysis equivalent.

| Enter / OpenAI Term | Module | Standard Statistical / Genetics Equivalent |
|---|---|---|
| `BAR_INCREMENT = 0` | `types.py`, `ledger.py` | Prespecified runtime evidence-tier invariant preventing observational association (`H1`) from being promoted to fine-mapped colocalization (`H2`) or clinical efficacy (`has_h3_evidence`) without passing explicit quantitative gates |
| $\perp_{\text{MISS}} \neq 0.0$ (`MissingSentinel`) | `types.py` | Explicit typed missing-value sentinel raising `TypeError` on arithmetic or boolean coercion to prevent silent `NaN -> 0.0` imputation |
| `Huber-Voronoi` (`Enter-Voronoi-Cone-A`) | `weights.py` | Proximal Huber + elastic-net FISTA regression with inverse-density Voronoi sample weighting for outlier-resistant cis-eQTL weight training |
| `Family 224` percolation check | `weights.py` | Spatial/pseudotime cell-density connectivity check flagging isolated outlier clusters in Voronoi weighting |
| `Family 093 / 101` log-Sobolev tail | `weights.py` | Sub-Gaussian concentration tail diagnostic on empirical cis-weight residuals |
| `RVW` cutoff residual sweep | `weights.py` | Residual-variance-weighted refit sweeping extreme high-residual observations with a `CutoffCertificate` |
| `S2O` functional priors | `weights.py` | PolyFun-style per-SNP $\ell_1$/$\ell_2$ penalty scaling derived from sequence-to-omics functional annotations |
| `Frame-Perturb` LD monitor | `ld_audit.py` | Operator-norm LD mismatch bound ($\|\Delta R\|_2$), gene-specific TWAS variance sensitivity $\varepsilon_g = \|w^\top \Delta R w\| / (w^\top R_{\text{ref}} w)$, and bounded Ledoit-Wolf-style shrinkage ($\rho \le 0.25$) |
| `GRH-v9` HS-vs-op drift ratio | `ld_audit.py` | Ratio $\|\Delta R\|_F / \|\Delta R\|_2$ distinguishing localized allele swaps (low ratio) from diffuse ancestry LD drift (high ratio) |
| `Family 239 / 219` spectral-edge check | `ld_audit.py` | Marchenko-Pastur / extreme eigenvalue edge check flagging rank-deficient or ill-conditioned LD panels |
| `W+/-` leverage audit | `ld_audit.py`, `genesets.py` | Positive/negative leverage decomposition quantifying whether a meta-Z or pathway Z is dominated by a single hub SNP or hub gene |
| `Pos-Split-A` cone quarantine | `cascade.py`, `types.py` | Monotone per-layer biological-cone compatibility check (tissue/modality/stage/trait ontology); quarantines incompatible peripheral layers without demoting a supported primary-cone gene |
| `Oai119-A` info-capacity weights | `cascade.py` | Hellinger / Fisher-information capacity weighting across multi-omic layers |
| `P2-Holonomy-ST` / `Oai282-A` holonomy curl | `cascade.py` | Triangle sign-inconsistency curl across `(layer_a, layer_b, trait)` flagging pleiotropic or regulatory-loop sign reversals |
| `Tower-Cut` + Joint SuSiE-RSS | `finemap.py` | Two-stage locus screening (`ACAT(p_LiJi, p_ACAT)`) + Benjamini-Bogomolov selective within-block BH + Empirical-Bayes joint gene+SNP SuSiE-RSS |
| `Oai227-A / 234 / 222` TAP jamming check | `finemap.py` | Thouless-Anderson-Palmer (TAP) spectral-radius diagnostic flagging collinearity-induced spin-glass jamming in SuSiE-RSS (`glassy_ld_jamming`) |
| `Enter-FTQC` KL-Chernoff tail | `finemap.py` | Kullback-Leibler / Chernoff upper tail certificate on block-level signal-to-noise |
| `Family 091 / 220` 2-ancestry Log-BM & ballisticity | `cat0.py` | Log-Brunn-Minkowski contraction and directional ballistic alignment for two-ancestry effect vectors (paired with primary deattenuated correlation) |
| `CAT(0)` orthant-cone $\kappa_{\text{anc}}$ | `cat0.py` | Experimental non-positively-curved metric diagnostic measuring cross-ancestry sign-orthant geometric contraction (non-causal; secondary to deattenuated correlation) |
| `Family 140` / `Family 122` I/O gates | `io.py` | Reference sample-size floor (`UNDERPOWERED_REFERENCE`) and missingness-pattern deletion-trace check (`DELETION_TRACE_FAILURE`) |
| `ISP-Lean` `DocumentaryRubric` | `types.py`, `ledger.py` | Four-field structured audit metadata (`claim_scope`, `assumptions`, `failure_mode`, `evidence_tier`) attached to outputs |
| `Oai280-A / Oai290-A` Dual-Ledger | `ledger.py` | Separation of `observed_signature`, `mechanistic_claim`, and `sector_certificate` in deterministic JSON ledgers |
