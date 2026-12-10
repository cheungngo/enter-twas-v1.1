"""Stage 4: Two-Level Block Screening & Joint Probit/Linear SuSiE Fine-Mapping.

Implements Level-1 block screening (minimum of Li-Ji M_eff Bonferroni and ACAT
block screening score, plus a diagnostic dyadic Chebyshev tail score) followed by
Level-2 joint GReX + direct-SNP SuSiE fine-mapping with TGVIS-style infinitesimal
background and mFABIO-style binary probit scaling.

Statistical contract:
  - Screened-out blocks emit MissingSentinel(NOT_EVALUATED) for gene_pips,
    gene_zscores, ld_epsilon_op, and max_snp_pip (never numeric 0.0).
  - When LD audit flags mismatch/ill-conditioning (ld_variance_inflation_applied=True),
    Stage 4 inflates the infinitesimal background variance sigma_inf_sq rather than
    switching the SuSiE model to ACAT.
  - gene_selective_pass records a marginal gene p-value threshold flag at
    alpha_2 * |A_1| / L (not a standalone within-block FDR proof on SuSiE PIPs).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.stats import norm

from .ld_audit import FramePerturbLDMonitor, cauchy_acat
from .types import MaybeFloat, MissingReason, MissingSentinel


def liji_effective_tests(ld_matrix: np.ndarray) -> float:
    """Li-Ji (2005) effective number of independent tests M_eff from LD eigenvalues."""
    R = 0.5 * (np.asarray(ld_matrix, dtype=float) + np.asarray(ld_matrix, dtype=float).T)
    eigs = np.maximum(np.linalg.eigvalsh(R), 0.0)
    m_eff = 0.0
    for lam in eigs:
        if lam > 0.0:
            m_eff += (1.0 if lam >= 1.0 else 0.0) + (lam - np.floor(lam))
    return max(float(m_eff), 1.0)


@dataclass
class CredibleSet:
    """Purity-filtered SuSiE credible set over joint [Genes, SNPs] features."""

    cs_id: int
    feature_names: List[str]
    gene_members: List[str]
    posterior_mass: float
    purity_min_abs_r: float

    @property
    def coverage(self) -> float:
        """Alias for posterior_mass (within-block posterior sum, not empirical simulation coverage)."""
        return self.posterior_mass


@dataclass
class LDBlockInput:
    """Single approximately independent LD block for screening + Joint SuSiE."""

    block_id: str
    z_gwas: np.ndarray              # shape (p_snps,)
    ld_ref: np.ndarray              # shape (p_snps, p_snps)
    grex_weights: np.ndarray        # shape (p_snps, n_genes)
    gene_ids: List[str]
    ld_null_emp: Optional[np.ndarray] = None
    is_binary_trait: bool = False
    case_prevalence: float = 0.50


@dataclass
class BlockFineMapResult:
    """Fine-mapping result for one LD block with explicit FITTED / SCREENED_OUT status."""

    block_id: str
    status: str  # 'FITTED' or 'SCREENED_OUT'
    survived_tower_cut: bool
    m_eff: float
    block_screen_score: float
    chebyshev_bound: float
    selective_fdr_alpha: float
    gene_pips: Dict[str, MaybeFloat]
    gene_zscores: Dict[str, MaybeFloat]
    gene_selective_pass: Dict[str, Optional[bool]]
    max_snp_pip: MaybeFloat
    credible_set_genes: List[str]
    credible_sets: List[CredibleSet]
    ld_variance_inflation_applied: bool
    ld_epsilon_op: MaybeFloat
    ld_audit_mode: str  # 'EMPIRICAL_COMPARATOR', 'PROXY_HEURISTIC', or 'NOT_EVALUATED'
    sigma_inf_sq: float
    converged: Optional[bool] = None
    n_iter: int = 0

    @property
    def block_pvalue(self) -> float:
        """Backward-compatible alias for block_screen_score."""
        return self.block_screen_score

    @property
    def used_acat_fallback(self) -> bool:
        """Backward-compatible alias for ld_variance_inflation_applied (Stage 4 inflates sigma_inf_sq)."""
        return self.ld_variance_inflation_applied


class TowerCutJointSuSiE:
    """Stage 4: Two-level block pruner + joint GReX/SNP SuSiE fine-mapper."""

    def __init__(
        self,
        alpha_level1: float = 0.05,
        alpha_level2: float = 0.05,
        n_effects_L: int = 5,
        prior_var_gene: float = 1.00,
        prior_var_snp: float = 0.05,
        cs_coverage: float = 0.95,
        cs_min_purity: float = 0.50,
        max_iter: int = 40,
        tol: float = 1e-4,
        ld_monitor: Optional[FramePerturbLDMonitor] = None,
    ) -> None:
        self.alpha_level1 = alpha_level1
        self.alpha_level2 = alpha_level2
        self.n_effects_L = n_effects_L
        self.prior_var_gene = prior_var_gene
        self.prior_var_snp = prior_var_snp
        self.cs_coverage = cs_coverage
        self.cs_min_purity = cs_min_purity
        self.max_iter = max_iter
        self.tol = tol
        self.ld_monitor = ld_monitor or FramePerturbLDMonitor()

    @staticmethod
    def _validate_block(block: LDBlockInput) -> None:
        z = np.asarray(block.z_gwas, dtype=float)
        R = np.asarray(block.ld_ref, dtype=float)
        W = np.asarray(block.grex_weights, dtype=float)
        if z.ndim != 1 or z.size == 0 or not np.all(np.isfinite(z)):
            raise ValueError(f"Block {block.block_id}: z_gwas must be a non-empty finite 1D array.")
        p = z.size
        if R.shape != (p, p) or not np.all(np.isfinite(R)):
            raise ValueError(f"Block {block.block_id}: ld_ref must be finite with shape ({p}, {p}), got {R.shape}.")
        if W.ndim != 2 or W.shape[0] != p or not np.all(np.isfinite(W)):
            raise ValueError(f"Block {block.block_id}: grex_weights must be finite with {p} rows, got {W.shape}.")
        if len(block.gene_ids) != W.shape[1]:
            raise ValueError(f"Block {block.block_id}: len(gene_ids)={len(block.gene_ids)} != W.shape[1]={W.shape[1]}.")
        if len(set(block.gene_ids)) != len(block.gene_ids):
            raise ValueError(f"Block {block.block_id}: duplicate gene_ids detected.")
        if block.ld_null_emp is not None:
            Re = np.asarray(block.ld_null_emp, dtype=float)
            if Re.shape != (p, p) or not np.all(np.isfinite(Re)):
                raise ValueError(f"Block {block.block_id}: ld_null_emp must be finite with shape ({p}, {p}).")

    def screen_block_level1(self, block: LDBlockInput) -> Tuple[bool, float, float, float]:
        """Level-1 block screen using min(p_liji, p_acat) plus diagnostic Chebyshev tail score."""
        self._validate_block(block)
        m_eff = liji_effective_tests(block.ld_ref)
        z_abs = np.abs(np.asarray(block.z_gwas, dtype=float))
        p_snps = 2.0 * norm.sf(z_abs)
        p_min = float(np.min(p_snps))
        p_liji = min(1.0, p_min * m_eff)
        p_acat = cauchy_acat(p_snps)
        screen_score = min(p_liji, p_acat)

        thresh_z2 = 2.0 * np.log(max(2.0 * m_eff, 2.0))
        delta_tower = max(0.0, float(np.max(z_abs ** 2)) / max(thresh_z2, 1.0) - 1.0)
        cheb_bound = float(np.exp(-0.5 * min(m_eff, 25.0) * (delta_tower ** 2)))

        survived = screen_score <= self.alpha_level1
        return survived, m_eff, screen_score, cheb_bound

    def _fit_joint_susie_rss(
        self,
        z_joint: np.ndarray,
        R_joint: np.ndarray,
        prior_vars: np.ndarray,
        sigma_inf_sq: float,
    ) -> Tuple[np.ndarray, np.ndarray, bool, int]:
        """Iterative Bayesian Stepwise Selection (SuSiE-RSS) with null-component option & TGVIS background.

        Includes an explicit null-effect component (log BF = 0) per single-effect row so
        weak-signal or pure-null blocks do not force unit posterior mass onto noise features.
        """
        m = len(z_joint)
        L = min(self.n_effects_L, m)
        alpha = np.zeros((L, m), dtype=float)
        mu = np.zeros((L, m), dtype=float)

        var_scale = 1.0 + max(sigma_inf_sq, 0.0)
        R_eff = R_joint + (sigma_inf_sq * np.eye(m))
        R_eff = 0.5 * (R_eff + R_eff.T)
        # Prior inclusion weight per feature vs. null weight
        log_pi_feat = -np.log(max(float(m), 1.0))
        log_pi_null = 0.0  # log(1.0) null prior odds anchor

        converged = False
        n_iter = 0
        for it in range(1, self.max_iter + 1):
            n_iter = it
            alpha_prev = alpha.copy()
            for l in range(L):
                b_other = np.sum(alpha * mu, axis=0) - alpha[l] * mu[l]
                z_res = z_joint - R_eff @ b_other

                v_j = prior_vars
                post_var = 1.0 / (1.0 / var_scale + 1.0 / np.maximum(v_j, 1e-8))
                post_mean = (post_var / var_scale) * z_res
                lbf = 0.5 * (
                    np.log(post_var / np.maximum(v_j, 1e-8))
                    + (post_mean ** 2) / np.maximum(post_var, 1e-12)
                )
                log_num = lbf + log_pi_feat
                lmax = max(float(np.max(log_num)), log_pi_null)
                w_feat = np.exp(log_num - lmax)
                w_null = float(np.exp(log_pi_null - lmax))
                denom = float(np.sum(w_feat)) + w_null
                alpha[l] = w_feat / max(denom, 1e-300)
                mu[l] = post_mean

            if float(np.max(np.abs(alpha - alpha_prev))) < self.tol:
                converged = True
                break

        pips = 1.0 - np.prod(1.0 - alpha, axis=0)
        return np.clip(pips, 0.0, 1.0), alpha, converged, n_iter

    def _extract_credible_sets(
        self,
        alpha: np.ndarray,
        R_joint: np.ndarray,
        gene_ids: Sequence[str],
        n_snps: int,
    ) -> List[CredibleSet]:
        """Extract purity-filtered credible sets from SuSiE alpha rows."""
        n_genes = len(gene_ids)
        names = list(gene_ids) + [f"SNP_{i}" for i in range(n_snps)]
        cs_list: List[CredibleSet] = []
        seen_sets = set()
        for l in range(alpha.shape[0]):
            row = alpha[l]
            if float(np.sum(row)) < self.cs_coverage:
                continue  # null component carries > (1 - cs_coverage) mass; no CS emitted
            order = np.argsort(row)[::-1]
            cumsum = np.cumsum(row[order])
            k_cut = int(np.searchsorted(cumsum, self.cs_coverage) + 1)
            k_cut = min(k_cut, len(order))
            members = order[:k_cut]
            post_mass = float(np.sum(row[members]))
            if len(members) > max(10, int(0.4 * len(row))):
                continue
            sub_R = np.abs(R_joint[np.ix_(members, members)])
            purity = float(np.min(sub_R)) if sub_R.size > 0 else 0.0
            if purity < self.cs_min_purity:
                continue
            key = tuple(sorted(int(m) for m in members))
            if key in seen_sets:
                continue
            seen_sets.add(key)
            feat_names = [names[int(idx)] for idx in members]
            g_members = [names[int(idx)] for idx in members if int(idx) < n_genes]
            cs_list.append(
                CredibleSet(
                    cs_id=len(cs_list) + 1,
                    feature_names=feat_names,
                    gene_members=g_members,
                    posterior_mass=post_mass,
                    purity_min_abs_r=purity,
                )
            )
        return cs_list

    def run_genome_wide(self, blocks: Sequence[LDBlockInput]) -> List[BlockFineMapResult]:
        """Execute two-level screening + Joint SuSiE across all LD blocks."""
        if not blocks:
            return []
        block_ids = [b.block_id for b in blocks]
        if len(set(block_ids)) != len(block_ids):
            raise ValueError("Duplicate block_id entries detected in blocks.")

        L_total = len(blocks)
        screened: List[Tuple[LDBlockInput, bool, float, float, float]] = []
        n_survived = 0

        for blk in blocks:
            survived, m_eff, screen_score, cheb = self.screen_block_level1(blk)
            screened.append((blk, survived, m_eff, screen_score, cheb))
            if survived:
                n_survived += 1

        alpha2_sel = self.alpha_level2 * (max(n_survived, 1) / L_total)
        null_z = [np.asarray(blk.z_gwas, dtype=float) for blk, surv, _, _, _ in screened if not surv]
        if len(null_z) >= 2:
            bg_z = np.concatenate(null_z)
            med_chi2_gw = float(np.median(bg_z ** 2))
            sigma_inf_gw = max(0.0, (med_chi2_gw / 0.4549364) - 1.0) * 0.25
        else:
            sigma_inf_gw = 0.0
        results: List[BlockFineMapResult] = []

        for blk, survived, m_eff, screen_score, cheb in screened:
            if not survived:
                na_pip = MissingSentinel(MissingReason.NOT_EVALUATED, f"Block {blk.block_id} screened out at Level 1")
                na_z = MissingSentinel(MissingReason.NOT_EVALUATED, f"Block {blk.block_id} screened out at Level 1")
                na_eps = MissingSentinel(MissingReason.NOT_EVALUATED, f"Block {blk.block_id} LD audit not run (screened out)")
                results.append(
                    BlockFineMapResult(
                        block_id=blk.block_id,
                        status="SCREENED_OUT",
                        survived_tower_cut=False,
                        m_eff=m_eff,
                        block_screen_score=screen_score,
                        chebyshev_bound=cheb,
                        selective_fdr_alpha=alpha2_sel,
                        gene_pips={g: na_pip for g in blk.gene_ids},
                        gene_zscores={g: na_z for g in blk.gene_ids},
                        gene_selective_pass={g: None for g in blk.gene_ids},
                        max_snp_pip=na_pip,
                        credible_set_genes=[],
                        credible_sets=[],
                        ld_variance_inflation_applied=False,
                        ld_epsilon_op=na_eps,
                        ld_audit_mode="NOT_EVALUATED",
                        sigma_inf_sq=0.0,
                        converged=None,
                        n_iter=0,
                    )
                )
                continue

            ld_audit = self.ld_monitor.audit_and_shrink_ld(
                blk.ld_ref,
                ld_null_emp=blk.ld_null_emp,
                z_gwas_diag=(None if blk.ld_null_emp is not None else blk.z_gwas),
            )
            R_s = ld_audit.ld_shrunk
            z_gwas = np.asarray(blk.z_gwas, dtype=float).copy()

            if blk.is_binary_trait:
                k_prev = float(np.clip(blk.case_prevalence, 0.01, 0.99))
                z_thresh = float(norm.isf(k_prev))
                phi_z = float(norm.pdf(z_thresh))
                probit_scale = phi_z / np.sqrt(k_prev * (1.0 - k_prev))
                z_gwas = z_gwas * float(np.clip(probit_scale, 0.5, 1.5))

            sigma_inf_sq = sigma_inf_gw
            W = np.asarray(blk.grex_weights, dtype=float)
            n_snps, n_genes = W.shape
            W_norm = np.zeros_like(W)
            valid_gene_mask = np.ones(n_genes, dtype=bool)
            for j in range(n_genes):
                quad = float(W[:, j] @ R_s @ W[:, j])
                if quad <= 1e-12:
                    valid_gene_mask[j] = False
                else:
                    W_norm[:, j] = W[:, j] / float(np.sqrt(quad))

            z_genes = W_norm.T @ z_gwas
            R_gg = W_norm.T @ R_s @ W_norm
            R_gs = W_norm.T @ R_s
            R_joint = np.block([[R_gg, R_gs], [R_gs.T, R_s]])
            R_joint = 0.5 * (R_joint + R_joint.T)
            e_min = float(np.min(np.linalg.eigvalsh(R_joint)))
            if e_min < 1e-3:
                R_joint = R_joint + (abs(e_min) + 0.02) * np.eye(R_joint.shape[0])

            z_joint = np.concatenate([z_genes, z_gwas])
            prior_vars = np.concatenate([
                np.full(n_genes, self.prior_var_gene, dtype=float),
                np.full(n_snps, self.prior_var_snp, dtype=float),
            ])

            if ld_audit.use_acat_fallback:
                sigma_inf_sq = max(sigma_inf_sq, 0.50 + ld_audit.epsilon_op)

            pips, alpha_mat, converged, n_iter = self._fit_joint_susie_rss(
                z_joint, R_joint, prior_vars, sigma_inf_sq
            )

            gene_pips: Dict[str, MaybeFloat] = {}
            gene_zscores: Dict[str, MaybeFloat] = {}
            gene_sel_pass: Dict[str, Optional[bool]] = {}
            for j, g in enumerate(blk.gene_ids):
                if not valid_gene_mask[j]:
                    gene_pips[g] = MissingSentinel(MissingReason.INVALID_INPUT, f"{g} zero-norm GReX weight column")
                    gene_zscores[g] = MissingSentinel(MissingReason.INVALID_INPUT, f"{g} zero-norm GReX weight column")
                    gene_sel_pass[g] = None
                else:
                    gene_pips[g] = float(pips[j])
                    gene_zscores[g] = float(z_genes[j])
                    pval = float(2.0 * norm.sf(abs(z_genes[j])))
                    gene_sel_pass[g] = (pval <= alpha2_sel)

            max_snp_pip: MaybeFloat = float(np.max(pips[n_genes:])) if n_snps > 0 else 0.0
            cs_list = self._extract_credible_sets(alpha_mat, R_joint, blk.gene_ids, n_snps)
            cs_genes = sorted(
                set(
                    [g for g, pip in gene_pips.items() if isinstance(pip, float) and pip >= 0.80]
                    + [g for cs in cs_list for g in cs.gene_members]
                )
            )

            results.append(
                BlockFineMapResult(
                    block_id=blk.block_id,
                    status="FITTED",
                    survived_tower_cut=True,
                    m_eff=m_eff,
                    block_screen_score=screen_score,
                    chebyshev_bound=cheb,
                    selective_fdr_alpha=alpha2_sel,
                    gene_pips=gene_pips,
                    gene_zscores=gene_zscores,
                    gene_selective_pass=gene_sel_pass,
                    max_snp_pip=max_snp_pip,
                    credible_set_genes=cs_genes,
                    credible_sets=cs_list,
                    ld_variance_inflation_applied=ld_audit.use_acat_fallback,
                    ld_epsilon_op=float(ld_audit.epsilon_op),
                    ld_audit_mode=ld_audit.audit_mode,
                    sigma_inf_sq=sigma_inf_sq,
                    converged=converged,
                    n_iter=n_iter,
                )
            )

        return results
