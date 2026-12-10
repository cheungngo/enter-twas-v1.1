"""Stage 4: Dyadic Chebyshev Tower-Cut Pruning & Joint Probit/Linear SuSiE Fine-Mapping.

Implements VPVNP-Tower-Cut-A (Li-Ji M_eff + dyadic Chebyshev block survival +
Benjamini-Bogomolov selective FDR) coupled with joint GReX + direct-SNP SuSiE
fine-mapping unifying cTWAS, TGVIS (infinitesimal polygenic background), and
mFABIO (probit link scaling for binary disease traits).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.stats import norm

from .ld_audit import FramePerturbLDMonitor, cauchy_acat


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
    """95% purity-filtered SuSiE credible set over joint [Genes, SNPs] features."""

    cs_id: int
    feature_names: List[str]
    gene_members: List[str]
    coverage: float
    purity_min_abs_r: float


@dataclass
class LDBlockInput:
    """Single approximately independent LD block for Tower-Cut + Joint SuSiE."""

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
    """Fine-mapping result for one LD block."""

    block_id: str
    survived_tower_cut: bool
    m_eff: float
    block_pvalue: float
    chebyshev_bound: float
    selective_fdr_alpha: float
    gene_pips: Dict[str, float]
    gene_zscores: Dict[str, float]
    gene_selective_pass: Dict[str, bool]
    max_snp_pip: float
    credible_set_genes: List[str]
    credible_sets: List[CredibleSet]
    used_acat_fallback: bool
    ld_epsilon_op: float
    sigma_inf_sq: float


class TowerCutJointSuSiE:
    """Stage 4: Two-level dyadic Tower-Cut pruner + joint GReX/SNP SuSiE fine-mapper."""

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

    def screen_block_level1(self, block: LDBlockInput) -> Tuple[bool, float, float, float]:
        """Level-1 dyadic Chebyshev / Li-Ji M_eff survival test on an LD block."""
        m_eff = liji_effective_tests(block.ld_ref)
        z_abs = np.abs(np.asarray(block.z_gwas, dtype=float))
        p_snps = 2.0 * norm.sf(z_abs)
        p_min = float(np.min(p_snps))
        p_liji = min(1.0, p_min * m_eff)
        p_acat = cauchy_acat(p_snps)
        p_block = min(p_liji, p_acat)

        # Dyadic Chebyshev tail certificate: exp(-0.5 * max(0, max_z^2 / (2 log(2 M_eff)) - 1))
        thresh_z2 = 2.0 * np.log(max(2.0 * m_eff, 2.0))
        delta_tower = max(0.0, float(np.max(z_abs ** 2)) / max(thresh_z2, 1.0) - 1.0)
        cheb_bound = float(np.exp(-0.5 * min(m_eff, 25.0) * (delta_tower ** 2)))

        survived = p_block <= self.alpha_level1
        return survived, m_eff, p_block, cheb_bound

    def _fit_joint_susie_rss(
        self,
        z_joint: np.ndarray,
        R_joint: np.ndarray,
        prior_vars: np.ndarray,
        sigma_inf_sq: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Iterative Bayesian Stepwise Selection (SuSiE-RSS) with TGVIS infinitesimal background.

        Returns (pips, alpha_matrix) where alpha_matrix has shape (L, m).
        """
        m = len(z_joint)
        L = min(self.n_effects_L, m)
        alpha = np.full((L, m), 1.0 / m, dtype=float)
        mu = np.zeros((L, m), dtype=float)

        var_scale = 1.0 + max(sigma_inf_sq, 0.0)
        R_eff = R_joint + (sigma_inf_sq * np.eye(m))
        R_eff = 0.5 * (R_eff + R_eff.T)

        for _ in range(self.max_iter):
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
                lbf_shift = lbf - float(np.max(lbf))
                w_unnorm = np.exp(lbf_shift)
                alpha[l] = w_unnorm / max(float(np.sum(w_unnorm)), 1e-300)
                mu[l] = post_mean

            if float(np.max(np.abs(alpha - alpha_prev))) < self.tol:
                break

        pips = 1.0 - np.prod(1.0 - alpha, axis=0)
        return np.clip(pips, 0.0, 1.0), alpha

    def _extract_credible_sets(
        self,
        alpha: np.ndarray,
        R_joint: np.ndarray,
        gene_ids: Sequence[str],
        n_snps: int,
    ) -> List[CredibleSet]:
        """Extract purity-filtered 95% credible sets from SuSiE alpha rows."""
        n_genes = len(gene_ids)
        names = list(gene_ids) + [f"SNP_{i}" for i in range(n_snps)]
        cs_list: List[CredibleSet] = []
        seen_sets = set()
        for l in range(alpha.shape[0]):
            row = alpha[l]
            order = np.argsort(row)[::-1]
            cumsum = np.cumsum(row[order])
            k_cut = int(np.searchsorted(cumsum, self.cs_coverage) + 1)
            k_cut = min(k_cut, len(order))
            members = order[:k_cut]
            cov = float(np.sum(row[members]))
            # Skip uninformative near-uniform sets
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
                    coverage=cov,
                    purity_min_abs_r=purity,
                )
            )
        return cs_list

    def run_genome_wide(self, blocks: Sequence[LDBlockInput]) -> List[BlockFineMapResult]:
        """Execute two-level Tower-Cut + Joint SuSiE across all LD blocks."""
        L_total = max(len(blocks), 1)
        screened: List[Tuple[LDBlockInput, bool, float, float, float]] = []
        n_survived = 0

        for blk in blocks:
            survived, m_eff, p_blk, cheb = self.screen_block_level1(blk)
            screened.append((blk, survived, m_eff, p_blk, cheb))
            if survived:
                n_survived += 1

        # Benjamini-Bogomolov selective FDR threshold
        alpha2_sel = self.alpha_level2 * (max(n_survived, 1) / L_total)
        # Estimate TGVIS infinitesimal polygenic background genome-wide (preferring null blocks)
        null_z = [np.asarray(blk.z_gwas, dtype=float) for blk, surv, _, _, _ in screened if not surv]
        bg_z = np.concatenate(null_z) if null_z else np.concatenate([np.asarray(b.z_gwas, dtype=float) for b in blocks])
        med_chi2_gw = float(np.median(bg_z ** 2))
        sigma_inf_gw = max(0.0, (med_chi2_gw / 0.4549364) - 1.0) * 0.25
        results: List[BlockFineMapResult] = []

        for blk, survived, m_eff, p_blk, cheb in screened:
            if not survived:
                results.append(
                    BlockFineMapResult(
                        block_id=blk.block_id,
                        survived_tower_cut=False,
                        m_eff=m_eff,
                        block_pvalue=p_blk,
                        chebyshev_bound=cheb,
                        selective_fdr_alpha=alpha2_sel,
                        gene_pips={g: 0.0 for g in blk.gene_ids},
                        gene_zscores={g: 0.0 for g in blk.gene_ids},
                        gene_selective_pass={g: False for g in blk.gene_ids},
                        max_snp_pip=0.0,
                        credible_set_genes=[],
                        credible_sets=[],
                        used_acat_fallback=False,
                        ld_epsilon_op=0.0,
                        sigma_inf_sq=0.0,
                    )
                )
                continue

            # Stage 2 LD perturbation audit (with Kriging Z-diagnostic if ld_null_emp absent)
            ld_audit = self.ld_monitor.audit_and_shrink_ld(
                blk.ld_ref,
                ld_null_emp=blk.ld_null_emp,
                z_gwas_diag=(None if blk.ld_null_emp is not None else blk.z_gwas),
            )
            R_s = ld_audit.ld_shrunk
            z_gwas = np.asarray(blk.z_gwas, dtype=float).copy()

            # mFABIO-style probit liability variance adjustment for binary traits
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
            for j in range(n_genes):
                denom = float(np.sqrt(max(float(W[:, j] @ R_s @ W[:, j]), 1e-12)))
                W_norm[:, j] = W[:, j] / denom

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

            pips, alpha_mat = self._fit_joint_susie_rss(z_joint, R_joint, prior_vars, sigma_inf_sq)
            gene_pips = {blk.gene_ids[j]: float(pips[j]) for j in range(n_genes)}
            gene_zscores = {blk.gene_ids[j]: float(z_genes[j]) for j in range(n_genes)}
            gene_pvals = {blk.gene_ids[j]: float(2.0 * norm.sf(abs(z_genes[j]))) for j in range(n_genes)}
            gene_sel_pass = {g: (p <= alpha2_sel) for g, p in gene_pvals.items()}

            max_snp_pip = float(np.max(pips[n_genes:])) if n_snps > 0 else 0.0
            cs_list = self._extract_credible_sets(alpha_mat, R_joint, blk.gene_ids, n_snps)
            cs_genes = sorted(
                set([g for g, pip in gene_pips.items() if pip >= 0.80] + [g for cs in cs_list for g in cs.gene_members])
            )

            results.append(
                BlockFineMapResult(
                    block_id=blk.block_id,
                    survived_tower_cut=True,
                    m_eff=m_eff,
                    block_pvalue=p_blk,
                    chebyshev_bound=cheb,
                    selective_fdr_alpha=alpha2_sel,
                    gene_pips=gene_pips,
                    gene_zscores=gene_zscores,
                    gene_selective_pass=gene_sel_pass,
                    max_snp_pip=max_snp_pip,
                    credible_set_genes=cs_genes,
                    credible_sets=cs_list,
                    used_acat_fallback=ld_audit.use_acat_fallback,
                    ld_epsilon_op=ld_audit.epsilon_op,
                    sigma_inf_sq=sigma_inf_sq,
                )
            )

        return results
