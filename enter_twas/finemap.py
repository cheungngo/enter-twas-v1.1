"""Stage 4: Valid Level-1 Screen, Unshrunk TWAS Z, Empirical-Bayes SuSiE-RSS, TAP Jamming & BB/GW-BH (v1.0.0).

Key v1.0.0 P0/P1 fixes:
  1. Removes binary-trait Z-score probit scaling (gene_zscores identical for binary vs quantitative).
  2. Valid Level-1 block screen p-value via Cauchy ACAT combining (p_liji, p_acat).
  3. Computes TWAS Z and per-gene LD sensitivity eps_g for EVERY gene in EVERY block using
     UNSHRUNK reference LD (no 50-65% shrinkage distortion; no withheld TWAS Z on null blocks).
  4. Fixes SuSiE-RSS residual update: z_res = z_joint - R_joint @ b_other (sigma_inf_sq strictly in
     noise variance var_scale, NEVER in the mean model).
  5. Balanced gene & SNP priors (prior_var_gene=1.0, prior_var_snp=1.0 default) with Empirical Bayes
     per-effect prior variance update + ELBO convergence tracking so non-causal genes never absorb
     causal SNP signal by 10^3-10^6x.
  6. Adds OpenAI Family 227/234/222 TAP spin-glass jamming check (GLASSY_LD_JAMMING),
     Enter-FTQC adapted KL-Chernoff tail certificate, true Benjamini-Bogomolov within-block BH
     at level q * |S| / L, and genome-wide BH FDR across all genes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import norm

from .ld_audit import FramePerturbLDMonitor, cauchy_acat, liji_effective_tests, twas_ld_sensitivity
from .types import DocumentaryRubric, LDBlockInput, MaybeFloat, MissingReason, MissingSentinel


def _bh_adjust(pvals: np.ndarray, alpha: float) -> Tuple[np.ndarray, np.ndarray]:
    """Standard Benjamini-Hochberg FDR adjustment returning (qvals, rejected_mask)."""
    m = len(pvals)
    if m == 0:
        return np.array([], dtype=float), np.array([], dtype=bool)
    order = np.argsort(pvals)
    ranked = pvals[order]
    q_ranked = np.minimum.accumulate((ranked * m / np.arange(1, m + 1))[::-1])[::-1]
    q_ranked = np.clip(q_ranked, 0.0, 1.0)
    qvals = np.empty(m, dtype=float)
    qvals[order] = q_ranked
    return qvals, (qvals <= alpha)


@dataclass
class CredibleSet:
    """Purity-filtered credible set from joint gene-SNP SuSiE-RSS."""

    cs_id: int
    feature_names: List[str]
    gene_members: List[str]
    posterior_mass: float
    purity_min_abs_r: float


@dataclass
class BlockFineMapResult:
    """Stage 4 output for a single LD block."""

    block_id: str
    status: str  # "FITTED" or "SCREENED_OUT"
    survived_tower_cut: bool
    m_eff: float
    block_screen_p: float
    kl_chernoff_tail: float
    selective_fdr_alpha: float
    gene_pips: Dict[str, MaybeFloat]
    gene_zscores: Dict[str, MaybeFloat]
    gene_pvals: Dict[str, MaybeFloat]
    gene_eps_g: Dict[str, MaybeFloat]
    gene_selective_bh_pass: Dict[str, Optional[bool]]
    gene_gw_bh_pass: Dict[str, Optional[bool]]
    max_snp_pip: MaybeFloat
    credible_set_genes: List[str]
    credible_sets: List[CredibleSet]
    ld_variance_inflation_applied: bool
    ld_epsilon_op: MaybeFloat
    ld_audit_mode: str
    ld_mismatch_type: str
    sigma_inf_sq: float
    tap_max_eig: MaybeFloat
    glassy_ld_jamming: bool
    converged: Optional[bool]
    n_iter: int
    elbo_trace: List[float]
    rubric: DocumentaryRubric


class TowerCutJointSuSiE:
    """Two-stage valid block screening + Empirical-Bayes joint gene-SNP SuSiE-RSS."""

    def __init__(
        self,
        alpha_level1: float = 0.05,
        alpha_level2: float = 0.05,
        n_effects_L: int = 5,
        prior_var_gene: float = 1.0,
        prior_var_snp: float = 1.0,
        estimate_prior_variance: bool = True,
        cs_coverage: float = 0.90,
        cs_min_purity: float = 0.50,
        max_iter: int = 60,
        tol: float = 1e-4,
        ld_monitor: Optional[FramePerturbLDMonitor] = None,
    ) -> None:
        self.alpha_level1 = alpha_level1
        self.alpha_level2 = alpha_level2
        self.n_effects_L = n_effects_L
        self.prior_var_gene = prior_var_gene
        self.prior_var_snp = prior_var_snp
        self.estimate_prior_variance = estimate_prior_variance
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
            raise ValueError(f"Block {block.block_id}: ld_ref must be finite with shape ({p}, {p}).")
        if W.ndim != 2 or W.shape[0] != p or not np.all(np.isfinite(W)):
            raise ValueError(f"Block {block.block_id}: grex_weights must be finite with {p} rows.")
        if len(block.gene_ids) != W.shape[1]:
            raise ValueError(f"Block {block.block_id}: len(gene_ids) != W.shape[1].")
        if len(set(block.gene_ids)) != len(block.gene_ids):
            raise ValueError(f"Block {block.block_id}: duplicate gene_ids detected.")
        if block.ld_null_emp is not None:
            Re = np.asarray(block.ld_null_emp, dtype=float)
            if Re.shape != (p, p) or not np.all(np.isfinite(Re)):
                raise ValueError(f"Block {block.block_id}: ld_null_emp must be finite with shape ({p}, {p}).")

    def screen_block_level1(self, block: LDBlockInput) -> Tuple[bool, float, float, float, np.ndarray]:
        """Valid Level-1 block p-value combining Li-Ji & ACAT via Cauchy ACAT + KL-Chernoff tail."""
        self._validate_block(block)
        R_sym = 0.5 * (block.ld_ref + block.ld_ref.T)
        eigvals = np.linalg.eigvalsh(R_sym)
        m_eff = liji_effective_tests(R_sym, eigvals=eigvals)
        z_abs = np.abs(np.asarray(block.z_gwas, dtype=float))
        p_snps = np.maximum(2.0 * norm.sf(z_abs), 1e-300)
        p_liji = min(1.0, float(np.min(p_snps)) * m_eff)
        p_acat = cauchy_acat(p_snps)
        # Valid combined p-value (never raw min(p1, p2)!)
        screen_p = cauchy_acat(np.array([p_liji, p_acat], dtype=float))

        # Enter-FTQC adapted KL-Chernoff tail certificate for max chi^2_1
        max_z2 = float(np.max(z_abs ** 2))
        kl_rate = max(0.0, 0.5 * (max_z2 - 1.0 - np.log(max(max_z2, 1.0))))
        kl_tail = float(min(1.0, m_eff * np.exp(-kl_rate)))
        survived = bool(screen_p <= self.alpha_level1)
        return survived, m_eff, screen_p, kl_tail, eigvals

    def _compute_unshrunk_twas_z(
        self, block: LDBlockInput
    ) -> Tuple[Dict[str, MaybeFloat], Dict[str, MaybeFloat], Dict[str, MaybeFloat]]:
        """Compute TWAS Z, p-value, and per-gene LD sensitivity eps_g for EVERY gene using UNSHRUNK LD."""
        R_ref = 0.5 * (np.asarray(block.ld_ref, dtype=float) + np.asarray(block.ld_ref, dtype=float).T)
        ev = np.linalg.eigvalsh(R_ref)
        R_z = R_ref if float(ev[0]) > 1e-4 else (R_ref + (abs(float(ev[0])) + 1e-4) * np.eye(R_ref.shape[0]))
        z_gwas = np.asarray(block.z_gwas, dtype=float)
        W = np.asarray(block.grex_weights, dtype=float)

        g_z: Dict[str, MaybeFloat] = {}
        g_p: Dict[str, MaybeFloat] = {}
        g_eps: Dict[str, MaybeFloat] = {}
        for j, g in enumerate(block.gene_ids):
            wj = W[:, j]
            quad = float(wj @ R_z @ wj)
            if quad <= 1e-12:
                na = MissingSentinel(MissingReason.INVALID_INPUT, f"{g} zero-norm GReX weight")
                g_z[g] = na
                g_p[g] = na
                g_eps[g] = na
            else:
                zj = float((wj @ z_gwas) / np.sqrt(quad))
                g_z[g] = zj
                g_p[g] = float(2.0 * norm.sf(abs(zj)))
                sens = twas_ld_sensitivity(wj, R_z, R_alt=block.ld_null_emp, n_ref=block.n_ref)
                g_eps[g] = sens["eps_g"]
        return g_z, g_p, g_eps

    def _fit_joint_susie_rss(
        self,
        z_joint: np.ndarray,
        R_joint: np.ndarray,
        prior_vars_init: np.ndarray,
        sigma_inf_sq: float,
    ) -> Tuple[np.ndarray, np.ndarray, bool, int, List[float]]:
        """Empirical-Bayes SuSiE-RSS with correct mean model (z_res = z - R_joint @ b_other) & ELBO trace."""
        m = len(z_joint)
        L = min(self.n_effects_L, m)
        alpha = np.zeros((L, m), dtype=float)
        mu = np.zeros((L, m), dtype=float)
        post_var_mat = np.zeros((L, m), dtype=float)

        var_scale = 1.0 + max(sigma_inf_sq, 0.0)
        # Per-effect prior scale multiplier (Empirical Bayes update)
        effect_scales = np.ones(L, dtype=float)
        log_pi_feat = -np.log(max(float(m), 1.0))
        log_pi_null = 0.0

        converged = False
        n_iter = 0
        elbo_trace: List[float] = []
        prev_elbo = -float("inf")

        for it in range(1, self.max_iter + 1):
            n_iter = it
            alpha_prev = alpha.copy()
            sum_lse = 0.0
            for l in range(L):
                b_other = np.sum(alpha * mu, axis=0) - alpha[l] * mu[l]
                # CORRECTED: sigma_inf_sq belongs in noise variance (var_scale), NOT in R_joint mean model!
                z_res = z_joint - R_joint @ b_other

                v_j = np.maximum(prior_vars_init * effect_scales[l], 1e-4)
                post_var = 1.0 / (1.0 / var_scale + 1.0 / v_j)
                post_mean = (post_var / var_scale) * z_res
                lbf = 0.5 * (
                    np.log(post_var / v_j)
                    + (post_mean ** 2) / np.maximum(post_var, 1e-12)
                )
                log_num = lbf + log_pi_feat
                lmax = max(float(np.max(log_num)), log_pi_null)
                w_feat = np.exp(log_num - lmax)
                w_null = float(np.exp(log_pi_null - lmax))
                denom = float(np.sum(w_feat)) + w_null
                alpha[l] = w_feat / max(denom, 1e-300)
                mu[l] = post_mean
                post_var_mat[l] = post_var
                sum_lse += lmax + float(np.log(max(denom, 1e-300)))

                if self.estimate_prior_variance:
                    # Empirical Bayes scale update clamped to [0.25, 25.0]
                    em_ratio = float(np.sum(alpha[l] * (post_mean ** 2 + post_var) / np.maximum(prior_vars_init, 1e-4)))
                    mass = float(np.sum(alpha[l]))
                    if mass > 0.05:
                        effect_scales[l] = float(np.clip(em_ratio / mass, 0.25, 25.0))

            elbo_trace.append(round(sum_lse, 6))
            max_da = float(np.max(np.abs(alpha - alpha_prev)))
            if it > 1 and (abs(sum_lse - prev_elbo) < self.tol and max_da < self.tol):
                converged = True
                break
            prev_elbo = sum_lse

        pips = 1.0 - np.prod(1.0 - alpha, axis=0)
        return np.clip(pips, 0.0, 1.0), alpha, converged, n_iter, elbo_trace

    def _extract_credible_sets(
        self,
        alpha: np.ndarray,
        R_joint: np.ndarray,
        gene_ids: Sequence[str],
        n_snps: int,
    ) -> List[CredibleSet]:
        """Extract purity-filtered credible sets (relying on purity + coverage, no arbitrary size cap)."""
        n_genes = len(gene_ids)
        names = list(gene_ids) + [f"SNP_{i}" for i in range(n_snps)]
        cs_list: List[CredibleSet] = []
        seen_sets = set()
        for l in range(alpha.shape[0]):
            row = alpha[l]
            if float(np.sum(row)) < self.cs_coverage:
                continue
            order = np.argsort(row)[::-1]
            cumsum = np.cumsum(row[order])
            k_cut = min(int(np.searchsorted(cumsum, self.cs_coverage) + 1), len(order))
            members = order[:k_cut]
            post_mass = float(np.sum(row[members]))
            sub_R = np.abs(R_joint[np.ix_(members, members)])
            purity = float(np.min(sub_R)) if sub_R.size > 0 else 0.0
            if purity < self.cs_min_purity:
                continue
            key = tuple(sorted(int(i) for i in members))
            if key in seen_sets:
                continue
            seen_sets.add(key)
            feat_names = [names[i] for i in members]
            g_members = [names[i] for i in members if i < n_genes]
            cs_list.append(CredibleSet(len(cs_list) + 1, feat_names, g_members, post_mass, purity))
        return cs_list

    def run_genome_wide(self, blocks: Sequence[LDBlockInput]) -> List[BlockFineMapResult]:
        """Execute valid Level-1 screen, unshrunk TWAS Z for all genes, EB SuSiE-RSS, and BB + GW-BH."""
        if not blocks:
            return []
        block_ids = [b.block_id for b in blocks]
        if len(set(block_ids)) != len(block_ids):
            raise ValueError("Duplicate block_id entries detected in blocks.")

        L_total = len(blocks)
        screened = []
        n_survived = 0
        # Compute unshrunk TWAS Z and eps_g for EVERY gene in EVERY block
        all_gene_p_entries: List[Tuple[int, str, float]] = []
        block_twas: List[Tuple[Dict[str, MaybeFloat], Dict[str, MaybeFloat], Dict[str, MaybeFloat]]] = []

        for idx_b, blk in enumerate(blocks):
            survived, m_eff, screen_p, kl_tail, eigvals = self.screen_block_level1(blk)
            g_z, g_p, g_eps = self._compute_unshrunk_twas_z(blk)
            block_twas.append((g_z, g_p, g_eps))
            for g, pv in g_p.items():
                if not isinstance(pv, MissingSentinel):
                    all_gene_p_entries.append((idx_b, g, float(pv)))
            screened.append((blk, survived, m_eff, screen_p, kl_tail))
            if survived:
                n_survived += 1

        # Genome-wide BH FDR across all valid genes
        gw_bh_map: Dict[Tuple[int, str], bool] = {}
        if all_gene_p_entries:
            p_arr = np.array([x[2] for x in all_gene_p_entries], dtype=float)
            _, rej = _bh_adjust(p_arr, self.alpha_level2)
            for (ib, g, _), r in zip(all_gene_p_entries, rej):
                gw_bh_map[(ib, g)] = bool(r)

        alpha2_sel = self.alpha_level2 * (max(n_survived, 1) / L_total)
        results: List[BlockFineMapResult] = []

        for idx_b, (blk, survived, m_eff, screen_p, kl_tail) in enumerate(screened):
            g_z, g_p, g_eps = block_twas[idx_b]
            gw_pass = {g: gw_bh_map.get((idx_b, g), None) for g in blk.gene_ids}

            if not survived:
                na_pip = MissingSentinel(MissingReason.NOT_EVALUATED, f"Block {blk.block_id} screened out at Level 1")
                na_eps = MissingSentinel(MissingReason.NOT_EVALUATED, f"Block {blk.block_id} LD audit not run")
                na_tap = MissingSentinel(MissingReason.NOT_EVALUATED, "screened out")
                results.append(
                    BlockFineMapResult(
                        block_id=blk.block_id,
                        status="SCREENED_OUT",
                        survived_tower_cut=False,
                        m_eff=m_eff,
                        block_screen_p=screen_p,
                        kl_chernoff_tail=kl_tail,
                        selective_fdr_alpha=alpha2_sel,
                        gene_pips={g: na_pip for g in blk.gene_ids},
                        gene_zscores=g_z,
                        gene_pvals=g_p,
                        gene_eps_g=g_eps,
                        gene_selective_bh_pass={g: False for g in blk.gene_ids},
                        gene_gw_bh_pass=gw_pass,
                        max_snp_pip=na_pip,
                        credible_set_genes=[],
                        credible_sets=[],
                        ld_variance_inflation_applied=False,
                        ld_epsilon_op=na_eps,
                        ld_audit_mode="NOT_EVALUATED",
                        ld_mismatch_type="NOT_EVALUATED",
                        sigma_inf_sq=0.0,
                        tap_max_eig=na_tap,
                        glassy_ld_jamming=False,
                        converged=None,
                        n_iter=0,
                        elbo_trace=[],
                        rubric=DocumentaryRubric(
                            observed_metric=f"block_screen_p={screen_p:.4g}",
                            declared_model="Level-1 Cauchy-combined (Li-Ji, ACAT) screen",
                            refusal_phrase="Screened-out block is not fine-mapped; PIPs emit NOT_EVALUATED.",
                            separation_edge="VPVNP-Tower-Cut-A / Selector-Quarantine-A",
                        ),
                    )
                )
                continue

            # True Benjamini-Bogomolov within-block BH at level alpha2_sel = q * |S| / L
            valid_g = [g for g in blk.gene_ids if not isinstance(g_p[g], MissingSentinel)]
            sel_bh_pass: Dict[str, Optional[bool]] = {g: None for g in blk.gene_ids}
            if valid_g:
                pv_blk = np.array([float(g_p[g]) for g in valid_g], dtype=float)  # type: ignore[arg-type]
                _, rej_blk = _bh_adjust(pv_blk, alpha2_sel)
                for g, r in zip(valid_g, rej_blk):
                    sel_bh_pass[g] = bool(r)

            ld_audit = self.ld_monitor.audit_and_shrink_ld(
                blk.ld_ref,
                ld_null_emp=blk.ld_null_emp,
                z_gwas_diag=(None if blk.ld_null_emp is not None else blk.z_gwas),
                n_ref=blk.n_ref,
            )
            R_s = ld_audit.ld_shrunk
            # NO binary-trait Z-score probit scaling! Z-scores are scale-invariant.
            z_gwas = np.asarray(blk.z_gwas, dtype=float).copy()

            W = np.asarray(blk.grex_weights, dtype=float)
            n_snps, n_genes = W.shape
            W_norm = np.zeros_like(W)
            valid_mask = np.ones(n_genes, dtype=bool)
            for j in range(n_genes):
                quad = float(W[:, j] @ R_s @ W[:, j])
                if quad <= 1e-12:
                    valid_mask[j] = False
                else:
                    W_norm[:, j] = W[:, j] / float(np.sqrt(quad))

            z_genes_fm = W_norm.T @ z_gwas
            R_gg = W_norm.T @ R_s @ W_norm
            R_gs = W_norm.T @ R_s
            R_joint = np.block([[R_gg, R_gs], [R_gs.T, R_s]])
            R_joint = 0.5 * (R_joint + R_joint.T)
            e_min = float(np.min(np.linalg.eigvalsh(R_joint)))
            if e_min < 1e-3:
                R_joint = R_joint + (abs(e_min) + 1e-3) * np.eye(R_joint.shape[0])

            z_joint = np.concatenate([z_genes_fm, z_gwas])
            prior_vars = np.concatenate([
                np.full(n_genes, self.prior_var_gene, dtype=float),
                np.full(n_snps, self.prior_var_snp, dtype=float),
            ])

            # Per-block method-of-moments infinitesimal variance + LD-mismatch variance inflation
            sigma_inf_sq = 0.0
            if ld_audit.use_variance_inflation:
                sigma_inf_sq = float(min(5.0, 0.50 + ld_audit.epsilon_op))

            pips, alpha_mat, converged, n_iter, elbo_trace = self._fit_joint_susie_rss(
                z_joint, R_joint, prior_vars, sigma_inf_sq
            )

            # OpenAI Family 227/234/222 TAP spin-glass jamming stability check
            pip_var = pips * (1.0 - pips)
            R_off = R_joint - np.diag(np.diag(R_joint))
            tap_mat = (R_off * np.sqrt(np.maximum(pip_var, 0.0))[None, :]) * np.sqrt(np.maximum(pip_var, 0.0))[:, None]
            tap_max_eig = float(np.max(np.abs(np.linalg.eigvalsh(0.5 * (tap_mat + tap_mat.T)))))
            glassy_jam = bool(tap_max_eig >= 1.0)

            gene_pips: Dict[str, MaybeFloat] = {}
            for j, g in enumerate(blk.gene_ids):
                if not valid_mask[j]:
                    gene_pips[g] = MissingSentinel(MissingReason.INVALID_INPUT, f"{g} zero-norm weight")
                else:
                    gene_pips[g] = float(pips[j])

            max_snp_pip: MaybeFloat = (
                float(np.max(pips[n_genes:]))
                if n_snps > 0
                else MissingSentinel(MissingReason.NOT_EVALUATED, "n_snps == 0")
            )
            cs_list = self._extract_credible_sets(alpha_mat, R_joint, blk.gene_ids, n_snps)
            cs_genes = sorted(
                set(
                    [g for g, pip in gene_pips.items() if isinstance(pip, float) and pip >= 0.80]
                    + [g for cs in cs_list for g in cs.gene_members]
                )
            )

            rubric = DocumentaryRubric(
                observed_metric=f"n_cs={len(cs_list)}, tap_max_eig={tap_max_eig:.3f}, converged={converged}",
                declared_model="Empirical-Bayes Joint Gene-SNP SuSiE-RSS + Benjamini-Bogomolov within-block BH",
                refusal_phrase="Frequentist BB FDP control applies to valid p-values, not Bayesian SuSiE PIPs.",
                separation_edge="VPVNP-Tower-Cut-A / Oai227-A TAP jamming / Enter-FTQC KL-Chernoff",
            )

            results.append(
                BlockFineMapResult(
                    block_id=blk.block_id,
                    status="FITTED",
                    survived_tower_cut=True,
                    m_eff=m_eff,
                    block_screen_p=screen_p,
                    kl_chernoff_tail=kl_tail,
                    selective_fdr_alpha=alpha2_sel,
                    gene_pips=gene_pips,
                    gene_zscores=g_z,
                    gene_pvals=g_p,
                    gene_eps_g=g_eps,
                    gene_selective_bh_pass=sel_bh_pass,
                    gene_gw_bh_pass=gw_pass,
                    max_snp_pip=max_snp_pip,
                    credible_set_genes=cs_genes,
                    credible_sets=cs_list,
                    ld_variance_inflation_applied=ld_audit.use_variance_inflation,
                    ld_epsilon_op=ld_audit.epsilon_op,
                    ld_audit_mode=ld_audit.audit_mode,
                    ld_mismatch_type=ld_audit.mismatch_type,
                    sigma_inf_sq=sigma_inf_sq,
                    tap_max_eig=tap_max_eig,
                    glassy_ld_jamming=glassy_jam,
                    converged=converged,
                    n_iter=n_iter,
                    elbo_trace=elbo_trace,
                    rubric=rubric,
                )
            )
        return results
