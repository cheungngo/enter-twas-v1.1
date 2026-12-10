"""Stage 2: Operator-Norm LD Perturbation Audit, Correlated Stouffer & W+/- Split.

Implements Enter-Frame-Perturb-A (covariance-frame perturbation bounds and
automatic Cauchy-ACAT fallback), Oai300-Paving-Audit-A (spectral paving and
Kriging null-Z LD mismatch diagnostics), and Enter-Coupled-Block-Split-A
Lemma 3.2(c) (projection-free W+/- hub decoupling).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import numpy as np
from scipy.stats import cauchy, norm


@dataclass
class LDAuditResult:
    """Operator-norm LD audit, spectral paving, and shrinkage certificate."""

    ld_shrunk: np.ndarray
    shrinkage_rho: float
    epsilon_op: float
    condition_number: float
    use_acat_fallback: bool
    relative_z_error_bound: float
    paving_blocks: int = 1
    kriging_mismatch_score: float = 0.0


@dataclass
class CorrelatedMetaZResult:
    """Calibrated multi-tissue Stouffer Z with Frame-Perturb error certificate."""

    z_corr: float
    pvalue: float
    method_used: str  # 'correlated_stouffer' or 'cauchy_acat_fallback'
    epsilon_op: float
    condition_number: float
    relative_error_bound: float


@dataclass
class WPlusMinusLeverageResult:
    """Projection-free W+/- spectral leverage audit (Enter-Coupled-Block-Split-A)."""

    eta_top1: float
    eta_topk: float
    is_polygenic: bool
    top_eigenvector: np.ndarray
    trace_w_plus: float
    trace_w_minus: float
    w_plus_norm: float
    w_minus_norm: float


def cauchy_acat(pvalues: np.ndarray, weights: Optional[np.ndarray] = None) -> float:
    """Cauchy Combination Test (ACAT) calibrated under arbitrary correlation."""
    p = np.clip(np.asarray(pvalues, dtype=float), 1e-15, 1.0 - 1e-15)
    w = np.full_like(p, 1.0 / len(p)) if weights is None else np.asarray(weights, dtype=float)
    w = w / max(float(np.sum(w)), 1e-12)
    t_stat = float(np.sum(w * np.tan((0.5 - p) * np.pi)))
    return float(np.clip(cauchy.sf(t_stat), 1e-300, 1.0))


class FramePerturbLDMonitor:
    """Stage 2 LD mismatch monitor, correlated Stouffer meta-analyzer, and W+/- auditor."""

    def __init__(
        self,
        kappa_max: float = 25.0,
        epsilon_max: float = 0.20,
        polygenic_eta_max: float = 0.25,
    ) -> None:
        self.kappa_max = kappa_max
        self.epsilon_max = epsilon_max
        self.polygenic_eta_max = polygenic_eta_max

    @staticmethod
    def estimate_kriging_mismatch(z_gwas: np.ndarray, ld_ref: np.ndarray) -> float:
        """DENTIST / Kriging-style spectral residual diagnostic from Z_GWAS vs R_ref.

        Under matched LD (Z ~ N(0, R_ref)), the whitened residual z^T R_reg^{-1} z / p
        is near 1.0; severe LD mismatch between GWAS and reference panel inflates the
        high-frequency tail eigenmodes, producing a positive mismatch score.
        """
        z = np.asarray(z_gwas, dtype=float).reshape(-1)
        p = len(z)
        if p < 3:
            return 0.0
        R = 0.5 * (np.asarray(ld_ref, dtype=float) + np.asarray(ld_ref, dtype=float).T)
        eigs, vecs = np.linalg.eigh(R)
        # Inspect high-frequency tail modes (smallest 25% of positive eigenvalues)
        pos = eigs > 0.05
        if int(np.sum(pos)) < 2:
            return 0.0
        proj = (vecs[:, pos].T @ z) ** 2 / np.maximum(eigs[pos], 0.05)
        n_tail = max(1, int(np.sum(pos) * 0.25))
        tail_ratio = float(np.median(proj[:n_tail])) / 0.4549364
        # Only excess tail inflation above 2.0 signals genuine LD/allele mismatch
        return float(max(0.0, (tail_ratio - 2.0) * 0.08))

    @staticmethod
    def spectral_paving_partition(
        ld_matrix: np.ndarray,
        max_subblock_kappa: float = 20.0,
    ) -> List[np.ndarray]:
        """Oai300-Paving-Audit-A: partition indices into well-conditioned correlation blocks."""
        R = 0.5 * (np.asarray(ld_matrix, dtype=float) + np.asarray(ld_matrix, dtype=float).T)
        p = R.shape[0]
        if p <= 2:
            return [np.arange(p)]
        eigs = np.linalg.eigvalsh(R)
        kappa = float(np.max(eigs)) / max(float(np.min(eigs)), 1e-12)
        if kappa <= max_subblock_kappa:
            return [np.arange(p)]
        # Greedy spectral paving along genomic order when off-diagonal correlation drops
        blocks: List[np.ndarray] = []
        start = 0
        for i in range(1, p):
            sub = R[start : i + 1, start : i + 1]
            sub_eigs = np.linalg.eigvalsh(sub)
            sub_k = float(np.max(sub_eigs)) / max(float(np.min(sub_eigs)), 1e-12)
            if sub_k > max_subblock_kappa and (i - start) >= 2:
                blocks.append(np.arange(start, i))
                start = i
        blocks.append(np.arange(start, p))
        return blocks

    def audit_and_shrink_ld(
        self,
        ld_ref: np.ndarray,
        ld_null_emp: Optional[np.ndarray] = None,
        z_gwas_diag: Optional[np.ndarray] = None,
    ) -> LDAuditResult:
        """Estimate LD mismatch epsilon_op and compute analytically shrunk LD matrix."""
        R_ref = 0.5 * (np.asarray(ld_ref, dtype=float) + np.asarray(ld_ref, dtype=float).T)
        p = R_ref.shape[0]
        eigs = np.linalg.eigvalsh(R_ref)
        lam_min = float(np.min(eigs))

        kriging_score = 0.0
        if z_gwas_diag is not None:
            kriging_score = self.estimate_kriging_mismatch(z_gwas_diag, R_ref)

        if ld_null_emp is not None:
            R_emp = 0.5 * (np.asarray(ld_null_emp, dtype=float) + np.asarray(ld_null_emp, dtype=float).T)
            delta_op = float(np.linalg.norm(R_ref - R_emp, ord=2))
        else:
            delta_op = max(0.0, -lam_min) + kriging_score + 1e-3

        denom = max(lam_min, 1e-4)
        eps_op = delta_op / denom

        # Analytic shrinkage rho ensures positive definiteness and caps condition number
        rho_pd = max(0.0, (-lam_min + 0.02) / (1.0 - lam_min + 1e-12))
        rho_eps = min(0.5, 0.5 * eps_op) if eps_op > 0.05 else 0.02
        rho = float(np.clip(max(rho_pd, rho_eps), 0.0, 0.65))
        R_shrunk = (1.0 - rho) * R_ref + rho * np.eye(p)

        eigs_s = np.linalg.eigvalsh(R_shrunk)
        kappa = float(np.max(eigs_s) / max(float(np.min(eigs_s)), 1e-12))
        use_acat = (kappa > self.kappa_max) or (eps_op >= self.epsilon_max)
        rel_err = (eps_op / (2.0 * (1.0 - eps_op))) if eps_op < 1.0 else float("inf")
        paving_blocks = len(self.spectral_paving_partition(R_shrunk, self.kappa_max))

        return LDAuditResult(
            ld_shrunk=R_shrunk,
            shrinkage_rho=rho,
            epsilon_op=eps_op,
            condition_number=kappa,
            use_acat_fallback=use_acat,
            relative_z_error_bound=rel_err,
            paving_blocks=paving_blocks,
            kriging_mismatch_score=kriging_score,
        )

    def correlated_stouffer(
        self,
        z_tissues: np.ndarray,
        sigma_est: np.ndarray,
        weights: Optional[np.ndarray] = None,
        delta_sigma_op: float = 0.02,
    ) -> CorrelatedMetaZResult:
        """Correlated multi-tissue Stouffer Z with Frame-Perturb-A bound & ACAT fallback."""
        z = np.asarray(z_tissues, dtype=float).reshape(-1)
        k = len(z)
        w = np.ones(k, dtype=float) if weights is None else np.asarray(weights, dtype=float).reshape(-1)
        S = 0.5 * (np.asarray(sigma_est, dtype=float) + np.asarray(sigma_est, dtype=float).T)
        eigs = np.linalg.eigvalsh(S)
        lam_min = float(np.min(eigs))
        lam_max = float(np.max(eigs))
        kappa = lam_max / max(lam_min, 1e-12)
        eps_op = delta_sigma_op / max(lam_min, 1e-12)

        if lam_min <= 1e-6 or kappa > self.kappa_max or eps_op >= self.epsilon_max:
            p_tissues = 2.0 * norm.sf(np.abs(z))
            p_acat = cauchy_acat(p_tissues, w)
            z_equiv = float(np.sign(np.dot(w, z)) * norm.isf(p_acat / 2.0))
            return CorrelatedMetaZResult(
                z_corr=z_equiv,
                pvalue=p_acat,
                method_used="cauchy_acat_fallback",
                epsilon_op=eps_op,
                condition_number=kappa,
                relative_error_bound=float("inf") if eps_op >= 1.0 else eps_op / (2.0 * (1.0 - eps_op)),
            )

        denom = float(np.sqrt(max(float(w @ S @ w), 1e-12)))
        z_corr = float(np.dot(w, z) / denom)
        pval = float(2.0 * norm.sf(abs(z_corr)))
        rel_err = eps_op / (2.0 * (1.0 - eps_op))
        return CorrelatedMetaZResult(
            z_corr=z_corr,
            pvalue=pval,
            method_used="correlated_stouffer",
            epsilon_op=eps_op,
            condition_number=kappa,
            relative_error_bound=rel_err,
        )

    def w_plus_minus_leverage_audit(
        self,
        operator_matrix: np.ndarray,
        top_k: int = 1,
    ) -> WPlusMinusLeverageResult:
        """Projection-free M = W_+ - W_- decomposition for polygenic vs. single-hub auditing."""
        M = 0.5 * (np.asarray(operator_matrix, dtype=float) + np.asarray(operator_matrix, dtype=float).T)
        eigs, vecs = np.linalg.eigh(M)
        pos_eigs = np.maximum(eigs, 0.0)
        neg_eigs = np.maximum(-eigs, 0.0)
        tr_pos = float(np.sum(pos_eigs))
        tr_neg = float(np.sum(neg_eigs))
        top_idx = int(np.argmax(pos_eigs))
        sorted_pos = np.sort(pos_eigs)[::-1]
        k_use = max(1, min(top_k, len(sorted_pos)))
        eta1 = float(sorted_pos[0] / max(tr_pos, 1e-12))
        etak = float(np.sum(sorted_pos[:k_use]) / max(tr_pos, 1e-12))
        return WPlusMinusLeverageResult(
            eta_top1=eta1,
            eta_topk=etak,
            is_polygenic=(eta1 < self.polygenic_eta_max),
            top_eigenvector=vecs[:, top_idx],
            trace_w_plus=tr_pos,
            trace_w_minus=tr_neg,
            w_plus_norm=float(np.max(pos_eigs)) if len(pos_eigs) else 0.0,
            w_minus_norm=float(np.max(neg_eigs)) if len(neg_eigs) else 0.0,
        )
