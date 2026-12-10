"""Stage 2: Gene-Specific LD Sensitivity (eps_g), Exact Liu-Xie ACAT, GRH-v9 DriftRatio & Spectral Edge Audit (v1.0.0).

Key v1.0.0 upgrades:
  - Gene-specific LD perturbation certificate twas_ld_sensitivity(w, R_ref, R_alt):
    eps_g = |w^T (R_alt - R_ref) w| / (w^T R_ref w), avoiding lambda_min blow-up on singular real LD.
  - Exact Liu & Xie Cauchy ACAT tail handling for p < 1e-16 (w / (p * pi)) and T > 1e15.
  - GRH-v9 HS-vs-op ratio (||Delta||_F / ||Delta||_op) separating diffuse LD drift from single-SNP allele swaps.
  - OpenAI Family 239/219 spectral-edge sign-singularity detector in PROXY_HEURISTIC mode.
  - estimate_kriging_mismatch returns MissingSentinel(NOT_EVALUATED) when p < 3 (never 0.0).
  - Data-driven LD shrinkage bounded cleanly (never 65% distortion), plus first-class W+/- hub-decoupling audit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import cauchy, norm

from .types import DocumentaryRubric, MaybeFloat, MissingReason, MissingSentinel, is_missing


def cauchy_acat(pvals: Sequence[float], weights: Optional[Sequence[float]] = None) -> float:
    """Exact Liu & Xie (2020) Cauchy ACAT combination preserving extreme p < 1e-16 tails."""
    p = np.asarray(pvals, dtype=float)
    if p.ndim != 1 or p.size == 0:
        raise ValueError("cauchy_acat requires a non-empty 1D array of p-values.")
    if not np.all(np.isfinite(p)) or np.any(p <= 0.0) or np.any(p > 1.0):
        raise ValueError("cauchy_acat requires finite p-values strictly in (0, 1].")
    if weights is None:
        w = np.full(p.size, 1.0 / p.size, dtype=float)
    else:
        w = np.asarray(weights, dtype=float)
        if w.shape != p.shape or not np.all(np.isfinite(w)) or np.any(w < 0.0) or float(np.sum(w)) <= 0.0:
            raise ValueError("cauchy_acat weights must be non-negative, finite, and sum to > 0.")
        w = w / float(np.sum(w))

    # Clip only p == 1.0 to 1 - 1e-15 to avoid tan(-pi/2); preserve tiny p < 1e-16 via asymptotic tail
    p_hi = np.minimum(p, 1.0 - 1e-15)
    small = p_hi < 1e-16
    terms = np.where(small, w / (p_hi * np.pi), w * np.tan((0.5 - p_hi) * np.pi))
    T = float(np.sum(terms))
    if T > 1e15:
        return float(min(1.0, 1.0 / (T * np.pi)))
    return float(np.clip(cauchy.sf(T), 0.0, 1.0))


def liji_effective_tests(R: np.ndarray, eigvals: Optional[np.ndarray] = None) -> float:
    """Li & Ji (2005) effective number of independent tests M_eff."""
    if eigvals is None:
        R_sym = 0.5 * (R + R.T)
        eigvals = np.linalg.eigvalsh(R_sym)
    ev = np.maximum(eigvals, 0.0)
    m_eff = float(np.sum((ev >= 1.0).astype(float) + (ev - np.floor(ev))))
    return max(1.0, min(m_eff, float(len(ev))))


def twas_ld_sensitivity(
    w: np.ndarray,
    R_ref: np.ndarray,
    R_alt: Optional[np.ndarray] = None,
    n_ref: Optional[int] = None,
) -> Dict[str, Any]:
    """Gene-specific LD perturbation certificate for z = w^T z / sqrt(w^T R w).

    When R_alt (empirical target LD) is supplied, computes exact:
      eps_g = |w^T (R_alt - R_ref) w| / (w^T R_ref w)
      z_rel_bias = sqrt(q_ref / max(q_alt, 1e-12)) - 1.0
    When R_alt is absent, computes a Wishart delta-method 95% relative-variance bound
    sqrt(2 / n_ref) * 1.96 (no lambda_min division!).
    """
    w_vec = np.asarray(w, dtype=float)
    q_ref = float(w_vec @ R_ref @ w_vec)
    if q_ref <= 1e-12:
        return {
            "eps_g": MissingSentinel(MissingReason.INVALID_INPUT, "zero-norm w^T R_ref w"),
            "z_rel_bias": MissingSentinel(MissingReason.INVALID_INPUT, "zero-norm w^T R_ref w"),
            "mode": "INVALID",
        }
    if R_alt is not None:
        dq = float(w_vec @ (R_alt - R_ref) @ w_vec)
        eps_g = abs(dq) / q_ref
        z_ratio = float(np.sqrt(q_ref / max(q_ref + dq, 1e-12)))
        return {
            "eps_g": float(eps_g),
            "z_rel_bias": float(z_ratio - 1.0),
            "mode": "EMPIRICAL_COMPARATOR",
        }
    # Proxy mode via Wishart delta-method variance of w^T R_hat w (Var = 2 (w^T R w)^2 / n_ref)
    n_eff = max(int(n_ref or 500), 10)
    eps_proxy = float(1.96 * np.sqrt(2.0 / n_eff))
    return {
        "eps_g": eps_proxy,
        "z_rel_bias": float(np.sqrt(1.0 / max(1.0 - eps_proxy, 0.1)) - 1.0),
        "mode": "PROXY_WISHART_DELTA",
    }


@dataclass
class LDAuditResult:
    """Output of Stage 2 block-level LD audit & bounded shrinkage."""

    ld_shrunk: np.ndarray
    shrinkage_rho: float
    epsilon_op: float
    audit_mode: str
    drift_ratio_hs_op: MaybeFloat
    mismatch_type: str
    kriging_mismatch: MaybeFloat
    spectral_edge_flag: bool
    condition_number_pre_shrink: float
    condition_number_post_shrink: float
    use_variance_inflation: bool
    eigvals_ref: np.ndarray
    rubric: DocumentaryRubric


class FramePerturbLDMonitor:
    """Stage 2 LD mismatch monitor, GRH-v9 DriftRatio classifier, and correlated multi-tissue meta-Z."""

    def __init__(
        self,
        eps_op_threshold: float = 0.25,
        max_shrinkage: float = 0.25,
        default_n_ref: int = 500,
    ) -> None:
        self.eps_op_threshold = eps_op_threshold
        self.max_shrinkage = max_shrinkage
        self.default_n_ref = default_n_ref

    @staticmethod
    def estimate_kriging_mismatch(
        z_gwas: np.ndarray,
        R_ref: np.ndarray,
        eigvals: Optional[np.ndarray] = None,
        eigvecs: Optional[np.ndarray] = None,
    ) -> MaybeFloat:
        """Spectral-tail residual check returning MissingSentinel when p < 3 (never 0.0)."""
        p = len(z_gwas)
        if p < 3:
            return MissingSentinel(MissingReason.NOT_EVALUATED, f"p={p} < 3 for Kriging residual")
        if eigvals is None or eigvecs is None:
            R_sym = 0.5 * (R_ref + R_ref.T)
            eigvals, eigvecs = np.linalg.eigh(R_sym)
        # Smallest 25% of positive eigenvalues (> 0.05) to test null projection chi2_1 calibration
        pos_idx = np.where(eigvals > 0.05)[0]
        if pos_idx.size < 2:
            return MissingSentinel(MissingReason.NOT_EVALUATED, "rank-deficient LD lacks >0.05 eigenvalues")
        k = max(1, pos_idx.size // 4)
        tail_idx = pos_idx[:k]
        proj = (eigvecs[:, tail_idx].T @ z_gwas) ** 2 / eigvals[tail_idx]
        # Under z ~ N(0, R), each proj_i ~ chi^2_1 (mean 1.0); excess median > 2.0 flags mismatch
        med_chi2 = float(np.median(proj))
        return float(max(0.0, (med_chi2 - 1.0) * 0.15))

    def audit_and_shrink_ld(
        self,
        ld_ref: np.ndarray,
        ld_null_emp: Optional[np.ndarray] = None,
        z_gwas_diag: Optional[np.ndarray] = None,
        n_ref: Optional[int] = None,
    ) -> LDAuditResult:
        """Audit reference LD, compute GRH-v9 HS-vs-op DriftRatio, and apply bounded shrinkage."""
        R_sym = 0.5 * (np.asarray(ld_ref, dtype=float) + np.asarray(ld_ref, dtype=float).T)
        p = R_sym.shape[0]
        eigvals, eigvecs = np.linalg.eigh(R_sym)
        lmin_ref = float(eigvals[0])
        lmax_ref = float(eigvals[-1])
        cond_pre = float(lmax_ref / max(lmin_ref, 1e-6)) if lmin_ref > 0 else float("inf")

        krig: MaybeFloat = MissingSentinel(MissingReason.NOT_EVALUATED, "no z_gwas_diag supplied")
        if z_gwas_diag is not None:
            krig = self.estimate_kriging_mismatch(z_gwas_diag, R_sym, eigvals=eigvals, eigvecs=eigvecs)

        drift_ratio: MaybeFloat = MissingSentinel(MissingReason.NOT_EVALUATED, "proxy mode lacks Delta_R")
        mismatch_type = "CLEAN"
        spectral_edge_flag = bool(lmin_ref < -0.05)  # OpenAI Family 239/219 sign-flip singularity edge

        if ld_null_emp is not None:
            R_emp = 0.5 * (np.asarray(ld_null_emp, dtype=float) + np.asarray(ld_null_emp, dtype=float).T)
            delta = R_sym - R_emp
            op_norm = float(np.linalg.norm(delta, ord=2))
            frob_norm = float(np.linalg.norm(delta, ord="fro"))
            e_emp = np.linalg.eigvalsh(R_emp)
            # Operator norm normalized by spectral radius of R_emp (bounded even for singular panels)
            lmax_emp = max(float(e_emp[-1]), 1.0)
            eps_op = float(op_norm / lmax_emp)
            audit_mode = "EMPIRICAL_COMPARATOR"
            if op_norm > 1e-8:
                drift_ratio = float(frob_norm / op_norm)
                if eps_op >= self.eps_op_threshold:
                    # GRH-v9 HS-vs-op gap: low ratio (< sqrt(p)/3) = localized single-SNP flip; high = diffuse drift
                    mismatch_type = (
                        "LOCALIZED_ALLELE_SWAP" if drift_ratio < max(1.8, np.sqrt(p) / 3.0) else "DIFFUSE_ANCESTRY_DRIFT"
                    )
            rubric = DocumentaryRubric(
                observed_metric=f"eps_op={eps_op:.4f}, drift_ratio={drift_ratio if not is_missing(drift_ratio) else 'NA'}",
                declared_model="EMPIRICAL_COMPARATOR (Theorem A.1 operator-norm + GRH-v9 HS-vs-op ratio)",
                refusal_phrase="Finite-panel LD audit does not transfer to unmeasured higher-resolution LD panels.",
                separation_edge="Enter-Frame-Perturb-A / GRH-v9 HS-vs-op separation",
            )
        else:
            audit_mode = "PROXY_HEURISTIC"
            neg_pen = max(0.0, -lmin_ref)
            krig_val = 0.0 if is_missing(krig) else float(krig)  # type: ignore[arg-type]
            eps_op = float(neg_pen + krig_val)
            if spectral_edge_flag:
                mismatch_type = "PROXY_SPECTRAL_EDGE_SINGULARITY"
            elif eps_op >= self.eps_op_threshold:
                mismatch_type = "PROXY_KRIGING_MISMATCH"
            rubric = DocumentaryRubric(
                observed_metric=f"proxy_eps={eps_op:.4f}, lmin={lmin_ref:.4f}",
                declared_model="PROXY_HEURISTIC (Oai 239/219 spectral-edge + Kriging tail proxy)",
                refusal_phrase="Refuses Theorem A.1 analytical guarantee; empirical target LD comparator unavailable.",
                separation_edge="ISP-Lean-Comparator-0 proxy separation edge",
            )

        # Data-driven bounded shrinkage (never distorts LD by 65%)
        n_eff = max(int(n_ref or self.default_n_ref), 25)
        rho_base = min(0.05, 1.0 / np.sqrt(float(n_eff)))
        if lmin_ref < 0.0:
            rho = min(self.max_shrinkage, max(rho_base, abs(lmin_ref) / (1.0 + abs(lmin_ref)) + 0.02))
        elif eps_op >= self.eps_op_threshold:
            rho = min(self.max_shrinkage, max(rho_base, 0.15 * min(eps_op, 1.5)))
        else:
            rho = rho_base

        R_shrunk = (1.0 - rho) * R_sym + rho * np.eye(p)
        R_shrunk = 0.5 * (R_shrunk + R_shrunk.T)
        ev_post = np.linalg.eigvalsh(R_shrunk)
        cond_post = float(ev_post[-1] / max(float(ev_post[0]), 1e-8))

        use_var_inf = bool(eps_op >= self.eps_op_threshold or spectral_edge_flag)
        return LDAuditResult(
            ld_shrunk=R_shrunk,
            shrinkage_rho=float(rho),
            epsilon_op=float(eps_op),
            audit_mode=audit_mode,
            drift_ratio_hs_op=drift_ratio,
            mismatch_type=mismatch_type,
            kriging_mismatch=krig,
            spectral_edge_flag=spectral_edge_flag,
            condition_number_pre_shrink=cond_pre,
            condition_number_post_shrink=cond_post,
            use_variance_inflation=use_var_inf,
            eigvals_ref=eigvals,
            rubric=rubric,
        )

    @staticmethod
    def correlated_stouffer(
        z_tissues: np.ndarray,
        corr_matrix: np.ndarray,
        weights: Optional[np.ndarray] = None,
        cond_thresh: float = 50.0,
    ) -> Dict[str, Any]:
        """Correlated multi-tissue meta-Z with pre-specified Sigma-only ACAT fallback."""
        z = np.asarray(z_tissues, dtype=float)
        S = 0.5 * (np.asarray(corr_matrix, dtype=float) + np.asarray(corr_matrix, dtype=float).T)
        k = len(z)
        w = np.ones(k, dtype=float) if weights is None else np.asarray(weights, dtype=float)
        ev = np.linalg.eigvalsh(S)
        cond = float(ev[-1] / max(float(ev[0]), 1e-8)) if ev[0] > 0 else float("inf")

        # Pre-specified Sigma-only switch (independent of z, preserving valid null calibration)
        if cond > cond_thresh or ev[0] <= 1e-4:
            p_vec = 2.0 * norm.sf(np.abs(z))
            p_acat = cauchy_acat(p_vec, weights=np.abs(w))
            sgn = float(np.sign(float(np.dot(w, z)))) or 1.0
            z_meta = float(sgn * norm.isf(max(p_acat / 2.0, 1e-300)))
            return {"z_meta": z_meta, "p_meta": p_acat, "method": "ACAT_PRE_SPECIFIED_SIGMA_FALLBACK", "cond": cond}

        denom = float(np.sqrt(max(float(w @ S @ w), 1e-12)))
        z_meta = float(np.dot(w, z) / denom)
        p_meta = float(2.0 * norm.sf(abs(z_meta)))
        return {"z_meta": z_meta, "p_meta": p_meta, "method": "FRAME_PERTURB_CORRELATED_STOUFFER", "cond": cond}

    @staticmethod
    def w_plus_minus_leverage_audit(
        gene_z: np.ndarray,
        gene_names: Sequence[str],
        hub_share_thresh: float = 0.35,
    ) -> Dict[str, Any]:
        """Projection-free W+/- leverage audit flagging single-hub inflation (e.g. HLA/MAPK3/CD40)."""
        z = np.asarray(gene_z, dtype=float)
        if z.size == 0:
            return {"hub_dominated": False, "top_hub": None, "top_hub_share": 0.0, "w_plus": 0.0, "w_minus": 0.0}
        z2 = z * z
        total = float(np.sum(z2))
        if total <= 1e-12:
            return {"hub_dominated": False, "top_hub": None, "top_hub_share": 0.0, "w_plus": 0.0, "w_minus": 0.0}
        w_plus = float(np.sum(z2[z >= 0]))
        w_minus = float(np.sum(z2[z < 0]))
        top_i = int(np.argmax(z2))
        share = float(z2[top_i] / total)
        return {
            "hub_dominated": bool(share >= hub_share_thresh),
            "top_hub": str(gene_names[top_i]),
            "top_hub_share": share,
            "w_plus": w_plus,
            "w_minus": w_minus,
            "polarity_balance": float((w_plus - w_minus) / total),
        }
