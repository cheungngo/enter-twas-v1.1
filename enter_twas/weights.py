"""Stage 1: Huber-Voronoi L2/L1 Cis-Weight Training & Finite-Cutoff Audits.

Implements Enter-Voronoi-Cone-A (Huber-Voronoi L2/L1 envelopes, bounded
influence, indefinite quadratic obstruction Q_obs) and X-Cutoff-B (finite-cutoff
residual certificate RVW(X, N) across cis-window sweeps).

Supports:
- Individual-level bulk, single-cell (including Poisson/NB dispersion weights),
  1D pseudotime trajectories (TWiST / pt-TWAS), and 2D spatial niches (Visium / MERFISH).
- Summary-level xQTL training (OTTERS / EXPRESSO / SAIGE-QTL) with Borzoi / AlphaGenome
  S2O deep-learning prior anchoring and explicit MissingSentinel(MISSING_S2O_PRIOR) tracking.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.spatial import Voronoi
from scipy.stats import kendalltau

from .types import MissingReason, MissingSentinel, SentinelArray, is_missing


def huber_psi(r: np.ndarray, delta: float) -> np.ndarray:
    """Derivative of Huber loss H_delta'(r) = clip(r, -delta, delta)."""
    return np.clip(r, -delta, delta)


def huber_loss(r: np.ndarray, delta: float) -> np.ndarray:
    """Elementwise Huber loss H_delta(r) transitioning from L2 to L1 at |r| = delta."""
    abs_r = np.abs(r)
    quad = 0.5 * (abs_r ** 2)
    lin = delta * (abs_r - 0.5 * delta)
    return np.where(abs_r <= delta, quad, lin)


def huber_weights(r: np.ndarray, delta: float, eps: float = 1e-12) -> np.ndarray:
    """IRLS weights psi_delta(r) / r in (0, 1]."""
    abs_r = np.abs(r)
    w = np.ones_like(abs_r, dtype=float)
    mask = abs_r > delta
    w[mask] = delta / np.maximum(abs_r[mask], eps)
    return w


def robust_mad_scale(r: np.ndarray, floor: float = 1e-6) -> float:
    """Consistent MAD scale estimator for Gaussian core."""
    med = float(np.median(r))
    mad = float(np.median(np.abs(r - med)))
    return max(1.4826 * mad, floor)


def compute_voronoi_weights(
    coords: Optional[np.ndarray],
    n_samples: int,
    max_area_quantile: float = 0.90,
) -> np.ndarray:
    """Compute clipped Voronoi area/interval weights for 2D spatial or 1D pseudotime coords.

    Prevents sparse boundary spots or extreme pseudotime endpoints from exerting
    unbounded leverage. Returns normalized weights summing to 1.0.
    """
    if coords is None:
        return np.full(n_samples, 1.0 / max(n_samples, 1), dtype=float)

    arr = np.asarray(coords, dtype=float)
    if arr.ndim == 1 or (arr.ndim == 2 and arr.shape[1] == 1):
        t = arr.reshape(-1)
        order = np.argsort(t)
        sorted_t = t[order]
        diffs = np.diff(sorted_t)
        med_gap = float(np.median(diffs)) if len(diffs) > 0 else 1.0
        intervals = np.empty_like(sorted_t)
        if len(sorted_t) == 1:
            intervals[0] = 1.0
        else:
            intervals[0] = min(diffs[0], med_gap)
            intervals[-1] = min(diffs[-1], med_gap)
            if len(sorted_t) > 2:
                intervals[1:-1] = 0.5 * (diffs[:-1] + diffs[1:])
        a_max = float(np.quantile(intervals, max_area_quantile)) if len(intervals) > 1 else 1.0
        clipped = np.minimum(np.maximum(intervals, 1e-8), max(a_max, 1e-8))
        out = np.empty_like(clipped)
        out[order] = clipped
        return out / float(np.sum(out))

    if arr.ndim == 2 and arr.shape[1] == 2 and arr.shape[0] >= 4:
        vor = Voronoi(arr)
        areas = np.zeros(arr.shape[0], dtype=float)
        finite_areas: List[float] = []
        for i, region_idx in enumerate(vor.point_region):
            verts = vor.regions[region_idx]
            if not verts or -1 in verts:
                areas[i] = np.nan
            else:
                poly = vor.vertices[verts]
                x, y = poly[:, 0], poly[:, 1]
                area = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
                areas[i] = area
                finite_areas.append(area)
        a_max = float(np.quantile(finite_areas, max_area_quantile)) if finite_areas else 1.0
        a_max = max(a_max, 1e-8)
        areas = np.where(np.isnan(areas), a_max, np.minimum(np.maximum(areas, 1e-8), a_max))
        return areas / float(np.sum(areas))

    return np.full(n_samples, 1.0 / max(n_samples, 1), dtype=float)


def _soft_threshold(v: np.ndarray, thresh: float) -> np.ndarray:
    return np.sign(v) * np.maximum(np.abs(v) - thresh, 0.0)


@dataclass
class WeightFitResult:
    """Output of HuberVoronoiWeightFitter with Enter-Voronoi-Cone-A & X-Cutoff-B certificates."""

    weights: np.ndarray
    delta: float
    q_obstruction: float
    rvw_cutoff_residual: float
    n_iter: int
    converged: bool
    coverage: float
    s2o_coverage: float = 0.0
    cutoff_sensitive: bool = False
    cutoff_rvw_by_window: Dict[str, float] = field(default_factory=dict)
    mode: str = "individual"


class HuberVoronoiWeightFitter:
    """Stage 1 cis-weight trainer unifying individual-level sc/spatial and summary xQTL + S2O priors."""

    def __init__(
        self,
        lambda1: float = 0.05,
        lambda2: float = 0.10,
        gamma_s2o: float = 0.25,
        rvw_sensitivity_threshold: float = 0.15,
        max_iter: int = 40,
        tol: float = 1e-6,
    ) -> None:
        self.lambda1 = lambda1
        self.lambda2 = lambda2
        self.gamma_s2o = gamma_s2o
        self.rvw_sensitivity_threshold = rvw_sensitivity_threshold
        self.max_iter = max_iter
        self.tol = tol

    def _prepare_s2o_anchor(
        self,
        p: int,
        s2o_prior: Optional[Sequence[object]],
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """Parse S2O prior scores without silently masking missingness.

        Returns (anchor_vector, observed_mask, s2o_coverage). For SNPs with missing
        S2O priors, anchor_mask[j] = False so the L1 penalty shrinks toward 0 only on
        unobserved priors while logging exact s2o_coverage < 1.0.
        """
        if s2o_prior is None:
            return np.zeros(p, dtype=float), np.zeros(p, dtype=bool), 0.0
        sa = SentinelArray(s2o_prior, default_reason=MissingReason.MISSING_S2O_PRIOR)
        mask = sa.observed_mask
        anchor = np.zeros(p, dtype=float)
        for j, item in enumerate(sa):
            if not isinstance(item, MissingSentinel):
                anchor[j] = self.gamma_s2o * float(item)
        return anchor, mask, sa.coverage

    def fit_individual(
        self,
        X: np.ndarray,
        y: np.ndarray,
        coords: Optional[np.ndarray] = None,
        s2o_prior: Optional[Sequence[object]] = None,
        snp_distances_kb: Optional[np.ndarray] = None,
        count_dispersion_weights: Optional[np.ndarray] = None,
    ) -> WeightFitResult:
        """Fit Huber-Voronoi L2/L1 cis-weights anchored to Borzoi/AlphaGenome S2O priors.

        Supports optional SAIGE-QTL / single-cell inverse-variance dispersion weights
        (count_dispersion_weights) combined multiplicatively with Voronoi cell-state weights.
        """
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)
        n, p = X.shape
        v_w = compute_voronoi_weights(coords, n)
        if count_dispersion_weights is not None:
            cw = np.clip(np.asarray(count_dispersion_weights, dtype=float).reshape(-1), 1e-6, 1e6)
            v_w = v_w * cw
            v_w = v_w / max(float(np.sum(v_w)), 1e-12)

        anchor, _, s2o_cov = self._prepare_s2o_anchor(p, s2o_prior)

        gram0 = (X.T * v_w) @ X + (self.lambda2 + 1e-4) * np.eye(p)
        rhs0 = (X.T * v_w) @ y + self.lambda2 * anchor
        w = np.linalg.solve(gram0, rhs0)

        delta = 1.345 * robust_mad_scale(y - X @ w)
        converged = False
        n_iter = 0

        for it in range(1, self.max_iter + 1):
            n_iter = it
            r = y - X @ w
            delta = 1.345 * robust_mad_scale(r)
            eff_w = v_w * huber_weights(r, delta)
            gram = (X.T * eff_w) @ X + (self.lambda2 + 1e-5) * np.eye(p)
            rhs = (X.T * eff_w) @ y + self.lambda2 * anchor
            w_ridge = np.linalg.solve(gram, rhs)
            w_new = anchor + _soft_threshold(w_ridge - anchor, self.lambda1)
            if float(np.linalg.norm(w_new - w)) <= self.tol * (1.0 + float(np.linalg.norm(w))):
                w = w_new
                converged = True
                break
            w = w_new

        raw_r = y - X @ w
        q_mat = (X.T * (v_w * np.sign(raw_r + 1e-12))) @ X
        q_mat = 0.5 * (q_mat + q_mat.T)
        eigs = np.linalg.eigvalsh(q_mat)
        op_norm = max(float(np.max(np.abs(eigs))), 1e-12)
        q_obs = max(0.0, -float(np.min(eigs))) / op_norm

        rvw, rvw_map = self._cutoff_residual_sweep(w, snp_distances_kb)
        return WeightFitResult(
            weights=w,
            delta=delta,
            q_obstruction=q_obs,
            rvw_cutoff_residual=rvw,
            n_iter=n_iter,
            converged=converged,
            coverage=1.0,
            s2o_coverage=s2o_cov,
            cutoff_sensitive=(rvw > self.rvw_sensitivity_threshold),
            cutoff_rvw_by_window=rvw_map,
            mode="individual",
        )

    def fit_summary(
        self,
        z_xqtl: Sequence[object],
        ld_matrix: np.ndarray,
        n_eqtl: int,
        s2o_prior: Optional[Sequence[object]] = None,
        snp_distances_kb: Optional[np.ndarray] = None,
        fista_steps: int = 35,
    ) -> WeightFitResult:
        """Fit Huber-clipped summary-level cis-weights (OTTERS/EXPRESSO/SAIGE-QTL mode).

        Uses proximal gradient (FISTA) on the Huber-clipped summary-statistic quadratic
        with S2O-anchored L1/L2 regularization and strict observed-SNP support tracking.
        """
        sa_z = SentinelArray(z_xqtl, default_reason=MissingReason.MISSING_INSTRUMENT)
        obs_mask = sa_z.observed_mask
        cov = sa_z.coverage
        p = len(sa_z)
        R = 0.5 * (np.asarray(ld_matrix, dtype=float) + np.asarray(ld_matrix, dtype=float).T)
        anchor, _, s2o_cov = self._prepare_s2o_anchor(p, s2o_prior)

        w = np.zeros(p, dtype=float)
        if not np.any(obs_mask):
            return WeightFitResult(
                weights=w,
                delta=0.0,
                q_obstruction=0.0,
                rvw_cutoff_residual=0.0,
                n_iter=0,
                converged=False,
                coverage=0.0,
                s2o_coverage=s2o_cov,
                cutoff_sensitive=False,
                mode="summary",
            )

        idx = np.where(obs_mask)[0]
        z_obs = sa_z.observed_values()
        R_obs = R[np.ix_(idx, idx)]
        anchor_obs = anchor[idx]

        # Clip extreme marginal xQTL Z-scores at Huber crossover delta
        delta = max(2.5, 1.345 * robust_mad_scale(z_obs))
        z_clip = huber_psi(z_obs, delta)
        scale = 1.0 / np.sqrt(max(n_eqtl, 1))
        b_vec = z_clip * scale

        # Ensure SPD summary Hessian H = R_obs + (lambda2 + 0.05) I
        eigs = np.linalg.eigvalsh(R_obs)
        op_norm = max(float(np.max(np.abs(eigs))), 1e-12)
        q_obs = max(0.0, -float(np.min(eigs))) / op_norm
        reg_shift = max(0.0, -float(np.min(eigs))) + self.lambda2 + 0.05
        H = R_obs + reg_shift * np.eye(len(idx))
        L_lip = max(float(np.linalg.eigvalsh(H)[-1]), 1e-6)
        step = 1.0 / L_lip

        # FISTA minimizing 0.5 w^T H w - (b + lambda2*anchor)^T w + lambda1*scale*||w - anchor||_1
        w_cur = anchor_obs.copy()
        y_cur = w_cur.copy()
        t_cur = 1.0
        converged = False
        n_iter = 0
        thresh = self.lambda1 * scale * step

        for it in range(1, fista_steps + 1):
            n_iter = it
            grad = H @ y_cur - b_vec - self.lambda2 * anchor_obs
            w_next = anchor_obs + _soft_threshold(y_cur - step * grad - anchor_obs, thresh)
            t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_cur * t_cur))
            y_cur = w_next + ((t_cur - 1.0) / t_next) * (w_next - w_cur)
            if float(np.linalg.norm(w_next - w_cur)) <= self.tol * (1.0 + float(np.linalg.norm(w_cur))):
                w_cur = w_next
                converged = True
                break
            w_cur = w_next
            t_cur = t_next

        w[idx] = w_cur
        rvw, rvw_map = self._cutoff_residual_sweep(w, snp_distances_kb)
        return WeightFitResult(
            weights=w,
            delta=delta,
            q_obstruction=q_obs,
            rvw_cutoff_residual=rvw,
            n_iter=n_iter,
            converged=converged,
            coverage=cov,
            s2o_coverage=s2o_cov,
            cutoff_sensitive=(rvw > self.rvw_sensitivity_threshold),
            cutoff_rvw_by_window=rvw_map,
            mode="summary",
        )

    @staticmethod
    def _cutoff_residual_sweep(
        w: np.ndarray,
        snp_distances_kb: Optional[np.ndarray],
        cutoffs_kb: Sequence[float] = (250.0, 500.0, 1000.0),
    ) -> Tuple[float, Dict[str, float]]:
        """Compute X-Cutoff-B normalized Kendall-tau rank distance across cis-window cutoffs."""
        if snp_distances_kb is None or len(w) < 3:
            return 0.0, {}
        dist = np.abs(np.asarray(snp_distances_kb, dtype=float))
        base_mask = dist <= cutoffs_kb[1]
        if int(np.sum(base_mask)) < 3:
            return 0.0, {}
        base_abs = np.where(base_mask, np.abs(w), 0.0)
        max_dist = 0.0
        rvw_map: Dict[str, float] = {}
        for c in (cutoffs_kb[0], cutoffs_kb[2]):
            alt_abs = np.where(dist <= c, np.abs(w), 0.0)
            tau, _ = kendalltau(base_abs, alt_abs)
            if np.isfinite(tau):
                d_val = 0.5 * (1.0 - float(tau))
                rvw_map[f"{int(cutoffs_kb[1])}kb_vs_{int(c)}kb"] = d_val
                max_dist = max(max_dist, d_val)
        return max_dist, rvw_map

    @staticmethod
    def score_l1000_reversal(
        z_drug: Sequence[object],
        disease_signs: Sequence[int],
        delta: Optional[float] = None,
    ) -> Tuple[object, float]:
        """Huber-clipped L1000 drug reversal over observed genes (bot != 0.0)."""
        obs_vals: List[float] = []
        for z_val, sgn in zip(z_drug, disease_signs):
            if not is_missing(z_val):
                obs_vals.append(float(z_val) * float(sgn))  # type: ignore[arg-type]
        total = max(len(disease_signs), 1)
        coverage = len(obs_vals) / total
        if not obs_vals:
            return MissingSentinel(MissingReason.MISSING_INSTRUMENT, "No observed L1000 genes"), 0.0
        arr = np.asarray(obs_vals, dtype=float)
        d_use = float(delta) if delta is not None else max(1.5, 1.345 * robust_mad_scale(arr))
        score = float(np.mean(huber_psi(arr, d_use)))
        return score, coverage
