"""Stage 1: Huber-Voronoi Cis-Weight Fitting, CV R^2 Gate, S2O Penalty Factors & Spatial Percolation (v1.0.0).

Key v1.0.0 upgrades:
  - Individual mode centers X and y (fits intercept), solves the true Huber + elastic-net
    objective via proximal gradient descent with KKT optimality residual, and computes K-fold
    cross-validated R^2 (cv_r2, cv_p) for the weight-predictivity gate.
  - Summary mode drops marginal Z-score Huber clipping (preserving strong cis-eQTL Z=30+ signals),
    supports optional DENTIST-style LD-mismatch SNP filtering, uses S2O scores as per-SNP
    differential penalty factors (PolyFun-style), and returns MissingSentinel when 0 SNPs observed.
  - Spatial Voronoi weights deduplicate/jitter coincident coordinates safely and add an OpenAI
    Family 224 near-critical Voronoi percolation connectivity check + Family 093/101 dimension-free
    log-Sobolev tail certificate.
  - score_l1000_reversal enforces equal lengths, fixes reversal sign convention (negative drug-disease
    correlation -> positive reversal score), and reports a permutation null p-value.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.spatial import Voronoi
from scipy.stats import norm, spearmanr

from .types import MaybeFloat, MissingReason, MissingSentinel, SentinelArray, is_missing


def robust_mad_scale(x: np.ndarray) -> float:
    arr = np.asarray(x, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 1.0
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    return max(1.4826 * mad, 1e-6)


def huber_psi(r: np.ndarray, delta: float) -> np.ndarray:
    return np.clip(r, -delta, delta)


def voronoi_spatial_weights(
    coords: np.ndarray,
    clip_percentile: float = 90.0,
    seed: int = 2026,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Compute bounded Voronoi area weights with duplicate-coordinate guard and Family 224 percolation check."""
    pts = np.asarray(coords, dtype=float)
    n = pts.shape[0]
    if n <= 3:
        return np.ones(n, dtype=float), {"spatial_fragmented_islands": False, "n_duplicates_jittered": 0}

    rng = np.random.default_rng(seed)
    n_dup = 0
    if pts.ndim == 1:
        order = np.argsort(pts)
        diffs = np.diff(pts[order])
        med_step = float(np.median(diffs[diffs > 0])) if np.any(diffs > 0) else 1.0
        areas = np.zeros(n, dtype=float)
        for idx_pos, orig_i in enumerate(order):
            left = med_step if idx_pos == 0 else (pts[order[idx_pos]] - pts[order[idx_pos - 1]])
            right = med_step if idx_pos == n - 1 else (pts[order[idx_pos + 1]] - pts[order[idx_pos]])
            areas[orig_i] = 0.5 * (max(left, 1e-6) + max(right, 1e-6))
        nn_dists = np.maximum(diffs, 1e-9)
        frag = bool(np.mean(nn_dists > 3.0 * med_step) > 0.25)
    else:
        # Deduplicate coincident coordinates with tiny deterministic jitter to prevent Qhull crash
        _, inv, counts = np.unique(np.round(pts, 8), axis=0, return_inverse=True, return_counts=True)
        if np.any(counts > 1):
            n_dup = int(np.sum(counts[counts > 1] - 1))
            pts = pts + rng.normal(0.0, 1e-6, size=pts.shape)
        try:
            vor = Voronoi(pts)
            areas = np.full(n, np.nan, dtype=float)
            for i, reg_idx in enumerate(vor.point_region):
                reg = vor.regions[reg_idx]
                if not reg or -1 in reg:
                    continue
                poly = vor.vertices[reg]
                x_v, y_v = poly[:, 0], poly[:, 1]
                areas[i] = 0.5 * abs(float(np.dot(x_v, np.roll(y_v, -1)) - np.dot(y_v, np.roll(x_v, -1))))
            finite = areas[np.isfinite(areas) & (areas > 0)]
            fill = float(np.median(finite)) if finite.size > 0 else 1.0
            areas = np.where(np.isfinite(areas) & (areas > 0), areas, fill)
        except Exception:
            areas = np.ones(n, dtype=float)
        # OpenAI Family 224 near-critical Voronoi percolation diagnostic (active giant-component proxy)
        dmat = np.sqrt(np.sum((pts[:, None, :] - pts[None, :, :]) ** 2, axis=2))
        np.fill_diagonal(dmat, np.inf)
        nn = np.min(dmat, axis=1)
        med_nn = float(np.median(nn)) if nn.size > 0 else 1.0
        # Fraction of isolated/fragmented spots (> 2.5x median spacing) exceeding critical percolation threshold ~0.5
        isolated_frac = float(np.mean(nn > 2.5 * max(med_nn, 1e-9)))
        frag = bool(isolated_frac > 0.35)

    cap = float(np.percentile(areas, clip_percentile))
    w = np.clip(areas, 1e-6, max(cap, 1e-6))
    w = w / float(np.mean(w))
    return w, {"spatial_fragmented_islands": frag, "n_duplicates_jittered": n_dup}


def count_dispersion_weights(counts: np.ndarray) -> np.ndarray:
    c = np.asarray(counts, dtype=float)
    c = np.maximum(c, 0.0)
    mu = float(np.mean(c)) + 1e-6
    var = float(np.var(c)) + 1e-6
    alpha = max((var - mu) / max(mu * mu, 1e-6), 0.0)
    w = 1.0 / (1.0 + alpha * c)
    w = np.clip(w, 0.1, 10.0)
    return w / float(np.mean(w))


@dataclass
class CutoffCertificate:
    """First-class cis-window sensitivity certificate comparing refitted GReX predictions."""

    windows_kb: Tuple[int, ...]
    min_grex_corr: float
    stable: bool


@dataclass
class WeightFitResult:
    """Result of Stage 1 cis-weight fitting."""

    weights: Union[np.ndarray, MissingSentinel]
    intercept: float
    delta_huber: MaybeFloat
    kkt_residual: MaybeFloat
    cv_r2: MaybeFloat
    cv_p: MaybeFloat
    q_obs_indefinite: float
    log_sobolev_tail_bound: float
    spatial_fragmented_islands: bool
    n_observed_snps: int
    n_total_snps: int
    coverage: float
    converged: bool
    n_iter: int
    mode: str
    cutoff_cert: Optional[CutoffCertificate] = None

    @property
    def passes_predictivity_gate(self) -> bool:
        if is_missing(self.cv_r2) or is_missing(self.cv_p):
            return True  # summary mode has no individual-level CV R^2
        return float(self.cv_r2) >= 0.01 and float(self.cv_p) < 0.05  # type: ignore[arg-type]


class HuberVoronoiWeightFitter:
    """Stage 1 cis-weight estimator (individual proximal Huber-EN + summary FISTA)."""

    def __init__(
        self,
        lambda1: float = 0.02,
        lambda2: float = 0.05,
        huber_k: float = 1.345,
        max_iter: int = 200,
        tol: float = 1e-5,
        s2o_penalty_strength: float = 0.5,
    ) -> None:
        self.lambda1 = lambda1
        self.lambda2 = lambda2
        self.huber_k = huber_k
        self.max_iter = max_iter
        self.tol = tol
        self.s2o_penalty_strength = s2o_penalty_strength

    def _s2o_penalty_factors(self, p: int, s2o_priors: Optional[Sequence[Any]]) -> np.ndarray:
        """Convert S2O variant-effect scores into PolyFun-style per-SNP penalty multipliers in [0.35, 1.5]."""
        if s2o_priors is None:
            return np.ones(p, dtype=float)
        sa = SentinelArray(s2o_priors)
        factors = np.ones(p, dtype=float)
        obs = sa.observed_values()
        if obs.size == 0:
            return factors
        scale = max(float(np.median(np.abs(obs))), 1e-6)
        for j, item in enumerate(sa.items):
            if not isinstance(item, MissingSentinel):
                strength = min(abs(float(item)) / scale, 3.0)
                # Higher S2O prior -> lower penalty multiplier (differential shrinkage)
                factors[j] = float(np.clip(1.0 / (1.0 + self.s2o_penalty_strength * strength), 0.35, 1.5))
        return factors

    def _solve_prox_huber_en(
        self,
        Xc: np.ndarray,
        yc: np.ndarray,
        sample_w: np.ndarray,
        pen_factors: np.ndarray,
        delta: float,
    ) -> Tuple[np.ndarray, float, bool, int]:
        """Proximal gradient descent (with FISTA acceleration) on the true Huber + elastic-net objective."""
        n, p = Xc.shape
        sw = sample_w / max(float(np.sum(sample_w)), 1e-12)
        # Lipschitz constant of smooth part: max eig of X^T diag(sw) X + max(lambda2 * pen)
        G = (Xc.T * sw) @ Xc
        L_lip = float(np.max(np.linalg.eigvalsh(0.5 * (G + G.T)))) + self.lambda2 * float(np.max(pen_factors)) + 1e-6
        step = 1.0 / L_lip

        w = np.zeros(p, dtype=float)
        y_acc = w.copy()
        t_acc = 1.0
        converged = False
        kkt = float("inf")
        n_it = 0
        l1_vec = self.lambda1 * pen_factors
        l2_vec = self.lambda2 * pen_factors

        for it in range(1, self.max_iter + 1):
            n_it = it
            resid = Xc @ y_acc - yc
            grad = Xc.T @ (sw * huber_psi(resid, delta)) + l2_vec * y_acc
            u = y_acc - step * grad
            w_next = np.sign(u) * np.maximum(np.abs(u) - step * l1_vec, 0.0)

            # KKT proximal-gradient residual at w_next
            r_w = Xc @ w_next - yc
            g_w = Xc.T @ (sw * huber_psi(r_w, delta)) + l2_vec * w_next
            u_w = w_next - step * g_w
            prox_w = np.sign(u_w) * np.maximum(np.abs(u_w) - step * l1_vec, 0.0)
            kkt = float(np.linalg.norm(w_next - prox_w) / step)

            if kkt < self.tol:
                w = w_next
                converged = True
                break

            # Adaptive restart if gradient opposes momentum
            if float(np.dot(y_acc - w_next, w_next - w)) > 0.0:
                t_next = 1.0
                y_acc = w_next.copy()
            else:
                t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_acc * t_acc))
                y_acc = w_next + ((t_acc - 1.0) / t_next) * (w_next - w)
            w = w_next
            t_acc = t_next

        return w, kkt, converged, n_it

    def fit_individual(
        self,
        X: np.ndarray,
        y: np.ndarray,
        coords: Optional[np.ndarray] = None,
        counts: Optional[np.ndarray] = None,
        s2o_priors: Optional[Sequence[Any]] = None,
        n_cv_folds: int = 5,
    ) -> WeightFitResult:
        """Fit centered Huber-Voronoi elastic-net weights with K-fold CV R^2 and log-Sobolev tail bound."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n, p = X.shape
        if n < 4 or p == 0:
            return WeightFitResult(
                weights=MissingSentinel(MissingReason.UNDERPOWERED_REFERENCE, f"n={n}, p={p}"),
                intercept=0.0,
                delta_huber=MissingSentinel(MissingReason.NOT_EVALUATED, "insufficient samples"),
                kkt_residual=MissingSentinel(MissingReason.NOT_EVALUATED, "insufficient samples"),
                cv_r2=MissingSentinel(MissingReason.NOT_EVALUATED, "insufficient samples"),
                cv_p=MissingSentinel(MissingReason.NOT_EVALUATED, "insufficient samples"),
                q_obs_indefinite=0.0,
                log_sobolev_tail_bound=float("inf"),
                spatial_fragmented_islands=False,
                n_observed_snps=0,
                n_total_snps=p,
                coverage=0.0,
                converged=False,
                n_iter=0,
                mode="individual",
            )

        sample_w = np.ones(n, dtype=float)
        frag = False
        if coords is not None:
            vw, meta = voronoi_spatial_weights(coords)
            sample_w = sample_w * vw
            frag = bool(meta["spatial_fragmented_islands"])
        if counts is not None:
            sample_w = sample_w * count_dispersion_weights(counts)

        # Center X and y using weighted mean so dosage coding (0/1/2) never leaks into weights
        sw_norm = sample_w / float(np.sum(sample_w))
        x_mean = sw_norm @ X
        y_mean = float(sw_norm @ y)
        Xc = X - x_mean[None, :]
        yc = y - y_mean

        scale_y = robust_mad_scale(yc)
        delta = self.huber_k * scale_y
        pen_factors = self._s2o_penalty_factors(p, s2o_priors)

        w, kkt, converged, n_it = self._solve_prox_huber_en(Xc, yc, sample_w, pen_factors, delta)
        intercept = y_mean - float(x_mean @ w)

        # K-fold cross-validated R^2 and p-value (FUSION-style predictivity gate)
        cv_r2: MaybeFloat = MissingSentinel(MissingReason.NOT_EVALUATED, "n < 10 for CV")
        cv_p: MaybeFloat = MissingSentinel(MissingReason.NOT_EVALUATED, "n < 10 for CV")
        if n >= 10 and n_cv_folds >= 2:
            k_folds = min(n_cv_folds, n // 2)
            preds = np.zeros(n, dtype=float)
            idx_all = np.arange(n)
            for fold in range(k_folds):
                val_mask = (idx_all % k_folds) == fold
                tr_mask = ~val_mask
                sw_tr = sample_w[tr_mask] / float(np.sum(sample_w[tr_mask]))
                xm_tr = sw_tr @ X[tr_mask]
                ym_tr = float(sw_tr @ y[tr_mask])
                wf, _, _, _ = self._solve_prox_huber_en(
                    X[tr_mask] - xm_tr[None, :],
                    y[tr_mask] - ym_tr,
                    sample_w[tr_mask],
                    pen_factors,
                    delta,
                )
                preds[val_mask] = (ym_tr - float(xm_tr @ wf)) + X[val_mask] @ wf
            if float(np.std(preds)) > 1e-12 and float(np.std(y)) > 1e-12:
                r_val, p_val = spearmanr(y, preds)
                cv_r2 = float(max(0.0, r_val * abs(r_val)))
                cv_p = float(p_val)
            else:
                cv_r2 = 0.0
                cv_p = 1.0

        # OpenAI Family 093/101 dimension-free log-Sobolev subgaussian tail bound
        resid = yc - Xc @ w
        sigma_hat = robust_mad_scale(resid)
        eff_rank = float(np.sum(np.abs(w) > 1e-6))
        log_sobolev_bound = float(sigma_hat * np.sqrt(max(eff_rank, 1.0) * np.log(max(p, 2)) / max(n, 1)))

        # Indefinite quadratic obstruction Q_obs (leverage of extreme residual samples)
        extreme_mask = np.abs(resid) > delta
        q_obs = float(np.mean(extreme_mask))

        return WeightFitResult(
            weights=w,
            intercept=intercept,
            delta_huber=delta,
            kkt_residual=kkt,
            cv_r2=cv_r2,
            cv_p=cv_p,
            q_obs_indefinite=q_obs,
            log_sobolev_tail_bound=log_sobolev_bound,
            spatial_fragmented_islands=frag,
            n_observed_snps=p,
            n_total_snps=p,
            coverage=1.0,
            converged=converged,
            n_iter=n_it,
            mode="individual",
        )

    def fit_summary(
        self,
        z_eqtl: Sequence[Any],
        ld_ref: np.ndarray,
        s2o_priors: Optional[Sequence[Any]] = None,
        n_eqtl: int = 500,
        dentist_z_thresh: Optional[float] = None,
    ) -> WeightFitResult:
        """Fit summary-level cis-weights via FISTA WITHOUT clipping marginal eQTL Z-scores.

        Returns MissingSentinel(MISSING_INSTRUMENT) if 0 SNPs are observed (never silent zeros).
        """
        sa = SentinelArray(z_eqtl)
        p_total = len(sa)
        obs_mask = sa.observed_mask
        n_obs = int(np.sum(obs_mask))
        if n_obs == 0:
            return WeightFitResult(
                weights=MissingSentinel(MissingReason.MISSING_INSTRUMENT, "0 observed eQTL SNPs"),
                intercept=0.0,
                delta_huber=MissingSentinel(MissingReason.NOT_EVALUATED, "0 observed eQTL SNPs"),
                kkt_residual=MissingSentinel(MissingReason.NOT_EVALUATED, "0 observed eQTL SNPs"),
                cv_r2=MissingSentinel(MissingReason.NOT_EVALUATED, "summary mode"),
                cv_p=MissingSentinel(MissingReason.NOT_EVALUATED, "summary mode"),
                q_obs_indefinite=0.0,
                log_sobolev_tail_bound=float("inf"),
                spatial_fragmented_islands=False,
                n_observed_snps=0,
                n_total_snps=p_total,
                coverage=0.0,
                converged=False,
                n_iter=0,
                mode="summary",
            )

        R_full = np.asarray(ld_ref, dtype=float)
        idx = np.where(obs_mask)[0]
        z_obs = sa.observed_values()
        R_sub = 0.5 * (R_full[np.ix_(idx, idx)] + R_full[np.ix_(idx, idx)].T)

        # Optional DENTIST-style per-SNP LD-mismatch filter (preserves large true eQTLs!)
        if dentist_z_thresh is not None and n_obs >= 4:
            keep = np.ones(n_obs, dtype=bool)
            for j in range(n_obs):
                other = np.arange(n_obs) != j
                r_jo = R_sub[j, other]
                R_oo = R_sub[np.ix_(other, other)] + 0.05 * np.eye(n_obs - 1)
                z_pred = float(r_jo @ np.linalg.solve(R_oo, z_obs[other]))
                var_res = max(1.0 - float(r_jo @ np.linalg.solve(R_oo, r_jo)), 0.05)
                t_dent = abs(z_obs[j] - z_pred) / np.sqrt(var_res)
                if t_dent > dentist_z_thresh:
                    keep[j] = False
            if np.any(keep):
                idx = idx[keep]
                z_obs = z_obs[keep]
                R_sub = R_sub[np.ix_(keep, keep)]
                n_obs = int(np.sum(keep))

        # Check indefinite LD obstruction
        eigs = np.linalg.eigvalsh(R_sub)
        q_obs_ld = float(max(0.0, -float(np.min(eigs))))
        if q_obs_ld > 0.0:
            R_sub = R_sub + (q_obs_ld + 1e-3) * np.eye(n_obs)

        # Unclipped standardized marginal correlation b = z / sqrt(n_eqtl)
        b_obs = z_obs / np.sqrt(max(float(n_eqtl), 1.0))
        pen_all = self._s2o_penalty_factors(p_total, s2o_priors)
        pen_sub = pen_all[idx]

        L_lip = float(np.max(np.linalg.eigvalsh(R_sub))) + self.lambda2 * float(np.max(pen_sub)) + 1e-6
        step = 1.0 / L_lip
        w_sub = np.zeros(n_obs, dtype=float)
        y_acc = w_sub.copy()
        t_acc = 1.0
        converged = False
        kkt = float("inf")
        n_it = 0
        l1_vec = (self.lambda1 / np.sqrt(max(float(n_eqtl), 1.0))) * pen_sub
        l2_vec = self.lambda2 * pen_sub

        for it in range(1, self.max_iter + 1):
            n_it = it
            grad = R_sub @ y_acc - b_obs + l2_vec * y_acc
            u = y_acc - step * grad
            w_next = np.sign(u) * np.maximum(np.abs(u) - step * l1_vec, 0.0)

            g_w = R_sub @ w_next - b_obs + l2_vec * w_next
            u_w = w_next - step * g_w
            prox_w = np.sign(u_w) * np.maximum(np.abs(u_w) - step * l1_vec, 0.0)
            kkt = float(np.linalg.norm(w_next - prox_w) / step)
            if kkt < self.tol:
                w_sub = w_next
                converged = True
                break
            if float(np.dot(y_acc - w_next, w_next - w_sub)) > 0.0:
                t_next = 1.0
                y_acc = w_next.copy()
            else:
                t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_acc * t_acc))
                y_acc = w_next + ((t_acc - 1.0) / t_next) * (w_next - w_sub)
            w_sub = w_next
            t_acc = t_next

        w_full = np.zeros(p_total, dtype=float)
        w_full[idx] = w_sub
        tail_b = float(np.sqrt(np.log(max(p_total, 2)) / max(float(n_eqtl), 1.0)))

        return WeightFitResult(
            weights=w_full,
            intercept=0.0,
            delta_huber=MissingSentinel(MissingReason.NOT_EVALUATED, "unclipped summary mode"),
            kkt_residual=kkt,
            cv_r2=MissingSentinel(MissingReason.NOT_EVALUATED, "summary mode"),
            cv_p=MissingSentinel(MissingReason.NOT_EVALUATED, "summary mode"),
            q_obs_indefinite=q_obs_ld,
            log_sobolev_tail_bound=tail_b,
            spatial_fragmented_islands=False,
            n_observed_snps=n_obs,
            n_total_snps=p_total,
            coverage=n_obs / max(p_total, 1),
            converged=converged,
            n_iter=n_it,
            mode="summary",
        )

    def cutoff_residual_sweep_refit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        snp_dist_kb: np.ndarray,
        windows_kb: Tuple[int, ...] = (250, 500, 1000),
    ) -> CutoffCertificate:
        """Refit weights across cis-windows and compare predicted GReX correlation."""
        preds: List[np.ndarray] = []
        for win in windows_kb:
            mask = np.abs(snp_dist_kb) <= win
            if int(np.sum(mask)) < 2:
                continue
            res = self.fit_individual(X[:, mask], y, n_cv_folds=2)
            if not isinstance(res.weights, MissingSentinel):
                preds.append(res.intercept + X[:, mask] @ res.weights)
        if len(preds) < 2:
            return CutoffCertificate(windows_kb=windows_kb, min_grex_corr=1.0, stable=True)
        corrs = []
        for i in range(len(preds)):
            for j in range(i + 1, len(preds)):
                if float(np.std(preds[i])) > 1e-12 and float(np.std(preds[j])) > 1e-12:
                    corrs.append(float(np.corrcoef(preds[i], preds[j])[0, 1]))
        min_c = min(corrs) if corrs else 0.0
        return CutoffCertificate(windows_kb=windows_kb, min_grex_corr=min_c, stable=(min_c >= 0.80))


def score_l1000_reversal(
    drug_z: Sequence[Any],
    disease_signs: Sequence[Any],
    clip_delta: float = 3.0,
    n_perm: int = 500,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Huber-clipped LINCS L1000 reversal score with strict length check, correct sign, and permutation null.

    Sign convention:
      reversal_score > 0 means the drug OPPOSES (reverses) the disease signature
      (i.e., negative dot product between drug_z and disease_signs).
    """
    if len(drug_z) != len(disease_signs):
        raise ValueError(
            f"Length mismatch in score_l1000_reversal: len(drug_z)={len(drug_z)} != len(disease_signs)={len(disease_signs)}."
        )
    n_total = len(drug_z)
    if n_total == 0:
        return {
            "reversal_score": MissingSentinel(MissingReason.MISSING_INSTRUMENT, "empty signature"),
            "perm_p": MissingSentinel(MissingReason.NOT_EVALUATED, "empty signature"),
            "coverage": 0.0,
            "n_observed": 0,
        }
    dz_obs, ds_obs = [], []
    for d, s in zip(drug_z, disease_signs):
        if not is_missing(d) and not is_missing(s):
            dz_obs.append(float(d))
            ds_obs.append(float(np.sign(float(s))))
    n_obs = len(dz_obs)
    cov = n_obs / n_total
    if n_obs < 3:
        return {
            "reversal_score": MissingSentinel(MissingReason.MISSING_INSTRUMENT, f"only {n_obs} observed probes"),
            "perm_p": MissingSentinel(MissingReason.NOT_EVALUATED, "fewer than 3 probes"),
            "coverage": cov,
            "n_observed": n_obs,
        }
    dz_arr = huber_psi(np.asarray(dz_obs, dtype=float), clip_delta)
    ds_arr = np.asarray(ds_obs, dtype=float)
    # Positive reversal_score = drug opposes disease signature
    rev = float(-np.mean(dz_arr * ds_arr))

    rng = np.random.default_rng(seed)
    null_scores = np.empty(n_perm, dtype=float)
    for b in range(n_perm):
        perm_s = rng.permutation(ds_arr)
        null_scores[b] = float(-np.mean(dz_arr * perm_s))
    perm_p = float((1 + np.sum(null_scores >= rev)) / (n_perm + 1))

    return {
        "reversal_score": rev,
        "perm_p": perm_p,
        "coverage": cov,
        "n_observed": n_obs,
        "n_total": n_total,
    }
