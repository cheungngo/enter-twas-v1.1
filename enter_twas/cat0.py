"""Stage 5: Origin-Glued Orthant-Cone CAT(0) Diagnostic for Multi-Ancestry & Trajectory Profiles.

Geometry contract:
  - Embeddings: Signed effect / Z-score profiles v in R^d (NOT raw nonnegative PIPs,
    which all reside in the single positive orthant where the metric is flat Euclidean).
  - Metric: Origin-glued orthant-cone CAT(0) space where two profiles in the same
    signed orthant have Euclidean distance ||u - v||_2, and profiles in distinct
    orthants are connected by the unique origin-crossing geodesic of length
    ||u||_2 + ||v||_2.
  - Diagnostic statistic: Geodesic excess contraction kappa_anc relative to the
    Euclidean comparison triangle (Bruhat-Tits CN inequality). Treated strictly as
    a geometric diagnostic, not a standalone causal proof.
  - Degeneracy handling: <3 profiles -> status='INSUFFICIENT_PROFILES' (kappa=None);
    degenerate/identical triangles (d_euc_sq <= 1e-12 or d_ab <= 1e-12) are excluded
    before division so identical profiles yield status='DEGENERATE_IDENTICAL' and
    kappa=None rather than 1.0.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np


@dataclass
class CAT0CurvatureResult:
    """Origin-glued orthant-cone CAT(0) diagnostic audit."""

    kappa_anc_mean: Optional[float]
    kappa_anc_ci95: Optional[Tuple[float, float]]
    pairwise_kappa: Dict[Tuple[str, str], float]
    is_eur_ld_flat: Optional[bool]
    frechet_mean_vector: np.ndarray
    mean_frechet_distance: float
    status: str = "OK"  # 'OK', 'INSUFFICIENT_PROFILES', 'DEGENERATE_IDENTICAL'
    max_cn_residual: float = 0.0  # raw d(x,m)^2 - (0.5 d(x,y)^2 + 0.5 d(x,z)^2 - 0.25 d(y,z)^2)
    n_degenerate_pairs: int = 0

    @property
    def bootstrap_dispersion(self) -> float:
        """Deprecated alias for mean_frechet_distance (mean cone distance to Frechet center)."""
        return self.mean_frechet_distance


class CAT0AncestryCurvature:
    """Origin-glued orthant-cone CAT(0) geometric diagnostic for signed profiles."""

    def __init__(self, flatness_threshold: float = 0.05) -> None:
        self.flatness_threshold = flatness_threshold

    @staticmethod
    def _to_split_orthant(profile: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Map a signed profile to (sign_pattern, nonneg_lengths). Zero coords map to +1."""
        v = np.asarray(profile, dtype=float).reshape(-1)
        if not np.all(np.isfinite(v)):
            raise ValueError("CAT(0) profiles must contain only finite numeric values.")
        signs = np.sign(v)
        signs[signs == 0.0] = 1.0
        lengths = np.abs(v)
        return signs, lengths

    @classmethod
    def cat0_cone_distance(cls, u: np.ndarray, v: np.ndarray) -> float:
        """Exact CAT(0) distance on the origin-glued orthant cone."""
        su, lu = cls._to_split_orthant(u)
        sv, lv = cls._to_split_orthant(v)
        if np.array_equal(su, sv):
            return float(np.linalg.norm(lu - lv))
        return float(np.linalg.norm(lu) + np.linalg.norm(lv))

    @classmethod
    def cat0_geodesic_interpolate(cls, u: np.ndarray, v: np.ndarray, t: float) -> np.ndarray:
        """Exact constant-speed geodesic gamma(t) from u (t=0) to v (t=1) in the orthant cone."""
        t = float(np.clip(t, 0.0, 1.0))
        su, lu = cls._to_split_orthant(u)
        sv, lv = cls._to_split_orthant(v)
        if np.array_equal(su, sv):
            return su * ((1.0 - t) * lu + t * lv)
        nu = float(np.linalg.norm(lu))
        nv = float(np.linalg.norm(lv))
        total = nu + nv
        if total <= 1e-15:
            return np.zeros_like(lu)
        dist_along = t * total
        if dist_along <= nu:
            scale = (nu - dist_along) / max(nu, 1e-15)
            return su * (lu * scale)
        scale = (dist_along - nu) / max(nv, 1e-15)
        return sv * (lv * scale)

    @classmethod
    def cat0_geodesic_midpoint(cls, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Exact geodesic midpoint gamma(0.5) in the origin-glued orthant cone."""
        return cls.cat0_geodesic_interpolate(u, v, 0.5)

    def _pairwise_kappa_dict(
        self,
        ancestry_profiles: Dict[str, np.ndarray],
        ref_key: str,
    ) -> Tuple[Dict[Tuple[str, str], float], List[float], float, int]:
        t_ref = np.asarray(ancestry_profiles[ref_key], dtype=float).reshape(-1)
        non_ref = [n for n in ancestry_profiles.keys() if n != ref_key]
        pairwise: Dict[Tuple[str, str], float] = {}
        kappas: List[float] = []
        max_cn_res = -float("inf")
        n_degen = 0

        for i in range(len(non_ref)):
            for j in range(i + 1, len(non_ref)):
                a, b = non_ref[i], non_ref[j]
                ta = np.asarray(ancestry_profiles[a], dtype=float).reshape(-1)
                tb = np.asarray(ancestry_profiles[b], dtype=float).reshape(-1)
                mid = self.cat0_geodesic_midpoint(ta, tb)

                d_cat_rm = self.cat0_cone_distance(t_ref, mid)
                d_ra = self.cat0_cone_distance(t_ref, ta)
                d_rb = self.cat0_cone_distance(t_ref, tb)
                d_ab = self.cat0_cone_distance(ta, tb)

                d_euc_sq_raw = 0.5 * (d_ra ** 2) + 0.5 * (d_rb ** 2) - 0.25 * (d_ab ** 2)
                cn_res = (d_cat_rm ** 2) - d_euc_sq_raw
                max_cn_res = max(max_cn_res, cn_res)

                # Guard against degenerate triangles (identical profiles or zero comparison distance)
                if d_ab <= 1e-12 or d_euc_sq_raw <= 1e-12:
                    n_degen += 1
                    continue

                d_euc_rm = float(np.sqrt(d_euc_sq_raw))
                # Raw unclipped contraction ratio (can detect numerical anomalies if < -1e-9)
                kappa = float(1.0 - (d_cat_rm / d_euc_rm))
                if abs(kappa) < 1e-12:
                    kappa = 0.0
                pairwise[(a, b)] = kappa
                kappas.append(kappa)

        if max_cn_res == -float("inf"):
            max_cn_res = 0.0
        return pairwise, kappas, float(max_cn_res), n_degen

    def compute_kappa_anc(
        self,
        ancestry_profiles: Dict[str, np.ndarray],
        ref_ancestry: str = "EUR",
        n_boot: int = 100,
        seed: int = 42,
    ) -> CAT0CurvatureResult:
        """Compute CAT(0) excess contraction diagnostic kappa_anc across >= 3 signed profiles."""
        names = list(ancestry_profiles.keys())
        if len(names) < 2:
            raise ValueError("CAT(0) curvature requires at least 2 profiles (3+ for non-empty triangles).")

        dims = {len(np.asarray(v, dtype=float).reshape(-1)) for v in ancestry_profiles.values()}
        if len(dims) != 1:
            raise ValueError(f"All ancestry profiles must have identical dimension, got {dims}.")

        arrs = [np.asarray(ancestry_profiles[k], dtype=float).reshape(-1) for k in names]
        for a in arrs:
            if not np.all(np.isfinite(a)):
                raise ValueError("All ancestry profiles must be finite.")

        frechet = self.sturm_frechet_mean(arrs)
        mean_dist = float(np.mean([self.cat0_cone_distance(frechet, a) for a in arrs]))

        if len(names) < 3:
            return CAT0CurvatureResult(
                kappa_anc_mean=None,
                kappa_anc_ci95=None,
                pairwise_kappa={},
                is_eur_ld_flat=None,
                frechet_mean_vector=frechet,
                mean_frechet_distance=mean_dist,
                status="INSUFFICIENT_PROFILES",
                max_cn_residual=0.0,
                n_degenerate_pairs=0,
            )

        ref_key = ref_ancestry if ref_ancestry in ancestry_profiles else names[0]
        pairwise, kappas, max_cn_res, n_degen = self._pairwise_kappa_dict(ancestry_profiles, ref_key)

        if not kappas:
            return CAT0CurvatureResult(
                kappa_anc_mean=None,
                kappa_anc_ci95=None,
                pairwise_kappa={},
                is_eur_ld_flat=None,
                frechet_mean_vector=frechet,
                mean_frechet_distance=mean_dist,
                status="DEGENERATE_IDENTICAL",
                max_cn_residual=max_cn_res,
                n_degenerate_pairs=n_degen,
            )

        mean_k = float(np.mean(kappas))

        # Feature-resampling bootstrap CI (returns None when disabled or dimension < 3)
        dim = next(iter(dims))
        ci95: Optional[Tuple[float, float]] = None
        if n_boot > 0 and dim >= 3:
            rng = np.random.default_rng(seed)
            boot_vals: List[float] = []
            for _ in range(n_boot):
                idx = rng.integers(0, dim, size=dim)
                sub_prof = {k: np.asarray(v, dtype=float).reshape(-1)[idx] for k, v in ancestry_profiles.items()}
                _, bk, _, _ = self._pairwise_kappa_dict(sub_prof, ref_key)
                if bk:
                    boot_vals.append(float(np.mean(bk)))
            if len(boot_vals) >= 10:
                ci95 = (float(np.quantile(boot_vals, 0.025)), float(np.quantile(boot_vals, 0.975)))

        return CAT0CurvatureResult(
            kappa_anc_mean=mean_k,
            kappa_anc_ci95=ci95,
            pairwise_kappa=pairwise,
            is_eur_ld_flat=(mean_k < self.flatness_threshold),
            frechet_mean_vector=frechet,
            mean_frechet_distance=mean_dist,
            status="OK",
            max_cn_residual=max_cn_res,
            n_degenerate_pairs=n_degen,
        )

    def compute_trajectory_curvature(
        self,
        pseudotime_bins: Dict[str, np.ndarray],
        origin_state: Optional[str] = None,
        n_boot: int = 100,
        seed: int = 42,
    ) -> CAT0CurvatureResult:
        """Embed signed continuous pseudotime cell-state profiles into the orthant-cone CAT(0) space."""
        keys = list(pseudotime_bins.keys())
        ref = origin_state if (origin_state in pseudotime_bins) else keys[0]
        return self.compute_kappa_anc(pseudotime_bins, ref_ancestry=ref, n_boot=n_boot, seed=seed)

    @classmethod
    def sturm_frechet_mean(
        cls,
        profiles: Sequence[np.ndarray],
        n_sweeps: int = 12,
    ) -> np.ndarray:
        """Sturm (2003) iterative exact geodesic averaging for the unique CAT(0) Frechet mean."""
        arrs = [np.asarray(p, dtype=float).reshape(-1) for p in profiles]
        if not arrs:
            return np.array([], dtype=float)
        mean = arrs[0].copy()
        step = 1
        for _ in range(n_sweeps):
            for p in arrs:
                step += 1
                mean = cls.cat0_geodesic_interpolate(mean, p, 1.0 / step)
        return mean
