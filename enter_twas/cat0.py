"""Stage 5: CAT(0) Metric Geometry for Trans-Ancestry Replication & Trajectory Curvature.

Implements VPVNP-CAT0-Price-A (BHV CAT(0) tree-space geodesic contraction index
kappa_anc separating genuine trans-ancestry fine-mapping from EUR-LD flatness,
unique Sturm iterative Frechet consensus stability, bootstrap uncertainty, and
continuous pseudotime trajectory curvature).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np


@dataclass
class CAT0CurvatureResult:
    """Trans-ancestry CAT(0) geodesic contraction and flatness audit."""

    kappa_anc_mean: float
    kappa_anc_ci95: Tuple[float, float]
    pairwise_kappa: Dict[Tuple[str, str], float]
    is_eur_ld_flat: bool
    frechet_mean_vector: np.ndarray
    bootstrap_dispersion: float


class CAT0AncestryCurvature:
    """BHV-inspired CAT(0) tree-space embedding for multi-ancestry & trajectory audits."""

    def __init__(self, flatness_threshold: float = 0.05) -> None:
        self.flatness_threshold = flatness_threshold

    @staticmethod
    def _to_split_orthant(profile: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Map a posterior/weight profile to its signed split orthant (sign pattern, non-neg lengths)."""
        v = np.asarray(profile, dtype=float).reshape(-1)
        signs = np.sign(v)
        signs[signs == 0.0] = 1.0
        lengths = np.abs(v)
        return signs, lengths

    @classmethod
    def cat0_cone_distance(cls, u: np.ndarray, v: np.ndarray) -> float:
        """Exact CAT(0) metric distance on the orthant cone glued at the origin."""
        su, lu = cls._to_split_orthant(u)
        sv, lv = cls._to_split_orthant(v)
        if np.array_equal(su, sv):
            return float(np.linalg.norm(lu - lv))
        return float(np.linalg.norm(lu) + np.linalg.norm(lv))

    @classmethod
    def cat0_geodesic_midpoint(cls, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Geodesic midpoint m(u, v) in the CAT(0) orthant cone space."""
        su, lu = cls._to_split_orthant(u)
        sv, lv = cls._to_split_orthant(v)
        if np.array_equal(su, sv):
            return su * 0.5 * (lu + lv)
        nu = float(np.linalg.norm(lu))
        nv = float(np.linalg.norm(lv))
        if nu + nv <= 1e-12:
            return np.zeros_like(lu)
        half_path = 0.5 * (nu + nv)
        if nu >= half_path:
            scale = (nu - half_path) / max(nu, 1e-12)
            return su * (lu * scale)
        scale = (nv - half_path) / max(nv, 1e-12)
        return sv * (lv * scale)

    def _pairwise_kappa_dict(
        self,
        ancestry_profiles: Dict[str, np.ndarray],
        ref_key: str,
    ) -> Tuple[Dict[Tuple[str, str], float], List[float]]:
        t_ref = np.asarray(ancestry_profiles[ref_key], dtype=float)
        non_ref = [n for n in ancestry_profiles.keys() if n != ref_key]
        pairwise: Dict[Tuple[str, str], float] = {}
        kappas: List[float] = []
        for i in range(len(non_ref)):
            for j in range(i + 1, len(non_ref)):
                a, b = non_ref[i], non_ref[j]
                ta = np.asarray(ancestry_profiles[a], dtype=float)
                tb = np.asarray(ancestry_profiles[b], dtype=float)
                mid = self.cat0_geodesic_midpoint(ta, tb)

                d_cat_rm = self.cat0_cone_distance(t_ref, mid)
                d_ra = self.cat0_cone_distance(t_ref, ta)
                d_rb = self.cat0_cone_distance(t_ref, tb)
                d_ab = self.cat0_cone_distance(ta, tb)
                d_euc_sq = max(0.5 * (d_ra ** 2) + 0.5 * (d_rb ** 2) - 0.25 * (d_ab ** 2), 1e-12)
                d_euc_rm = float(np.sqrt(d_euc_sq))

                kappa = float(np.clip(1.0 - (d_cat_rm / max(d_euc_rm, 1e-12)), 0.0, 1.0))
                pairwise[(a, b)] = kappa
                kappas.append(kappa)
        return pairwise, kappas

    def compute_kappa_anc(
        self,
        ancestry_profiles: Dict[str, np.ndarray],
        ref_ancestry: str = "EUR",
        n_boot: int = 100,
        seed: int = 42,
    ) -> CAT0CurvatureResult:
        """Compute CAT(0) excess contraction kappa_anc + bootstrap 95% CI across ancestries."""
        names = list(ancestry_profiles.keys())
        ref_key = ref_ancestry if ref_ancestry in ancestry_profiles else names[0]
        pairwise, kappas = self._pairwise_kappa_dict(ancestry_profiles, ref_key)
        mean_k = float(np.mean(kappas)) if kappas else 0.0

        # Feature-resampling bootstrap CI for kappa_anc
        dim = len(np.asarray(ancestry_profiles[ref_key], dtype=float).reshape(-1))
        if n_boot > 0 and dim >= 3 and kappas:
            rng = np.random.default_rng(seed)
            boot_vals: List[float] = []
            for _ in range(n_boot):
                idx = rng.integers(0, dim, size=dim)
                sub_prof = {k: np.asarray(v, dtype=float).reshape(-1)[idx] for k, v in ancestry_profiles.items()}
                _, bk = self._pairwise_kappa_dict(sub_prof, ref_key)
                boot_vals.append(float(np.mean(bk)) if bk else 0.0)
            ci_lo, ci_hi = float(np.quantile(boot_vals, 0.025)), float(np.quantile(boot_vals, 0.975))
        else:
            ci_lo, ci_hi = mean_k, mean_k

        frechet = self.sturm_frechet_mean([ancestry_profiles[k] for k in names])
        dispersion = float(
            np.mean([self.cat0_cone_distance(frechet, ancestry_profiles[k]) for k in names])
        )
        return CAT0CurvatureResult(
            kappa_anc_mean=mean_k,
            kappa_anc_ci95=(ci_lo, ci_hi),
            pairwise_kappa=pairwise,
            is_eur_ld_flat=(mean_k < self.flatness_threshold),
            frechet_mean_vector=frechet,
            bootstrap_dispersion=dispersion,
        )

    def compute_trajectory_curvature(
        self,
        pseudotime_bins: Dict[str, np.ndarray],
        origin_state: Optional[str] = None,
    ) -> CAT0CurvatureResult:
        """Embed continuous pseudotime cell-state profiles into BHV CAT(0) space."""
        keys = list(pseudotime_bins.keys())
        ref = origin_state if (origin_state in pseudotime_bins) else keys[0]
        return self.compute_kappa_anc(pseudotime_bins, ref_ancestry=ref)

    @classmethod
    def sturm_frechet_mean(
        cls,
        profiles: Sequence[np.ndarray],
        n_sweeps: int = 12,
    ) -> np.ndarray:
        """Sturm (2003) iterative geodesic averaging for the unique CAT(0) Frechet mean."""
        arrs = [np.asarray(p, dtype=float) for p in profiles]
        if not arrs:
            return np.array([], dtype=float)
        mean = arrs[0].copy()
        step = 1
        for _ in range(n_sweeps):
            for p in arrs:
                step += 1
                w = 1.0 / step
                mid = cls.cat0_geodesic_midpoint(mean, p)
                mean = (1.0 - 2.0 * w) * mean + (2.0 * w) * mid if w <= 0.5 else mid
        return mean
