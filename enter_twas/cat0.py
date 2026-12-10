"""Stage 5: Deattenuated Cross-Ancestry Correlation (Primary), 2-Ancestry Log-BM & Experimental CAT(0) (v1.0.0).

Key v1.0.0 upgrades:
  - Primary metric: measurement-error-aware deattenuated cross-ancestry correlation
    (deattenuated_corr) + concordant sign test on jointly significant genes.
  - 2-Ancestry Log-Brunn-Minkowski (OpenAI Family 091) & Directional Ballisticity (Family 220)
    support 2-ancestry pairs (e.g. EUR-EAS, EUR-AFR) cleanly without returning None.
  - Experimental CAT(0) orthant-cone geometry (experimental_cat0) normalizes profiles to unit
    norm (removing sample-size sqrt(N) confounding), averages symmetrically across all reference
    choices (removing EUR asymmetry), sets max_cn_residual=None when not computed, and is strictly
    labeled experimental (never a PASS/FAIL ledger gate).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import binomtest

from .types import DocumentaryRubric


def deattenuated_corr(
    beta_a: np.ndarray,
    se_a: np.ndarray,
    beta_b: np.ndarray,
    se_b: np.ndarray,
) -> Dict[str, Optional[float]]:
    """Measurement-error-corrected cross-ancestry effect correlation & jointly-significant sign test."""
    ba = np.asarray(beta_a, dtype=float)
    sa = np.asarray(se_a, dtype=float)
    bb = np.asarray(beta_b, dtype=float)
    sb = np.asarray(se_b, dtype=float)
    if ba.size < 3:
        return {"r_deattenuated": None, "r_raw": None, "sign_concordance": None, "sign_p": None, "n_joint_sig": 0}
    va = float(np.var(ba, ddof=1) - np.mean(sa ** 2))
    vb = float(np.var(bb, ddof=1) - np.mean(sb ** 2))
    cov_ab = float(np.cov(ba, bb, ddof=1)[0, 1])
    r_raw = float(np.corrcoef(ba, bb)[0, 1]) if np.std(ba) > 1e-12 and np.std(bb) > 1e-12 else 0.0
    if va <= 1e-12 or vb <= 1e-12:
        r_deatt = None
    else:
        r_deatt = float(np.clip(cov_ab / np.sqrt(va * vb), -1.0, 1.0))

    # Sign test on genes with |Z| >= 1.96 in both ancestries
    za = np.abs(ba / np.maximum(sa, 1e-12))
    zb = np.abs(bb / np.maximum(sb, 1e-12))
    sig_mask = (za >= 1.96) & (zb >= 1.96)
    n_sig = int(np.sum(sig_mask))
    if n_sig >= 1:
        n_conc = int(np.sum(np.sign(ba[sig_mask]) == np.sign(bb[sig_mask])))
        sign_conc = float(n_conc / n_sig)
        sign_p = float(binomtest(n_conc, n_sig, p=0.5, alternative="greater").pvalue)
    else:
        sign_conc = None
        sign_p = None
    return {
        "r_deattenuated": r_deatt,
        "r_raw": r_raw,
        "sign_concordance": sign_conc,
        "sign_p": sign_p,
        "n_joint_sig": n_sig,
    }


def log_brunn_minkowski_2anc(
    prof_a: np.ndarray,
    prof_b: np.ndarray,
) -> Dict[str, float]:
    """OpenAI Family 091 & 220: 2-ancestry Log-Brunn-Minkowski volume contraction & directional ballisticity."""
    a = np.asarray(prof_a, dtype=float)
    b = np.asarray(prof_b, dtype=float)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return {"log_bm_contraction": 0.0, "ballistic_alignment": 0.0}
    ua, ub = a / na, b / nb
    # Geometric-mean magnitude overlap (Log-Brunn-Minkowski 1/2-blend)
    gm_norm = float(np.linalg.norm(np.sqrt(np.abs(ua) * np.abs(ub)) * np.sign(ua + ub)))
    cos_sim = float(np.dot(ua, ub))
    # Ballisticity: fraction of top-energy coordinates aligned in direction
    top_mask = (np.abs(ua) + np.abs(ub)) >= np.median(np.abs(ua) + np.abs(ub))
    ballistic = float(np.mean(np.sign(ua[top_mask]) == np.sign(ub[top_mask]))) if np.any(top_mask) else 0.0
    return {
        "log_bm_contraction": float(max(0.0, 1.0 - gm_norm)),
        "ballistic_alignment": ballistic,
        "cosine_similarity": cos_sim,
    }


def _same_orthant(u: np.ndarray, v: np.ndarray, tol: float = 1e-12) -> bool:
    return bool(np.all((u * v) >= -tol))


def cat0_orthant_distance(u: np.ndarray, v: np.ndarray) -> float:
    if _same_orthant(u, v):
        return float(np.linalg.norm(u - v))
    return float(np.linalg.norm(u) + np.linalg.norm(v))


def cat0_geodesic_interpolate(u: np.ndarray, v: np.ndarray, t: float) -> np.ndarray:
    t = float(np.clip(t, 0.0, 1.0))
    if _same_orthant(u, v):
        return (1.0 - t) * u + t * v
    nu = float(np.linalg.norm(u))
    nv = float(np.linalg.norm(v))
    d_tot = nu + nv
    if d_tot < 1e-15:
        return np.zeros_like(u)
    s = t * d_tot
    if s <= nu:
        return u * (1.0 - s / max(nu, 1e-15))
    return v * ((s - nu) / max(nv, 1e-15))


def sturm_frechet_mean(profiles: List[np.ndarray], n_sweeps: int = 20, tol: float = 1e-5) -> np.ndarray:
    m = profiles[0].copy()
    k_step = 1
    for _ in range(n_sweeps):
        m_prev = m.copy()
        for p in profiles:
            k_step += 1
            m = cat0_geodesic_interpolate(m, p, 1.0 / k_step)
        if cat0_orthant_distance(m, m_prev) < tol:
            break
    return m


@dataclass
class CrossAncestryResult:
    """Output of Stage 5 cross-ancestry concordance & experimental CAT(0) diagnostic."""

    status: str  # "OK", "TWO_ANCESTRY_LOG_BM", "DEGENERATE_IDENTICAL", "INSUFFICIENT_PROFILES"
    n_ancestries: int
    kappa_anc_mean: Optional[float]  # experimental CAT(0), symmetric over all refs
    kappa_anc_ci95: Optional[Tuple[float, float]]
    max_cn_residual: Optional[float]
    mean_frechet_distance: Optional[float]
    two_ancestry_log_bm: Optional[Dict[str, float]]
    deattenuated_pairs: Dict[str, Dict[str, Optional[float]]]
    same_orthant_flat: bool
    rubric: DocumentaryRubric

    # Backward-compatible aliases for v0.4.0 callers
    @property
    def bootstrap_dispersion(self) -> Optional[float]:
        return self.mean_frechet_distance

    @property
    def is_eur_ld_flat(self) -> bool:
        return self.same_orthant_flat


# Backward-compatible alias
CAT0CurvatureResult = CrossAncestryResult


class CAT0AncestryCurvature:
    """Stage 5 cross-ancestry analyzer (primary: deattenuated corr + 2-anc Log-BM; experimental: symmetric CAT(0))."""

    @staticmethod
    def _cn_kappa_triple(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> Tuple[float, float]:
        m = cat0_geodesic_interpolate(y, z, 0.5)
        d_xm2 = cat0_orthant_distance(x, m) ** 2
        d_xy2 = cat0_orthant_distance(x, y) ** 2
        d_xz2 = cat0_orthant_distance(x, z) ** 2
        d_yz2 = cat0_orthant_distance(y, z) ** 2
        rhs = 0.5 * d_xy2 + 0.5 * d_xz2 - 0.25 * d_yz2
        raw_res = d_xm2 - rhs  # <= 0 for CAT(0)
        if rhs <= 1e-12:
            return 0.0, float(raw_res)
        kappa = float(max(0.0, (rhs - d_xm2) / rhs))
        return kappa, float(raw_res)

    def compute_kappa_anc(
        self,
        ancestry_profiles: Dict[str, np.ndarray],
        ancestry_ses: Optional[Dict[str, np.ndarray]] = None,
        n_boot: int = 100,
        seed: int = 2026,
        normalize_profiles: bool = True,
    ) -> CrossAncestryResult:
        """Compute primary deattenuated correlation, 2-ancestry Log-BM, and symmetric experimental CAT(0)."""
        keys = sorted(ancestry_profiles.keys())
        K = len(keys)
        if K < 2:
            return CrossAncestryResult(
                status="INSUFFICIENT_PROFILES",
                n_ancestries=K,
                kappa_anc_mean=None,
                kappa_anc_ci95=None,
                max_cn_residual=None,
                mean_frechet_distance=None,
                two_ancestry_log_bm=None,
                deattenuated_pairs={},
                same_orthant_flat=True,
                rubric=DocumentaryRubric(
                    observed_metric=f"K={K} ancestries",
                    declared_model="Stage 5 Cross-Ancestry Module",
                    refusal_phrase="Requires >= 2 ancestries for Log-BM / deattenuated correlation.",
                    separation_edge="VPVNP-CAT0-Price-A / Oai 091",
                ),
            )

        raw_vecs = [np.asarray(ancestry_profiles[k], dtype=float) for k in keys]
        # Pairwise deattenuated correlation if SEs supplied
        deatt: Dict[str, Dict[str, Optional[float]]] = {}
        if ancestry_ses:
            for i in range(K):
                for j in range(i + 1, K):
                    ka, kb = keys[i], keys[j]
                    if ka in ancestry_ses and kb in ancestry_ses:
                        deatt[f"{ka}_vs_{kb}"] = deattenuated_corr(
                            raw_vecs[i], np.asarray(ancestry_ses[ka], dtype=float),
                            raw_vecs[j], np.asarray(ancestry_ses[kb], dtype=float),
                        )

        # Normalize to unit norm to remove GWAS sqrt(N) sample-size confounding
        vecs = []
        for v in raw_vecs:
            nv = float(np.linalg.norm(v))
            vecs.append(v / nv if (normalize_profiles and nv > 1e-12) else v.copy())

        # Pairwise 2-ancestry Log-Brunn-Minkowski (Family 091) & ballisticity (Family 220)
        log_bm = log_brunn_minkowski_2anc(vecs[0], vecs[1])

        if K == 2:
            return CrossAncestryResult(
                status="TWO_ANCESTRY_LOG_BM",
                n_ancestries=2,
                kappa_anc_mean=None,
                kappa_anc_ci95=None,
                max_cn_residual=None,
                mean_frechet_distance=float(cat0_orthant_distance(vecs[0], vecs[1]) / 2.0),
                two_ancestry_log_bm=log_bm,
                deattenuated_pairs=deatt,
                same_orthant_flat=_same_orthant(vecs[0], vecs[1]),
                rubric=DocumentaryRubric(
                    observed_metric=f"log_bm_contraction={log_bm['log_bm_contraction']:.4f}, ballistic={log_bm['ballistic_alignment']:.3f}",
                    declared_model="2-Ancestry Log-Brunn-Minkowski (Oai 091) & Ballisticity (Oai 220)",
                    refusal_phrase="Geometric diagnostic only; does not establish causal variant sharing.",
                    separation_edge="Oai 091 / Oai 220 / VPVNP-HostCoupling-A",
                ),
            )

        # Check identical profiles (degenerate)
        max_pair_diff = max(float(np.linalg.norm(vecs[i] - vecs[j])) for i in range(K) for j in range(i + 1, K))
        if max_pair_diff < 1e-10:
            return CrossAncestryResult(
                status="DEGENERATE_IDENTICAL",
                n_ancestries=K,
                kappa_anc_mean=None,
                kappa_anc_ci95=None,
                max_cn_residual=None,
                mean_frechet_distance=0.0,
                two_ancestry_log_bm=log_bm,
                deattenuated_pairs=deatt,
                same_orthant_flat=True,
                rubric=DocumentaryRubric(
                    observed_metric="identical normalized profiles",
                    declared_model="Experimental CAT(0) Orthant-Cone Diagnostic",
                    refusal_phrase="Identical profiles have zero geodesic diameter; kappa_anc is undefined (None).",
                    separation_edge="VPVNP-CAT0-Price-A degenerate guard",
                ),
            )

        # Symmetric experimental CAT(0): average over ALL distinct ordered triples (r, i, j)
        kappas: List[float] = []
        residuals: List[float] = []
        for r in range(K):
            for i in range(K):
                for j in range(i + 1, K):
                    if i == r or j == r:
                        continue
                    kp, res = self._cn_kappa_triple(vecs[r], vecs[i], vecs[j])
                    kappas.append(kp)
                    residuals.append(res)

        kappa_mean = float(np.mean(kappas)) if kappas else 0.0
        max_cn_res = float(np.max(residuals)) if residuals else 0.0
        f_mean = sturm_frechet_mean(vecs)
        mean_f_dist = float(np.mean([cat0_orthant_distance(v, f_mean) for v in vecs]))
        same_orth = all(_same_orthant(vecs[0], v) for v in vecs[1:])

        ci95: Optional[Tuple[float, float]] = None
        if n_boot > 0 and vecs[0].size >= 2:
            rng = np.random.default_rng(seed)
            d = vecs[0].size
            boot_vals = np.empty(n_boot, dtype=float)
            for b in range(n_boot):
                cols = rng.integers(0, d, size=d)
                b_vecs = []
                for v in raw_vecs:
                    vb = v[cols]
                    nvb = float(np.linalg.norm(vb))
                    b_vecs.append(vb / nvb if (normalize_profiles and nvb > 1e-12) else vb)
                bk = []
                for r in range(K):
                    for i in range(K):
                        for j in range(i + 1, K):
                            if i == r or j == r:
                                continue
                            kp_b, _ = self._cn_kappa_triple(b_vecs[r], b_vecs[i], b_vecs[j])
                            bk.append(kp_b)
                boot_vals[b] = float(np.mean(bk)) if bk else 0.0
            ci95 = (float(np.percentile(boot_vals, 2.5)), float(np.percentile(boot_vals, 97.5)))

        return CrossAncestryResult(
            status="OK",
            n_ancestries=K,
            kappa_anc_mean=kappa_mean,
            kappa_anc_ci95=ci95,
            max_cn_residual=max_cn_res,
            mean_frechet_distance=mean_f_dist,
            two_ancestry_log_bm=log_bm,
            deattenuated_pairs=deatt,
            same_orthant_flat=same_orth,
            rubric=DocumentaryRubric(
                observed_metric=f"experimental_kappa_anc={kappa_mean:.4f}, same_orthant={same_orth}",
                declared_model="Experimental Symmetric CAT(0) Orthant-Cone Diagnostic (unit-norm profiles)",
                refusal_phrase="Experimental geometric diagnostic only; not a causal test or ledger promotion gate.",
                separation_edge="VPVNP-CAT0-Price-A / Chrono-Diamond-Transfer-A",
            ),
        )
