"""New v1.0.0 Module: Cone-Typed Gene-Set / Pathway Engine with W+/- Hub-Decoupling Audit.

Directly addresses pathway inflation (HLA/MHC, CHR3P21, MAPK3 single-hub dominance) audited
in Enter-BioInfo-Methods-A and Study 086S, returning typed GeneSetRecord entries with
coverage, hub-decoupling flags, and DocumentaryRubric rather than raw p-values.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy.stats import norm

from .ld_audit import FramePerturbLDMonitor, cauchy_acat
from .types import BiologicalCone, DocumentaryRubric, MaybeFloat, MissingReason, MissingSentinel, is_missing


@dataclass
class GeneSetRecord:
    """Typed pathway-level summary under the Enter-TWAS cone + zero-imputation contract."""

    set_id: str
    cone: BiologicalCone
    z_competitive: MaybeFloat
    p_competitive: MaybeFloat
    p_acat: MaybeFloat
    n_genes_observed: int
    n_genes_total: int
    coverage: float
    hub_dominated: bool
    top_hub_gene: Optional[str]
    top_hub_share: float
    w_plus: float
    w_minus: float
    z_leave_top_hub_out: MaybeFloat
    rubric: DocumentaryRubric


class GeneSetEngine:
    """Competitive pathway TWAS engine with correlated calibration and W+/- hub-decoupling audit."""

    def __init__(self, hub_share_thresh: float = 0.35, min_genes: int = 3) -> None:
        self.hub_share_thresh = hub_share_thresh
        self.min_genes = min_genes

    def evaluate_sets(
        self,
        gene_z_map: Dict[str, MaybeFloat],
        gene_sets: Dict[str, Sequence[str]],
        cone: BiologicalCone,
        gene_corr: Optional[Dict[str, np.ndarray]] = None,
    ) -> List[GeneSetRecord]:
        """Evaluate all gene sets against background gene Z-scores with W+/- hub-decoupling."""
        bg_vals = [float(v) for v in gene_z_map.values() if not is_missing(v)]
        bg_mean = float(np.mean(bg_vals)) if bg_vals else 0.0
        bg_std = float(np.std(bg_vals)) if len(bg_vals) > 1 else 1.0
        bg_std = max(bg_std, 1e-6)

        records: List[GeneSetRecord] = []
        for set_id, members in gene_sets.items():
            n_tot = len(members)
            obs_names: List[str] = []
            obs_z: List[float] = []
            for g in members:
                val = gene_z_map.get(g)
                if val is not None and not is_missing(val):
                    obs_names.append(g)
                    obs_z.append(float(val))
            n_obs = len(obs_z)
            cov = n_obs / max(n_tot, 1)
            if n_obs < self.min_genes:
                na = MissingSentinel(MissingReason.MISSING_INSTRUMENT, f"{set_id}: {n_obs} < {self.min_genes} genes")
                records.append(
                    GeneSetRecord(
                        set_id=set_id,
                        cone=cone,
                        z_competitive=na,
                        p_competitive=na,
                        p_acat=na,
                        n_genes_observed=n_obs,
                        n_genes_total=n_tot,
                        coverage=cov,
                        hub_dominated=False,
                        top_hub_gene=None,
                        top_hub_share=0.0,
                        w_plus=0.0,
                        w_minus=0.0,
                        z_leave_top_hub_out=na,
                        rubric=DocumentaryRubric(
                            observed_metric=f"n_obs={n_obs}/{n_tot}",
                            declared_model="Competitive GeneSetEngine + W+/- hub audit",
                            refusal_phrase="Insufficient observed genes; emits MissingSentinel.",
                            separation_edge="Enter-BioInfo-Methods-A pathway-set unit",
                        ),
                    )
                )
                continue

            z_arr = np.asarray(obs_z, dtype=float)
            # Standardized competitive Z relative to genome-wide background
            z_centered = (z_arr - bg_mean) / bg_std
            if gene_corr and set_id in gene_corr and gene_corr[set_id].shape == (n_obs, n_obs):
                st = FramePerturbLDMonitor.correlated_stouffer(z_centered, gene_corr[set_id])
                z_comp = float(st["z_meta"])
                p_comp = float(st["p_meta"])
            else:
                z_comp = float(np.sum(z_centered) / np.sqrt(float(n_obs)))
                p_comp = float(2.0 * norm.sf(abs(z_comp)))

            p_genes = np.maximum(2.0 * norm.sf(np.abs(z_arr)), 1e-300)
            p_ac = cauchy_acat(p_genes)

            hub = FramePerturbLDMonitor.w_plus_minus_leverage_audit(
                z_arr, obs_names, hub_share_thresh=self.hub_share_thresh
            )
            # Leave-top-hub-out sensitivity Z
            if n_obs > self.min_genes and hub["top_hub"] is not None:
                top_i = obs_names.index(hub["top_hub"])
                z_loo_arr = np.delete(z_centered, top_i)
                z_loo: MaybeFloat = float(np.sum(z_loo_arr) / np.sqrt(float(len(z_loo_arr))))
            else:
                z_loo = MissingSentinel(MissingReason.NOT_EVALUATED, "too few genes for leave-hub-out")

            rubric = DocumentaryRubric(
                observed_metric=f"Z_comp={z_comp:.3f}, hub={hub['top_hub']} ({hub['top_hub_share']:.2f})",
                declared_model="Competitive pathway-set Z + W+/- single-hub decoupling",
                refusal_phrase="Pathway-set evidence unit; does not establish causality of any individual gene.",
                separation_edge="Enter-BioInfo-Methods-A / Oai300-Paving-Audit-A",
            )
            records.append(
                GeneSetRecord(
                    set_id=set_id,
                    cone=cone,
                    z_competitive=z_comp,
                    p_competitive=p_comp,
                    p_acat=p_ac,
                    n_genes_observed=n_obs,
                    n_genes_total=n_tot,
                    coverage=cov,
                    hub_dominated=bool(hub["hub_dominated"]),
                    top_hub_gene=hub["top_hub"],
                    top_hub_share=float(hub["top_hub_share"]),
                    w_plus=float(hub["w_plus"]),
                    w_minus=float(hub["w_minus"]),
                    z_leave_top_hub_out=z_loo,
                    rubric=rubric,
                )
            )
        return records
