"""Stage 3: Backward-Intertwiner Multi-Omic xQTL Cascade & Pos-Split-A Cone Gates.

Implements Family 293-02 (backward intertwiners pulling downstream trait
likelihoods across caQTL -> mQTL -> sQTL/APA/isoform -> eQTL -> pQTL with
transitive commutant checks) gated by Pos-Split-A typed biological cones to
prevent silent cross-domain sign flips. Also supports multi-isoform aggregation
(isoTWAS / 3'aTWAS / ASTWAS) with sign-flip quarantine.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.stats import chi2, norm

from .ld_audit import cauchy_acat
from .types import BiologicalCone, MissingReason, MissingSentinel, TypedEffect, is_missing


DEFAULT_CASCADE_ORDER: Tuple[str, ...] = ("caQTL", "mQTL", "sQTL", "APA", "isoform", "eQTL", "pQTL")


@dataclass
class ConeAuditResult:
    """Result of Pos-Split-A domain-cone pooling audit."""

    compatible: bool
    quarantined: bool
    reason: Optional[MissingReason]
    pooled_beta: object  # float or MissingSentinel
    cochran_q: float
    cochran_p: float
    component_effects: List[TypedEffect] = field(default_factory=list)


@dataclass
class IsoformAggregateResult:
    """Result of isoTWAS / 3'aTWAS / ASTWAS multi-isoform aggregation with sign-switch guard."""

    gene_id: str
    acat_pvalue: object  # float or MissingSentinel
    dominant_direction: Optional[int]
    isoform_sign_switch: bool
    n_isoforms_observed: int
    isoform_zscores: Dict[str, float] = field(default_factory=dict)


@dataclass
class CascadeResult:
    """Result of 293-02 backward-intertwiner multi-omic cascade for a gene."""

    gene_id: str
    pulled_log_bf: object  # float or MissingSentinel
    layer_contributions: Dict[str, object]
    coverage: float
    cone_discordance: bool
    commutant_defect: float = 0.0
    quarantined_pairs: List[str] = field(default_factory=list)


class BackwardIntertwinerCascade:
    """Unifies isoTWAS, ASTWAS, and OPERA cascades via backward intertwiners + Pos-Split cones."""

    def __init__(
        self,
        layer_order: Sequence[str] = DEFAULT_CASCADE_ORDER,
        intertwiner_decay: float = 0.85,
    ) -> None:
        self.layer_order = tuple(layer_order)
        self.intertwiner_decay = float(intertwiner_decay)

    @staticmethod
    def audit_and_pool_effects(effects: Sequence[TypedEffect]) -> ConeAuditResult:
        """Pos-Split-A gate: never pool incompatible cones or opposite-sign cross-cone effects."""
        if not effects:
            return ConeAuditResult(
                compatible=False,
                quarantined=True,
                reason=MissingReason.MISSING_INSTRUMENT,
                pooled_beta=MissingSentinel(MissingReason.MISSING_INSTRUMENT, "Empty effect list"),
                cochran_q=0.0,
                cochran_p=1.0,
                component_effects=[],
            )

        valid = [e for e in effects if not is_missing(e.beta) and not is_missing(e.se)]
        if not valid:
            return ConeAuditResult(
                compatible=False,
                quarantined=True,
                reason=MissingReason.MISSING_INSTRUMENT,
                pooled_beta=MissingSentinel(MissingReason.MISSING_INSTRUMENT, "All effects missing"),
                cochran_q=0.0,
                cochran_p=1.0,
                component_effects=list(effects),
            )

        ref_cone = valid[0].cone
        all_compat = all(ref_cone.compatible_with(e.cone) for e in valid[1:])

        betas = np.array([float(e.beta) for e in valid], dtype=float)  # type: ignore[arg-type]
        ses = np.array([max(float(e.se), 1e-8) for e in valid], dtype=float)  # type: ignore[arg-type]
        inv_var = 1.0 / (ses ** 2)
        ivw_beta = float(np.sum(inv_var * betas) / np.sum(inv_var))
        q_stat = float(np.sum(inv_var * ((betas - ivw_beta) ** 2)))
        df = max(len(valid) - 1, 1)
        q_p = float(chi2.sf(q_stat, df)) if len(valid) > 1 else 1.0

        has_sign_flip = bool(np.any(betas > 0.0) and np.any(betas < 0.0))
        if not all_compat:
            msg = (
                "Cross-cone sign flip quarantined (Pos-Split-A)"
                if has_sign_flip
                else "Incompatible biological cones cannot be pooled directly"
            )
            return ConeAuditResult(
                compatible=False,
                quarantined=True,
                reason=MissingReason.CONE_DISCORDANCE,
                pooled_beta=MissingSentinel(MissingReason.CONE_DISCORDANCE, msg),
                cochran_q=q_stat,
                cochran_p=q_p,
                component_effects=list(valid),
            )

        return ConeAuditResult(
            compatible=True,
            quarantined=False,
            reason=None,
            pooled_beta=ivw_beta,
            cochran_q=q_stat,
            cochran_p=q_p,
            component_effects=list(valid),
        )

    @staticmethod
    def aggregate_isoforms(
        gene_id: str,
        isoform_effects: Sequence[TypedEffect],
    ) -> IsoformAggregateResult:
        """Aggregate isoform/APA/sQTL effects via ACAT while flagging opposite-sign isoform switches."""
        valid = [e for e in isoform_effects if not is_missing(e.zscore)]
        if not valid:
            return IsoformAggregateResult(
                gene_id=gene_id,
                acat_pvalue=MissingSentinel(MissingReason.MISSING_INSTRUMENT, f"{gene_id} has no valid isoforms"),
                dominant_direction=None,
                isoform_sign_switch=False,
                n_isoforms_observed=0,
            )
        z_map = {e.feature_id: float(e.zscore) for e in valid}  # type: ignore[arg-type]
        z_arr = np.array(list(z_map.values()), dtype=float)
        p_arr = 2.0 * norm.sf(np.abs(z_arr))
        p_acat = cauchy_acat(p_arr)
        sign_switch = bool(np.any(z_arr > 1.96) and np.any(z_arr < -1.96))
        dom_idx = int(np.argmax(np.abs(z_arr)))
        dom_dir = 1 if z_arr[dom_idx] >= 0.0 else -1
        return IsoformAggregateResult(
            gene_id=gene_id,
            acat_pvalue=p_acat,
            dominant_direction=dom_dir,
            isoform_sign_switch=sign_switch,
            n_isoforms_observed=len(valid),
            isoform_zscores=z_map,
        )

    @staticmethod
    def check_transitive_commutant(
        pi_ab: np.ndarray,
        pi_bc: np.ndarray,
        pi_ac: np.ndarray,
    ) -> float:
        """Family 293-02 transitive commutant defect ||Pi_{a->c} - Pi_{a->b} Pi_{b->c}||_op."""
        A = np.asarray(pi_ab, dtype=float)
        B = np.asarray(pi_bc, dtype=float)
        C = np.asarray(pi_ac, dtype=float)
        diff = C - (A @ B)
        return float(np.linalg.norm(diff, ord=2))

    def pull_backward(
        self,
        gene_id: str,
        layer_effects: Dict[str, TypedEffect],
        trait_z: float,
        transition_matrices: Optional[Dict[str, float]] = None,
    ) -> CascadeResult:
        """Pull downstream trait signal backward through observed xQTL layers (Family 293-02).

        Enforces cone compatibility on (cell_state, stage, polarity) across layers.
        Missing layers remain MissingSentinel(MISSING_INSTRUMENT) rather than 0.0.
        """
        contributions: Dict[str, object] = {}
        observed_effects: List[TypedEffect] = []
        quarantined_pairs: List[str] = []

        for layer in self.layer_order:
            eff = layer_effects.get(layer)
            if eff is None or is_missing(eff.beta) or is_missing(eff.se):
                contributions[layer] = MissingSentinel(
                    MissingReason.MISSING_INSTRUMENT, f"{gene_id}:{layer} absent"
                )
            else:
                observed_effects.append(eff)

        coverage = len(observed_effects) / max(len(self.layer_order), 1)
        if not observed_effects:
            return CascadeResult(
                gene_id=gene_id,
                pulled_log_bf=MissingSentinel(MissingReason.MISSING_INSTRUMENT, "No xQTL layers"),
                layer_contributions=contributions,
                coverage=0.0,
                cone_discordance=False,
            )

        # Pos-Split-A cone consistency across layers (lock cell_state, stage, polarity)
        ref = observed_effects[0]
        cone_discordance = False
        for eff in observed_effects[1:]:
            if not ref.cone.compatible_with(eff.cone, allow_layer_cascade=True):
                cone_discordance = True
                quarantined_pairs.append(f"{ref.cone.layer}!={eff.cone.layer}({eff.cone.to_tuple()})")

        if cone_discordance:
            return CascadeResult(
                gene_id=gene_id,
                pulled_log_bf=MissingSentinel(
                    MissingReason.CONE_DISCORDANCE,
                    f"Cascade cone mismatch on {gene_id}: {', '.join(quarantined_pairs)}",
                ),
                layer_contributions=contributions,
                coverage=coverage,
                cone_discordance=True,
                quarantined_pairs=quarantined_pairs,
            )

        # Transitive backward intertwiner pullback from downstream (pQTL/eQTL) to upstream (caQTL)
        total_log_bf = 0.0
        n_layers = len(self.layer_order)
        for idx, layer in enumerate(self.layer_order):
            eff = layer_effects.get(layer)
            if eff is None or is_missing(eff.beta) or is_missing(eff.se):
                continue
            z_layer = float(eff.zscore)  # type: ignore[arg-type]
            dist_from_downstream = (n_layers - 1) - idx
            pi_weight = (
                float(transition_matrices[layer])
                if (transition_matrices is not None and layer in transition_matrices)
                else (self.intertwiner_decay ** dist_from_downstream)
            )
            prior_var = 0.25
            v = 1.0
            r_shrink = prior_var / (prior_var + v)
            z_coupled = np.sign(z_layer * trait_z) * np.sqrt(abs(z_layer * trait_z))
            lbf = 0.5 * (np.log(1.0 - r_shrink) + r_shrink * (z_coupled ** 2))
            contrib = float(pi_weight * lbf)
            contributions[layer] = contrib
            total_log_bf += contrib

        return CascadeResult(
            gene_id=gene_id,
            pulled_log_bf=float(total_log_bf),
            layer_contributions=contributions,
            coverage=coverage,
            cone_discordance=False,
        )
