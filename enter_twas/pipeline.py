"""End-to-end EnterTWASPipeline orchestrator over prepared LD blocks and weights.

Explicitly records a stage_manifest showing which stages executed vs. skipped
(e.g., Stage 1 weights precomputed externally vs. fitted, Stage 2 LD audit inside
surviving blocks, Stage 3 cascade post-finemapping audit, Stage 5 run-level vs.
locus-level CAT(0) diagnostic).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence
import numpy as np

from .cascade import BackwardIntertwinerCascade, CascadeResult
from .cat0 import CAT0AncestryCurvature, CAT0CurvatureResult
from .finemap import BlockFineMapResult, LDBlockInput, TowerCutJointSuSiE
from .ld_audit import FramePerturbLDMonitor
from .ledger import DualLedgerExporter, LedgerRecord
from .types import H3ClinicalEvidence, MissingReason, MissingSentinel, TypedEffect, is_missing
from .weights import HuberVoronoiWeightFitter


@dataclass
class PipelineOutput:
    """Complete audited output of an Enter-TWAS run."""

    block_results: List[BlockFineMapResult]
    cascade_results: Dict[str, CascadeResult]
    cat0_result: Optional[CAT0CurvatureResult]
    ledger_records: List[LedgerRecord]
    deviations: List[str]
    stage_manifest: Dict[str, str] = field(default_factory=dict)
    exported_files: Optional[Dict[str, str]] = None


class EnterTWASPipeline:
    """Orchestrates Stages 2-6 over prepared weights & LD blocks under BAR_INCREMENT = 0."""

    def __init__(
        self,
        weight_fitter: Optional[HuberVoronoiWeightFitter] = None,
        ld_monitor: Optional[FramePerturbLDMonitor] = None,
        cascade: Optional[BackwardIntertwinerCascade] = None,
        finemapper: Optional[TowerCutJointSuSiE] = None,
        cat0_engine: Optional[CAT0AncestryCurvature] = None,
        exporter: Optional[DualLedgerExporter] = None,
    ) -> None:
        self.weight_fitter = weight_fitter or HuberVoronoiWeightFitter()
        self.ld_monitor = ld_monitor or FramePerturbLDMonitor()
        self.cascade = cascade or BackwardIntertwinerCascade()
        self.finemapper = finemapper or TowerCutJointSuSiE(ld_monitor=self.ld_monitor)
        self.cat0_engine = cat0_engine or CAT0AncestryCurvature()
        self.exporter = exporter or DualLedgerExporter()

    def run(
        self,
        blocks: Sequence[LDBlockInput],
        gene_f_stats: Optional[Dict[str, object]] = None,
        gene_pph4: Optional[Dict[str, object]] = None,
        gene_layer_effects: Optional[Dict[str, Dict[str, TypedEffect]]] = None,
        gene_h3_clinical: Optional[Dict[str, Sequence[H3ClinicalEvidence]]] = None,
        ancestry_profiles: Optional[Dict[str, np.ndarray]] = None,
        locus_ancestry_profiles: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
        output_dir: Optional[str] = None,
        cache_paths: Sequence[str] = (),
        study_name: str = "Enter-TWAS",
    ) -> PipelineOutput:
        """Run Stages 2-6 over prepared LD blocks, multi-omic cascades, and multi-ancestry profiles."""
        f_map = gene_f_stats or {}
        pph4_map = gene_pph4 or {}
        layer_map = gene_layer_effects or {}
        h3_map = gene_h3_clinical or {}
        locus_anc_map = locus_ancestry_profiles or {}
        deviations: List[str] = []

        stage_manifest: Dict[str, str] = {
            "Stage1_Weights": "SKIPPED_PRECOMPUTED_WEIGHTS_IN_BLOCKS",
            "Stage2_LD_Audit": "EXECUTED_WITHIN_SURVIVING_BLOCKS",
            "Stage3_Cascade": "EXECUTED_POST_FINEMAP_AUDIT" if layer_map else "SKIPPED_NO_LAYER_EFFECTS",
            "Stage4_Screen_SuSiE": "EXECUTED" if blocks else "SKIPPED_EMPTY_BLOCKS",
            "Stage5_CAT0_RunLevel": "SKIPPED_NO_PROFILES",
            "Stage6_DualLedger": "EXECUTED",
        }

        block_results = self.finemapper.run_genome_wide(blocks)
        n_survived = sum(1 for r in block_results if r.survived_tower_cut)
        deviations.append(
            f"Level-1 screen evaluated {len(blocks)} LD blocks -> {n_survived} active blocks fitted."
        )

        # Stage 5: Run-level CAT(0) diagnostic (kept separate from gene-level fields)
        cat0_res: Optional[CAT0CurvatureResult] = None
        if ancestry_profiles and len(ancestry_profiles) >= 2:
            cat0_res = self.cat0_engine.compute_kappa_anc(ancestry_profiles)
            stage_manifest["Stage5_CAT0_RunLevel"] = f"EXECUTED_STATUS_{cat0_res.status}"
            if cat0_res.status == "OK" and cat0_res.is_eur_ld_flat:
                deviations.append(
                    f"Run-level CAT(0) diagnostic flagged EUR-LD flatness (kappa_anc={cat0_res.kappa_anc_mean:.4f})."
                )
            elif cat0_res.status != "OK":
                deviations.append(f"Run-level CAT(0) diagnostic not estimable (status={cat0_res.status}).")

        cascade_results: Dict[str, CascadeResult] = {}
        ledger_records: List[LedgerRecord] = []

        for blk_res in block_results:
            if blk_res.ld_variance_inflation_applied:
                deviations.append(
                    f"Block {blk_res.block_id}: LD eps_op={blk_res.ld_epsilon_op:.3f} "
                    f"({blk_res.ld_audit_mode}) triggered sigma_inf_sq variance inflation."
                )
            for gene_id, pip in blk_res.gene_pips.items():
                signed_z = blk_res.gene_zscores.get(
                    gene_id, MissingSentinel(MissingReason.NOT_EVALUATED, "Z not evaluated")
                )
                sel_pass = blk_res.gene_selective_pass.get(gene_id, None)
                cone_evaluated = gene_id in layer_map
                cone_disc = False
                if cone_evaluated and not is_missing(signed_z):
                    c_res = self.cascade.pull_backward(
                        gene_id=gene_id,
                        layer_effects=layer_map[gene_id],
                        trait_z=float(signed_z),  # type: ignore[arg-type]
                    )
                    cascade_results[gene_id] = c_res
                    cone_disc = c_res.cone_discordance
                    if cone_disc:
                        deviations.append(
                            f"Gene {gene_id}: Pos-Split-A quarantined cross-cone discordance ({c_res.quarantined_pairs})."
                        )
                elif cone_evaluated and is_missing(signed_z):
                    cone_evaluated = False  # screened-out gene has no fitted trait_z

                # Locus-specific kappa_anc ONLY if per-gene/locus profiles were explicitly provided
                locus_kappa: Optional[float] = None
                if gene_id in locus_anc_map and len(locus_anc_map[gene_id]) >= 3:
                    l_cat = self.cat0_engine.compute_kappa_anc(locus_anc_map[gene_id], n_boot=0)
                    locus_kappa = l_cat.kappa_anc_mean

                f_val = f_map.get(
                    gene_id,
                    MissingSentinel(MissingReason.MISSING_INSTRUMENT, f"{gene_id} lacks SMR F-stat"),
                )
                pph4_val = pph4_map.get(
                    gene_id,
                    MissingSentinel(MissingReason.MISSING_INSTRUMENT, f"{gene_id} lacks Coloc PP.H4"),
                )
                rec = self.exporter.classify_record(
                    gene_id=gene_id,
                    block_id=blk_res.block_id,
                    fit_status=blk_res.status,
                    pip=pip,
                    f_stat=f_val,
                    pp_h4=pph4_val,
                    ld_epsilon_op=blk_res.ld_epsilon_op,
                    cone_discordance=cone_disc,
                    cone_evaluated=cone_evaluated,
                    kappa_anc=locus_kappa,
                    twas_z=signed_z,
                    selective_fdr_pass=sel_pass,
                    h3_clinical=h3_map.get(gene_id),
                )
                ledger_records.append(rec)

        exported: Optional[Dict[str, str]] = None
        if output_dir is not None:
            exported = self.exporter.export_bundle(
                output_dir=output_dir,
                records=ledger_records,
                cache_paths=cache_paths,
                deviations=deviations,
                study_name=study_name,
                stage_manifest=stage_manifest,
            )

        return PipelineOutput(
            block_results=block_results,
            cascade_results=cascade_results,
            cat0_result=cat0_res,
            ledger_records=ledger_records,
            deviations=deviations,
            stage_manifest=stage_manifest,
            exported_files=exported,
        )
