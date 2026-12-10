"""End-to-end 6-stage EnterTWASPipeline orchestrator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence
import numpy as np

from .cascade import BackwardIntertwinerCascade, CascadeResult
from .cat0 import CAT0AncestryCurvature, CAT0CurvatureResult
from .finemap import BlockFineMapResult, LDBlockInput, TowerCutJointSuSiE
from .ld_audit import FramePerturbLDMonitor
from .ledger import DualLedgerExporter, LedgerRecord
from .types import H3ClinicalEvidence, MissingReason, MissingSentinel, TypedEffect
from .weights import HuberVoronoiWeightFitter


@dataclass
class PipelineOutput:
    """Complete audited output of an Enter-TWAS run."""

    block_results: List[BlockFineMapResult]
    cascade_results: Dict[str, CascadeResult]
    cat0_result: Optional[CAT0CurvatureResult]
    ledger_records: List[LedgerRecord]
    deviations: List[str]
    exported_files: Optional[Dict[str, str]] = None


class EnterTWASPipeline:
    """Orchestrates Stages 1-6 of Enter-TWAS with strict BAR_INCREMENT = 0 enforcement."""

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
        output_dir: Optional[str] = None,
        cache_paths: Sequence[str] = (),
        study_name: str = "Enter-TWAS",
    ) -> PipelineOutput:
        """Run Stages 2-6 over prepared LD blocks, multi-omic cascades, and multi-ancestry profiles."""
        f_map = gene_f_stats or {}
        pph4_map = gene_pph4 or {}
        layer_map = gene_layer_effects or {}
        h3_map = gene_h3_clinical or {}
        deviations: List[str] = []

        # Stage 4 (internally invokes Stage 2 LD perturbation audit)
        block_results = self.finemapper.run_genome_wide(blocks)
        n_survived = sum(1 for r in block_results if r.survived_tower_cut)
        deviations.append(
            f"Tower-Cut screened {len(blocks)} LD blocks -> {n_survived} active blocks survived Level-1 gate."
        )

        # Stage 5: CAT(0) trans-ancestry curvature if multi-ancestry profiles provided
        cat0_res: Optional[CAT0CurvatureResult] = None
        if ancestry_profiles and len(ancestry_profiles) >= 2:
            cat0_res = self.cat0_engine.compute_kappa_anc(ancestry_profiles)
            if cat0_res.is_eur_ld_flat:
                deviations.append(
                    f"CAT(0) audit flagged EUR-LD flatness (mean kappa_anc={cat0_res.kappa_anc_mean:.4f})."
                )

        # Stage 3 & Stage 6: Cascade cone audit (using true signed GReX Z) + Dual-Ledger classification
        cascade_results: Dict[str, CascadeResult] = {}
        ledger_records: List[LedgerRecord] = []

        for blk_res in block_results:
            if blk_res.used_acat_fallback:
                deviations.append(
                    f"Block {blk_res.block_id}: LD eps_op={blk_res.ld_epsilon_op:.3f} triggered ACAT/shrinkage guard."
                )
            for gene_id, pip in blk_res.gene_pips.items():
                signed_z = float(blk_res.gene_zscores.get(gene_id, 0.0))
                sel_pass = bool(blk_res.gene_selective_pass.get(gene_id, False))
                cone_disc = False
                if gene_id in layer_map:
                    c_res = self.cascade.pull_backward(
                        gene_id=gene_id,
                        layer_effects=layer_map[gene_id],
                        trait_z=signed_z,
                    )
                    cascade_results[gene_id] = c_res
                    cone_disc = c_res.cone_discordance
                    if cone_disc:
                        deviations.append(
                            f"Gene {gene_id}: Pos-Split-A quarantined cross-cone discordance ({c_res.quarantined_pairs})."
                        )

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
                    pip=pip if blk_res.survived_tower_cut else 0.0,
                    f_stat=f_val,
                    pp_h4=pph4_val,
                    ld_epsilon_op=blk_res.ld_epsilon_op,
                    cone_discordance=cone_disc,
                    kappa_anc=(cat0_res.kappa_anc_mean if cat0_res is not None else None),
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
            )

        return PipelineOutput(
            block_results=block_results,
            cascade_results=cascade_results,
            cat0_result=cat0_res,
            ledger_records=ledger_records,
            deviations=deviations,
            exported_files=exported,
        )
