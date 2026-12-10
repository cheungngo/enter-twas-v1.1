"""End-to-End Enter-TWAS v1.0.0 Pipeline Orchestrator (Stages 1-6 + Gene-Sets + run_from_files)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .cascade import BackwardIntertwinerCascade, CascadeResult
from .cat0 import CAT0AncestryCurvature, CrossAncestryResult
from .finemap import BlockFineMapResult, TowerCutJointSuSiE
from .genesets import GeneSetEngine, GeneSetRecord
from .io import harmonize_alleles, load_gwas_sumstats, load_ld_matrix
from .ld_audit import FramePerturbLDMonitor
from .ledger import DualLedgerExporter, LedgerRecord
from .types import (
    BiologicalCone,
    H3ClinicalEvidence,
    LDBlockInput,
    MissingReason,
    MissingSentinel,
    TypedEffect,
    is_missing,
)
from .weights import HuberVoronoiWeightFitter


@dataclass
class PipelineOutput:
    """Complete auditable output of an Enter-TWAS v1.0.0 run."""

    block_results: List[BlockFineMapResult]
    cascade_results: Dict[str, CascadeResult]
    cross_ancestry_result: Optional[CrossAncestryResult]
    gene_set_results: List[GeneSetRecord]
    ledger_records: List[LedgerRecord]
    stage_manifest: Dict[str, Any]
    deviations: List[str]
    run_log: List[str]
    exported_files: Dict[str, str]


class EnterTWASPipeline:
    """Orchestrates Stages 1-6, optional GeneSetEngine, and deterministic Dual-Ledger export."""

    def __init__(
        self,
        weight_fitter: Optional[HuberVoronoiWeightFitter] = None,
        ld_monitor: Optional[FramePerturbLDMonitor] = None,
        cascade: Optional[BackwardIntertwinerCascade] = None,
        finemapper: Optional[TowerCutJointSuSiE] = None,
        ancestry_engine: Optional[CAT0AncestryCurvature] = None,
        geneset_engine: Optional[GeneSetEngine] = None,
        exporter: Optional[DualLedgerExporter] = None,
    ) -> None:
        self.weight_fitter = weight_fitter or HuberVoronoiWeightFitter()
        self.ld_monitor = ld_monitor or FramePerturbLDMonitor()
        self.cascade = cascade or BackwardIntertwinerCascade()
        self.finemapper = finemapper or TowerCutJointSuSiE(ld_monitor=self.ld_monitor)
        self.ancestry_engine = ancestry_engine or CAT0AncestryCurvature()
        self.geneset_engine = geneset_engine or GeneSetEngine()
        self.exporter = exporter or DualLedgerExporter()

    def run(
        self,
        blocks: Sequence[LDBlockInput],
        gene_f_stats: Optional[Dict[str, Any]] = None,
        gene_pph4: Optional[Dict[str, Any]] = None,
        gene_layer_effects: Optional[Dict[str, Dict[str, TypedEffect]]] = None,
        gene_h3_clinical: Optional[Dict[str, Sequence[H3ClinicalEvidence]]] = None,
        ancestry_profiles: Optional[Dict[str, np.ndarray]] = None,
        ancestry_ses: Optional[Dict[str, np.ndarray]] = None,
        gene_sets: Optional[Dict[str, Sequence[str]]] = None,
        gene_set_cone: Optional[BiologicalCone] = None,
        output_dir: Optional[str] = None,
        cache_paths: Sequence[str] = (),
        study_name: str = "Enter-TWAS",
    ) -> PipelineOutput:
        f_map = gene_f_stats or {}
        pph4_map = gene_pph4 or {}
        layer_map = gene_layer_effects or {}
        h3_map = gene_h3_clinical or {}

        deviations: List[str] = []
        run_log: List[str] = []
        stage_manifest: Dict[str, Any] = {
            "Stage1_Weights": "PRECOMPUTED_IN_BLOCKS",
            "Stage2_LDAudit": "EXECUTED_PER_BLOCK_AND_PER_GENE_EPS_G",
            "Stage3_Cascade": "EXECUTED" if layer_map else "SKIPPED_NO_LAYER_EFFECTS",
            "Stage4_FineMap": "EXECUTED",
            "Stage5_CrossAncestry": "SKIPPED_NO_ANCESTRY_PROFILES",
            "Stage6_DualLedger": "EXECUTED",
            "GeneSetEngine": "EXECUTED" if gene_sets else "SKIPPED_NO_GENE_SETS",
        }

        # Stage 4 (includes unshrunk TWAS Z + per-gene eps_g for every gene + Level-1 screen + EB SuSiE-RSS)
        block_results = self.finemapper.run_genome_wide(blocks)
        n_surv = sum(1 for r in block_results if r.survived_tower_cut)
        run_log.append(f"Stage 4 evaluated {len(block_results)} LD blocks; {n_surv} survived Level-1 screen.")

        # Stage 5: Cross-ancestry concordance (primary deattenuated corr + 2-anc Log-BM + experimental CAT(0))
        anc_res: Optional[CrossAncestryResult] = None
        if ancestry_profiles and len(ancestry_profiles) >= 2:
            anc_res = self.ancestry_engine.compute_kappa_anc(ancestry_profiles, ancestry_ses=ancestry_ses)
            stage_manifest["Stage5_CrossAncestry"] = f"EXECUTED_{anc_res.status}"
            run_log.append(f"Stage 5 cross-ancestry completed (status={anc_res.status}, K={anc_res.n_ancestries}).")

        # Map block_id -> LDBlockInput for CV R^2 & cone metadata
        blk_lookup = {b.block_id: b for b in blocks}
        cascade_results: Dict[str, CascadeResult] = {}
        ledger_records: List[LedgerRecord] = []
        gene_z_all: Dict[str, Any] = {}

        for blk_res in block_results:
            blk_in = blk_lookup[blk_res.block_id]
            cone_key = ":".join(blk_in.cone.canonical_key()) if blk_in.cone else "default"
            if blk_res.ld_variance_inflation_applied:
                deviations.append(
                    f"Block {blk_res.block_id}: LD {blk_res.ld_mismatch_type} ({blk_res.ld_audit_mode}) "
                    f"triggered sigma_inf_sq={blk_res.sigma_inf_sq:.3f}."
                )
            if blk_res.glassy_ld_jamming:
                deviations.append(
                    f"Block {blk_res.block_id}: TAP spin-glass LD jamming detected (tap_max_eig={blk_res.tap_max_eig:.3f})."
                )

            for gene_id, pip in blk_res.gene_pips.items():
                tz = blk_res.gene_zscores.get(gene_id, MissingSentinel(MissingReason.NOT_EVALUATED, "Z missing"))
                tp = blk_res.gene_pvals.get(gene_id, MissingSentinel(MissingReason.NOT_EVALUATED, "P missing"))
                eps_g = blk_res.gene_eps_g.get(gene_id, MissingSentinel(MissingReason.NOT_EVALUATED, "eps_g missing"))
                gene_z_all[gene_id] = tz

                cone_eval = gene_id in layer_map
                prim_disc = False
                if cone_eval and not is_missing(tz):
                    c_res = self.cascade.pull_backward(
                        gene_id=gene_id,
                        layer_effects=layer_map[gene_id],
                        trait_z=float(tz),  # type: ignore[arg-type]
                        primary_cone=blk_in.cone,
                    )
                    cascade_results[gene_id] = c_res
                    prim_disc = c_res.primary_cone_discordance
                    if c_res.quarantined_layers:
                        run_log.append(
                            f"Gene {gene_id}: monotone per-layer quarantine excluded {c_res.quarantined_layers}."
                        )
                    if prim_disc:
                        deviations.append(f"Gene {gene_id}: primary-cone sign discordance quarantined.")
                    if c_res.pleiotropy_loop_flag:
                        deviations.append(f"Gene {gene_id}: P2-Holonomy-ST flagged pleiotropy loop (curl={c_res.holonomy_curl:.3f}).")

                f_val = f_map.get(gene_id, MissingSentinel(MissingReason.MISSING_INSTRUMENT, f"{gene_id} lacks F-stat"))
                pph4_val = pph4_map.get(gene_id, MissingSentinel(MissingReason.MISSING_INSTRUMENT, f"{gene_id} lacks PP.H4"))
                cv_r2 = blk_in.gene_cv_r2.get(gene_id) if blk_in.gene_cv_r2 else None
                cv_p = blk_in.gene_cv_p.get(gene_id) if blk_in.gene_cv_p else None

                rec = self.exporter.classify_record(
                    gene_id=gene_id,
                    block_id=blk_res.block_id,
                    fit_status=blk_res.status,
                    pip=pip,
                    f_stat=f_val,
                    pp_h4=pph4_val,
                    ld_eps_g=eps_g,
                    twas_z=tz,
                    twas_p=tp,
                    gw_bh_pass=blk_res.gene_gw_bh_pass.get(gene_id),
                    selective_bh_pass=blk_res.gene_selective_bh_pass.get(gene_id),
                    primary_cone_discordance=prim_disc,
                    cone_evaluated=cone_eval,
                    glassy_ld_jamming=blk_res.glassy_ld_jamming,
                    cv_r2=cv_r2,
                    cv_p=cv_p,
                    cone_key=cone_key,
                    h3_clinical=h3_map.get(gene_id),
                )
                ledger_records.append(rec)

        # Optional GeneSetEngine
        gs_records: List[GeneSetRecord] = []
        if gene_sets:
            gs_cone = gene_set_cone or BiologicalCone("pan-tissue", "pathway", "adult", "disease-liability")
            gs_records = self.geneset_engine.evaluate_sets(gene_z_all, gene_sets, cone=gs_cone)

        exported: Dict[str, str] = {}
        if output_dir:
            from . import __version__
            exported = self.exporter.export_all(
                records=ledger_records,
                output_dir=output_dir,
                study_name=study_name,
                package_version=__version__,
                deviations=deviations,
                run_log=run_log,
                stage_manifest=stage_manifest,
                extra_metadata={
                    "cross_ancestry_status": anc_res.status if anc_res else None,
                    "n_gene_sets": len(gs_records),
                },
                cache_paths=cache_paths,
            )

        return PipelineOutput(
            block_results=block_results,
            cascade_results=cascade_results,
            cross_ancestry_result=anc_res,
            gene_set_results=gs_records,
            ledger_records=ledger_records,
            stage_manifest=stage_manifest,
            deviations=deviations,
            run_log=run_log,
            exported_files=exported,
        )

    def run_from_files(
        self,
        gwas_path: str | Path,
        ref_snps_path: str | Path,
        ld_matrix_path: str | Path,
        eqtl_z_by_gene: Dict[str, Sequence[Any]],
        block_id: str = "FILE_BLOCK_1",
        n_eqtl: int = 500,
        output_dir: Optional[str] = None,
        study_name: str = "Enter-TWAS-FileRun",
    ) -> PipelineOutput:
        """End-to-end file-based entry point wiring io.py -> Stage 1 summary weights -> Stages 2-6."""
        import pandas as pd

        gwas_df = load_gwas_sumstats(gwas_path)
        ref_df = pd.read_csv(ref_snps_path, sep="\t" if str(ref_snps_path).endswith(".tsv") else ",")
        snps = ref_df["SNP"].astype(str).tolist()
        R = load_ld_matrix(ld_matrix_path, expected_snps=snps)
        aligned_z, _ = harmonize_alleles(ref_df, gwas_df, value_col="Z")
        keep = np.array([not isinstance(v, MissingSentinel) for v in aligned_z], dtype=bool)
        if int(np.sum(keep)) < 2:
            raise ValueError("Fewer than 2 harmonized GWAS SNPs overlap the reference panel.")
        z_vec = np.array([float(v) for v in aligned_z if not isinstance(v, MissingSentinel)], dtype=float)
        R_sub = R[np.ix_(keep, keep)]

        gene_ids = list(eqtl_z_by_gene.keys())
        W = np.zeros((len(z_vec), len(gene_ids)), dtype=float)
        for j, g in enumerate(gene_ids):
            ez_sub = [eqtl_z_by_gene[g][i] for i in range(len(keep)) if keep[i]]
            w_res = self.weight_fitter.fit_summary(ez_sub, R_sub, n_eqtl=n_eqtl)
            if not isinstance(w_res.weights, MissingSentinel):
                W[:, j] = w_res.weights

        blk = LDBlockInput(block_id=block_id, z_gwas=z_vec, ld_ref=R_sub, grex_weights=W, gene_ids=gene_ids, n_ref=n_eqtl)
        out = self.run(blocks=[blk], output_dir=output_dir, study_name=study_name)
        out.stage_manifest["Stage1_Weights"] = "EXECUTED_SUMMARY_FISTA_FROM_FILES"
        return out
