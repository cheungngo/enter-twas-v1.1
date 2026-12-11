"""Enter-TWAS v1.2.0: Auditable, Zero-Imputation Multi-Omic TWAS Framework wired onto enter-core>=0.2.0.

Experimental diagnostics (BHV CAT(0) curvature, TAP spin-glass jamming) are quarantined in
`enter_twas.experimental` (ADR-005) and are NOT exported in `__all__`.
"""

from __future__ import annotations

import enter_core
from enter_core import (
    block_diagonal_r_paving,
    chebyshev_spectral_screen,
    cutoff_stability_certificate,
    finite_sample_op_bound,
    kl_chernoff_sequential_pvalue,
    moment_quotient_outlier_screen,
    relative_sign_cancellation_audit,
    seesaw_coloc_power_budget,
)

from .ast_guard import audit_package_ast, scan_file_for_silent_coercions
from .cascade import BackwardIntertwinerCascade, CascadeResult, PooledConeResult
from .cat0 import CrossAncestryResult, deattenuated_corr
from .finemap import BlockFineMapResult, CredibleSet, TowerCutJointSuSiE
from .genesets import GeneSetEngine, GeneSetRecord
from .io import (
    check_deletion_trace_overlap,
    check_sample_complexity,
    harmonise_alleles,
    harmonize_alleles,
    harmonize_weights,
    load_fusion_weights,
    load_gwas_sumstats,
    load_ld_matrix,
    load_predictdb_weights,
    load_s2o_priors,
)
from .ld_audit import (
    FramePerturbLDMonitor,
    LDAuditResult,
    cauchy_acat,
    detect_allele_swapped_snps,
    liji_effective_tests,
    twas_ld_sensitivity,
)
from .ledger import DualLedgerExporter, LedgerRecord, atomic_write_text
from .pipeline import EnterTWASPipeline, PipelineOutput
from .types import (
    BAR_INCREMENT,
    EPISTEMIC_LOCK_STATEMENT,
    BiologicalCone,
    DocumentaryRubric,
    H3ClinicalEvidence,
    LDBlockInput,
    LedgerTier,
    MaybeFloat,
    MissingReason,
    MissingSentinel,
    RunConfig,
    SentinelArray,
    TypedEffect,
    is_missing,
    lift,
)
from .weights import (
    CutoffCertificate,
    HuberVoronoiWeightFitter,
    WeightFitResult,
    clipped_voronoi_weights,
    cutoff_residual_sweep_refit,
    robust_mad_scale,
    score_l1000_reversal,
)

__version__ = "1.2.0"


def _verify_enter_core_handshake(min_version: tuple[int, int] = (0, 2)) -> str:
    ver_str = str(enter_core.__version__)
    parts = tuple(int(p) for p in ver_str.split(".")[:2])
    if parts < min_version:
        raise RuntimeError(
            f"enter-twas {__version__} requires enter-core>={min_version[0]}.{min_version[1]}, got {ver_str}"
        )
    if enter_core.BAR_INCREMENT != 0:
        raise RuntimeError("Structural lock violation: enter_core.BAR_INCREMENT != 0")
    return ver_str


ENTER_CORE_VERSION = _verify_enter_core_handshake()

ENTER_CORE_COMPAT = {
    "version": __version__,
    "enter_core_version": ENTER_CORE_VERSION,
    "enter_core_wired": True,
    "l1000_sign_conventions": ("legacy_positive", "adr003_negative"),
    "acat_exact_logp": True,
    "experimental_quarantined": True,
    "bar_increment": enter_core.BAR_INCREMENT,
}

__all__ = [
    "__version__",
    "ENTER_CORE_VERSION",
    "ENTER_CORE_COMPAT",
    "BAR_INCREMENT",
    "EPISTEMIC_LOCK_STATEMENT",
    "BiologicalCone",
    "DocumentaryRubric",
    "H3ClinicalEvidence",
    "LDBlockInput",
    "LedgerTier",
    "MaybeFloat",
    "MissingReason",
    "MissingSentinel",
    "RunConfig",
    "SentinelArray",
    "TypedEffect",
    "is_missing",
    "lift",
    "audit_package_ast",
    "scan_file_for_silent_coercions",
    "CutoffCertificate",
    "HuberVoronoiWeightFitter",
    "WeightFitResult",
    "clipped_voronoi_weights",
    "cutoff_residual_sweep_refit",
    "robust_mad_scale",
    "score_l1000_reversal",
    "FramePerturbLDMonitor",
    "LDAuditResult",
    "cauchy_acat",
    "detect_allele_swapped_snps",
    "liji_effective_tests",
    "twas_ld_sensitivity",
    "BackwardIntertwinerCascade",
    "CascadeResult",
    "PooledConeResult",
    "BlockFineMapResult",
    "CredibleSet",
    "TowerCutJointSuSiE",
    "CrossAncestryResult",
    "deattenuated_corr",
    "GeneSetEngine",
    "GeneSetRecord",
    "DualLedgerExporter",
    "LedgerRecord",
    "atomic_write_text",
    "EnterTWASPipeline",
    "PipelineOutput",
    "check_deletion_trace_overlap",
    "check_sample_complexity",
    "harmonise_alleles",
    "harmonize_alleles",
    "harmonize_weights",
    "load_fusion_weights",
    "load_gwas_sumstats",
    "load_ld_matrix",
    "load_predictdb_weights",
    "load_s2o_priors",
    "block_diagonal_r_paving",
    "chebyshev_spectral_screen",
    "cutoff_stability_certificate",
    "finite_sample_op_bound",
    "kl_chernoff_sequential_pvalue",
    "moment_quotient_outlier_screen",
    "relative_sign_cancellation_audit",
    "seesaw_coloc_power_budget",
]
