"""Stage 6: Dual-Ledger H1/H2/H3 Evidence Rules, SHA256 Manifest, CSV & MASTER Summary.

Enforces runtime invariant BAR_INCREMENT = 0 and bot_MISS != 0.0 across JSON/CSV
serialization (allow_nan=False). Screened-out or unfitted genes can NEVER receive
H2 promotion via max(PIP, PP.H4); every gate is explicitly logged as PASS, FAIL,
or NOT_EVALUATED.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from typing import Any, Dict, List, Optional, Sequence
import pandas as pd

from .types import (
    BAR_INCREMENT,
    H3ClinicalEvidence,
    LedgerTier,
    MissingReason,
    MissingSentinel,
    is_missing,
)


@dataclass
class LedgerRecord:
    """Single audited gene-level output bound to H1/H2/H3 evidence rules."""

    gene_id: str
    tier: LedgerTier
    pip: object  # float or MissingSentinel
    f_stat: object
    pp_h4: object
    ld_epsilon_op: object  # float or MissingSentinel
    cone_discordance: bool
    block_id: Optional[str] = None
    fit_status: str = "FITTED"  # 'FITTED', 'SCREENED_OUT', 'INVALID_INPUT'
    twas_z: object = None       # float, None, or MissingSentinel
    selective_fdr_pass: Optional[bool] = None
    locus_kappa_anc: Optional[float] = None  # strictly locus-level, never run-level
    h2_route: Optional[str] = None  # 'JOINT_FINEMAP_H2', 'EXTERNAL_COLOC_ONLY_UNFITTED', or None
    gate_statuses: Dict[str, str] = field(default_factory=dict)
    h3_clinical: List[H3ClinicalEvidence] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    @property
    def kappa_anc(self) -> Optional[float]:
        """Backward-compatible alias for locus_kappa_anc."""
        return self.locus_kappa_anc


class DualLedgerExporter:
    """Enforces H1 -> H2 evidence gates, bot != 0.0 strict JSON serialization, SHA256 & DEVIATIONS.md."""

    def __init__(
        self,
        min_f_stat: float = 10.0,
        min_pip: float = 0.80,
        min_pph4: float = 0.80,
        max_ld_epsilon: float = 0.20,
        require_coloc_for_h2: bool = False,
        min_pip_or_pph4: Optional[float] = None,
    ) -> None:
        self.min_f_stat = min_f_stat
        self.min_pip = min_pip_or_pph4 if min_pip_or_pph4 is not None else min_pip
        self.min_pph4 = min_pip_or_pph4 if min_pip_or_pph4 is not None else min_pph4
        self.max_ld_epsilon = max_ld_epsilon
        self.require_coloc_for_h2 = require_coloc_for_h2

    def classify_record(
        self,
        gene_id: str,
        pip: object,
        f_stat: object,
        pp_h4: object,
        ld_epsilon_op: object,
        cone_discordance: bool,
        kappa_anc: Optional[float] = None,
        twas_z: object = None,
        selective_fdr_pass: Optional[bool] = None,
        h3_clinical: Optional[Sequence[H3ClinicalEvidence]] = None,
        block_id: Optional[str] = None,
        fit_status: str = "FITTED",
        cone_evaluated: bool = True,
    ) -> LedgerRecord:
        """Apply explicit H1/H2 evidence rules; screened-out genes can NEVER receive H2."""
        notes: List[str] = []
        h3_list = list(h3_clinical) if h3_clinical else []

        gates: Dict[str, str] = {
            "finemap": "PASS" if fit_status == "FITTED" else "NOT_EVALUATED",
            "f_stat": "NOT_EVALUATED",
            "pip": "NOT_EVALUATED",
            "coloc_pph4": "NOT_EVALUATED",
            "ld_audit": "NOT_EVALUATED",
            "cone_audit": ("FAIL" if cone_discordance else "PASS") if cone_evaluated else "NOT_EVALUATED",
            "ancestry_cat0": "NOT_EVALUATED" if kappa_anc is None else ("PASS" if kappa_anc > 0.0 else "FAIL"),
        }

        # Evaluate F-stat and PP.H4 gates cleanly without numeric coercion of sentinels
        f_ok = False
        if not is_missing(f_stat):
            f_f = float(f_stat)  # type: ignore[arg-type]
            f_ok = f_f >= self.min_f_stat
            gates["f_stat"] = "PASS" if f_ok else "FAIL"
            if not f_ok:
                notes.append(f"F={f_f:.2f} < {self.min_f_stat}")
        else:
            notes.append("F-stat missing (bot != 0.0)")

        pph4_ok = False
        if not is_missing(pp_h4):
            pph4_f = float(pp_h4)  # type: ignore[arg-type]
            pph4_ok = pph4_f >= self.min_pph4
            gates["coloc_pph4"] = "PASS" if pph4_ok else "FAIL"

        # Block screened-out or unfitted genes from H2 regardless of external PP.H4
        if fit_status != "FITTED" or is_missing(pip) or is_missing(ld_epsilon_op):
            route = "EXTERNAL_COLOC_ONLY_UNFITTED" if (f_ok and pph4_ok) else None
            notes.append(
                f"Remains H1: fit_status={fit_status} (PIP/LD not evaluated; cannot clear joint H2 gate)"
            )
            if route:
                notes.append(
                    "External colocalization meets PP.H4 threshold, reported separately without fine-mapping H2 promotion."
                )
            return LedgerRecord(
                gene_id=gene_id,
                block_id=block_id,
                fit_status=fit_status,
                tier=LedgerTier.H1_ASSOCIATION,
                pip=pip,
                f_stat=f_stat,
                pp_h4=pp_h4,
                ld_epsilon_op=ld_epsilon_op,
                cone_discordance=cone_discordance,
                twas_z=twas_z,
                selective_fdr_pass=selective_fdr_pass,
                locus_kappa_anc=kappa_anc,
                h2_route=route,
                gate_statuses=gates,
                h3_clinical=h3_list,
                notes=notes,
            )

        pip_f = float(pip)  # type: ignore[arg-type]
        eps_f = float(ld_epsilon_op)  # type: ignore[arg-type]
        pip_ok = pip_f >= self.min_pip
        ld_ok = eps_f < self.max_ld_epsilon
        gates["pip"] = "PASS" if pip_ok else "FAIL"
        gates["ld_audit"] = "PASS" if ld_ok else "FAIL"

        can_promote = True
        if not f_ok:
            can_promote = False
        if not pip_ok:
            can_promote = False
            notes.append(f"PIP={pip_f:.3f} < {self.min_pip}")
        if self.require_coloc_for_h2 and not pph4_ok:
            can_promote = False
            notes.append(f"Coloc PP.H4 required and failed/missing (< {self.min_pph4})")
        if cone_discordance:
            can_promote = False
            notes.append("Blocked by Pos-Split-A cone discordance")
        if not ld_ok:
            can_promote = False
            notes.append(f"LD audit eps_op={eps_f:.3f} >= {self.max_ld_epsilon}")

        tier = LedgerTier.H2_CAUSAL_COLOC if can_promote else LedgerTier.H1_ASSOCIATION
        h2_route = "JOINT_FINEMAP_H2" if can_promote else None
        if can_promote:
            notes.append("Met prespecified H2 evidence criteria (H3 clinical remains orthogonal; BAR_INCREMENT=0)")

        return LedgerRecord(
            gene_id=gene_id,
            block_id=block_id,
            fit_status=fit_status,
            tier=tier,
            pip=pip_f,
            f_stat=(f_stat if isinstance(f_stat, MissingSentinel) else float(f_stat)),
            pp_h4=pp_h4,
            ld_epsilon_op=eps_f,
            cone_discordance=cone_discordance,
            twas_z=twas_z,
            selective_fdr_pass=selective_fdr_pass,
            locus_kappa_anc=kappa_anc,
            h2_route=h2_route,
            gate_statuses=gates,
            h3_clinical=h3_list,
            notes=notes,
        )

    @staticmethod
    def sha256_file(path: str, chunk_size: int = 1 << 20) -> str:
        """Compute streaming SHA256 digest of a file."""
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            while True:
                chunk = fh.read(chunk_size)
                if not chunk:
                    break
                h.update(chunk)
        return h.hexdigest()

    @staticmethod
    def _serialize_val(v: Any) -> Any:
        if isinstance(v, MissingSentinel):
            return {"sentinel": v.reason.value, "detail": v.detail}
        if isinstance(v, (float, int)) and not isinstance(v, bool):
            if not math.isfinite(float(v)):
                return {"sentinel": MissingReason.INVALID_INPUT.value, "detail": f"non-finite value {v}"}
        return v

    @staticmethod
    def _csv_val(v: Any) -> Any:
        if isinstance(v, MissingSentinel):
            return f"BOT:{v.reason.value}"
        if isinstance(v, float) and not math.isfinite(v):
            return f"BOT:{MissingReason.INVALID_INPUT.value}"
        return v

    def export_bundle(
        self,
        output_dir: str,
        records: Sequence[LedgerRecord],
        cache_paths: Sequence[str] = (),
        deviations: Sequence[str] = (),
        study_name: str = "Enter-TWAS",
        stage_manifest: Optional[Dict[str, str]] = None,
    ) -> Dict[str, str]:
        """Write ledger.json (allow_nan=False), ledger_genes.csv, cache_manifest.json, DEVIATIONS.md, MASTER_summary.txt."""
        os.makedirs(output_dir, exist_ok=True)
        ts = datetime.now(timezone.utc).isoformat()

        n_h1 = sum(1 for r in records if r.tier == LedgerTier.H1_ASSOCIATION)
        n_h2 = sum(1 for r in records if r.tier == LedgerTier.H2_CAUSAL_COLOC)
        n_h3 = sum(1 for r in records if r.tier == LedgerTier.H3_CLINICAL_SAFETY)

        ledger_payload = {
            "schema": "enter_twas.dual_ledger.v3",
            "study_name": study_name,
            "bar_increment": BAR_INCREMENT,
            "generated_utc": ts,
            "stage_manifest": stage_manifest or {},
            "summary": {
                "total_records": len(records),
                "tier_h1": n_h1,
                "tier_h2": n_h2,
                "tier_h3": n_h3,
                "records_with_orthogonal_h3_evidence": sum(1 for r in records if r.h3_clinical),
            },
            "records": [
                {
                    "block_id": r.block_id,
                    "gene_id": r.gene_id,
                    "fit_status": r.fit_status,
                    "tier": r.tier.value,
                    "h2_route": r.h2_route,
                    "gate_statuses": r.gate_statuses,
                    "twas_z": self._serialize_val(r.twas_z),
                    "selective_fdr_pass": r.selective_fdr_pass,
                    "pip": self._serialize_val(r.pip),
                    "f_stat": self._serialize_val(r.f_stat),
                    "pp_h4": self._serialize_val(r.pp_h4),
                    "ld_epsilon_op": self._serialize_val(r.ld_epsilon_op),
                    "cone_discordance": r.cone_discordance,
                    "locus_kappa_anc": self._serialize_val(r.locus_kappa_anc),
                    "h3_clinical": [
                        {
                            "drug_or_intervention": h.drug_or_intervention,
                            "source": h.source,
                            "safety_gate_passed": h.safety_gate_passed,
                            "effect_summary": h.effect_summary,
                            "disproportionality_ror": self._serialize_val(h.disproportionality_ror),
                        }
                        for h in r.h3_clinical
                    ],
                    "notes": r.notes,
                }
                for r in records
            ],
        }
        ledger_path = os.path.join(output_dir, "ledger.json")
        with open(ledger_path, "w", encoding="utf-8") as fh:
            json.dump(ledger_payload, fh, indent=2, allow_nan=False)

        csv_rows = [
            {
                "block_id": r.block_id,
                "gene_id": r.gene_id,
                "fit_status": r.fit_status,
                "tier": r.tier.value,
                "h2_route": r.h2_route or "",
                "twas_z": self._csv_val(r.twas_z),
                "selective_fdr_pass": r.selective_fdr_pass,
                "pip": self._csv_val(r.pip),
                "f_stat": self._csv_val(r.f_stat),
                "pp_h4": self._csv_val(r.pp_h4),
                "ld_epsilon_op": self._csv_val(r.ld_epsilon_op),
                "cone_discordance": r.cone_discordance,
                "locus_kappa_anc": self._csv_val(r.locus_kappa_anc),
                "n_h3_clinical": len(r.h3_clinical),
                "notes": " | ".join(r.notes),
            }
            for r in records
        ]
        csv_path = os.path.join(output_dir, "ledger_genes.csv")
        pd.DataFrame(csv_rows).to_csv(csv_path, index=False)

        manifest_entries: List[Dict[str, Any]] = []
        for p in cache_paths:
            if os.path.exists(p):
                manifest_entries.append({
                    "path": p,
                    "status": "PRESENT",
                    "bytes": os.path.getsize(p),
                    "sha256": self.sha256_file(p),
                })
            else:
                manifest_entries.append({
                    "path": p,
                    "status": "PENDING_EXTERNAL",
                    "bytes": None,
                    "sha256": None,
                })

        manifest_path = os.path.join(output_dir, "cache_manifest.json")
        with open(manifest_path, "w", encoding="utf-8") as fh:
            json.dump(
                {"generated_utc": ts, "bar_increment": BAR_INCREMENT, "files": manifest_entries},
                fh,
                indent=2,
                allow_nan=False,
            )

        dev_lines = [
            "# Enter-TWAS DEVIATIONS.md",
            f"- Study: {study_name}",
            f"- Generated UTC: {ts}",
            f"- Standing Runtime Invariant: `BAR_INCREMENT = {BAR_INCREMENT}` (`bot_MISS != 0.0`)",
            "",
            "## Logged Deviations & Quarantines",
        ]
        if deviations:
            for d in deviations:
                dev_lines.append(f"- {d}")
        else:
            dev_lines.append("- None recorded.")

        dev_path = os.path.join(output_dir, "DEVIATIONS.md")
        with open(dev_path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(dev_lines) + "\n")

        summary_lines = [
            "=" * 88,
            f"ENTER-TWAS MASTER SUMMARY ({study_name})",
            f"Generated UTC     : {ts}",
            f"Runtime Invariant : BAR_INCREMENT = {BAR_INCREMENT} | bot_MISS != 0.0",
            "=" * 88,
            f"Total Genes Audited : {len(records)}",
            f"  Tier H1 (Assoc)   : {n_h1}",
            f"  Tier H2 (Met Crit): {n_h2}",
            f"  Tier H3 (Clin)    : {n_h3} (orthogonal; attached on {sum(1 for r in records if r.h3_clinical)} genes)",
            "",
            "Genes Meeting Prespecified H2 Evidence Criteria:",
        ]
        h2_recs = [r for r in records if r.tier == LedgerTier.H2_CAUSAL_COLOC]
        if h2_recs:
            for r in h2_recs:
                eps_str = f"{r.ld_epsilon_op:.4f}" if isinstance(r.ld_epsilon_op, float) else str(r.ld_epsilon_op)
                summary_lines.append(
                    f"  - [{r.block_id}] {r.gene_id}: PIP={r.pip}, F={r.f_stat}, PP.H4={r.pp_h4}, "
                    f"Z={r.twas_z}, eps_op={eps_str}, route={r.h2_route}"
                )
        else:
            summary_lines.append("  - None cleared prespecified H2 gates.")
        summary_lines.extend(["", "Deviations:"])
        summary_lines.extend([f"  - {d}" for d in deviations] or ["  - None."])
        summary_path = os.path.join(output_dir, "MASTER_summary.txt")
        with open(summary_path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(summary_lines) + "\n")

        return {
            "ledger_json": ledger_path,
            "ledger_genes_csv": csv_path,
            "cache_manifest_json": manifest_path,
            "deviations_md": dev_path,
            "master_summary_txt": summary_path,
        }
