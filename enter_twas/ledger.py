"""Stage 6: Dual-Ledger H1/H2/H3 Quarantine, SHA256 Manifest, CSV & MASTER Summary.

Implements Dual-Ledger-DM-Capacity-A, Dual-Ledger-Selector-Quarantine-A, En09-B,
and VPVNP-Lean-Comparator-0 deterministic witness governance.
Standing evidentiary lock: BAR_INCREMENT = 0.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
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
    """Single audited gene-level output bound to H1/H2/H3 typestate."""

    gene_id: str
    tier: LedgerTier
    pip: object  # float or MissingSentinel
    f_stat: object
    pp_h4: object
    ld_epsilon_op: float
    cone_discordance: bool
    twas_z: Optional[float] = None
    selective_fdr_pass: bool = False
    kappa_anc: Optional[float] = None
    h3_clinical: List[H3ClinicalEvidence] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)


class DualLedgerExporter:
    """Enforces H1 -> H2 promotion locks, bot != 0.0 serialization, SHA256 & DEVIATIONS.md."""

    def __init__(
        self,
        min_f_stat: float = 10.0,
        min_pip_or_pph4: float = 0.80,
        max_ld_epsilon: float = 0.20,
    ) -> None:
        self.min_f_stat = min_f_stat
        self.min_pip_or_pph4 = min_pip_or_pph4
        self.max_ld_epsilon = max_ld_epsilon

    def classify_record(
        self,
        gene_id: str,
        pip: object,
        f_stat: object,
        pp_h4: object,
        ld_epsilon_op: float,
        cone_discordance: bool,
        kappa_anc: Optional[float] = None,
        twas_z: Optional[float] = None,
        selective_fdr_pass: bool = False,
        h3_clinical: Optional[Sequence[H3ClinicalEvidence]] = None,
    ) -> LedgerRecord:
        """Promote H1 -> H2 strictly if all evidentiary gates pass; never auto-promote to H3."""
        notes: List[str] = []
        h3_list = list(h3_clinical) if h3_clinical else []

        if is_missing(pip) or is_missing(f_stat):
            notes.append("Quarantined at H1: missing instrument or PIP (bot != 0.0)")
            return LedgerRecord(
                gene_id=gene_id,
                tier=LedgerTier.H1_ASSOCIATION,
                pip=pip,
                f_stat=f_stat,
                pp_h4=pp_h4,
                ld_epsilon_op=ld_epsilon_op,
                cone_discordance=cone_discordance,
                twas_z=twas_z,
                selective_fdr_pass=selective_fdr_pass,
                kappa_anc=kappa_anc,
                h3_clinical=h3_list,
                notes=notes,
            )

        pip_f = float(pip)  # type: ignore[arg-type]
        f_f = float(f_stat)  # type: ignore[arg-type]
        pph4_f = 0.0 if is_missing(pp_h4) else float(pp_h4)  # type: ignore[arg-type]

        can_promote = True
        if f_f < self.min_f_stat:
            can_promote = False
            notes.append(f"F={f_f:.2f} < {self.min_f_stat}")
        if max(pip_f, pph4_f) < self.min_pip_or_pph4:
            can_promote = False
            notes.append(f"max(PIP={pip_f:.3f}, PP.H4={pph4_f:.3f}) < {self.min_pip_or_pph4}")
        if cone_discordance:
            can_promote = False
            notes.append("Blocked by Pos-Split-A cone discordance")
        if ld_epsilon_op >= self.max_ld_epsilon:
            can_promote = False
            notes.append(f"LD mismatch eps_op={ld_epsilon_op:.3f} >= {self.max_ld_epsilon}")

        tier = LedgerTier.H2_CAUSAL_COLOC if can_promote else LedgerTier.H1_ASSOCIATION
        if can_promote:
            notes.append("Cleared H2 causal/coloc gate (H3 clinical remains orthogonal; BAR_INCREMENT=0)")

        return LedgerRecord(
            gene_id=gene_id,
            tier=tier,
            pip=pip_f,
            f_stat=f_f,
            pp_h4=pp_h4,
            ld_epsilon_op=ld_epsilon_op,
            cone_discordance=cone_discordance,
            twas_z=twas_z,
            selective_fdr_pass=selective_fdr_pass,
            kappa_anc=kappa_anc,
            h3_clinical=h3_list,
            notes=notes,
        )

    @staticmethod
    def sha256_file(path: str, chunk_size: int = 1 << 20) -> str:
        """Compute streaming SHA256 digest of a cache file."""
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
        return v

    @staticmethod
    def _csv_val(v: Any) -> Any:
        if isinstance(v, MissingSentinel):
            return f"BOT:{v.reason.value}"
        return v

    def export_bundle(
        self,
        output_dir: str,
        records: Sequence[LedgerRecord],
        cache_paths: Sequence[str] = (),
        deviations: Sequence[str] = (),
        study_name: str = "Enter-TWAS",
    ) -> Dict[str, str]:
        """Write ledger.json, ledger_genes.csv, cache_manifest.json, DEVIATIONS.md, and MASTER_summary.txt."""
        os.makedirs(output_dir, exist_ok=True)
        ts = datetime.now(timezone.utc).isoformat()

        n_h1 = sum(1 for r in records if r.tier == LedgerTier.H1_ASSOCIATION)
        n_h2 = sum(1 for r in records if r.tier == LedgerTier.H2_CAUSAL_COLOC)
        n_h3 = sum(1 for r in records if r.tier == LedgerTier.H3_CLINICAL_SAFETY)

        ledger_payload = {
            "schema": "enter_twas.dual_ledger.v2",
            "study_name": study_name,
            "bar_increment": BAR_INCREMENT,
            "generated_utc": ts,
            "summary": {
                "total_records": len(records),
                "tier_h1": n_h1,
                "tier_h2": n_h2,
                "tier_h3": n_h3,
                "records_with_orthogonal_h3_evidence": sum(1 for r in records if r.h3_clinical),
            },
            "records": [
                {
                    "gene_id": r.gene_id,
                    "tier": r.tier.value,
                    "twas_z": r.twas_z,
                    "selective_fdr_pass": r.selective_fdr_pass,
                    "pip": self._serialize_val(r.pip),
                    "f_stat": self._serialize_val(r.f_stat),
                    "pp_h4": self._serialize_val(r.pp_h4),
                    "ld_epsilon_op": r.ld_epsilon_op,
                    "cone_discordance": r.cone_discordance,
                    "kappa_anc": r.kappa_anc,
                    "h3_clinical": [
                        {
                            "drug_or_intervention": h.drug_or_intervention,
                            "source": h.source,
                            "safety_gate_passed": h.safety_gate_passed,
                            "effect_summary": h.effect_summary,
                            "disproportionality_ror": h.disproportionality_ror,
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
            json.dump(ledger_payload, fh, indent=2)

        # Tidy CSV export preserving explicit BOT:<REASON> strings instead of NaN/0
        csv_rows = [
            {
                "gene_id": r.gene_id,
                "tier": r.tier.value,
                "twas_z": r.twas_z,
                "selective_fdr_pass": r.selective_fdr_pass,
                "pip": self._csv_val(r.pip),
                "f_stat": self._csv_val(r.f_stat),
                "pp_h4": self._csv_val(r.pp_h4),
                "ld_epsilon_op": r.ld_epsilon_op,
                "cone_discordance": r.cone_discordance,
                "kappa_anc": r.kappa_anc,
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
            )

        dev_lines = [
            "# Enter-TWAS DEVIATIONS.md",
            f"- Study: {study_name}",
            f"- Generated UTC: {ts}",
            f"- Standing Lock: `BAR_INCREMENT = {BAR_INCREMENT}` (`bot_MISS != 0.0`)",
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
            f"Generated UTC : {ts}",
            f"Standing Lock : BAR_INCREMENT = {BAR_INCREMENT} | bot_MISS != 0.0",
            "=" * 88,
            f"Total Genes Audited : {len(records)}",
            f"  Tier H1 (Assoc)   : {n_h1}",
            f"  Tier H2 (Causal)  : {n_h2}",
            f"  Tier H3 (Clin)    : {n_h3} (orthogonal; attached on {sum(1 for r in records if r.h3_clinical)} genes)",
            "",
            "Top H2 Causal / Colocalized Genes:",
        ]
        h2_recs = [r for r in records if r.tier == LedgerTier.H2_CAUSAL_COLOC]
        if h2_recs:
            for r in h2_recs:
                summary_lines.append(
                    f"  - {r.gene_id}: PIP={r.pip}, F={r.f_stat}, PP.H4={r.pp_h4}, "
                    f"Z={r.twas_z}, eps_op={r.ld_epsilon_op:.4f}, kappa_anc={r.kappa_anc}"
                )
        else:
            summary_lines.append("  - None cleared H2 gates.")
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
