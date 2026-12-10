"""Stage 6: Deterministic Dual-Ledger Exporter (H0/H1/H2 + Orthogonal H3 Flag, Config Hash & Sector Certs, v1.0.0)."""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .types import (
    BAR_INCREMENT,
    DocumentaryRubric,
    H3ClinicalEvidence,
    LedgerTier,
    MaybeFloat,
    MissingReason,
    MissingSentinel,
    is_missing,
)


def _normalize_json_val(v: Any) -> Any:
    """Normalize MissingSentinel, numpy scalars, and finite primitives for strict allow_nan=False JSON."""
    if isinstance(v, MissingSentinel):
        return v.to_dict()
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, (np.integer, int)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        fv = float(v)
        if not math.isfinite(fv):
            return {"sentinel": MissingReason.INVALID_INPUT.value, "detail": "non-finite float"}
        return fv
    if isinstance(v, dict):
        return {str(k): _normalize_json_val(val) for k, val in v.items()}
    if isinstance(v, (list, tuple)):
        return [_normalize_json_val(x) for x in v]
    return v


@dataclass
class LedgerRecord:
    """Auditable dual-ledger gene record separating observed signature from mechanistic claim."""

    gene_id: str
    block_id: str
    cone_key: str
    fit_status: str  # "FITTED" or "SCREENED_OUT"
    tier: LedgerTier  # H0, H1, or H2
    pip: MaybeFloat
    f_stat: MaybeFloat
    pp_h4: MaybeFloat
    ld_eps_g: MaybeFloat
    twas_z: MaybeFloat
    twas_p: MaybeFloat
    gw_bh_pass: Optional[bool]
    selective_bh_pass: Optional[bool]
    cv_r2_pass: Optional[bool]
    primary_cone_discordance: bool
    glassy_ld_jamming: bool
    h2_route: Optional[str]
    gate_statuses: Dict[str, str]
    has_h3_evidence: bool
    h3_clinical: List[H3ClinicalEvidence] = field(default_factory=list)
    observed_signature: Dict[str, Any] = field(default_factory=dict)
    mechanistic_claim: Dict[str, Any] = field(default_factory=dict)
    sector_certificate: str = ""
    rubric: Optional[DocumentaryRubric] = None
    notes: List[str] = field(default_factory=list)


class DualLedgerExporter:
    """Enforces H0/H1/H2 evidence rules, BAR_INCREMENT=0, orthogonal H3 flag, and byte-identical JSON exports."""

    def __init__(
        self,
        min_f_stat: float = 10.0,
        min_pip: float = 0.80,
        min_pph4: float = 0.80,
        max_ld_eps_g: float = 0.25,
        require_coloc_for_h2: bool = False,
        min_cv_r2: float = 0.01,
        max_cv_p: float = 0.05,
    ) -> None:
        self.min_f_stat = min_f_stat
        self.min_pip = min_pip
        self.min_pph4 = min_pph4
        self.max_ld_eps_g = max_ld_eps_g
        self.require_coloc_for_h2 = require_coloc_for_h2
        self.min_cv_r2 = min_cv_r2
        self.max_cv_p = max_cv_p

    def config_dict(self) -> Dict[str, Any]:
        return {
            "bar_increment": BAR_INCREMENT,
            "min_f_stat": self.min_f_stat,
            "min_pip": self.min_pip,
            "min_pph4": self.min_pph4,
            "max_ld_eps_g": self.max_ld_eps_g,
            "require_coloc_for_h2": self.require_coloc_for_h2,
            "min_cv_r2": self.min_cv_r2,
            "max_cv_p": self.max_cv_p,
        }

    def config_sha256(self) -> str:
        raw = json.dumps(self.config_dict(), sort_keys=True, allow_nan=False).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def classify_record(
        self,
        gene_id: str,
        block_id: str,
        fit_status: str,
        pip: MaybeFloat,
        f_stat: MaybeFloat,
        pp_h4: MaybeFloat,
        ld_eps_g: MaybeFloat,
        twas_z: MaybeFloat,
        twas_p: MaybeFloat,
        gw_bh_pass: Optional[bool],
        selective_bh_pass: Optional[bool],
        primary_cone_discordance: bool,
        cone_evaluated: bool = True,
        glassy_ld_jamming: bool = False,
        cv_r2: Optional[float] = None,
        cv_p: Optional[float] = None,
        cone_key: str = "default",
        h3_clinical: Optional[Sequence[H3ClinicalEvidence]] = None,
    ) -> LedgerRecord:
        """Apply strict H0 -> H1 -> H2 evidence rules with orthogonal H3 flag and dual-ledger separation."""
        notes: List[str] = []
        h3_list = list(h3_clinical or [])
        has_h3 = len(h3_list) > 0

        # Predictivity gate (if individual-level CV R^2 provided)
        if cv_r2 is not None and cv_p is not None:
            cv_ok: Optional[bool] = bool(cv_r2 >= self.min_cv_r2 and cv_p < self.max_cv_p)
        else:
            cv_ok = None

        # H1 gate: requires TWAS significance (GW-BH or Selective-BH) AND predictivity gate (when evaluated)
        sig_ok = bool(gw_bh_pass is True or selective_bh_pass is True)
        h1_ok = sig_ok and (cv_ok is not False)

        f_ok = (not is_missing(f_stat)) and (float(f_stat) >= self.min_f_stat)  # type: ignore[arg-type]
        pph4_ok = (not is_missing(pp_h4)) and (float(pp_h4) >= self.min_pph4)  # type: ignore[arg-type]
        eps_ok = (not is_missing(ld_eps_g)) and (float(ld_eps_g) < self.max_ld_eps_g)  # type: ignore[arg-type]

        gates: Dict[str, str] = {
            "twas_fdr": "PASS" if sig_ok else "FAIL",
            "weight_cv_r2": "NOT_EVALUATED" if cv_ok is None else ("PASS" if cv_ok else "FAIL"),
            "f_stat": "NOT_EVALUATED" if is_missing(f_stat) else ("PASS" if f_ok else "FAIL"),
            "coloc_pph4": "NOT_EVALUATED" if is_missing(pp_h4) else ("PASS" if pph4_ok else "FAIL"),
            "cone_audit": "NOT_EVALUATED" if not cone_evaluated else ("FAIL" if primary_cone_discordance else "PASS"),
            "ld_eps_g": "NOT_EVALUATED" if is_missing(ld_eps_g) else ("PASS" if eps_ok else "FAIL"),
            "tap_jamming": "FAIL" if glassy_ld_jamming else "PASS",
        }

        # Screened-out or unfitted gene can NEVER receive H2!
        if fit_status != "FITTED" or is_missing(pip):
            gates["pip"] = "NOT_EVALUATED"
            tier = LedgerTier.H1_ASSOCIATION if h1_ok else LedgerTier.H0_NO_EVIDENCE
            h2_route = "EXTERNAL_COLOC_ONLY_UNFITTED" if (f_ok and pph4_ok) else None
            if h2_route:
                notes.append("Blocked from H2: block was SCREENED_OUT; external PP.H4 cannot bypass fine-mapping.")
            sector_cert = hashlib.sha256(f"{gene_id}|{block_id}|{cone_key}|{tier.value}".encode()).hexdigest()[:16]
            return LedgerRecord(
                gene_id=gene_id,
                block_id=block_id,
                cone_key=cone_key,
                fit_status=fit_status,
                tier=tier,
                pip=pip,
                f_stat=f_stat,
                pp_h4=pp_h4,
                ld_eps_g=ld_eps_g,
                twas_z=twas_z,
                twas_p=twas_p,
                gw_bh_pass=gw_bh_pass,
                selective_bh_pass=selective_bh_pass,
                cv_r2_pass=cv_ok,
                primary_cone_discordance=primary_cone_discordance,
                glassy_ld_jamming=glassy_ld_jamming,
                h2_route=h2_route,
                gate_statuses=gates,
                has_h3_evidence=has_h3,
                h3_clinical=h3_list,
                observed_signature={"twas_z": twas_z, "twas_p": twas_p, "fit_status": fit_status},
                mechanistic_claim={"tier": tier.value, "h2_route": h2_route, "bar_increment": BAR_INCREMENT},
                sector_certificate=sector_cert,
                rubric=DocumentaryRubric(
                    observed_metric=f"fit_status={fit_status}, tier={tier.value}",
                    declared_model="Dual-Ledger H0/H1/H2 evidence rules",
                    refusal_phrase="Unfitted block refuses H2 promotion regardless of external PP.H4.",
                    separation_edge="Dual-Ledger-Selector-Quarantine-A / Oai290-A",
                ),
                notes=notes,
            )

        pip_f = float(pip)  # type: ignore[arg-type]
        pip_ok = pip_f >= self.min_pip
        gates["pip"] = "PASS" if pip_ok else "FAIL"

        can_h2 = h1_ok and f_ok and pip_ok and eps_ok and (not primary_cone_discordance) and (not glassy_ld_jamming)
        if self.require_coloc_for_h2 and not pph4_ok:
            can_h2 = False
            notes.append(f"Coloc PP.H4 required and failed/missing (< {self.min_pph4}).")
        if not h1_ok:
            notes.append("Did not pass H1 TWAS FDR / weight-predictivity gate.")
        if not f_ok:
            notes.append(f"F-stat failed or missing (< {self.min_f_stat}).")
        if not pip_ok:
            notes.append(f"PIP={pip_f:.3f} < {self.min_pip}.")
        if not eps_ok:
            notes.append(f"Gene LD sensitivity eps_g failed/missing (>= {self.max_ld_eps_g}).")
        if primary_cone_discordance:
            notes.append("Blocked by primary-cone polarity discordance.")
        if glassy_ld_jamming:
            notes.append("Blocked by TAP spin-glass LD jamming (tap_max_eig >= 1.0).")

        if can_h2:
            tier = LedgerTier.H2_FINEMAP_COLOC
            h2_route = "JOINT_FINEMAP_H2"
            notes.append("Met prespecified H2 criteria (H3 clinical remains orthogonal; BAR_INCREMENT=0).")
        elif h1_ok:
            tier = LedgerTier.H1_ASSOCIATION
            h2_route = None
        else:
            tier = LedgerTier.H0_NO_EVIDENCE
            h2_route = None

        sector_cert = hashlib.sha256(f"{gene_id}|{block_id}|{cone_key}|{tier.value}|{pip_f:.6f}".encode()).hexdigest()[:16]
        return LedgerRecord(
            gene_id=gene_id,
            block_id=block_id,
            cone_key=cone_key,
            fit_status=fit_status,
            tier=tier,
            pip=pip_f,
            f_stat=f_stat,
            pp_h4=pp_h4,
            ld_eps_g=ld_eps_g,
            twas_z=twas_z,
            twas_p=twas_p,
            gw_bh_pass=gw_bh_pass,
            selective_bh_pass=selective_bh_pass,
            cv_r2_pass=cv_ok,
            primary_cone_discordance=primary_cone_discordance,
            glassy_ld_jamming=glassy_ld_jamming,
            h2_route=h2_route,
            gate_statuses=gates,
            has_h3_evidence=has_h3,
            h3_clinical=h3_list,
            observed_signature={"twas_z": twas_z, "twas_p": twas_p, "pip": pip_f, "ld_eps_g": ld_eps_g},
            mechanistic_claim={"tier": tier.value, "h2_route": h2_route, "bar_increment": BAR_INCREMENT},
            sector_certificate=sector_cert,
            rubric=DocumentaryRubric(
                observed_metric=f"PIP={pip_f:.3f}, tier={tier.value}, has_h3={has_h3}",
                declared_model="Dual-Ledger H0/H1/H2 prespecified evidence rules (BAR_INCREMENT=0)",
                refusal_phrase="H2 is a statistical fine-mapping tier, not a closed causal or clinical proof.",
                separation_edge="Dual-Ledger-DM-Capacity-A / Oai280-A / Oai290-A",
            ),
            notes=notes,
        )

    @staticmethod
    def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            while True:
                chunk = fh.read(chunk_size)
                if not chunk:
                    break
                h.update(chunk)
        return h.hexdigest()

    def export_all(
        self,
        records: Sequence[LedgerRecord],
        output_dir: str | Path,
        study_name: str = "Enter-TWAS",
        package_version: str = "1.0.0",
        deviations: Sequence[str] = (),
        run_log: Sequence[str] = (),
        stage_manifest: Optional[Dict[str, Any]] = None,
        extra_metadata: Optional[Dict[str, Any]] = None,
        cache_paths: Sequence[str] = (),
    ) -> Dict[str, str]:
        """Export byte-identical deterministic ledger.json (timestamps isolated in run_meta.json) + SHA256 manifest."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        # Enforce unique (gene_id, cone_key, block_id) keys
        seen_keys = set()
        for r in records:
            k = (r.gene_id, r.cone_key, r.block_id)
            if k in seen_keys:
                raise ValueError(f"Duplicate ledger record key detected: {k}")
            seen_keys.add(k)

        tier_counts = {
            "H0": sum(1 for r in records if r.tier == LedgerTier.H0_NO_EVIDENCE),
            "H1": sum(1 for r in records if r.tier == LedgerTier.H1_ASSOCIATION),
            "H2": sum(1 for r in records if r.tier == LedgerTier.H2_FINEMAP_COLOC),
            "H3_FLAGGED": sum(1 for r in records if r.has_h3_evidence),
        }

        # Deterministic ledger payload (NO UTC timestamp inside ledger.json -> byte-identical across reruns!)
        ledger_payload = {
            "study_name": study_name,
            "package_version": package_version,
            "bar_increment": BAR_INCREMENT,
            "config": self.config_dict(),
            "config_sha256": self.config_sha256(),
            "tier_counts": tier_counts,
            "stage_manifest": _normalize_json_val(stage_manifest or {}),
            "extra_metadata": _normalize_json_val(extra_metadata or {}),
            "records": [
                _normalize_json_val({
                    "gene_id": r.gene_id,
                    "block_id": r.block_id,
                    "cone_key": r.cone_key,
                    "fit_status": r.fit_status,
                    "tier": r.tier.value,
                    "pip": r.pip,
                    "f_stat": r.f_stat,
                    "pp_h4": r.pp_h4,
                    "ld_eps_g": r.ld_eps_g,
                    "twas_z": r.twas_z,
                    "twas_p": r.twas_p,
                    "gw_bh_pass": r.gw_bh_pass,
                    "selective_bh_pass": r.selective_bh_pass,
                    "cv_r2_pass": r.cv_r2_pass,
                    "primary_cone_discordance": r.primary_cone_discordance,
                    "glassy_ld_jamming": r.glassy_ld_jamming,
                    "h2_route": r.h2_route,
                    "gate_statuses": r.gate_statuses,
                    "has_h3_evidence": r.has_h3_evidence,
                    "h3_clinical": [
                        {
                            "drug_or_intervention": h.drug_or_intervention,
                            "source": h.source,
                            "direction": h.direction,
                            "summary": h.summary,
                            "evidence_grade": h.evidence_grade,
                        }
                        for h in r.h3_clinical
                    ],
                    "observed_signature": r.observed_signature,
                    "mechanistic_claim": r.mechanistic_claim,
                    "sector_certificate": r.sector_certificate,
                    "rubric": r.rubric.to_dict() if r.rubric else None,
                    "notes": r.notes,
                })
                for r in records
            ],
        }

        ledger_json_path = out / "ledger.json"
        ledger_json_path.write_text(
            json.dumps(ledger_payload, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8"
        )

        # CSV table
        csv_path = out / "ledger_genes.csv"
        fieldnames = [
            "gene_id", "block_id", "cone_key", "fit_status", "tier", "h2_route",
            "twas_z", "twas_p", "gw_bh_pass", "selective_bh_pass", "pip", "f_stat",
            "pp_h4", "ld_eps_g", "primary_cone_discordance", "glassy_ld_jamming",
            "has_h3_evidence", "sector_certificate",
        ]
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fieldnames)
            w.writeheader()
            for r in records:
                def _fmt(val: Any) -> str:
                    if isinstance(val, MissingSentinel):
                        return val.reason.value
                    return "" if val is None else str(val)
                w.writerow({
                    "gene_id": r.gene_id,
                    "block_id": r.block_id,
                    "cone_key": r.cone_key,
                    "fit_status": r.fit_status,
                    "tier": r.tier.value,
                    "h2_route": r.h2_route or "",
                    "twas_z": _fmt(r.twas_z),
                    "twas_p": _fmt(r.twas_p),
                    "gw_bh_pass": _fmt(r.gw_bh_pass),
                    "selective_bh_pass": _fmt(r.selective_bh_pass),
                    "pip": _fmt(r.pip),
                    "f_stat": _fmt(r.f_stat),
                    "pp_h4": _fmt(r.pp_h4),
                    "ld_eps_g": _fmt(r.ld_eps_g),
                    "primary_cone_discordance": str(r.primary_cone_discordance),
                    "glassy_ld_jamming": str(r.glassy_ld_jamming),
                    "has_h3_evidence": str(r.has_h3_evidence),
                    "sector_certificate": r.sector_certificate,
                })

        # DEVIATIONS.md (actual deviations separated from run_log)
        dev_path = out / "DEVIATIONS.md"
        dev_lines = [
            f"# {study_name} — Deviations & Run Log (v{package_version})",
            "",
            "## Deviations",
        ]
        if deviations:
            dev_lines.extend(f"- {d}" for d in deviations)
        else:
            dev_lines.append("- None recorded.")
        dev_lines.extend(["", "## Informational Run Log"])
        if run_log:
            dev_lines.extend(f"- {l}" for l in run_log)
        else:
            dev_lines.append("- Standard pipeline execution.")
        dev_path.write_text("\n".join(dev_lines) + "\n", encoding="utf-8")

        # MASTER_summary.txt
        summary_path = out / "MASTER_summary.txt"
        h2_genes = [r.gene_id for r in records if r.tier == LedgerTier.H2_FINEMAP_COLOC]
        sum_lines = [
            f"=== {study_name} MASTER SUMMARY (enter_twas v{package_version}) ===",
            f"Standing Runtime Invariant: BAR_INCREMENT = {BAR_INCREMENT} | bot_MISS != 0.0",
            f"Config SHA256: {self.config_sha256()}",
            f"Counts: H0={tier_counts['H0']} | H1={tier_counts['H1']} | H2={tier_counts['H2']} | H3_Flagged={tier_counts['H3_FLAGGED']}",
            f"Genes Meeting Prespecified H2 Evidence Criteria: {', '.join(h2_genes) if h2_genes else 'None'}",
        ]
        summary_path.write_text("\n".join(sum_lines) + "\n", encoding="utf-8")

        # Separate non-deterministic run_meta.json (timestamps live here, not in ledger.json)
        meta_path = out / "run_meta.json"
        meta_path.write_text(
            json.dumps(
                {
                    "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                    "package_version": package_version,
                    "config_sha256": self.config_sha256(),
                },
                indent=2,
                allow_nan=False,
            ),
            encoding="utf-8",
        )

        # Deterministic cache_manifest.json hashing ledger outputs + external caches
        manifest_files: Dict[str, Dict[str, Any]] = {}
        for p in sorted([ledger_json_path, csv_path, dev_path, summary_path]):
            manifest_files[p.name] = {"sha256": self.sha256_file(p), "bytes": p.stat().st_size}
        for cp in cache_paths:
            cpath = Path(cp)
            if cpath.exists():
                manifest_files[cpath.name] = {"sha256": self.sha256_file(cpath), "bytes": cpath.stat().st_size}
        manifest_path = out / "cache_manifest.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "study_name": study_name,
                    "package_version": package_version,
                    "config_sha256": self.config_sha256(),
                    "files": manifest_files,
                },
                indent=2,
                sort_keys=True,
                allow_nan=False,
            ),
            encoding="utf-8",
        )

        return {
            "ledger_json": str(ledger_json_path),
            "ledger_genes_csv": str(csv_path),
            "deviations_md": str(dev_path),
            "master_summary_txt": str(summary_path),
            "run_meta_json": str(meta_path),
            "cache_manifest_json": str(manifest_path),
        }
