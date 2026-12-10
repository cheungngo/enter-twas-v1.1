"""Real-world genomics I/O adapters for Enter-TWAS (GWAS, xQTL, S2O priors, LD, CGR-v2).

Supports tabular TSV/CSV/Parquet summary statistics (GWAS, OTTERS/EXPRESSO/SAIGE-QTL,
Borzoi/AlphaGenome S2O variant scores) and LD matrices (.npy/.npz/.tsv.gz), with
strict allele harmonization and explicit MissingSentinel handling (bot != 0.0).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd

from .types import MissingReason, MissingSentinel


COMPLEMENT = {"A": "T", "T": "A", "C": "G", "G": "C"}


def _pick_col(df: pd.DataFrame, candidates: Sequence[str], required: bool = True) -> Optional[str]:
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    if required:
        raise ValueError(f"Missing required column; expected one of {list(candidates)}, got {list(df.columns)}")
    return None


def _read_table(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    if p.suffix.lower() == ".parquet":
        return pd.read_parquet(p)
    sep = "," if p.suffix.lower() == ".csv" else "\t"
    return pd.read_csv(p, sep=sep, low_memory=False)


def load_gwas_sumstats(path: str | Path) -> pd.DataFrame:
    """Load GWAS summary statistics and compute Z-scores if only BETA/SE are present."""
    df = _read_table(path).copy()
    snp_col = _pick_col(df, ["SNP", "RSID", "VARIANT_ID", "ID"])
    a1_col = _pick_col(df, ["A1", "EFFECT_ALLELE", "ALT"], required=False)
    a2_col = _pick_col(df, ["A2", "OTHER_ALLELE", "REF"], required=False)
    z_col = _pick_col(df, ["Z", "ZSCORE", "Z_SCORE"], required=False)
    beta_col = _pick_col(df, ["BETA", "EFFECT", "LOG_OR"], required=False)
    se_col = _pick_col(df, ["SE", "STDERR"], required=False)

    out = pd.DataFrame({"SNP": df[snp_col].astype(str)})
    if a1_col:
        out["A1"] = df[a1_col].astype(str).str.upper()
    if a2_col:
        out["A2"] = df[a2_col].astype(str).str.upper()
    if z_col:
        out["Z"] = pd.to_numeric(df[z_col], errors="coerce")
    elif beta_col and se_col:
        beta = pd.to_numeric(df[beta_col], errors="coerce")
        se = pd.to_numeric(df[se_col], errors="coerce").replace(0.0, np.nan)
        out["Z"] = beta / se
    else:
        raise ValueError("GWAS table must include Z or both BETA and SE columns.")
    return out.dropna(subset=["SNP", "Z"]).drop_duplicates("SNP")


def harmonize_alleles(
    ref_snps: pd.DataFrame,
    query_df: pd.DataFrame,
    value_col: str = "Z",
) -> Tuple[List[object], Dict[str, int]]:
    """Harmonize query summary stats to reference SNP order & alleles (drop strand-ambiguous).

    Returns (aligned_values_with_MissingSentinel, stats_dict). Unmatched or palindromic
    SNPs become MissingSentinel(MISSING_INSTRUMENT) rather than 0.0.
    """
    q_map = query_df.set_index("SNP")
    aligned: List[object] = []
    stats = {"matched": 0, "flipped": 0, "ambiguous_dropped": 0, "missing": 0}

    has_alleles = {"A1", "A2"}.issubset(ref_snps.columns) and {"A1", "A2"}.issubset(query_df.columns)
    for row in ref_snps.itertuples(index=False):
        snp = str(getattr(row, "SNP"))
        if snp not in q_map.index:
            aligned.append(MissingSentinel(MissingReason.MISSING_INSTRUMENT, f"{snp} absent"))
            stats["missing"] += 1
            continue
        q_row = q_map.loc[snp]
        val = float(q_row[value_col])
        if not np.isfinite(val):
            aligned.append(MissingSentinel(MissingReason.MISSING_INSTRUMENT, f"{snp} non-finite"))
            stats["missing"] += 1
            continue

        if not has_alleles:
            aligned.append(val)
            stats["matched"] += 1
            continue

        ra1, ra2 = str(getattr(row, "A1")).upper(), str(getattr(row, "A2")).upper()
        qa1, qa2 = str(q_row["A1"]).upper(), str(q_row["A2"]).upper()
        # Palindromic A/T or C/G check
        if {ra1, ra2} in ({"A", "T"}, {"C", "G"}):
            aligned.append(MissingSentinel(MissingReason.MISSING_INSTRUMENT, f"{snp} palindromic"))
            stats["ambiguous_dropped"] += 1
            continue
        if (qa1, qa2) == (ra1, ra2) or (
            COMPLEMENT.get(qa1) == ra1 and COMPLEMENT.get(qa2) == ra2
        ):
            aligned.append(val)
            stats["matched"] += 1
        elif (qa1, qa2) == (ra2, ra1) or (
            COMPLEMENT.get(qa1) == ra2 and COMPLEMENT.get(qa2) == ra1
        ):
            aligned.append(-val)
            stats["flipped"] += 1
        else:
            aligned.append(MissingSentinel(MissingReason.MISSING_INSTRUMENT, f"{snp} allele mismatch"))
            stats["missing"] += 1

    return aligned, stats


def load_s2o_priors(
    path: str | Path,
    snp_order: Sequence[str],
    score_col: str = "S2O_SCORE",
) -> List[object]:
    """Load Borzoi/AlphaGenome S2O variant-effect priors aligned to snp_order (bot != 0.0)."""
    df = _read_table(path)
    snp_col = _pick_col(df, ["SNP", "RSID", "VARIANT_ID", "ID"])
    sc_col = _pick_col(df, [score_col, "BORZOI_SCORE", "ALPHAGENOME_SCORE", "SCORE"])
    lut = dict(zip(df[snp_col].astype(str), pd.to_numeric(df[sc_col], errors="coerce")))
    out: List[object] = []
    for snp in snp_order:
        val = lut.get(str(snp), np.nan)
        if np.isfinite(val):
            out.append(float(val))
        else:
            out.append(MissingSentinel(MissingReason.MISSING_S2O_PRIOR, f"{snp} lacks S2O prior"))
    return out


def load_ld_matrix(path: str | Path) -> np.ndarray:
    """Load a square LD correlation matrix from .npy, .npz, or whitespace/tab text."""
    p = Path(path)
    if p.suffix.lower() == ".npy":
        mat = np.load(p)
    elif p.suffix.lower() == ".npz":
        z = np.load(p)
        mat = z[z.files[0]]
    else:
        mat = np.loadtxt(p)
    mat = np.asarray(mat, dtype=float)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(f"Expected square LD matrix, got shape {mat.shape}")
    return 0.5 * (mat + mat.T)
