"""Stage 6 I/O: Vectorized Allele Harmonization, Weight/LD Alignment, Sample-Floor & Deletion-Trace Guards (v1.0.0)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm

from .types import MissingReason, MissingSentinel

COMPLEMENT = {"A": "T", "T": "A", "C": "G", "G": "C"}


def _read_table(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    if p.suffix.lower() == ".parquet":
        return pd.read_parquet(p)
    sep = "," if p.suffix.lower() == ".csv" else "\t"
    return pd.read_csv(p, sep=sep)


def _pick_col(df: pd.DataFrame, candidates: Sequence[str], required: bool = True) -> Optional[str]:
    upper_map = {c.upper(): c for c in df.columns}
    for cand in candidates:
        if cand.upper() in upper_map:
            return upper_map[cand.upper()]
    if required:
        raise ValueError(f"Required column not found; expected one of {list(candidates)}, got {list(df.columns)}")
    return None


def load_gwas_sumstats(
    path: str | Path,
    deduplicate: str = "error",
) -> pd.DataFrame:
    """Load GWAS summary statistics preserving N, CHR, BP, EAF and supporting P+sign fallback to Z."""
    df = _read_table(path)
    snp_col = _pick_col(df, ["SNP", "RSID", "VARIANT_ID", "ID"])
    out = pd.DataFrame({"SNP": df[snp_col].astype(str)})

    if deduplicate == "error":
        dups = out["SNP"][out["SNP"].duplicated()].unique().tolist()
        if dups:
            raise ValueError(f"Duplicate SNP IDs detected in GWAS file: {dups[:5]}")
    elif deduplicate == "first":
        df = df.loc[~out["SNP"].duplicated()].reset_index(drop=True)
        out = pd.DataFrame({"SNP": df[snp_col].astype(str)})

    a1_col = _pick_col(df, ["A1", "EFFECT_ALLELE", "ALT"], required=False)
    a2_col = _pick_col(df, ["A2", "OTHER_ALLELE", "REF"], required=False)
    if a1_col and a2_col:
        out["A1"] = df[a1_col].astype(str).str.upper()
        out["A2"] = df[a2_col].astype(str).str.upper()

    z_col = _pick_col(df, ["Z", "ZSCORE", "Z_SCORE"], required=False)
    b_col = _pick_col(df, ["BETA", "B", "EFFECT"], required=False)
    se_col = _pick_col(df, ["SE", "STDERR"], required=False)
    p_col = _pick_col(df, ["P", "PVAL", "P_VALUE"], required=False)

    if z_col:
        out["Z"] = pd.to_numeric(df[z_col], errors="coerce")
    elif b_col and se_col:
        b = pd.to_numeric(df[b_col], errors="coerce")
        se = pd.to_numeric(df[se_col], errors="coerce")
        out["BETA"] = b
        out["SE"] = se
        out["Z"] = np.where(se > 0, b / se, np.nan)
    elif p_col and b_col:
        pv = np.clip(pd.to_numeric(df[p_col], errors="coerce"), 1e-300, 1.0)
        b = pd.to_numeric(df[b_col], errors="coerce")
        out["Z"] = np.sign(b) * norm.isf(pv / 2.0)
    else:
        raise ValueError("GWAS table must supply Z, (BETA, SE), or (P, BETA).")

    for col_name, cands in [
        ("N", ["N", "NEFF", "N_OBS"]),
        ("CHR", ["CHR", "CHROM"]),
        ("BP", ["BP", "POS"]),
        ("EAF", ["EAF", "FRQ", "AF", "MAF"]),
    ]:
        found = _pick_col(df, cands, required=False)
        if found:
            out[col_name] = pd.to_numeric(df[found], errors="coerce")

    return out.loc[np.isfinite(out["Z"])].reset_index(drop=True)


def harmonize_alleles(
    ref_df: pd.DataFrame,
    query_df: pd.DataFrame,
    value_col: str = "Z",
    allow_id_only: bool = False,
    resolve_palindromic_by_eaf: bool = False,
    palindromic_eaf_band: Tuple[float, float] = (0.40, 0.60),
) -> Tuple[List[Any], Dict[str, Any]]:
    """Vectorized merge-based strand-safe allele harmonization (with optional EAF palindromic resolution)."""
    if query_df["SNP"].duplicated().any():
        raise ValueError("Duplicate SNP IDs in query_df; deduplicate explicitly before harmonization.")

    has_alleles = ("A1" in ref_df.columns and "A2" in ref_df.columns and
                   "A1" in query_df.columns and "A2" in query_df.columns)
    if not has_alleles and not allow_id_only:
        raise ValueError(
            "Allele columns (A1, A2) missing in ref_df or query_df; pass allow_id_only=True to opt in."
        )

    q_cols = ["SNP", value_col] + (["A1", "A2"] if has_alleles else [])
    if resolve_palindromic_by_eaf and "EAF" in query_df.columns and "EAF" in ref_df.columns:
        q_cols.append("EAF")
    merged = ref_df.reset_index(drop=True).merge(
        query_df[q_cols], on="SNP", how="left", suffixes=("_ref", "_q")
    )

    stats: Dict[str, Any] = {
        "matched": 0,
        "flipped": 0,
        "ambiguous_dropped": 0,
        "palindromic_eaf_resolved": 0,
        "missing": 0,
        "mode": "strand_safe" if has_alleles else "id_only_opt_in",
    }
    aligned: List[Any] = []
    vals = merged[value_col].to_numpy()
    snps = merged["SNP"].to_numpy()

    if not has_alleles:
        for snp, val in zip(snps, vals):
            if pd.isna(val) or not np.isfinite(float(val)):
                aligned.append(MissingSentinel(MissingReason.MISSING_INSTRUMENT, f"{snp} missing"))
                stats["missing"] += 1
            else:
                aligned.append(float(val))
                stats["matched"] += 1
        return aligned, stats

    ra1 = merged["A1_ref"].astype(str).str.upper().to_numpy()
    ra2 = merged["A2_ref"].astype(str).str.upper().to_numpy()
    qa1 = merged["A1_q"].fillna("").astype(str).str.upper().to_numpy()
    qa2 = merged["A2_q"].fillna("").astype(str).str.upper().to_numpy()
    has_eaf = resolve_palindromic_by_eaf and "EAF_ref" in merged.columns and "EAF_q" in merged.columns
    reaf = merged["EAF_ref"].to_numpy() if has_eaf else None
    qeaf = merged["EAF_q"].to_numpy() if has_eaf else None

    for i in range(len(merged)):
        val = vals[i]
        snp = snps[i]
        if pd.isna(val) or not np.isfinite(float(val)) or not qa1[i]:
            aligned.append(MissingSentinel(MissingReason.MISSING_INSTRUMENT, f"{snp} missing"))
            stats["missing"] += 1
            continue
        fval = float(val)
        pair_ref = {ra1[i], ra2[i]}
        is_pal = pair_ref in ({"A", "T"}, {"C", "G"})
        if is_pal:
            if has_eaf and not pd.isna(reaf[i]) and not pd.isna(qeaf[i]):
                er, eq = float(reaf[i]), float(qeaf[i])
                lo, hi = palindromic_eaf_band
                if (er < lo or er > hi) and (eq < lo or eq > hi):
                    same_side = (er < 0.5 and eq < 0.5) or (er > 0.5 and eq > 0.5)
                    aligned.append(fval if same_side else -fval)
                    stats["palindromic_eaf_resolved"] += 1
                    if not same_side:
                        stats["flipped"] += 1
                    else:
                        stats["matched"] += 1
                    continue
            aligned.append(MissingSentinel(MissingReason.MISSING_INSTRUMENT, f"{snp} palindromic"))
            stats["ambiguous_dropped"] += 1
            continue

        if (qa1[i], qa2[i]) == (ra1[i], ra2[i]) or (
            COMPLEMENT.get(qa1[i]) == ra1[i] and COMPLEMENT.get(qa2[i]) == ra2[i]
        ):
            aligned.append(fval)
            stats["matched"] += 1
        elif (qa1[i], qa2[i]) == (ra2[i], ra1[i]) or (
            COMPLEMENT.get(qa1[i]) == ra2[i] and COMPLEMENT.get(qa2[i]) == ra1[i]
        ):
            aligned.append(-fval)
            stats["flipped"] += 1
        else:
            aligned.append(MissingSentinel(MissingReason.MISSING_INSTRUMENT, f"{snp} allele mismatch"))
            stats["missing"] += 1

    return aligned, stats


def harmonize_weights(
    ref_df: pd.DataFrame,
    weights_df: pd.DataFrame,
    weight_col: str = "WEIGHT",
    allow_id_only: bool = False,
) -> Tuple[List[Any], Dict[str, Any]]:
    """Align cis-eQTL weights onto the same canonical reference allele frame as GWAS & LD."""
    return harmonize_alleles(ref_df, weights_df, value_col=weight_col, allow_id_only=allow_id_only)


def load_s2o_priors(
    path: str | Path,
    snp_order: Sequence[str],
    score_col: str = "S2O_SCORE",
    deduplicate: str = "error",
) -> List[Any]:
    """Load Borzoi/AlphaGenome S2O priors with strict duplicate-SNP rejection (bot != 0.0)."""
    df = _read_table(path)
    snp_col = _pick_col(df, ["SNP", "RSID", "VARIANT_ID", "ID"])
    sc_col = _pick_col(df, [score_col, "BORZOI_SCORE", "ALPHAGENOME_SCORE", "SCORE"])
    snps_s = df[snp_col].astype(str)
    if deduplicate == "error" and snps_s.duplicated().any():
        raise ValueError(f"Duplicate SNPs in S2O prior file: {snps_s[snps_s.duplicated()].tolist()[:5]}")
    lut = dict(zip(snps_s, pd.to_numeric(df[sc_col], errors="coerce")))
    out: List[Any] = []
    for snp in snp_order:
        val = lut.get(str(snp), np.nan)
        if np.isfinite(val):
            out.append(float(val))
        else:
            out.append(MissingSentinel(MissingReason.MISSING_S2O_PRIOR, f"{snp} lacks S2O prior"))
    return out


def load_ld_matrix(
    path: str | Path,
    expected_snps: Optional[Sequence[str]] = None,
    npz_key: Optional[str] = None,
) -> np.ndarray:
    """Load square LD correlation matrix verifying finiteness, unit diagonal, [-1, 1] range & SNP count."""
    p = Path(path)
    if p.suffix.lower() == ".npy":
        mat = np.load(p)
    elif p.suffix.lower() == ".npz":
        z = np.load(p)
        if npz_key is not None:
            mat = z[npz_key]
        elif len(z.files) == 1:
            mat = z[z.files[0]]
        else:
            raise ValueError(f"Ambiguous multi-array .npz ({z.files}); specify npz_key explicitly.")
    else:
        mat = np.loadtxt(p)
    mat = np.asarray(mat, dtype=float)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(f"Expected square LD matrix, got shape {mat.shape}")
    if not np.all(np.isfinite(mat)):
        raise ValueError("LD matrix contains non-finite values.")
    if float(np.max(np.abs(np.diag(mat) - 1.0))) > 1e-2:
        raise ValueError("LD correlation matrix must have unit diagonal (within 1e-2).")
    if float(np.min(mat)) < -1.001 or float(np.max(mat)) > 1.001:
        raise ValueError("LD correlation matrix entries must lie within [-1, 1].")
    if expected_snps is not None and mat.shape[0] != len(expected_snps):
        raise ValueError(f"LD matrix dim {mat.shape[0]} != len(expected_snps)={len(expected_snps)}.")
    return 0.5 * (mat + mat.T)


def check_sample_complexity(n_ref: int, m_eff: float, min_ratio: float = 5.0) -> Tuple[bool, Optional[MissingSentinel]]:
    """OpenAI Family 140 Gaussian regression sample-complexity floor."""
    if float(n_ref) < min_ratio * max(m_eff, 1.0):
        return False, MissingSentinel(
            MissingReason.UNDERPOWERED_REFERENCE,
            f"n_ref={n_ref} < {min_ratio} * m_eff={m_eff:.1f} (Family 140 sample floor)",
        )
    return True, None


def check_deletion_trace_overlap(
    n_observed: int,
    n_total: int,
    min_overlap: float = 0.50,
) -> Tuple[bool, Optional[MissingSentinel]]:
    """OpenAI Family 122 deletion-trace reconstruction threshold for missing GWAS/LD SNP overlap."""
    cov = n_observed / max(n_total, 1)
    if cov < min_overlap:
        return False, MissingSentinel(
            MissingReason.DELETION_TRACE_FAILURE,
            f"SNP overlap {n_observed}/{n_total} ({cov:.2%}) < {min_overlap:.0%} reconstruction floor",
        )
    return True, None
