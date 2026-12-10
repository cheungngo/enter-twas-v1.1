"""Core epistemic types, strict MissingSentinel arithmetic, ontology cones, and documentary rubrics (v1.0.0)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Final, List, Optional, Sequence, Tuple, Union

import numpy as np

BAR_INCREMENT: Final[int] = 0


class MissingReason(str, Enum):
    MISSING_INSTRUMENT = "MISSING_INSTRUMENT"
    NOT_EVALUATED = "NOT_EVALUATED"
    CONE_DISCORDANCE = "CONE_DISCORDANCE"
    DEGENERATE_GEOMETRY = "DEGENERATE_GEOMETRY"
    INVALID_INPUT = "INVALID_INPUT"
    MISSING_S2O_PRIOR = "MISSING_S2O_PRIOR"
    UNDERPOWERED_REFERENCE = "UNDERPOWERED_REFERENCE"
    DELETION_TRACE_FAILURE = "DELETION_TRACE_FAILURE"
    GLASSY_LD_JAMMING = "GLASSY_LD_JAMMING"
    CAPACITY_REFUSAL = "CAPACITY_REFUSAL"


class LedgerTier(str, Enum):
    H0_NO_EVIDENCE = "H0"
    H1_ASSOCIATION = "H1"
    H2_FINEMAP_COLOC = "H2"
    # Backward-compatible alias for v0.4.0 callers
    H2_CAUSAL_COLOC = "H2"


@dataclass(frozen=True)
class MissingSentinel:
    """Explicit bot_MISS sentinel (bot != 0.0).

    All numeric coercions, arithmetic operations, and truthiness checks raise TypeError
    so missing evidence can never silently pass a branch or coerce to 0.0.
    """

    reason: MissingReason = MissingReason.MISSING_INSTRUMENT
    detail: str = ""

    def _forbid(self, op: str) -> Any:
        raise TypeError(
            f"Forbidden operation '{op}' on {self.reason.value} "
            f"(zero-imputation invariant: bot_MISS != 0.0; detail='{self.detail}')."
        )

    def __float__(self) -> float:
        return self._forbid("float()")

    def __int__(self) -> int:
        return self._forbid("int()")

    def __bool__(self) -> bool:
        return self._forbid("bool()")

    def __add__(self, other: Any) -> Any:
        return self._forbid("+")

    def __radd__(self, other: Any) -> Any:
        return self._forbid("+")

    def __sub__(self, other: Any) -> Any:
        return self._forbid("-")

    def __rsub__(self, other: Any) -> Any:
        return self._forbid("-")

    def __mul__(self, other: Any) -> Any:
        return self._forbid("*")

    def __rmul__(self, other: Any) -> Any:
        return self._forbid("*")

    def __truediv__(self, other: Any) -> Any:
        return self._forbid("/")

    def __rtruediv__(self, other: Any) -> Any:
        return self._forbid("/")

    def __lt__(self, other: Any) -> Any:
        return self._forbid("<")

    def __le__(self, other: Any) -> Any:
        return self._forbid("<=")

    def __gt__(self, other: Any) -> Any:
        return self._forbid(">")

    def __ge__(self, other: Any) -> Any:
        return self._forbid(">=")

    def to_dict(self) -> Dict[str, str]:
        return {"sentinel": self.reason.value, "detail": self.detail}


MaybeFloat = Union[float, MissingSentinel]


def is_missing(val: Any) -> bool:
    if isinstance(val, MissingSentinel) or val is None:
        return True
    if isinstance(val, (float, np.floating)):
        return not math.isfinite(float(val))
    return False


class SentinelArray:
    """1D container preserving explicit MissingSentinel entries alongside finite floats."""

    def __init__(self, values: Sequence[Any]) -> None:
        self._items: List[MaybeFloat] = []
        for v in values:
            if isinstance(v, MissingSentinel):
                self._items.append(v)
            elif v is None or (isinstance(v, (float, np.floating)) and not math.isfinite(float(v))):
                self._items.append(MissingSentinel(MissingReason.MISSING_INSTRUMENT, "non-finite input"))
            else:
                self._items.append(float(v))

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, idx: int) -> MaybeFloat:
        return self._items[idx]

    @property
    def items(self) -> List[MaybeFloat]:
        return list(self._items)

    @property
    def observed_mask(self) -> np.ndarray:
        return np.array([not isinstance(v, MissingSentinel) for v in self._items], dtype=bool)

    @property
    def coverage(self) -> float:
        if not self._items:
            return 0.0
        return float(np.mean(self.observed_mask))

    def observed_values(self) -> np.ndarray:
        vals = [float(v) for v in self._items if not isinstance(v, MissingSentinel)]
        return np.asarray(vals, dtype=float)

    def to_numpy_strict(self) -> np.ndarray:
        if any(isinstance(v, MissingSentinel) for v in self._items):
            raise TypeError("SentinelArray contains MissingSentinel; silent coercion to ndarray is forbidden.")
        return np.asarray([float(v) for v in self._items], dtype=float)


def _norm_tok(s: str) -> str:
    return s.strip().lower().replace("-", "_").replace(" ", "_")


@dataclass(frozen=True)
class BiologicalCone:
    """Ontology-aware biological cone typing (tissue, omic_layer, developmental_stage, endpoint)."""

    tissue: str
    omic_layer: str
    developmental_stage: str = "adult"
    endpoint: str = "disease-liability"
    uberon_id: Optional[str] = None
    cl_id: Optional[str] = None
    hsapdv_id: Optional[str] = None
    spatial_section: Optional[str] = None
    pseudotime_bin: Optional[str] = None

    def canonical_key(self) -> Tuple[str, str, str, str]:
        t = _norm_tok(self.uberon_id or self.tissue)
        c = _norm_tok(self.cl_id or "")
        st = _norm_tok(self.hsapdv_id or self.developmental_stage)
        ep = _norm_tok(self.endpoint)
        return (f"{t}:{c}" if c else t, _norm_tok(self.omic_layer), st, ep)

    def is_compatible_with(self, other: "BiologicalCone", allow_cross_layer: bool = False) -> bool:
        """Check cone compatibility using ontology IDs when available, else normalized strings."""
        t1 = _norm_tok(self.uberon_id or self.tissue)
        t2 = _norm_tok(other.uberon_id or other.tissue)
        st1 = _norm_tok(self.hsapdv_id or self.developmental_stage)
        st2 = _norm_tok(other.hsapdv_id or other.developmental_stage)
        ep1 = _norm_tok(self.endpoint)
        ep2 = _norm_tok(other.endpoint)
        if t1 != t2 or st1 != st2 or ep1 != ep2:
            return False
        if self.cl_id and other.cl_id and _norm_tok(self.cl_id) != _norm_tok(other.cl_id):
            return False
        if not allow_cross_layer and _norm_tok(self.omic_layer) != _norm_tok(other.omic_layer):
            return False
        return True


@dataclass(frozen=True)
class TypedEffect:
    """Typed omic effect bound to a BiologicalCone with shared validity check."""

    gene_id: str
    beta: MaybeFloat
    se: MaybeFloat
    pval: MaybeFloat
    cone: BiologicalCone
    n_obs: Optional[int] = None

    @property
    def is_valid(self) -> bool:
        if is_missing(self.beta) or is_missing(self.se):
            return False
        return float(self.se) > 0.0  # type: ignore[arg-type]

    @property
    def z_score(self) -> MaybeFloat:
        if not self.is_valid:
            return MissingSentinel(MissingReason.INVALID_INPUT, f"{self.gene_id} invalid beta/se")
        return float(self.beta) / float(self.se)  # type: ignore[arg-type]


@dataclass(frozen=True)
class DocumentaryRubric:
    """ISP-Lean four-field documentary rubric separating observation from formal claim."""

    observed_metric: str
    declared_model: str
    refusal_phrase: str
    separation_edge: str

    def to_dict(self) -> Dict[str, str]:
        return {
            "observed_metric": self.observed_metric,
            "declared_model": self.declared_model,
            "refusal_phrase": self.refusal_phrase,
            "separation_edge": self.separation_edge,
        }


@dataclass(frozen=True)
class H3ClinicalEvidence:
    """Orthogonal H3 clinical/pharmacological record (never alters H1/H2 tier)."""

    drug_or_intervention: str
    source: str
    direction: str
    summary: str
    evidence_grade: str = "observational"


@dataclass
class LDBlockInput:
    """Input bundle for a single LD block in Stage 4 fine-mapping."""

    block_id: str
    z_gwas: np.ndarray
    ld_ref: np.ndarray
    grex_weights: np.ndarray
    gene_ids: List[str]
    ld_null_emp: Optional[np.ndarray] = None
    n_ref: Optional[int] = None
    is_binary_trait: bool = False
    case_prevalence: float = 0.50
    gene_cv_r2: Optional[Dict[str, float]] = None
    gene_cv_p: Optional[Dict[str, float]] = None
    cone: Optional[BiologicalCone] = None
