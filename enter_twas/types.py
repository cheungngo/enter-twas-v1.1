"""Core typestate primitives, biological cones, sentinel arrays, and H1/H2/H3 runtime invariants.

Implements Dual-Ledger-DM-Capacity-A, Dual-Ledger-Selector-Quarantine-A, En09-B,
and Pos-Split-A cone typing. Standing runtime invariant: BAR_INCREMENT = 0.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union
import math
import numpy as np


BAR_INCREMENT: int = 0  # Standing runtime invariant: observational calls never auto-promote.


class LedgerTier(str, Enum):
    """Three-tier evidentiary rule lattice (H1 / H2 / H3)."""

    H1_ASSOCIATION = "H1"      # Screening, TWAS Z, MAGMA, STRING proximity, L1000 reversal
    H2_CAUSAL_COLOC = "H2"     # Prespecified H2 evidence criteria (F>=10, fitted PIP, LD & cone pass)
    H3_CLINICAL_SAFETY = "H3"  # Orthogonal clinical / FAERS / NMA safety evidence


class MissingReason(str, Enum):
    """Explicit sentinel codes preventing silent NaN -> 0.0 coercion."""

    MISSING_INSTRUMENT = "MISSING_INSTRUMENT"
    MISSING_LD = "MISSING_LD"
    MISSING_S2O_PRIOR = "MISSING_S2O_PRIOR"
    CONE_DISCORDANCE = "CONE_DISCORDANCE"
    ILL_CONDITIONED_LD = "ILL_CONDITIONED_LD"
    MISSING_ANCESTRY = "MISSING_ANCESTRY"
    NOT_EVALUATED = "NOT_EVALUATED"
    DEGENERATE_GEOMETRY = "DEGENERATE_GEOMETRY"
    INVALID_INPUT = "INVALID_INPUT"


@dataclass(frozen=True)
class MissingSentinel:
    """Lifted bottom element (bot != 0.0) in R_bot = R U {bot}.

    Any numeric coercion raises TypeError unless explicitly handled via
    observed-support aggregation that reports coverage fraction c in [0, 1].
    """

    reason: MissingReason
    detail: str = ""

    def __float__(self) -> float:
        raise TypeError(
            f"Cannot coerce {self.reason.value} to float (zero-imputation lock: bot != 0.0)."
        )

    def __int__(self) -> int:
        raise TypeError(
            f"Cannot coerce {self.reason.value} to int (zero-imputation lock: bot != 0.0)."
        )

    def __add__(self, other: Any) -> "MissingSentinel":
        return self

    def __radd__(self, other: Any) -> "MissingSentinel":
        return self

    def __mul__(self, other: Any) -> "MissingSentinel":
        return self

    def __rmul__(self, other: Any) -> "MissingSentinel":
        return self

    def __repr__(self) -> str:
        return f"MissingSentinel({self.reason.value})"


MaybeFloat = Union[float, MissingSentinel]


def is_missing(val: Any) -> bool:
    """Return True if value is a MissingSentinel, None, or non-finite float."""
    if isinstance(val, MissingSentinel) or val is None:
        return True
    if isinstance(val, (int, float, np.floating, np.integer)):
        return not math.isfinite(float(val))
    return False


class SentinelArray:
    """Missingness-safe 1D array over R_bot = R U {bot} preventing silent NaN -> 0.0 casts.

    Every element is either a finite float or a typed MissingSentinel. Reductions
    return (value_or_sentinel, coverage_fraction) so observed support is never hidden.
    """

    def __init__(
        self,
        values: Sequence[Any],
        default_reason: MissingReason = MissingReason.MISSING_INSTRUMENT,
    ) -> None:
        self._items: List[MaybeFloat] = []
        for idx, v in enumerate(values):
            if isinstance(v, MissingSentinel):
                self._items.append(v)
            elif is_missing(v):
                self._items.append(MissingSentinel(default_reason, f"index={idx} non-finite/None"))
            else:
                self._items.append(float(v))

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, idx: int) -> MaybeFloat:
        return self._items[idx]

    def __iter__(self) -> Iterator[MaybeFloat]:
        return iter(self._items)

    @property
    def observed_mask(self) -> np.ndarray:
        return np.array([not isinstance(x, MissingSentinel) for x in self._items], dtype=bool)

    @property
    def coverage(self) -> float:
        if not self._items:
            return 0.0
        return float(np.mean(self.observed_mask))

    def observed_values(self) -> np.ndarray:
        return np.array(
            [float(x) for x in self._items if not isinstance(x, MissingSentinel)],
            dtype=float,
        )

    def lifted_mean(self) -> Tuple[MaybeFloat, float]:
        """Compute mean strictly over observed support; returns (bot, 0.0) if empty."""
        obs = self.observed_values()
        cov = self.coverage
        if len(obs) == 0:
            return MissingSentinel(MissingReason.MISSING_INSTRUMENT, "Empty observed support"), 0.0
        return float(np.mean(obs)), cov

    def lifted_sum(self) -> Tuple[MaybeFloat, float]:
        """Compute sum strictly over observed support; returns (bot, 0.0) if empty."""
        obs = self.observed_values()
        cov = self.coverage
        if len(obs) == 0:
            return MissingSentinel(MissingReason.MISSING_INSTRUMENT, "Empty observed support"), 0.0
        return float(np.sum(obs)), cov

    def to_numpy_strict(self) -> np.ndarray:
        """Convert to float ndarray ONLY if all entries are observed; empty returns empty ndarray."""
        if not self._items:
            return np.array([], dtype=float)
        if self.coverage < 1.0:
            missing_idx = [i for i, x in enumerate(self._items) if isinstance(x, MissingSentinel)]
            raise TypeError(
                f"Refusing to coerce SentinelArray with {len(missing_idx)} missing entries "
                f"(first={self._items[missing_idx[0]]}) into dense float array (bot != 0.0)."
            )
        return self.observed_values()


@dataclass(frozen=True)
class BiologicalCone:
    """Pos-Split-A typed biological domain cone for genomic effect sizes."""

    cell_state: str  # e.g., 'CNS-cortex', 'CNS-astrocyte', 'peripheral-blood', 'pseudotime-early'
    layer: str       # e.g., 'caQTL', 'mQTL', 'sQTL', 'APA', 'isoform', 'eQTL', 'pQTL', 'GWAS'
    stage: str       # e.g., 'fetal', 'adult', 'aged'
    polarity: str    # e.g., 'disease-liability', 'symptom-sleep', 'symptom-mood', 'drug-reversal'

    def compatible_with(self, other: "BiologicalCone", allow_layer_cascade: bool = False) -> bool:
        """Check cone compatibility; layer cascades are allowed only inside BackwardIntertwiner."""
        same_layer = True if allow_layer_cascade else (self.layer == other.layer)
        return (
            self.cell_state == other.cell_state
            and same_layer
            and self.stage == other.stage
            and self.polarity == other.polarity
        )

    def to_tuple(self) -> Tuple[str, str, str, str]:
        return (self.cell_state, self.layer, self.stage, self.polarity)


@dataclass
class TypedEffect:
    """A single estimated genomic effect bound to its cone and evidentiary tier."""

    feature_id: str
    beta: MaybeFloat
    se: MaybeFloat
    pvalue: MaybeFloat
    cone: BiologicalCone
    tier: LedgerTier = LedgerTier.H1_ASSOCIATION
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_valid(self) -> bool:
        """Shared validity rule: finite beta and strictly positive finite SE."""
        if is_missing(self.beta) or is_missing(self.se):
            return False
        return float(self.se) > 0.0  # type: ignore[arg-type]

    @property
    def zscore(self) -> MaybeFloat:
        if not self.is_valid:
            return MissingSentinel(
                MissingReason.MISSING_INSTRUMENT,
                f"{self.feature_id} missing beta or non-positive SE",
            )
        return float(self.beta) / float(self.se)  # type: ignore[arg-type]


@dataclass(frozen=True)
class H3ClinicalEvidence:
    """Orthogonal H3 clinical / pharmacovigilance evidence (never auto-promoted from H1/H2)."""

    gene_id: str
    drug_or_intervention: str
    source: str                 # e.g., 'FAERS', 'NMA', 'RCT'
    safety_gate_passed: bool
    effect_summary: str
    disproportionality_ror: Optional[float] = None
    notes: str = ""
