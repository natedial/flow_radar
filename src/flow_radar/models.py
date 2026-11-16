from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional


class StructureType(str, Enum):
    OUTRIGHT = "outright"
    SPREAD = "spread"
    FLY = "fly"
    UNMATCHED = "unmatched"


class Confidence(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


@dataclass(frozen=True)
class SwapLeg:
    """Normalized single USD SOFR IRS print."""

    leg_id: str
    timestamp: datetime
    tenor_years: float
    tenor_label: str  # e.g. "10y"
    notional_mm: float
    fixed_rate: Optional[float]  # percent, e.g. 4.07
    # +1 = pay fixed, -1 = receive fixed (from reporting convention)
    pay_fixed_sign: int
    # SDR package linkage (Package indicator + transaction price); None if outright print
    package_key: str | None = None
    raw: dict = field(default_factory=dict, compare=False, hash=False)

    @property
    def signed_notional_mm(self) -> float:
        return self.pay_fixed_sign * self.notional_mm


@dataclass(frozen=True)
class StructureHit:
    structure_type: StructureType
    label: str
    tenors: tuple[str, ...]
    size_mm: float
    level: Optional[float]
    confidence: Confidence
    legs: tuple[SwapLeg, ...]
    timestamp: datetime

    @property
    def leg_ids(self) -> tuple[str, ...]:
        return tuple(leg.leg_id for leg in self.legs)
