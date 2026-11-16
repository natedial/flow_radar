from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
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


class LevelSource(str, Enum):
    PACKAGE_PRICE = "package_price"
    PACKAGE_SPREAD = "package_spread"
    LEG_RATES = "leg_rates"
    FIXED_RATE = "fixed_rate"
    UNRECOVERED_UPFRONT = "unrecovered_upfront"
    UNRECOVERED_SIGN = "unrecovered_sign"
    UNRECOVERED = "unrecovered"


@dataclass(frozen=True)
class SwapLeg:
    """One USD SOFR swap as currently reported, with enough detail to re-price it.

    The public SDR file carries no pay/receive side, so neither does this.
    """

    leg_key: str                       # dissemination id of the first report
    dissemination_id: str              # dissemination id of the report the terms came from
    original_dissemination_id: Optional[str]
    status: str                        # "active" | "cancelled"
    action_type: Optional[str]
    event_type: Optional[str]
    execution_ts: datetime             # tz-aware UTC
    event_ts: datetime                 # tz-aware UTC, first report's event time
    source_file_date: date
    terminated_ts: Optional[datetime]
    termination_event: Optional[str]
    effective_date: date
    expiration_date: date
    tenor_years: float
    tenor_label: str
    forward_start_years: float
    notional: float                    # USD, as first traded
    current_notional: float            # USD, latest reported
    notional_capped: bool
    fixed_rate_pct: Optional[float]
    upfront_amount: Optional[float]
    upfront_type: Optional[str]
    dv01: float                        # USD per bp
    package_indicator: bool
    package_price: Optional[float]
    package_price_notation: Optional[int]
    package_spread: Optional[float]
    package_spread_notation: Optional[int]
    cleared: Optional[str]
    block: bool
    platform: Optional[str]
    underlier: str
    package_key: Optional[str] = None

    @property
    def notional_mm(self) -> float:
        return self.notional / 1_000_000.0

    @property
    def has_upfront(self) -> bool:
        return self.upfront_type is not None or self.package_price_notation == 1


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
        return tuple(leg.leg_key for leg in self.legs)
