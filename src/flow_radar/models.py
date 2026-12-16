from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from enum import Enum
from typing import Optional


class StructureType(str, Enum):
    OUTRIGHT = "outright"
    SPREAD = "spread"
    CURVE = "curve"
    FLY = "fly"
    UNMATCHED = "unmatched"


class Confidence(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class LevelSource(str, Enum):
    PACKAGE_PRICE = "package_price"
    PACKAGE_SPREAD = "package_spread"
    PACKAGE_SPREAD_PERCENT = "package_spread_percent"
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
    package_legs: Optional[int] = None  # legs in this leg's SDR package; None if not a package
    package_id: Optional[str] = None    # identity of that package; None if not a package
    compression: bool = False           # True for >20-leg dumps or seasoned book consolidations
    embedded_option_type: Optional[str] = None
    prime_brokerage: bool = False
    post_priced: bool = False

    @property
    def notional_mm(self) -> float:
        return self.notional / 1_000_000.0

    @property
    def has_upfront(self) -> bool:
        return self.upfront_type is not None or self.package_price_notation == 1


@dataclass(frozen=True)
class StructureHit:
    structure_key: str                 # sha1 of the sorted leg keys, first 16 hex chars
    structure_type: StructureType
    label: str
    tenors: tuple[str, ...]
    size_mm: float                     # outright/spread: notional; curve: short leg; fly: shorter wing
    dv01: float                        # USD per bp of the leg that defines size_mm
    meaningful: bool
    level: Optional[float]
    level_source: LevelSource
    raw_package_value: Optional[float]
    package_agrees: Optional[bool]
    confidence: Confidence
    legs: tuple[SwapLeg, ...]          # ascending end-maturity order
    execution_ts: datetime
    event_ts: datetime
    status: str = "active"
    swap_spread: bool = False
    spread_kind: Optional[str] = None  # "hl"|"mms"|"invoice"|"box"|"other"|"candidate_mms"|"candidate_invoice"
    spread_ref: Optional[str] = None   # e.g. "10y HL", "10y MMS (Nov36)", "TYH7 Invoice"
    capped: bool = False

    @property
    def leg_keys(self) -> tuple[str, ...]:
        return tuple(leg.leg_key for leg in self.legs)

    @property
    def leg_ids(self) -> tuple[str, ...]:
        return self.leg_keys
