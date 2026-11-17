"""Lifecycle-resolved SDR rows -> SwapLeg, keeping USD SOFR vanilla swaps."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timezone
from typing import Any, Optional
from zoneinfo import ZoneInfo

import pandas as pd

from flow_radar.dv01.base import Dv01Provider
from flow_radar.models import SwapLeg

NEW_YORK = ZoneInfo("America/New_York")

# DTCC / CFTC column names vary slightly across vintages; accept aliases.
_NOTIONAL_COLS = ["Notional amount-Leg 1", "Notional Amount 1", "Notional amount 1"]
# Leg 1 first; some fixed/float swaps report leg 1 floating and the fixed rate on leg 2.
_RATE_COLS = ["Fixed rate-Leg 1", "Fixed Rate 1", "Fixed rate 1", "Fixed rate-Leg 2", "Fixed Rate 2", "Fixed rate 2"]
_EFFECTIVE_COLS = ["Effective Date", "Effective date", "Effective Date 1"]
_EXPIRATION_COLS = ["Expiration Date", "Expiration date", "Expiration Date 1"]
_UNDERLIER_COLS = [
    "UPI Underlier Name",
    "Underlier ID-Leg 1",
    "Underlier ID 1",
    "Underlying identification",
    "Product name",
]
_CURRENCY_COLS = ["Notional currency-Leg 1", "Notional Currency 1", "Notional currency 1"]
_PACKAGE_INDICATOR_COLS = ["Package indicator", "Package Indicator"]
_PACKAGE_PRICE_COLS = ["Package transaction price", "Package Transaction Price"]
_PACKAGE_PRICE_NOTATION_COLS = ["Package transaction price notation"]
_PACKAGE_SPREAD_COLS = ["Package transaction spread"]
_PACKAGE_SPREAD_NOTATION_COLS = ["Package transaction spread notation"]
_OTHER_TYPE_COLS = ["Other payment type"]
_OTHER_AMOUNT_COLS = ["Other payment amount"]
_CLEARED_COLS = ["Cleared"]
_BLOCK_COLS = ["Block trade election indicator"]
_PLATFORM_COLS = ["Platform identifier"]

BENCHMARK_TENORS = {"1y", "2y", "3y", "4y", "5y", "7y", "10y", "12y", "15y", "20y", "30y"}

# Plain USD SOFR fixed/float OIS — exclude basis ("vs"), term, averages, ISR.
_VANILLA_SOFR_RE = re.compile(r"^USD[- ]SOFR(?:[- ]OIS)?(?:[- ]COMPOUND)?$", re.I)
_USD_RE = re.compile(r"^USD$|US DOLLAR", re.I)

# After converting DTCC decimal -> percent.
_RATE_PCT_MIN = -5.0
_RATE_PCT_MAX = 15.0

_YEAR_SNAP_DAYS = 21
_SPOT_DAYS = 7
_DAYS_PER_YEAR = 365.25
_DAYS_PER_MONTH = _DAYS_PER_YEAR / 12


@dataclass
class NormalizeResult:
    legs: list[SwapLeg]
    rejects: dict[str, int] = field(default_factory=dict)
    rows_seen: int = 0

    @property
    def reject_total(self) -> int:
        return sum(self.rejects.values())


def _first(row: pd.Series, cols: list[str]) -> Any:
    for col in cols:
        if col in row.index:
            val = row[col]
            if val is not None and not (isinstance(val, float) and math.isnan(val)) and not pd.isna(val):
                if str(val).strip() != "":
                    return val
    return None


def _text(row: pd.Series, cols: list[str]) -> Optional[str]:
    val = _first(row, cols)
    return None if val is None else str(val).strip()


def _parse_timestamp(value: Any) -> Optional[datetime]:
    if value is None:
        return None
    ts = pd.to_datetime(value, utc=True, errors="coerce")
    if pd.isna(ts):
        return None
    return ts.to_pydatetime()


def _parse_date(value: Any) -> Optional[date]:
    if value is None:
        return None
    ts = pd.to_datetime(value, errors="coerce")
    if pd.isna(ts):
        return None
    return ts.date()


def _parse_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return None if isinstance(value, float) and math.isnan(value) else float(value)
    text = str(value).strip().replace(",", "").rstrip("+")
    if not text or text.upper() in {"NAN", "NA", "N/A", "NULL"}:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _parse_notation(value: Any) -> Optional[int]:
    num = _parse_float(value)
    if num is None or num != int(num):
        return None
    return int(num)


def _truthy(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes", "y", "t"}


def _is_capped(value: Any) -> bool:
    return value is not None and str(value).strip().endswith("+")


def _is_vanilla_sofr(underlier: str) -> bool:
    if " vs " in underlier.lower():
        return False
    return bool(_VANILLA_SOFR_RE.match(underlier.strip()))


def _normalize_rate_pct(raw: Optional[float]) -> tuple[Optional[float], Optional[str]]:
    if raw is None:
        return None, "missing_fixed_rate"
    rate = float(raw)
    if abs(rate) < 1.0:
        rate *= 100.0
    if rate < _RATE_PCT_MIN or rate > _RATE_PCT_MAX:
        return None, "rate_out_of_range"
    return rate, None


def tenor_from_days(days: int) -> tuple[float, str]:
    """(tenor_years, label): whole years within 21 days snap, short odd tenors in months."""
    years = days / _DAYS_PER_YEAR
    whole = round(years)
    if 1 <= whole <= 50 and abs(days - whole * _DAYS_PER_YEAR) <= _YEAR_SNAP_DAYS:
        return float(whole), f"{whole}y"
    if years < 2:
        return years, f"{max(1, round(days / _DAYS_PER_MONTH))}m"
    return years, f"{years:.1f}y"


def _upfront(row: pd.Series) -> tuple[Optional[str], Optional[float]]:
    kinds = _text(row, _OTHER_TYPE_COLS)
    if kinds is None:
        return None, None
    parts = [k.strip().upper() for k in kinds.split(";")]
    if "UFRO" not in parts:
        return None, None
    amounts = (_text(row, _OTHER_AMOUNT_COLS) or "").split(";")
    total = 0.0
    for kind, amount in zip(parts, amounts + [""] * (len(parts) - len(amounts))):
        if kind != "UFRO":
            continue
        val = _parse_float(amount)
        if val is None:
            return "UFRO", None
        total += val
    return "UFRO", total


def _is_placeholder(value: str) -> bool:
    digits = [c for c in value if c.isdigit()]
    return len(digits) >= 5 and set(digits) == {"9"}


def _package_key(row: pd.Series, event_ts: datetime) -> Optional[str]:
    """Link legs of the same SDR package; None if not a package print."""
    if not _truthy(_first(row, _PACKAGE_INDICATOR_COLS)):
        return None
    price = _first(row, _PACKAGE_PRICE_COLS)
    # all-9s is the CFTC "unknown" placeholder: shared by unrelated packages, so not a link
    if price is not None and not _is_placeholder(str(price)):
        return f"pkg:{str(price).strip()}"
    # Packaged rows sometimes omit price; keep same-timestamp packaged legs together.
    return f"pkg:noprice:{event_ts.astimezone(timezone.utc).isoformat()}"


def row_to_leg(row: pd.Series) -> tuple[Optional[SwapLeg], Optional[str]]:
    """Return (leg, reject_reason) for one lifecycle-resolved trade row."""
    currency = _text(row, _CURRENCY_COLS)
    if currency is None or not _USD_RE.search(currency):
        return None, "not_usd"
    underlier = _text(row, _UNDERLIER_COLS)
    if underlier is None or not _is_vanilla_sofr(underlier):
        return None, "not_vanilla_sofr"

    event_ts = _parse_timestamp(_first(row, ["first_event_ts", "Event timestamp"]))
    if event_ts is None:
        return None, "missing_timestamp"
    execution_ts = _parse_timestamp(_first(row, ["first_execution_ts", "Execution Timestamp"])) or event_ts

    raw_first = _first(row, ["first_notional"] + _NOTIONAL_COLS)
    raw_current = _first(row, _NOTIONAL_COLS)
    notional = _parse_float(raw_first)
    if notional is None or notional <= 0:
        return None, "missing_notional"
    current = _parse_float(raw_current)
    if current is None:
        current = notional

    effective = _parse_date(_first(row, _EFFECTIVE_COLS))
    expiration = _parse_date(_first(row, _EXPIRATION_COLS))
    if effective is None or expiration is None:
        return None, "missing_tenor"
    trade_day = execution_ts.astimezone(NEW_YORK).date()
    start = max(effective, trade_day)
    days = (expiration - start).days
    if days <= 0:
        return None, "missing_tenor"
    tenor_years, tenor_label = tenor_from_days(days)
    gap = (effective - trade_day).days
    forward_start_years = gap / _DAYS_PER_YEAR if gap > _SPOT_DAYS else 0.0
    if 0 < gap <= _SPOT_DAYS:
        # spot start: measure the tenor from the effective date, as quoted
        tenor_years, tenor_label = tenor_from_days((expiration - effective).days)

    rate, rate_reject = _normalize_rate_pct(_parse_float(_first(row, _RATE_COLS)))
    if rate_reject is not None:
        return None, rate_reject

    upfront_type, upfront_amount = _upfront(row)
    disc = _text(row, ["Dissemination Identifier"])
    leg_key = _text(row, ["leg_key"]) or disc
    if leg_key is None:
        return None, "missing_id"

    terminated = _parse_timestamp(_first(row, ["terminated_ts"]))
    leg = SwapLeg(
        leg_key=leg_key,
        dissemination_id=disc or leg_key,
        original_dissemination_id=_text(row, ["Original Dissemination Identifier"]),
        status=_text(row, ["status"]) or "active",
        action_type=_text(row, ["Action type"]),
        event_type=_text(row, ["Event type"]),
        execution_ts=execution_ts,
        event_ts=event_ts,
        source_file_date=_first(row, ["source_file_date"]),
        terminated_ts=terminated,
        termination_event=_text(row, ["termination_event"]),
        effective_date=effective,
        expiration_date=expiration,
        tenor_years=tenor_years,
        tenor_label=tenor_label,
        forward_start_years=forward_start_years,
        notional=notional,
        current_notional=current,
        notional_capped=_is_capped(raw_first) or _is_capped(raw_current),
        fixed_rate_pct=rate,
        upfront_amount=upfront_amount,
        upfront_type=upfront_type,
        dv01=0.0,
        package_indicator=_truthy(_first(row, _PACKAGE_INDICATOR_COLS)),
        package_price=_parse_float(_first(row, _PACKAGE_PRICE_COLS)),
        package_price_notation=_parse_notation(_first(row, _PACKAGE_PRICE_NOTATION_COLS)),
        package_spread=_parse_float(_first(row, _PACKAGE_SPREAD_COLS)),
        package_spread_notation=_parse_notation(_first(row, _PACKAGE_SPREAD_NOTATION_COLS)),
        cleared=_text(row, _CLEARED_COLS),
        block=_truthy(_first(row, _BLOCK_COLS)),
        platform=_text(row, _PLATFORM_COLS),
        underlier=underlier,
        package_key=_package_key(row, event_ts),
    )
    return leg, None


def normalize_frame(trades: pd.DataFrame, *, dv01: Dv01Provider | None = None) -> NormalizeResult:
    legs: list[SwapLeg] = []
    rejects: Counter[str] = Counter()
    for _, row in trades.iterrows():
        leg, reason = row_to_leg(row)
        if leg is None:
            rejects[reason or "unknown"] += 1
            continue
        if dv01 is not None:
            leg = replace(leg, dv01=dv01.leg_dv01(leg.notional, leg.tenor_years, leg.forward_start_years))
        legs.append(leg)
    return NormalizeResult(legs=legs, rejects=dict(rejects), rows_seen=len(trades))


def is_benchmark_tenor(tenor_label: str) -> bool:
    return tenor_label.lower() in BENCHMARK_TENORS
