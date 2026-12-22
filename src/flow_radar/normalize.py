"""Lifecycle-resolved SDR rows -> SwapLeg, keeping USD SOFR vanilla swaps."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timezone
from typing import Any, Mapping, Optional
from zoneinfo import ZoneInfo

import pandas as pd

from flow_radar.dv01.base import Dv01Provider
from flow_radar.models import SwapLeg

NEW_YORK = ZoneInfo("America/New_York")

# DTCC / CFTC column names vary slightly across vintages; accept aliases.
_NOTIONAL_COLS = ["Notional amount-Leg 1", "Notional Amount 1", "Notional amount 1"]
_NOTIONAL_2_COLS = ["Notional amount-Leg 2", "Notional Amount 2", "Notional amount 2"]
# Leg 1 first; some fixed/float swaps report leg 1 floating and the fixed rate on leg 2.
_RATE_LEG1_COLS = ["Fixed rate-Leg 1", "Fixed Rate 1", "Fixed rate 1"]
_RATE_LEG2_COLS = ["Fixed rate-Leg 2", "Fixed Rate 2", "Fixed rate 2"]
_RATE_COLS = _RATE_LEG1_COLS + _RATE_LEG2_COLS
_SPREAD_COLS = ["Spread-Leg 1", "Spread-Leg 2", "Spread 1", "Spread 2"]
_EFFECTIVE_COLS = ["Effective Date", "Effective date", "Effective Date 1"]
_EXPIRATION_COLS = ["Expiration Date", "Expiration date", "Expiration Date 1"]
_UNDERLIER_COLS = [
    "UPI Underlier Name",
    "Underlier ID-Leg 1",
    "Underlier ID 1",
    "Underlying identification",
    "Product name",
]
_UPI_FISN_COLS = ["UPI FISN"]
_CURRENCY_COLS = ["Notional currency-Leg 1", "Notional Currency 1", "Notional currency 1"]
_CURRENCY_2_COLS = ["Notional currency-Leg 2", "Notional Currency 2", "Notional currency 2"]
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
_OPTION_TYPE_COLS = ["Option Type"]
_OPTION_STYLE_COLS = ["Option Style"]
_FIRST_EXERCISE_COLS = ["First exercise date"]
_OPTION_PREMIUM_COLS = ["Option Premium Amount"]
_EMBEDDED_OPTION_COLS = ["Embedded Option type"]
_NOTIONAL_SCHEDULE_COLS = [
    "Notional amount in effect on associated effective date-Leg 1",
    "Notional amount in effect on associated effective date-Leg 2",
]
_FIXED_PAY_FREQ_LEG1_COLS = ["Fixed rate payment frequency period-Leg 1"]
_FIXED_PAY_FREQ_LEG2_COLS = ["Fixed rate payment frequency period-Leg 2"]
_PRIME_BROKERAGE_COLS = ["Prime brokerage transaction indicator"]
_POST_PRICED_COLS = ["Post-priced swap indicator"]

_USED_COLS: tuple[str, ...] = tuple(
    dict.fromkeys(
        [
            *_NOTIONAL_COLS,
            *_NOTIONAL_2_COLS,
            *_RATE_COLS,
            *_SPREAD_COLS,
            *_EFFECTIVE_COLS,
            *_EXPIRATION_COLS,
            *_UNDERLIER_COLS,
            *_UPI_FISN_COLS,
            *_CURRENCY_COLS,
            *_CURRENCY_2_COLS,
            *_PACKAGE_INDICATOR_COLS,
            *_PACKAGE_PRICE_COLS,
            *_PACKAGE_PRICE_NOTATION_COLS,
            *_PACKAGE_SPREAD_COLS,
            *_PACKAGE_SPREAD_NOTATION_COLS,
            *_OTHER_TYPE_COLS,
            *_OTHER_AMOUNT_COLS,
            *_CLEARED_COLS,
            *_BLOCK_COLS,
            *_PLATFORM_COLS,
            *_OPTION_TYPE_COLS,
            *_OPTION_STYLE_COLS,
            *_FIRST_EXERCISE_COLS,
            *_OPTION_PREMIUM_COLS,
            *_EMBEDDED_OPTION_COLS,
            *_NOTIONAL_SCHEDULE_COLS,
            *_FIXED_PAY_FREQ_LEG1_COLS,
            *_FIXED_PAY_FREQ_LEG2_COLS,
            *_PRIME_BROKERAGE_COLS,
            *_POST_PRICED_COLS,
            "first_event_ts",
            "Event timestamp",
            "first_execution_ts",
            "Execution Timestamp",
            "first_notional",
            "Dissemination Identifier",
            "Original Dissemination Identifier",
            "leg_key",
            "status",
            "Action type",
            "Event type",
            "source_file_date",
            "terminated_ts",
            "termination_event",
        ]
    )
)

BENCHMARK_TENORS = {"1y", "2y", "3y", "4y", "5y", "7y", "10y", "12y", "15y", "20y", "30y"}

# Plain USD SOFR fixed/float OIS — exclude basis ("vs"), term, averages, ISR.
_VANILLA_SOFR_RE = re.compile(r"^USD[- ]SOFR(?:[- ]OIS)?(?:[- ]COMPOUND)?$", re.I)
_VANILLA_FISN = {"na/swap ois usd", "na/swap fxd flt usd"}
_USD_RE = re.compile(r"^USD$|US DOLLAR", re.I)

# After converting DTCC decimal -> percent.
_RATE_PCT_MIN = -5.0
_RATE_PCT_MAX = 15.0
_ZERO_COUPON_MIN_YEARS = 1.25
_NOTIONAL_LEG_DIFF_TOL = 0.01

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


def _is_missing(val: Any) -> bool:
    if val is None or val is pd.NA:
        return True
    if isinstance(val, str):
        return val == "" or val.isspace()
    if isinstance(val, float):
        return math.isnan(val)
    if isinstance(val, (int, bool, date, datetime)):
        return False
    return bool(pd.isna(val))


def _first(row: Mapping[str, Any], cols: list[str]) -> Any:
    for col in cols:
        if col in row:
            val = row[col]
            if not _is_missing(val):
                return val
    return None


def _text(row: Mapping[str, Any], cols: list[str]) -> Optional[str]:
    val = _first(row, cols)
    return None if val is None else str(val).strip()


def _parse_timestamp(value: Any) -> Optional[datetime]:
    if _is_missing(value):
        return None
    if isinstance(value, datetime):
        if isinstance(value, pd.Timestamp):
            value = value.to_pydatetime()
        return value.astimezone(timezone.utc) if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
    if isinstance(value, str):
        s = value.strip()
        try:
            dt = datetime.fromisoformat(s)
            return dt.astimezone(timezone.utc) if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    ts = pd.to_datetime(value, utc=True, errors="coerce")
    if pd.isna(ts):
        return None
    return ts.to_pydatetime()


def _parse_date(value: Any) -> Optional[date]:
    if _is_missing(value):
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        s = value.strip()
        if len(s) == 10 and s[4] == "-" and s[7] == "-":
            try:
                return date.fromisoformat(s)
            except ValueError:
                pass
        try:
            return datetime.fromisoformat(s).date()
        except ValueError:
            pass
    ts = pd.to_datetime(value, errors="coerce")
    if pd.isna(ts):
        return None
    return ts.date()


def _parse_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(value) else None
    text = str(value).strip().replace(",", "").rstrip("+")
    if not text or text.upper() in {"NAN", "NA", "N/A", "NULL"}:
        return None
    try:
        num = float(text)
    except ValueError:
        return None
    return num if math.isfinite(num) else None  # "inf" and "1e999" are not quantities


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


def _upfront(row: Mapping[str, Any]) -> tuple[Optional[str], Optional[float]]:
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


def _canonical_number(value: Any) -> Optional[str]:
    num = _parse_float(value)
    if num is None:
        return None
    if num == 0.0:
        num = 0.0
    return f"{num:.10g}"


def _has_nonzero_float_spread(row: Mapping[str, Any]) -> bool:
    for col in _SPREAD_COLS:
        if col in row:
            val = _parse_float(row[col])
            if val is not None and abs(val) > 1e-9:
                return True
    return False


def _is_amortizing(row: Mapping[str, Any]) -> bool:
    for col in _NOTIONAL_SCHEDULE_COLS:
        if col in row:
            raw = row[col]
            if _is_missing(raw):
                continue
            text = str(raw).strip()
            if ";" not in text:
                continue
            vals = {v for part in text.split(";") if (v := _parse_float(part)) is not None}
            if len(vals) > 1:
                return True
    return False


def _is_option_or_cancellable(row: Mapping[str, Any]) -> bool:
    if (
        _text(row, _OPTION_TYPE_COLS) is not None
        or _text(row, _OPTION_STYLE_COLS) is not None
        or _text(row, _FIRST_EXERCISE_COLS) is not None
    ):
        return True
    prem = _parse_float(_first(row, _OPTION_PREMIUM_COLS))
    if prem is not None and prem > 0:
        return True
    embedded = _text(row, _EMBEDDED_OPTION_COLS)
    if embedded is not None and embedded.upper() == "CANC":
        return True
    return False


def _is_zero_coupon(row: Mapping[str, Any], tenor_years: float) -> bool:
    if tenor_years <= _ZERO_COUPON_MIN_YEARS:
        return False
    for cols in (_FIXED_PAY_FREQ_LEG1_COLS, _FIXED_PAY_FREQ_LEG2_COLS):
        freq = _text(row, cols)
        if freq is not None and freq.upper() in {"EXPI", "ADHO"}:
            return True
    return False


def _package_key(row: Mapping[str, Any], execution_ts: datetime) -> Optional[str]:
    """Link legs of the same SDR package; None if not a package print."""
    if not _truthy(_first(row, _PACKAGE_INDICATOR_COLS)):
        return None
    plat = _text(row, _PLATFORM_COLS) or ""
    price = _first(row, _PACKAGE_PRICE_COLS)
    # all-9s is the CFTC "unknown" placeholder: shared by unrelated packages, so not a link
    if price is not None and not _is_placeholder(str(price)):
        canon = _canonical_number(price)
        if canon is not None:
            notation = _parse_notation(_first(row, _PACKAGE_PRICE_NOTATION_COLS))
            return f"pkg:{plat}:p:{notation}:{canon}"
    spread = _first(row, _PACKAGE_SPREAD_COLS)
    if spread is not None and not _is_placeholder(str(spread)):
        canon = _canonical_number(spread)
        if canon is not None:
            notation = _parse_notation(_first(row, _PACKAGE_SPREAD_NOTATION_COLS))
            return f"pkg:{plat}:s:{notation}:{canon}"
    # Packaged rows occasionally omit both price and spread; keep same-execution-time,
    # same-platform packaged legs together.
    return f"pkg:{plat}:noprice:{execution_ts.astimezone(timezone.utc).isoformat()}"


def row_to_leg(row: Mapping[str, Any]) -> tuple[Optional[SwapLeg], Optional[str]]:
    """Return (leg, reject_reason) for one lifecycle-resolved trade row."""
    currency = _text(row, _CURRENCY_COLS)
    if currency is None or not _USD_RE.search(currency):
        return None, "not_usd"
    currency2 = _text(row, _CURRENCY_2_COLS)
    if currency2 is not None and not _USD_RE.search(currency2):
        return None, "not_usd"

    fisn = _text(row, _UPI_FISN_COLS)
    if fisn is not None and fisn.lower() not in _VANILLA_FISN:
        return None, "not_vanilla_sofr"

    underlier = _text(row, _UNDERLIER_COLS)
    if underlier is None or not _is_vanilla_sofr(underlier):
        return None, "not_vanilla_sofr"

    if _is_option_or_cancellable(row):
        return None, "option_or_cancellable"

    if _has_nonzero_float_spread(row):
        return None, "nonzero_float_spread"

    if _is_amortizing(row):
        return None, "amortizing"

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
    capped = _is_capped(raw_first) or _is_capped(raw_current)

    raw_n2 = _first(row, _NOTIONAL_2_COLS)
    notional2 = _parse_float(raw_n2)
    if (
        notional2 is not None
        and notional2 > 0
        and not capped
        and not _is_capped(raw_n2)
        and abs(current - notional2) / max(current, notional2) > _NOTIONAL_LEG_DIFF_TOL
    ):
        return None, "uneven_leg_notionals"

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

    if _is_zero_coupon(row, tenor_years):
        return None, "zero_coupon"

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
        notional_capped=capped,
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
        package_key=_package_key(row, execution_ts),
        embedded_option_type=_text(row, _EMBEDDED_OPTION_COLS),
        prime_brokerage=_truthy(_first(row, _PRIME_BROKERAGE_COLS)),
        post_priced=_truthy(_first(row, _POST_PRICED_COLS)),
    )
    return leg, None


def normalize_frame(trades: pd.DataFrame, *, dv01: Dv01Provider | None = None) -> NormalizeResult:
    n_rows = len(trades)
    if n_rows == 0:
        return NormalizeResult(legs=[], rejects={}, rows_seen=0)
    legs: list[SwapLeg] = []
    rejects: Counter[str] = Counter()
    present = [c for c in _USED_COLS if c in trades.columns]
    if present:
        cols = [trades[c].tolist() for c in present]
        row_iter = (dict(zip(present, vals)) for vals in zip(*cols))
    else:
        row_iter = ({} for _ in range(n_rows))
    for row in row_iter:
        leg, reason = row_to_leg(row)
        if leg is None:
            rejects[reason or "unknown"] += 1
            continue
        if dv01 is not None:
            leg = replace(leg, dv01=dv01.leg_dv01(leg.notional, leg.tenor_years, leg.forward_start_years))
        legs.append(leg)
    return NormalizeResult(legs=legs, rejects=dict(rejects), rows_seen=n_rows)


def is_benchmark_tenor(tenor_label: str) -> bool:
    return tenor_label.lower() in BENCHMARK_TENORS
