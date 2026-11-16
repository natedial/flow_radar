from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

import pandas as pd

from flow_radar.models import SwapLeg

# DTCC / CFTC PPD column names vary slightly across vintages; accept aliases.
_TIMESTAMP_COLS = [
    "Dissemination Timestamp",
    "Dissemination timestamp",
    "Event timestamp",
]
_NOTIONAL_COLS = [
    "Notional amount-Leg 1",
    "Notional Amount 1",
    "Notional amount 1",
]
_RATE_COLS = [
    "Fixed rate-Leg 1",
    "Fixed Rate 1",
    "Fixed rate 1",
]
_EFFECTIVE_COLS = [
    "Effective Date",
    "Effective date",
    "Effective Date 1",
]
_EXPIRATION_COLS = [
    "Expiration Date",
    "Expiration date",
    "Expiration Date 1",
]
_UNDERLIER_COLS = [
    "UPI Underlier Name",
    "Underlier ID-Leg 1",
    "Underlier ID 1",
    "Underlying identification",
    "Product name",
]
_EVENT_COLS = ["Event Type", "Event type", "Action type"]
_CURRENCY_COLS = [
    "Notional currency-Leg 1",
    "Notional Currency 1",
    "Notional currency 1",
]
_DISC_ID_COLS = ["Dissemination Identifier", "Dissemination ID", "DISSEMINATION_ID"]
_PACKAGE_INDICATOR_COLS = ["Package indicator", "Package Indicator"]
_PACKAGE_PRICE_COLS = [
    "Package transaction price",
    "Package Transaction Price",
]

BENCHMARK_TENORS = {
    "1y",
    "2y",
    "3y",
    "4y",
    "5y",
    "7y",
    "10y",
    "12y",
    "15y",
    "20y",
    "30y",
}

# Plain USD SOFR fixed/float OIS — exclude basis ("vs"), term, averages, ISR.
_VANILLA_SOFR_RE = re.compile(
    r"^USD[- ]SOFR(?:[- ]OIS)?(?:[- ]COMPOUND)?$",
    re.I,
)
_USD_RE = re.compile(r"^USD$|US DOLLAR", re.I)

# After converting DTCC decimal → percent.
_RATE_PCT_MIN = -5.0
_RATE_PCT_MAX = 15.0

# Drop seasoned/backdated prints whose effective is more than this many
# calendar days before the event. Spot (T+2) and forward starts are kept.
DEFAULT_MAX_SEASONED_DAYS = 14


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
        if col in row.index and pd.notna(row[col]) and str(row[col]).strip() != "":
            return row[col]
    return None


def _parse_timestamp(value: Any) -> Optional[datetime]:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    ts = pd.to_datetime(value, utc=True, errors="coerce")
    if pd.isna(ts):
        return None
    return ts.to_pydatetime()


def _parse_float(value: Any) -> Optional[float]:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace(",", "")
    if not text or text.upper() in {"NAN", "NA", "N/A", "NULL"}:
        return None
    text = text.rstrip("+")
    try:
        return float(text)
    except ValueError:
        return None


def _tenor_from_dates(effective: Any, expiration: Any) -> Optional[tuple[float, str, bool]]:
    """Return (years, label, is_benchmark)."""
    eff = pd.to_datetime(effective, errors="coerce")
    exp = pd.to_datetime(expiration, errors="coerce")
    if pd.isna(eff) or pd.isna(exp):
        return None
    days = (exp - eff).days
    if days <= 0:
        return None
    years = days / 365.25
    benchmarks = [1, 2, 3, 4, 5, 7, 10, 12, 15, 20, 30]
    nearest = min(benchmarks, key=lambda y: abs(y - years))
    if abs(nearest - years) / nearest <= 0.08:
        return float(nearest), f"{nearest}y", True
    label = f"{years:.0f}y" if abs(years - round(years)) < 0.1 else f"{years:.1f}y"
    return years, label, False


def _underlier_text(row: pd.Series) -> Optional[str]:
    val = _first(row, _UNDERLIER_COLS)
    if val is None:
        return None
    return str(val).strip()


def _is_vanilla_sofr(underlier: str) -> bool:
    text = underlier.strip()
    if " vs " in text.lower():
        return False
    return bool(_VANILLA_SOFR_RE.match(text))


def _looks_usd(row: pd.Series) -> bool:
    val = _first(row, _CURRENCY_COLS)
    if val is None:
        return False
    return bool(_USD_RE.search(str(val).strip()))


def _is_trad(row: pd.Series) -> bool:
    val = _first(row, _EVENT_COLS)
    if val is None:
        return True
    return str(val).strip().upper() in {"TRAD", "NEWT", "NEW", "TRADE"}


def _pay_fixed_sign(row: pd.Series) -> int:
    for col in row.index:
        name = str(col).lower()
        if "direction" not in name and not ("pay" in name and "receive" in name):
            continue
        val = str(row[col]).strip().upper()
        if val in {"PAYER", "PAY FIXED", "P"} or (
            "PAY" in val and "RECEIVE" not in val
        ):
            return 1
        if val in {"RECEIVER", "RECEIVE FIXED", "R", "REC"} or "RECEIVE" in val:
            return -1
    return 1


def _truthy(value: Any) -> bool:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return False
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    return text in {"true", "1", "yes", "y", "t"}


def _package_key(row: pd.Series, leg_id: str, event_ts: datetime) -> str | None:
    """Link legs that belong to the same SDR package; None if not a package print."""
    if not _truthy(_first(row, _PACKAGE_INDICATOR_COLS)):
        return None
    price = _first(row, _PACKAGE_PRICE_COLS)
    if price is not None:
        return f"pkg:{str(price).strip()}"
    # Packaged rows sometimes omit price; keep same-timestamp packaged legs together
    # without merging into the unlinked pool.
    ts_key = event_ts.astimezone(timezone.utc).isoformat()
    return f"pkg:noprice:{ts_key}"


def _normalize_rate_pct(raw: Optional[float]) -> tuple[Optional[float], Optional[str]]:
    """Return (rate_pct, reject_reason)."""
    if raw is None:
        return None, "missing_fixed_rate"
    rate = float(raw)
    if abs(rate) < 1.0:
        rate *= 100.0
    if rate < _RATE_PCT_MIN or rate > _RATE_PCT_MAX:
        return None, "rate_out_of_range"
    return rate, None


def _is_seasoned(
    effective: Any,
    event_ts: datetime,
    max_days: int = DEFAULT_MAX_SEASONED_DAYS,
) -> bool:
    """True when effective is more than max_days before the event calendar date.

    Spot (T+0..T+2) and forward starts (effective on/after event) are kept.
    """
    eff = pd.to_datetime(effective, errors="coerce")
    if pd.isna(eff):
        return False
    event_day = (
        event_ts.astimezone(timezone.utc).date()
        if event_ts.tzinfo
        else event_ts.date()
    )
    eff_day = pd.Timestamp(eff).date()
    lag_days = (event_day - eff_day).days
    return lag_days > max_days


def row_to_leg(
    row: pd.Series,
    index: int,
    *,
    max_seasoned_days: int = DEFAULT_MAX_SEASONED_DAYS,
) -> tuple[Optional[SwapLeg], Optional[str]]:
    """Return (leg, reject_reason)."""
    if not _is_trad(row):
        return None, "not_trad"
    if not _looks_usd(row):
        return None, "not_usd"

    underlier = _underlier_text(row)
    if underlier is None or not _is_vanilla_sofr(underlier):
        return None, "not_vanilla_sofr"

    ts = _parse_timestamp(_first(row, _TIMESTAMP_COLS))
    if ts is None:
        return None, "missing_timestamp"
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)

    notional = _parse_float(_first(row, _NOTIONAL_COLS))
    if notional is None or notional <= 0:
        return None, "missing_notional"
    notional_mm = notional / 1_000_000.0

    effective = _first(row, _EFFECTIVE_COLS)
    tenor = _tenor_from_dates(effective, _first(row, _EXPIRATION_COLS))
    if tenor is None:
        return None, "missing_tenor"
    tenor_years, tenor_label, _is_bench = tenor

    if _is_seasoned(effective, ts, max_days=max_seasoned_days):
        return None, "seasoned"

    rate, rate_reject = _normalize_rate_pct(_parse_float(_first(row, _RATE_COLS)))
    if rate_reject is not None:
        return None, rate_reject

    disc = _first(row, _DISC_ID_COLS)
    leg_id = str(disc) if disc is not None else f"row-{index}"

    leg = SwapLeg(
        leg_id=leg_id,
        timestamp=ts,
        tenor_years=tenor_years,
        tenor_label=tenor_label,
        notional_mm=notional_mm,
        fixed_rate=rate,
        pay_fixed_sign=_pay_fixed_sign(row),
        package_key=_package_key(row, leg_id, ts),
        raw={str(k): (None if pd.isna(v) else v) for k, v in row.items()},
    )
    return leg, None


def normalize_frame(
    df: pd.DataFrame,
    *,
    max_seasoned_days: int = DEFAULT_MAX_SEASONED_DAYS,
) -> NormalizeResult:
    legs: list[SwapLeg] = []
    rejects: Counter[str] = Counter()
    for i, (_, row) in enumerate(df.iterrows()):
        leg, reason = row_to_leg(row, i, max_seasoned_days=max_seasoned_days)
        if leg is None:
            rejects[reason or "unknown"] += 1
        else:
            legs.append(leg)
    return NormalizeResult(
        legs=legs,
        rejects=dict(rejects),
        rows_seen=len(df),
    )


def is_benchmark_tenor(tenor_label: str) -> bool:
    return tenor_label.lower() in BENCHMARK_TENORS
