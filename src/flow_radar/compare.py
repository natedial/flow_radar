"""Compare each structure's traded level with the mid live when it executed.

This is the evidence for a direction call, not the call itself: the output has a
signed edge and no `side`. The store stays side-free too; nothing here writes to it.

Two steps, so a pricing service can replace the first one:

1. `leg_mids` gives every leg a par mid from curve snapshots (`load_mids`).
2. `compare_structures` combines leg mids in LEVEL_CONVENTION and subtracts.

edge_bp = traded level - mid level. In LEVEL_CONVENTION a positive edge means the
trade printed above mid: an outright above mid, a curve steeper than mid, or a
fly with its belly above mid.

What cannot be compared fairly gets a `mid_status` saying why and a null edge,
never an approximation.
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from flow_radar.level import leg_level_bp
from flow_radar.models import StructureType
from flow_radar.store import partition_date

DEFAULT_MAX_AGE = timedelta(minutes=5)
MID_COLUMNS = ("ts", "tenor_years", "mid_pct")

OK = "ok"
NO_LEVEL = "no_level"                      # traded level unrecovered (e.g. an upfront)
NEEDS_TREASURY_MID = "needs_treasury_mid"  # swap spread: a swap curve alone cannot mark it
POST_PRICED = "post_priced"                # priced after execution, so that mid is the wrong one
SEASONED = "seasoned"                      # started before the trade date: not a par swap
FORWARD_START = "forward_start"            # a spot par curve does not quote it
STALE_MID = "stale_mid"                    # no snapshot within max_age before execution
OUTSIDE_CURVE = "outside_curve"            # maturity beyond the quoted tenors
NO_LEG = "no_leg"                          # a leg is missing from the mids or the store

COMPARISON_COLUMNS = (
    "structure_key", "execution_ts", "structure_type", "label", "dv01", "confidence",
    "level", "mid_level", "edge_bp", "mid_ts", "mid_age_s", "mid_status",
)

_DAYS_PER_YEAR = 365.25
# Holiday-adjusted end dates land a few days past the quoted tenor.
_END_TOLERANCE_YEARS = 10 / _DAYS_PER_YEAR
_HAS_ZONE = r"(?:Z|[+-]\d{2}:?\d{2})$"


def load_mids(path: Path) -> pd.DataFrame:
    """Load par SOFR swap curve snapshots (.csv or .parquet) and check them.

    Columns: `ts` (with a time zone), `tenor_years`, `mid_pct` (4.12 means 4.12%).
    Every `ts` must quote the same tenors, so a partial snapshot cannot be
    silently interpolated across a gap.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        df = pd.read_parquet(path)
    elif suffix == ".csv":
        df = pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported mids file format {path.suffix!r}; use .csv or .parquet")
    return validate_mids(df)


def validate_mids(df: pd.DataFrame) -> pd.DataFrame:
    missing = set(MID_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Mids missing required columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("Mids file has no rows")
    ts = df["ts"]
    if pd.api.types.is_datetime64_any_dtype(ts):
        zoned = ts.dt.tz is not None
    else:
        ts = ts.astype(str).str.strip()
        zoned = bool(ts.str.contains(_HAS_ZONE).all())
    if not zoned:
        raise ValueError("Mids `ts` needs a time zone on every row, e.g. 2026-12-11T15:00:00Z")
    out = pd.DataFrame(
        {
            "ts": pd.to_datetime(ts, utc=True, errors="coerce", format="ISO8601"),
            "tenor_years": pd.to_numeric(df["tenor_years"], errors="coerce"),
            "mid_pct": pd.to_numeric(df["mid_pct"], errors="coerce"),
        }
    )
    if out["ts"].isna().any() or not np.isfinite(out[["tenor_years", "mid_pct"]].to_numpy(dtype=float)).all():
        raise ValueError("Mids have blank or unreadable values")
    if (out["tenor_years"] <= 0).any():
        raise ValueError("Mids `tenor_years` must be positive")
    if out["mid_pct"].abs().max() < 0.25:
        raise ValueError("Mids `mid_pct` look like decimals; use percent (4.12, not 0.0412)")
    if out["mid_pct"].abs().max() > 25:
        raise ValueError("Mids `mid_pct` look like basis points; use percent (4.12, not 412)")
    if out.duplicated(["ts", "tenor_years"]).any():
        raise ValueError("Mids quote the same ts and tenor twice")
    if out.groupby("ts").size().nunique() != 1 or (out.groupby("tenor_years").size() != out["ts"].nunique()).any():
        raise ValueError("Every mids snapshot must quote the same tenors")
    return out.sort_values(["ts", "tenor_years"]).reset_index(drop=True)


def leg_mids(legs: pd.DataFrame, mids: pd.DataFrame, *, max_age: timedelta = DEFAULT_MAX_AGE) -> pd.DataFrame:
    """Par mid per leg: the last snapshot at or before its execution, linear in maturity.

    Never looks ahead: a snapshot after the trade may already contain its impact.
    """
    curve = mids.pivot(index="ts", columns="tenor_years", values="mid_pct").sort_index()
    tenors = curve.columns.to_numpy(dtype=float)
    values = curve.to_numpy(dtype=float)
    rows = []
    for leg in legs.itertuples(index=False):
        mid: Optional[float] = None
        mid_ts = pd.NaT
        # exact dates: tenor_years snaps by up to 21 days, worth a bp on a steep front end
        years = (leg.expiration_date - leg.effective_date).days / _DAYS_PER_YEAR
        i = curve.index.searchsorted(leg.execution_ts, side="right") - 1
        if leg.post_priced:
            status = POST_PRICED
        elif leg.effective_date < partition_date(leg.execution_ts):
            status = SEASONED
        elif leg.forward_start_years > 0:
            status = FORWARD_START
        elif not tenors[0] - _END_TOLERANCE_YEARS <= years <= tenors[-1] + _END_TOLERANCE_YEARS:
            status = OUTSIDE_CURVE
        elif i < 0 or leg.execution_ts - curve.index[i] > max_age:
            status = STALE_MID
        else:
            status, mid_ts = OK, curve.index[i]
            mid = float(np.interp(years, tenors, values[i]))
        rows.append((leg.leg_key, mid, mid_ts, status))
    out = pd.DataFrame(rows, columns=["leg_key", "mid_pct", "mid_ts", "mid_status"])
    out["mid_pct"] = out["mid_pct"].astype(float)
    out["mid_ts"] = pd.to_datetime(out["mid_ts"], utc=True)
    return out


def compare_structures(structures: pd.DataFrame, mids_by_leg: pd.DataFrame) -> pd.DataFrame:
    """One row per active structure: traded level, mid level and signed edge, or why there is none.

    `mids_by_leg` has `leg_key`, `mid_pct`, `mid_ts` and `mid_status`, from `leg_mids`
    or from a pricing service. Levels are percent for outrights and bp otherwise,
    as in the store; `edge_bp` is always bp.
    """
    by_leg = {m.leg_key: m for m in mids_by_leg.itertuples(index=False)}
    rows = []
    for s in structures[structures["status"] == "active"].itertuples(index=False):
        mid_level = edge = age = None
        mid_ts = pd.NaT
        found = [by_leg.get(key) for key in s.leg_keys.split("|")]
        stype = StructureType(s.structure_type)
        if stype is StructureType.SPREAD or bool(getattr(s, "swap_spread", False)):
            status = NEEDS_TREASURY_MID
        elif pd.isna(s.level):
            status = NO_LEVEL
        elif any(m is None for m in found):
            status = NO_LEG
        else:
            status = next((m.mid_status for m in found if m.mid_status != OK), OK)
        if status == OK:
            rates = [m.mid_pct for m in found]
            if stype is StructureType.OUTRIGHT:
                mid_level = rates[0]
                edge = (s.level - mid_level) * 100
            else:
                mid_level = leg_level_bp(stype, rates)
                edge = s.level - mid_level
            mid_ts = min(m.mid_ts for m in found)
            age = (s.execution_ts - mid_ts).total_seconds()
        rows.append(
            (s.structure_key, s.execution_ts, s.structure_type, s.label, s.dv01, s.confidence,
             s.level, mid_level, edge, mid_ts, age, status)
        )
    out = pd.DataFrame(rows, columns=list(COMPARISON_COLUMNS))
    for col in ("level", "mid_level", "edge_bp", "mid_age_s"):
        out[col] = out[col].astype(float)
    for col in ("execution_ts", "mid_ts"):
        out[col] = pd.to_datetime(out[col], utc=True)
    return out
