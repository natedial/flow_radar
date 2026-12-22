"""Compare each structure's traded level with the mid live when it executed.

Two steps, so a pricing service can replace the first one:

1. `leg_mids` gives every leg a par mid from tick data (`load_mids`).
2. `compare_structures` combines leg mids in LEVEL_CONVENTION and subtracts.

edge_bp = traded level - mid level. In LEVEL_CONVENTION a positive edge means the
trade printed above mid: an outright above mid, a curve steeper than mid, or a
fly with its belly above mid. `direction.add_sides` turns the edge into a side.

What cannot be compared fairly gets a `mid_status` saying why and a null edge,
never an approximation. Nothing here writes to the store, which stays side-free.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from flow_radar.level import leg_level_bp
from flow_radar.models import StructureType
from flow_radar.store import partition_date

DEFAULT_MAX_AGE = timedelta(seconds=60)

OK = "ok"
NO_LEVEL = "no_level"                      # traded level unrecovered (e.g. an upfront)
NEEDS_TREASURY_MID = "needs_treasury_mid"  # swap spread with no spread mid for its Treasury
POST_PRICED = "post_priced"                # priced after execution, so that mid is the wrong one
SEASONED = "seasoned"                      # started before the trade date: not a par swap
FORWARD_START = "forward_start"            # a spot par curve does not quote it
STALE_MID = "stale_mid"                    # no tick within max_age before execution
OUTSIDE_CURVE = "outside_curve"            # maturity beyond the quoted tenors
NO_LEG = "no_leg"                          # a leg is missing from the mids or the store

QUOTED = "quoted"              # every leg is a quoted tenor
INTERPOLATED = "interpolated"  # at least one leg sits between quoted tenors

COMPARISON_COLUMNS = (
    "structure_key", "execution_ts", "structure_type", "label", "dv01", "confidence", "in_package",
    "level", "mid_level", "edge_bp", "leg_edge_bp", "mid_ts", "mid_age_s", "mid_method", "mid_status",
)

_DAYS_PER_YEAR = 365.25
# A standard tenor's end date rolls off weekends and holidays, but it is still
# that quoted instrument: take the quote, not a point interpolated days away.
_SAME_TENOR_DAYS = 5
_HAS_ZONE = r"(?:Z|[+-]\d{2}:?\d{2})$"
_HEADLINE_RE = re.compile(r"^(\d+)y HL$")


@dataclass(frozen=True)
class TickMids:
    """Mid ticks per tenor. Tenors tick independently, so each has its own times."""

    tenors: np.ndarray                                      # ascending years
    ticks: tuple[tuple[pd.DatetimeIndex, np.ndarray], ...]  # (times, mids), aligned with tenors

    def at(self, i: int, ts: pd.Timestamp, max_age: timedelta) -> Optional[tuple[float, pd.Timestamp]]:
        """Last mid of tenor `i` at or before `ts`, unless older than max_age. Never looks ahead."""
        times, values = self.ticks[i]
        k = times.searchsorted(ts, side="right") - 1
        if k < 0 or ts - times[k] > max_age:
            return None
        return float(values[k]), times[k]


def load_mids(path: Path, *, value: str = "mid_pct") -> TickMids:
    """Load mid ticks from a .parquet or .csv file, or every .parquet file in a directory.

    Columns: `ts` (with a time zone), `tenor_years`, and `mid_pct` (par SOFR swap
    mid, 4.12 means 4.12%) or, for swap spreads, `mid_bp`.
    """
    path = Path(path)
    if path.is_dir():
        files = sorted(path.glob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"No .parquet files in {path}")
    else:
        files = [path]
    frames = []
    for f in files:
        suffix = f.suffix.lower()
        if suffix not in {".parquet", ".csv"}:
            raise ValueError(f"Unsupported mids file format {f.suffix!r}; use .parquet or .csv")
        try:
            frames.append(_clean_mids(pd.read_parquet(f) if suffix == ".parquet" else pd.read_csv(f), value))
        except ValueError as exc:
            raise ValueError(f"{f}: {exc}") from None
    return _index_mids(pd.concat(frames, ignore_index=True), value)


def tick_mids(df: pd.DataFrame, *, value: str = "mid_pct") -> TickMids:
    """Check a frame of ticks and index it by tenor."""
    return _index_mids(_clean_mids(df, value), value)


def _clean_mids(df: pd.DataFrame, value: str) -> pd.DataFrame:
    missing = {"ts", "tenor_years", value} - set(df.columns)
    if missing:
        raise ValueError(f"Mids missing required columns: {sorted(missing)}")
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
            "tenor_years": pd.to_numeric(df["tenor_years"], errors="coerce").astype(float),
            value: pd.to_numeric(df[value], errors="coerce").astype(float),
        }
    )
    if out["ts"].isna().any() or not np.isfinite(out[["tenor_years", value]].to_numpy()).all():
        raise ValueError("Mids have blank or unreadable values")
    if (out["tenor_years"] <= 0).any():
        raise ValueError("Mids `tenor_years` must be positive")
    return out


def _index_mids(df: pd.DataFrame, value: str) -> TickMids:
    if df.empty:
        raise ValueError("Mids have no rows")
    top = df[value].abs().max()
    if value == "mid_pct" and top < 0.25:
        raise ValueError("Mids `mid_pct` look like decimals; use percent (4.12, not 0.0412)")
    if value == "mid_pct" and top > 25:
        raise ValueError("Mids `mid_pct` look like basis points or finer; use percent (4.12, not 412)")
    # stable: of several ticks at one instant, the last one filed stands
    df = df.sort_values("ts", kind="stable")
    tenors, ticks = [], []
    for tenor, grp in df.groupby("tenor_years", sort=True):
        tenors.append(tenor)
        ticks.append((pd.DatetimeIndex(grp["ts"]), grp[value].to_numpy()))
    return TickMids(np.array(tenors, dtype=float), tuple(ticks))


def leg_mids(legs: pd.DataFrame, mids: TickMids, *, max_age: timedelta = DEFAULT_MAX_AGE) -> pd.DataFrame:
    """Par mid per leg at its own execution time: the quote for a quoted tenor, else linear in maturity."""
    rows = []
    for leg in legs.itertuples(index=False):
        mid: Optional[float] = None
        mid_ts, method = pd.NaT, None
        if leg.post_priced:
            status = POST_PRICED
        elif leg.effective_date < partition_date(leg.execution_ts):
            status = SEASONED
        elif leg.forward_start_years > 0:
            status = FORWARD_START
        else:
            # exact dates: tenor_years snaps by up to 21 days
            days = (leg.expiration_date - leg.effective_date).days
            gaps = np.abs(mids.tenors * _DAYS_PER_YEAR - days)
            nearest, right = int(gaps.argmin()), int(mids.tenors.searchsorted(days / _DAYS_PER_YEAR))
            if gaps[nearest] <= _SAME_TENOR_DAYS:
                nodes, method = [nearest], QUOTED
            elif 0 < right < len(mids.tenors):
                nodes, method = [right - 1, right], INTERPOLATED
            else:
                nodes = []
            found = [mids.at(i, leg.execution_ts, max_age) for i in nodes]
            if not nodes:
                status = OUTSIDE_CURVE
            elif any(f is None for f in found):
                status, method = STALE_MID, None
            else:
                status = OK
                mid = float(np.interp(days / _DAYS_PER_YEAR, mids.tenors[nodes], [f[0] for f in found]))
                mid_ts = min(f[1] for f in found)
        rows.append((leg.leg_key, mid, mid_ts, method, status))
    out = pd.DataFrame(rows, columns=["leg_key", "mid_pct", "mid_ts", "mid_method", "mid_status"])
    out["mid_pct"] = out["mid_pct"].astype(float)
    out["mid_ts"] = pd.to_datetime(out["mid_ts"], utc=True)
    return out


def _spread_mid(s, spread_mids: Optional[TickMids], max_age: timedelta):
    """(mid bp, mid_ts, status) for a headline swap spread; other kinds need a mid for their own Treasury."""
    match = _HEADLINE_RE.match(s.spread_ref) if s.spread_kind == "hl" and isinstance(s.spread_ref, str) else None
    if spread_mids is None or match is None:
        return None, pd.NaT, NEEDS_TREASURY_MID
    at = np.flatnonzero(spread_mids.tenors == float(match.group(1)))
    if not len(at):
        return None, pd.NaT, NEEDS_TREASURY_MID
    found = spread_mids.at(int(at[0]), s.execution_ts, max_age)
    return (None, pd.NaT, STALE_MID) if found is None else (*found, OK)


def compare_structures(
    structures: pd.DataFrame,
    legs: pd.DataFrame,
    mids_by_leg: pd.DataFrame,
    *,
    spread_mids: Optional[TickMids] = None,
    max_age: timedelta = DEFAULT_MAX_AGE,
) -> pd.DataFrame:
    """One row per active structure: traded level, mid level and signed edge, or why there is none.

    `mids_by_leg` comes from `leg_mids` or from a pricing service with the same
    columns. Levels are percent for outrights and bp otherwise, as in the store;
    edges are always bp. `leg_edge_bp` is a curve or fly's edge from its leg rates
    alone, to check a level that came from the package field.
    """
    mid_of = {m.leg_key: m for m in mids_by_leg.itertuples(index=False)}
    leg_of = {l.leg_key: l for l in legs.itertuples(index=False)}
    rows = []
    for s in structures[structures["status"] == "active"].itertuples(index=False):
        mid_level = edge = leg_edge = age = method = None
        mid_ts = pd.NaT
        keys = s.leg_keys.split("|")
        stype = StructureType(s.structure_type)
        in_package = False
        if any(k not in leg_of or k not in mid_of for k in keys):
            status = NO_LEG
        elif pd.isna(s.level):
            status = NO_LEVEL
        elif stype is StructureType.SPREAD:
            if leg_of[keys[0]].post_priced:
                status = POST_PRICED
            else:
                mid_level, mid_ts, status = _spread_mid(s, spread_mids, max_age)
            if status == OK:
                edge, method = s.level - mid_level, QUOTED
        elif s.swap_spread:
            status = NEEDS_TREASURY_MID
        else:
            found = [mid_of[k] for k in keys]
            status = next((m.mid_status for m in found if m.mid_status != OK), OK)
            if status == OK:
                rates = [m.mid_pct for m in found]
                if stype is StructureType.OUTRIGHT:
                    mid_level = rates[0]
                    edge = (s.level - mid_level) * 100
                else:
                    mid_level = leg_level_bp(stype, rates)
                    edge = s.level - mid_level
                    leg_edge = leg_level_bp(stype, [leg_of[k].fixed_rate_pct for k in keys]) - mid_level
                mid_ts = min(m.mid_ts for m in found)
                method = INTERPOLATED if any(m.mid_method != QUOTED for m in found) else QUOTED
        if stype is StructureType.OUTRIGHT and keys[0] in leg_of:
            in_package = not pd.isna(leg_of[keys[0]].package_legs)
        if status == OK:
            age = (s.execution_ts - mid_ts).total_seconds()
        rows.append(
            (s.structure_key, s.execution_ts, s.structure_type, s.label, s.dv01, s.confidence, in_package,
             s.level, mid_level, edge, leg_edge, mid_ts, age, method, status)
        )
    out = pd.DataFrame(rows, columns=list(COMPARISON_COLUMNS))
    for col in ("level", "mid_level", "edge_bp", "leg_edge_bp", "mid_age_s"):
        out[col] = out[col].astype(float)
    for col in ("execution_ts", "mid_ts"):
        out[col] = pd.to_datetime(out[col], utc=True)
    return out
