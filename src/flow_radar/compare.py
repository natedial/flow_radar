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

import math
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
DEFAULT_UPFRONT_TOL_BP = 5.0

OK = "ok"
NO_LEVEL = "no_level"                      # traded level unrecovered (e.g. missing rate or upfront)
AMBIGUOUS_UPFRONT = "ambiguous_upfront"    # UFRO coupon too close to mid to resolve upfront sign
CAPPED_UPFRONT = "capped_upfront"          # UFRO leg has CFTC-capped notional (true size unknown)
NEEDS_TREASURY_MID = "needs_treasury_mid"  # swap spread with no spread mid for its Treasury
POST_PRICED = "post_priced"                # priced after execution, so that mid is the wrong one
SEASONED = "seasoned"                      # started before the trade date: not a par swap
FORWARD_START = "forward_start"            # curve lacks front-end coverage or forward pricing disabled
STALE_MID = "stale_mid"                    # no tick within max_age before execution
OUTSIDE_CURVE = "outside_curve"            # maturity beyond the quoted tenors
NO_LEG = "no_leg"                          # a leg is missing from the mids or the store

QUOTED = "quoted"                              # every leg is a spot quoted tenor
INTERPOLATED = "interpolated"                  # spot leg between quoted tenors
FORWARD_QUOTED = "forward_quoted"              # forward leg with both start & end on quoted tenors
FORWARD_INTERPOLATED = "forward_interpolated"  # forward leg with interpolated start or end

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


def _annual_schedule(start: float, end: float) -> tuple[np.ndarray, np.ndarray]:
    """Annual SOFR OIS payment dates and year-fractions working backward from `end` (front stub if any)."""
    if end <= start + 1e-9:
        return np.array([], dtype=float), np.array([], dtype=float)
    if end - start <= 1.0 + 1e-9:
        return np.array([end], dtype=float), np.array([end - start], dtype=float)
    dates: list[float] = []
    t = end
    while t > start + 1e-9:
        dates.append(t)
        t -= 1.0
    dates.reverse()
    pay = np.array(dates, dtype=float)
    prev = np.empty_like(pay)
    prev[0] = start
    prev[1:] = pay[:-1]
    return pay, pay - prev


@dataclass(frozen=True)
class DiscountCurve:
    """Piecewise-constant-forward SOFR OIS discount curve bootstrapped from spot par swap rates."""

    knots: np.ndarray     # ascending times in years starting at 0.0
    log_dfs: np.ndarray   # log P(t) at each knot, starting at 0.0

    def df(self, t: float | np.ndarray) -> np.ndarray:
        return np.exp(np.interp(t, self.knots, self.log_dfs))

    def annuity(self, start: float, end: float) -> float:
        """Discounted annual-pay SOFR OIS annuity A(start, end) = sum(dt_k * P(t_k))."""
        pay, dts = _annual_schedule(start, end)
        if not len(pay):
            return 0.0
        return float(np.sum(dts * self.df(pay)))

    def forward_par_rate_pct(self, start: float, end: float) -> float:
        """Implied forward par SOFR OIS swap rate in percent for [start, end]."""
        ann = self.annuity(start, end)
        if ann <= 0:
            raise ValueError(f"Non-positive annuity for [{start}, {end}]")
        p_start = float(self.df(start))
        p_end = float(self.df(end))
        return ((p_start - p_end) / ann) * 100.0


def bootstrap_discount_curve(tenors: np.ndarray, par_rates_pct: np.ndarray) -> DiscountCurve:
    """Bootstrap an exact annual-pay SOFR OIS discount curve from spot par swap rates (in percent)."""
    order = np.argsort(tenors)
    ts = np.asarray(tenors, dtype=float)[order]
    rates = np.asarray(par_rates_pct, dtype=float)[order] / 100.0

    knots = [0.0]
    log_dfs = [0.0]

    for t_mat, s in zip(ts, rates):
        t_prev = knots[-1]
        if t_mat <= t_prev + 1e-9:
            continue
        p_prev = math.exp(log_dfs[-1])
        pay, dts = _annual_schedule(0.0, float(t_mat))
        known_mask = pay <= t_prev + 1e-9
        known_ann = 0.0
        if np.any(known_mask):
            known_ann = float(np.sum(dts[known_mask] * np.exp(np.interp(pay[known_mask], knots, log_dfs))))

        new_pay = pay[~known_mask]
        new_dts = dts[~known_mask]

        if len(new_pay) == 1 and abs(new_pay[0] - t_mat) < 1e-9:
            p_mat = (1.0 - s * known_ann) / (1.0 + s * float(new_dts[0]))
            p_mat = max(p_mat, 1e-12)
            knots.append(float(t_mat))
            log_dfs.append(math.log(p_mat))
            continue

        # Solve for constant forward rate f on (t_prev, t_mat] via Newton-Raphson.
        # g(f) = (1 - P(t_mat; f)) - s * (known_ann + sum(dt_k * P(t_k; f))) is strictly increasing.
        offsets = new_pay - t_prev
        mat_offset = float(t_mat) - t_prev
        f = max(-0.1, min(0.5, float(s)))
        for _ in range(20):
            p_new = p_prev * np.exp(-f * offsets)
            p_end = p_prev * math.exp(-f * mat_offset)
            g = (1.0 - p_end) - s * (known_ann + float(np.sum(new_dts * p_new)))
            if abs(g) < 1e-13:
                break
            dg = mat_offset * p_end + s * float(np.sum(new_dts * offsets * p_new))
            if dg <= 1e-15:
                break
            step = g / dg
            f = max(-0.2, min(1.0, f - step))
            if abs(step) < 1e-13:
                break
        knots.append(float(t_mat))
        log_dfs.append(log_dfs[-1] - f * mat_offset)

    return DiscountCurve(np.array(knots, dtype=float), np.array(log_dfs, dtype=float))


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


def _snap_tenor(mids: TickMids, days: int) -> tuple[float, bool]:
    """Return (snapped_years, is_quoted) snapping dates within _SAME_TENOR_DAYS onto a quoted node."""
    gaps = np.abs(mids.tenors * _DAYS_PER_YEAR - days)
    nearest = int(gaps.argmin())
    if gaps[nearest] <= _SAME_TENOR_DAYS:
        return float(mids.tenors[nearest]), True
    return days / _DAYS_PER_YEAR, False


def _curve_snapshot(
    mids: TickMids,
    ts: pd.Timestamp,
    max_age: timedelta,
    end_years: float,
    cache: dict[tuple[tuple[float, float], ...], DiscountCurve],
) -> tuple[Optional[DiscountCurve], pd.Timestamp, set[float]]:
    """Build (or reuse cached) discount curve from all fresh ticks needed to cover `end_years`."""
    right = int(mids.tenors.searchsorted(end_years - _SAME_TENOR_DAYS / _DAYS_PER_YEAR))
    if right >= len(mids.tenors):
        return None, pd.NaT, set()
    idx_end = min(len(mids.tenors) - 1, right)
    used_tenors: list[float] = []
    used_rates: list[float] = []
    used_ts: list[pd.Timestamp] = []
    for i in range(idx_end + 1):
        found = mids.at(i, ts, max_age)
        if found is None:
            continue
        used_tenors.append(float(mids.tenors[i]))
        used_rates.append(found[0])
        used_ts.append(found[1])
    if not used_tenors or used_tenors[-1] + _SAME_TENOR_DAYS / _DAYS_PER_YEAR < end_years:
        return None, pd.NaT, set()
    key = tuple(zip(used_tenors, used_rates))
    curve = cache.get(key)
    if curve is None:
        curve = bootstrap_discount_curve(np.array(used_tenors), np.array(used_rates))
        cache[key] = curve
    return curve, min(used_ts), set(used_tenors)


def leg_mids(
    legs: pd.DataFrame,
    mids: TickMids,
    *,
    max_age: timedelta = DEFAULT_MAX_AGE,
    derive_forwards: bool = True,
) -> pd.DataFrame:
    """Par mid and annuity per leg at its own execution time.

    Spot legs use the exact quote for a quoted tenor or linear par interpolation
    between adjacent tenors. Forward-start legs (when `derive_forwards=True` and
    the spot curve covers `[start, end]`) are derived from an annual-pay SOFR OIS
    discount curve bootstrapped from the live spot ticks.
    """
    rows = []
    curve_cache: dict[tuple[tuple[float, float], ...], DiscountCurve] = {}
    for leg in legs.itertuples(index=False):
        mid: Optional[float] = None
        annuity: Optional[float] = None
        mid_ts, method = pd.NaT, None
        trade_day = partition_date(leg.execution_ts)
        if leg.post_priced:
            status = POST_PRICED
        elif leg.effective_date < trade_day:
            status = SEASONED
        elif leg.forward_start_years > 0:
            if not derive_forwards:
                status = FORWARD_START
            else:
                start_days = (leg.effective_date - trade_day).days
                end_days = (leg.expiration_date - trade_day).days
                start_y, start_quoted = _snap_tenor(mids, start_days)
                end_y, end_quoted = _snap_tenor(mids, end_days)
                min_t = float(mids.tenors[0]) - _SAME_TENOR_DAYS / _DAYS_PER_YEAR
                max_t = float(mids.tenors[-1]) + _SAME_TENOR_DAYS / _DAYS_PER_YEAR
                if start_y < min_t:
                    status = FORWARD_START
                elif end_y > max_t or end_y <= start_y:
                    status = OUTSIDE_CURVE
                else:
                    curve, snap_ts, fresh = _curve_snapshot(mids, leg.execution_ts, max_age, end_y, curve_cache)
                    missing_quoted = (start_quoted and start_y not in fresh) or (end_quoted and end_y not in fresh)
                    if curve is None or missing_quoted or curve.knots[1] - _SAME_TENOR_DAYS / _DAYS_PER_YEAR > start_y:
                        status = STALE_MID
                    else:
                        status = OK
                        mid = curve.forward_par_rate_pct(start_y, end_y)
                        annuity = curve.annuity(start_y, end_y)
                        mid_ts = snap_ts
                        method = FORWARD_QUOTED if (start_quoted and end_quoted) else FORWARD_INTERPOLATED
        else:
            # exact dates: tenor_years snaps by up to 21 days
            days = (leg.expiration_date - leg.effective_date).days
            gaps = np.abs(mids.tenors * _DAYS_PER_YEAR - days)
            nearest, right = int(gaps.argmin()), int(mids.tenors.searchsorted(days / _DAYS_PER_YEAR))
            if gaps[nearest] <= _SAME_TENOR_DAYS:
                nodes, method = [nearest], QUOTED
                mat_y = float(mids.tenors[nearest])
            elif 0 < right < len(mids.tenors):
                nodes, method = [right - 1, right], INTERPOLATED
                mat_y = days / _DAYS_PER_YEAR
            else:
                nodes = []
                mat_y = days / _DAYS_PER_YEAR
            found = [mids.at(i, leg.execution_ts, max_age) for i in nodes]
            if not nodes:
                status = OUTSIDE_CURVE
            elif any(f is None for f in found):
                status, method = STALE_MID, None
            else:
                status = OK
                mid = float(np.interp(days / _DAYS_PER_YEAR, mids.tenors[nodes], [f[0] for f in found]))
                mid_ts = min(f[1] for f in found)
                curve, _, _ = _curve_snapshot(mids, leg.execution_ts, max_age, mat_y, curve_cache)
                if curve is not None:
                    annuity = curve.annuity(0.0, mat_y)
        rows.append((leg.leg_key, mid, mid_ts, method, status, annuity))
    out = pd.DataFrame(rows, columns=["leg_key", "mid_pct", "mid_ts", "mid_method", "mid_status", "annuity"])
    out["mid_pct"] = out["mid_pct"].astype(float)
    out["annuity"] = out["annuity"].astype(float)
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


def _recover_ufro_leg_rate(leg, mid_row, *, upfront_tol_bp: float) -> tuple[Optional[float], str]:
    """Recover par-equivalent traded rate (%) for a UFRO leg when upfront sign is unambiguous."""
    if pd.isna(leg.upfront_type):
        if pd.isna(leg.fixed_rate_pct):
            return None, NO_LEVEL
        return float(leg.fixed_rate_pct), OK
    if bool(getattr(leg, "notional_capped", False)):
        return None, CAPPED_UPFRONT
    annuity = getattr(mid_row, "annuity", math.nan)
    if (
        pd.isna(leg.fixed_rate_pct)
        or pd.isna(leg.upfront_amount)
        or float(leg.upfront_amount) <= 0
        or pd.isna(leg.notional)
        or float(leg.notional) <= 0
        or pd.isna(annuity)
        or float(annuity) <= 0
    ):
        return None, NO_LEVEL

    delta_pct = (float(leg.upfront_amount) / (float(leg.notional) * float(annuity))) * 100.0
    cpn = float(leg.fixed_rate_pct)
    mid_pct = float(mid_row.mid_pct)
    r_plus, r_minus = cpn + delta_pct, cpn - delta_pct
    e_plus = (r_plus - mid_pct) * 100.0
    e_minus = (r_minus - mid_pct) * 100.0
    ok_plus = abs(e_plus) <= upfront_tol_bp
    ok_minus = abs(e_minus) <= upfront_tol_bp
    if ok_plus and ok_minus:
        return None, AMBIGUOUS_UPFRONT
    chosen = r_plus if abs(e_plus) <= abs(e_minus) else r_minus
    return chosen, OK


def _combine_methods(found: list) -> str:
    methods = {m.mid_method for m in found}
    has_fwd = bool(methods & {FORWARD_QUOTED, FORWARD_INTERPOLATED})
    if methods & {INTERPOLATED, FORWARD_INTERPOLATED}:
        return FORWARD_INTERPOLATED if has_fwd else INTERPOLATED
    if has_fwd:
        return FORWARD_QUOTED
    return QUOTED


def compare_structures(
    structures: pd.DataFrame,
    legs: pd.DataFrame,
    mids_by_leg: pd.DataFrame,
    *,
    spread_mids: Optional[TickMids] = None,
    max_age: timedelta = DEFAULT_MAX_AGE,
    recover_upfronts: bool = True,
    upfront_tol_bp: float = DEFAULT_UPFRONT_TOL_BP,
) -> pd.DataFrame:
    """One row per active structure: traded level, mid level and signed edge, or why there is none.

    `mids_by_leg` comes from `leg_mids` or from a pricing service with the same
    columns. Levels are percent for outrights and bp otherwise, as in the store;
    edges are always bp. `leg_edge_bp` is a curve or fly's edge from its leg rates
    alone, to check a level that came from the package field.

    When `recover_upfronts=True` and `mids_by_leg` carries `annuity`, structures
    with `level = NaN` due to `UFRO` upfronts recover their par-equivalent level
    whenever the upfront sign is unambiguous against mid and notional is uncapped.
    """
    mid_of = {m.leg_key: m for m in mids_by_leg.itertuples(index=False)}
    leg_of = {l.leg_key: l for l in legs.itertuples(index=False)}
    rows = []
    for s in structures[structures["status"] == "active"].itertuples(index=False):
        traded_level = s.level
        mid_level = edge = leg_edge = age = method = None
        mid_ts = pd.NaT
        keys = s.leg_keys.split("|")
        stype = StructureType(s.structure_type)
        in_package = False
        if any(k not in leg_of or k not in mid_of for k in keys):
            status = NO_LEG
        elif stype is StructureType.SPREAD:
            if pd.isna(s.level):
                status = NO_LEVEL
            elif leg_of[keys[0]].post_priced:
                status = POST_PRICED
            else:
                mid_level, mid_ts, status = _spread_mid(s, spread_mids, max_age)
            if status == OK:
                edge, method = s.level - mid_level, QUOTED
        elif s.swap_spread:
            status = NEEDS_TREASURY_MID
        else:
            found = [mid_of[k] for k in keys]
            if pd.isna(s.level):
                has_ufro = any(not pd.isna(leg_of[k].upfront_type) for k in keys)
                if not (recover_upfronts and has_ufro):
                    status = NO_LEVEL
                else:
                    status = next((m.mid_status for m in found if m.mid_status != OK), OK)
                    if status == OK:
                        rec_rates: list[float] = []
                        for k, m in zip(keys, found):
                            r_rec, r_stat = _recover_ufro_leg_rate(leg_of[k], m, upfront_tol_bp=upfront_tol_bp)
                            if r_stat != OK or r_rec is None:
                                status = r_stat
                                break
                            rec_rates.append(r_rec)
                        if status == OK:
                            mid_rates = [m.mid_pct for m in found]
                            if stype is StructureType.OUTRIGHT:
                                traded_level = rec_rates[0]
                                mid_level = mid_rates[0]
                                edge = (traded_level - mid_level) * 100
                            else:
                                traded_level = leg_level_bp(stype, rec_rates)
                                mid_level = leg_level_bp(stype, mid_rates)
                                edge = traded_level - mid_level
                                leg_edge = edge
                            mid_ts = min(m.mid_ts for m in found)
                            method = _combine_methods(found)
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
                        leg_edge = leg_level_bp(stype, [leg_of[k].fixed_rate_pct for k in keys]) - mid_level
                    mid_ts = min(m.mid_ts for m in found)
                    method = _combine_methods(found)
        if stype is StructureType.OUTRIGHT and keys[0] in leg_of:
            in_package = not pd.isna(leg_of[keys[0]].package_legs)
        if status == OK:
            age = (s.execution_ts - mid_ts).total_seconds()
        rows.append(
            (s.structure_key, s.execution_ts, s.structure_type, s.label, s.dv01, s.confidence, in_package,
             traded_level, mid_level, edge, leg_edge, mid_ts, age, method, status)
        )
    out = pd.DataFrame(rows, columns=list(COMPARISON_COLUMNS))
    for col in ("level", "mid_level", "edge_bp", "leg_edge_bp", "mid_age_s"):
        out[col] = out[col].astype(float)
    for col in ("execution_ts", "mid_ts"):
        out[col] = pd.to_datetime(out[col], utc=True)
    return out
