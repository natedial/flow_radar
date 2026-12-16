"""A small daily file an agent can read: the meaningful structures, and where
risk printed by tenor over the last few business days.

It is a filter and roll-up of the store, nothing more: no side, sector,
principal-component or pressure judgement. DV01 is gross (the public file
carries no side), and each leg's DV01 is placed at its end date, so a 1y5y
forward counts at 6y.

A roll is a two-leg spread whose legs end within ROLL_MAX_GAP_YEARS of each
other (a seasoned 30y against a new 30y, say). Its legs largely offset, so it
is tagged, never dropped: the agent decides what to make of it.

A switch is a two-leg package of two outrights with the same dates and the
same notional at different coupons (a coupon or off-market switch). Its legs
net to about no rate risk, so it is tagged like a roll. Packages are told
apart by package_id; partitions written before that column existed fall back
to matching on execution time, dates and notional.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from datetime import date
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from flow_radar.cluster import MAX_PACKAGE_LEGS
from flow_radar.fetch.dtcc import business_days_ending
from flow_radar.store import read_partition

SCHEMA_VERSION = 1
HISTORY_DAYS = 5
ROLL_MAX_GAP_YEARS = 0.6

_GRID_YEARS: tuple[float, ...] = (*range(1, 11), 12, 15, 20, 25, 30, 40, 50)
TENOR_POINTS: tuple[str, ...] = ("<1y", *(f"{y}y" for y in _GRID_YEARS))


def tenor_point(years: float) -> str:
    """The grid point nearest a maturity in years; ties go to the shorter point."""
    if years < 1.0:
        return "<1y"
    best = min(_GRID_YEARS, key=lambda y: (abs(y - years), y))
    return f"{best}y"


def manifest_path(store_root: Path, day: date) -> Path:
    return Path(store_root) / "manifest" / f"date={day.isoformat()}.json"


def _read(store_root: Path, table: str, day: date) -> Optional[pd.DataFrame]:
    try:
        return read_partition(store_root, table, day)
    except FileNotFoundError:
        return None


def _is_compressed(legs: pd.DataFrame) -> pd.Series:
    compressed = legs["package_legs"].fillna(0) > MAX_PACKAGE_LEGS
    if "compression" in legs.columns:
        compressed = compressed | legs["compression"].fillna(False).astype(bool)
    return compressed


def _counted_legs(legs: pd.DataFrame) -> pd.DataFrame:
    """Active legs outside compression/consolidation packages."""
    return legs[(legs["status"] == "active") & ~_is_compressed(legs)]


def _end_years(legs: pd.DataFrame) -> pd.Series:
    return legs["tenor_years"] + legs["forward_start_years"].fillna(0.0)


def roll_keys(legs: pd.DataFrame) -> set[str]:
    """Structure keys of two-leg spreads whose legs end less than ROLL_MAX_GAP_YEARS apart."""
    matched = legs[legs["structure_key"].notna()]
    ends = _end_years(matched).groupby(matched["structure_key"])
    spans = ends.max() - ends.min()
    sizes = ends.size()
    return set(spans[(sizes == 2) & (spans < ROLL_MAX_GAP_YEARS)].index)


SWITCH_NOTIONAL_TOL = 0.15
_SWITCH_DATES = ["effective_date", "expiration_date"]


def switch_keys(legs: pd.DataFrame) -> set[str]:
    """Structure keys of the two outrights in a same-dates, near-equal-notional two-leg package."""
    pkg = legs[(legs["package_legs"] == 2) & legs["structure_key"].notna()]
    if pkg.empty:
        return set()
    by = ["package_id"] if "package_id" in pkg.columns else ["execution_ts", *_SWITCH_DATES]
    groups = pkg.groupby(by, dropna=True)
    paired = (groups["structure_key"].transform("size") == 2) & (groups["structure_key"].transform("nunique") == 2)
    for col in _SWITCH_DATES:
        paired &= groups[col].transform("nunique") == 1
    n_max = groups["notional"].transform("max")
    n_min = groups["notional"].transform("min")
    n_mean = (n_max + n_min) / 2.0
    paired &= (n_mean > 0) & (((n_max - n_min) / n_mean) <= SWITCH_NOTIONAL_TOL)
    # Identical-rate pairs carrying a non-zero package_spread (e.g. two 50mm 10y fills at -39bp)
    # are split fills of a swap spread, not a coupon or CCP basis switch.
    if "fixed_rate_pct" in pkg.columns and "package_spread" in pkg.columns:
        same_rate = groups["fixed_rate_pct"].transform("nunique") == 1
        has_nz_spread = pkg["package_spread"].fillna(0.0).abs() > 1e-9
        paired &= ~(same_rate & has_nz_spread)
    return set(pkg.loc[paired, "structure_key"])


_FIELDS = ("dv01", "legs", "meaningful_dv01", "roll_dv01", "switch_dv01", "swap_spread_dv01")


def _swap_spread_keys(structures: Optional[pd.DataFrame]) -> set[str]:
    if structures is None or "swap_spread" not in structures.columns:
        return set()
    active_ss = structures[(structures["status"] == "active") & structures["swap_spread"].fillna(False).astype(bool)]
    return set(active_ss["structure_key"])


def _risk_for_day(
    legs: Optional[pd.DataFrame],
    meaningful_keys: set[str],
    swap_spread_keys: set[str],
) -> Optional[dict[str, dict[str, float]]]:
    if legs is None:
        return None
    counted = _counted_legs(legs)
    rolls, switches = roll_keys(counted), switch_keys(counted)
    out = {t: {f: 0.0 for f in _FIELDS} for t in TENOR_POINTS}
    for years, dv01, key in zip(_end_years(counted), counted["dv01"].fillna(0.0), counted["structure_key"]):
        cell = out[tenor_point(float(years))]
        cell["dv01"] += float(dv01)
        cell["legs"] += 1
        if isinstance(key, str) and key in meaningful_keys:
            cell["meaningful_dv01"] += float(dv01)
        if isinstance(key, str) and key in rolls:
            cell["roll_dv01"] += float(dv01)
        if isinstance(key, str) and key in switches:
            cell["switch_dv01"] += float(dv01)
        if isinstance(key, str) and key in swap_spread_keys:
            cell["swap_spread_dv01"] += float(dv01)
    return out


def _clean(value: Any) -> Any:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if hasattr(value, "item"):  # numpy scalar
        return value.item()
    return value


def build_manifest(store_root: Path, day: date, *, cutoff: float, history_days: int = HISTORY_DAYS) -> dict:
    structures = _read(store_root, "structures", day)
    legs = _read(store_root, "legs", day)
    if structures is None or legs is None:
        raise FileNotFoundError(f"No store partition for {day.isoformat()} under {store_root}")

    active = structures[structures["status"] == "active"]
    meaningful = active[active["dv01"] >= cutoff].sort_values(["dv01", "structure_key"], ascending=[False, True])
    upfront = legs["upfront_type"].notna() | (legs["package_price_notation"] == 1)
    upfront_legs = legs[upfront].groupby("structure_key").size()
    rolls_today = roll_keys(_counted_legs(legs))
    switches_today = switch_keys(_counted_legs(legs))

    rows = [
        {
            "label": r.label,
            "structure_type": r.structure_type,
            "tenors": r.tenors,
            "size_mm": _clean(r.size_mm),
            "dv01": _clean(r.dv01),
            "level": _clean(r.level),
            "level_source": r.level_source,
            "confidence": r.confidence,
            "execution_ts": _clean(r.execution_ts),
            "structure_key": r.structure_key,
            "upfront_legs": int(upfront_legs.get(r.structure_key, 0)),
            "roll": r.structure_key in rolls_today,
            "switch": r.structure_key in switches_today,
            "swap_spread": bool(getattr(r, "swap_spread", False)),
            "spread_kind": _clean(getattr(r, "spread_kind", None)),
            "spread_ref": _clean(getattr(r, "spread_ref", None)),
            "capped": bool(getattr(r, "capped", False)),
        }
        for r in meaningful.itertuples(index=False)
    ]

    days = business_days_ending(day, history_days)
    keys_today = set(meaningful["structure_key"])
    ss_keys_today = _swap_spread_keys(structures)
    per_day = []
    prior_days: list[tuple[pd.DataFrame, pd.DataFrame]] = []
    for d in days:
        if d == day:
            per_day.append(_risk_for_day(legs, keys_today, ss_keys_today))
            continue
        d_structures, d_legs = _read(store_root, "structures", d), _read(store_root, "legs", d)
        if d_legs is not None and d_structures is not None:
            prior_days.append((d_legs, d_structures))
        d_keys = set() if d_structures is None else set(
            d_structures.loc[(d_structures["status"] == "active") & (d_structures["dv01"] >= cutoff), "structure_key"]
        )
        per_day.append(_risk_for_day(d_legs, d_keys, _swap_spread_keys(d_structures)))

    points = []
    for tenor in TENOR_POINTS:
        point: dict[str, Any] = {"tenor": tenor, **{f: [] for f in _FIELDS}}
        for risk in per_day:
            for field in _FIELDS:
                value = None if risk is None else round(risk[tenor][field], 2)
                point[field].append(int(value) if field == "legs" and value is not None else value)
        points.append(point)

    from flow_radar.patterns import detect_patterns

    pattern_hits = detect_patterns(legs, structures, prior_days=prior_days)
    excluded_compression = int(((legs["status"] == "active") & _is_compressed(legs)).sum())
    swap_spreads = int(active["swap_spread"].sum()) if "swap_spread" in active.columns else 0
    capped_count = int(active["capped"].sum()) if "capped" in active.columns else 0
    if "spread_kind" in active.columns:
        sk_series = active["spread_kind"].dropna().astype(str)
        ss_by_kind = {
            k: int(v)
            for k, v in sk_series[~sk_series.str.startswith("candidate_")].value_counts().sort_index().items()
        }
        cand_by_kind = {
            k: int(v)
            for k, v in sk_series[sk_series.str.startswith("candidate_")].value_counts().sort_index().items()
        }
    else:
        ss_by_kind, cand_by_kind = {}, {}
    return {
        "schema_version": SCHEMA_VERSION,
        "date": day.isoformat(),
        "meaningful_cutoff_usd": cutoff,
        "dv01_note": "gross USD per bp; no side; each leg at its end date",
        "meaningful_structures": rows,
        "patterns": [hit.to_dict() for hit in pattern_hits],
        "risk_by_tenor": {"dates": [d.isoformat() for d in days], "points": points},
        "counts": {
            "structures": {k: int(v) for k, v in active["structure_type"].value_counts().sort_index().items()},
            "level_sources": {k: int(v) for k, v in active["level_source"].value_counts().sort_index().items()},
            "meaningful": len(rows),
            "rolls": len(rolls_today & set(active["structure_key"])),
            "switches": len(switches_today & set(active["structure_key"])) // 2,
            "swap_spreads": swap_spreads,
            "swap_spreads_by_kind": ss_by_kind,
            "spread_candidates": cand_by_kind,
            "capped": capped_count,
            "excluded": {
                "compression_legs": excluded_compression,
                "cancelled_legs": int((legs["status"] == "cancelled").sum()),
            },
        },
    }


def write_manifest(store_root: Path, day: date, manifest: dict) -> Path:
    path = manifest_path(store_root, day)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".part-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as fh:
            json.dump(manifest, fh, indent=2)
            fh.write("\n")
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)
    return path
