"""A small daily file an agent can read: the meaningful structures, and where
risk printed by tenor over the last few business days.

It is a filter and roll-up of the store, nothing more: no side, sector,
principal-component or pressure judgement. DV01 is gross (the public file
carries no side), and each leg's DV01 is placed at its end date, so a 1y5y
forward counts at 6y.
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


def _counted_legs(legs: pd.DataFrame) -> pd.DataFrame:
    """Active legs outside compression packages."""
    compressed = legs["package_legs"].fillna(0) > MAX_PACKAGE_LEGS
    return legs[(legs["status"] == "active") & ~compressed]


def _risk_for_day(legs: Optional[pd.DataFrame], meaningful_keys: set[str]) -> Optional[dict[str, dict[str, float]]]:
    if legs is None:
        return None
    counted = _counted_legs(legs)
    out = {t: {"dv01": 0.0, "legs": 0, "meaningful_dv01": 0.0} for t in TENOR_POINTS}
    end_years = counted["tenor_years"] + counted["forward_start_years"].fillna(0.0)
    for years, dv01, key in zip(end_years, counted["dv01"].fillna(0.0), counted["structure_key"]):
        cell = out[tenor_point(float(years))]
        cell["dv01"] += float(dv01)
        cell["legs"] += 1
        if isinstance(key, str) and key in meaningful_keys:
            cell["meaningful_dv01"] += float(dv01)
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
        }
        for r in meaningful.itertuples(index=False)
    ]

    days = business_days_ending(day, history_days)
    keys_today = set(meaningful["structure_key"])
    per_day = []
    for d in days:
        if d == day:
            per_day.append(_risk_for_day(legs, keys_today))
            continue
        d_structures, d_legs = _read(store_root, "structures", d), _read(store_root, "legs", d)
        d_keys = set() if d_structures is None else set(
            d_structures.loc[(d_structures["status"] == "active") & (d_structures["dv01"] >= cutoff), "structure_key"]
        )
        per_day.append(_risk_for_day(d_legs, d_keys))

    points = []
    for tenor in TENOR_POINTS:
        point: dict[str, Any] = {"tenor": tenor, "dv01": [], "legs": [], "meaningful_dv01": []}
        for risk in per_day:
            for field in ("dv01", "legs", "meaningful_dv01"):
                point[field].append(None if risk is None else round(risk[tenor][field], 2))
        points.append(point)

    excluded_compression = int(((legs["status"] == "active") & (legs["package_legs"].fillna(0) > MAX_PACKAGE_LEGS)).sum())
    return {
        "schema_version": SCHEMA_VERSION,
        "date": day.isoformat(),
        "meaningful_cutoff_usd": cutoff,
        "dv01_note": "gross USD per bp; no side; each leg at its end date",
        "meaningful_structures": rows,
        "risk_by_tenor": {"dates": [d.isoformat() for d in days], "points": points},
        "counts": {
            "structures": {k: int(v) for k, v in active["structure_type"].value_counts().sort_index().items()},
            "level_sources": {k: int(v) for k, v in active["level_source"].value_counts().sort_index().items()},
            "meaningful": len(rows),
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
