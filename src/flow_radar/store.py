"""Date-partitioned Parquet store for legs and structures.

    <root>/legs/date=YYYY-MM-DD/part.parquet
    <root>/structures/date=YYYY-MM-DD/part.parquet

A partition date is the New York calendar date of execution. Writing a set of
dates replaces each of those partitions atomically, including dates with no
rows, so re-running a window is an upsert.
"""

from __future__ import annotations

import os
import tempfile
from datetime import date, datetime
from pathlib import Path
from typing import Mapping, Sequence
from zoneinfo import ZoneInfo

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from flow_radar.level import LEVEL_CONVENTION
from flow_radar.models import StructureHit, SwapLeg

NEW_YORK = ZoneInfo("America/New_York")
_TS = pa.timestamp("us", tz="UTC")

LEG_SCHEMA = pa.schema(
    [
        ("leg_key", pa.string()),
        ("dissemination_id", pa.string()),
        ("original_dissemination_id", pa.string()),
        ("status", pa.string()),
        ("action_type", pa.string()),
        ("event_type", pa.string()),
        ("execution_ts", _TS),
        ("event_ts", _TS),
        ("source_file_date", pa.date32()),
        ("terminated_ts", _TS),
        ("termination_event", pa.string()),
        ("effective_date", pa.date32()),
        ("expiration_date", pa.date32()),
        ("tenor_years", pa.float64()),
        ("tenor_label", pa.string()),
        ("forward_start_years", pa.float64()),
        ("notional", pa.float64()),
        ("current_notional", pa.float64()),
        ("notional_capped", pa.bool_()),
        ("fixed_rate_pct", pa.float64()),
        ("upfront_amount", pa.float64()),
        ("upfront_type", pa.string()),
        ("dv01", pa.float64()),
        ("package_indicator", pa.bool_()),
        ("package_price", pa.float64()),
        ("package_price_notation", pa.int64()),
        ("package_spread", pa.float64()),
        ("package_spread_notation", pa.int64()),
        ("package_legs", pa.int64()),
        ("package_id", pa.string()),
        ("compression", pa.bool_()),
        ("cleared", pa.string()),
        ("block", pa.bool_()),
        ("platform", pa.string()),
        ("underlier", pa.string()),
        ("embedded_option_type", pa.string()),
        ("prime_brokerage", pa.bool_()),
        ("post_priced", pa.bool_()),
        ("structure_key", pa.string()),
    ]
)

STRUCTURE_SCHEMA = pa.schema(
    [
        ("structure_key", pa.string()),
        ("execution_ts", _TS),
        ("event_ts", _TS),
        ("structure_type", pa.string()),
        ("label", pa.string()),
        ("tenors", pa.string()),
        ("size_mm", pa.float64()),
        ("dv01", pa.float64()),
        ("meaningful", pa.bool_()),
        ("level", pa.float64()),
        ("level_source", pa.string()),
        ("level_convention", pa.string()),
        ("raw_package_value", pa.float64()),
        ("confidence", pa.string()),
        ("n_legs", pa.int64()),
        ("leg_keys", pa.string()),
        ("swap_spread", pa.bool_()),
        ("spread_kind", pa.string()),
        ("spread_ref", pa.string()),
        ("capped", pa.bool_()),
        ("status", pa.string()),
    ]
)

LEG_COLUMNS: tuple[str, ...] = tuple(LEG_SCHEMA.names)
STRUCTURE_COLUMNS: tuple[str, ...] = tuple(STRUCTURE_SCHEMA.names)
_SCHEMAS = {"legs": LEG_SCHEMA, "structures": STRUCTURE_SCHEMA}


def partition_date(ts: datetime) -> date:
    return ts.astimezone(NEW_YORK).date()


def _frame(rows: list[dict], schema: pa.Schema) -> pd.DataFrame:
    table = pa.Table.from_pylist(rows, schema=schema)
    return table.to_pandas()


def legs_frame(legs: Sequence[SwapLeg], structure_of: Mapping[str, str]) -> pd.DataFrame:
    rows = []
    for leg in legs:
        row = {name: getattr(leg, name) for name in LEG_COLUMNS if name != "structure_key"}
        row["structure_key"] = structure_of.get(leg.leg_key)
        rows.append(row)
    return _frame(rows, LEG_SCHEMA)


def structures_frame(hits: Sequence[StructureHit]) -> pd.DataFrame:
    rows = [
        {
            "structure_key": h.structure_key,
            "execution_ts": h.execution_ts,
            "event_ts": h.event_ts,
            "structure_type": h.structure_type.value,
            "label": h.label,
            "tenors": "|".join(h.tenors),
            "size_mm": h.size_mm,
            "dv01": h.dv01,
            "meaningful": h.meaningful,
            "level": h.level,
            "level_source": h.level_source.value,
            "level_convention": LEVEL_CONVENTION,
            "raw_package_value": h.raw_package_value,
            "confidence": h.confidence.value,
            "n_legs": len(h.legs),
            "leg_keys": "|".join(h.leg_keys),
            "swap_spread": h.swap_spread,
            "spread_kind": h.spread_kind,
            "spread_ref": h.spread_ref,
            "capped": h.capped,
            "status": h.status,
        }
        for h in hits
    ]
    return _frame(rows, STRUCTURE_SCHEMA)


def _partition_path(root: Path, table: str, day: date) -> Path:
    return Path(root) / table / f"date={day.isoformat()}" / "part.parquet"


def write_partitions(
    root: Path,
    table: str,
    df: pd.DataFrame,
    dates: Sequence[date],
    date_of: pd.Series,
) -> None:
    """Replace the partition for every date in `dates` with the rows of `df` on that date."""
    if table not in _SCHEMAS:
        raise ValueError(f"Unknown table {table!r}; expected one of {sorted(_SCHEMAS)}")
    schema = _SCHEMAS[table]
    keys = list(date_of)
    for day in dates:
        mask = [k == day for k in keys]
        part = df[mask] if len(df) else df
        out = _partition_path(root, table, day)
        out.parent.mkdir(parents=True, exist_ok=True)
        arrow = pa.Table.from_pandas(part.reset_index(drop=True), schema=schema, preserve_index=False)
        fd, tmp = tempfile.mkstemp(dir=out.parent, prefix=".part-", suffix=".tmp")
        os.close(fd)
        try:
            pq.write_table(arrow, tmp)
            os.replace(tmp, out)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise


def read_partition(root: Path, table: str, day: date) -> pd.DataFrame:
    return pq.read_table(_partition_path(root, table, day)).to_pandas()
