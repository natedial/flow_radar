from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from flow_radar.dv01.static import StaticTenorDv01
from flow_radar.matchers.registry import match_cluster
from flow_radar.store import (
    LEG_COLUMNS,
    STRUCTURE_COLUMNS,
    legs_frame,
    partition_date,
    read_partition,
    structures_frame,
    write_partitions,
)

from conftest import make_leg

SPEC_LEG_COLUMNS = (
    "leg_key, dissemination_id, original_dissemination_id, status, action_type, event_type, "
    "execution_ts, event_ts, source_file_date, terminated_ts, termination_event, effective_date, "
    "expiration_date, tenor_years, tenor_label, forward_start_years, notional, current_notional, "
    "notional_capped, fixed_rate_pct, upfront_amount, upfront_type, dv01, package_indicator, "
    "package_price, package_price_notation, package_spread, package_spread_notation, package_legs, package_id, compression, cleared, "
    "block, platform, underlier, embedded_option_type, prime_brokerage, post_priced, structure_key"
)
SPEC_STRUCTURE_COLUMNS = (
    "structure_key, execution_ts, event_ts, structure_type, label, tenors, size_mm, dv01, "
    "meaningful, level, level_source, level_convention, raw_package_value, confidence, n_legs, "
    "leg_keys, swap_spread, spread_kind, spread_ref, capped, status"
)
DAY = date(2026, 7, 22)


def _cols(text: str) -> tuple[str, ...]:
    return tuple(c.strip() for c in text.split(","))


def _sample():
    dv01 = StaticTenorDv01({10: 850})
    leg = make_leg(leg_key="4344048546000000701", notional_mm=56, rate=4.12203, dv01=47_600.0)
    hits = match_cluster([leg], dv01)
    return [leg], hits


def test_columns_match_spec() -> None:
    assert LEG_COLUMNS == _cols(SPEC_LEG_COLUMNS)
    assert STRUCTURE_COLUMNS == _cols(SPEC_STRUCTURE_COLUMNS)
    assert tuple(legs_frame([], {}).columns) == LEG_COLUMNS
    assert tuple(structures_frame([]).columns) == STRUCTURE_COLUMNS


def test_partition_date_is_new_york() -> None:
    assert partition_date(datetime(2026, 7, 23, 1, 30, tzinfo=timezone.utc)) == date(2026, 7, 22)
    assert partition_date(datetime(2026, 7, 22, 20, 0, tzinfo=timezone.utc)) == date(2026, 7, 22)


def test_roundtrip_and_ids_stay_strings(tmp_path: Path) -> None:
    legs, hits = _sample()
    lf = legs_frame(legs, {legs[0].leg_key: hits[0].structure_key})
    sf = structures_frame(hits)
    write_partitions(tmp_path, "legs", lf, [DAY], pd.Series([DAY] * len(lf)))
    write_partitions(tmp_path, "structures", sf, [DAY], pd.Series([DAY] * len(sf)))
    back = read_partition(tmp_path, "legs", DAY)
    assert back["leg_key"].iloc[0] == "4344048546000000701"
    assert back["structure_key"].iloc[0] == hits[0].structure_key
    s = read_partition(tmp_path, "structures", DAY)
    assert s["level_convention"].iloc[0] == "curve=long-short; fly=2*belly-wings; bp"
    assert s["level_source"].iloc[0] == "fixed_rate"
    assert s["leg_keys"].iloc[0] == "4344048546000000701"
    assert s["n_legs"].iloc[0] == 1
    assert str(s["execution_ts"].dt.tz) == "UTC"


def test_rewrite_replaces_partition(tmp_path: Path) -> None:
    legs, _ = _sample()
    many = legs_frame([make_leg(leg_key=str(i)) for i in range(3)], {})
    write_partitions(tmp_path, "legs", many, [DAY], pd.Series([DAY] * 3))
    one = legs_frame(legs, {})
    write_partitions(tmp_path, "legs", one, [DAY], pd.Series([DAY]))
    assert len(read_partition(tmp_path, "legs", DAY)) == 1


def test_rows_go_to_their_own_dates(tmp_path: Path) -> None:
    lf = legs_frame([make_leg(leg_key="a"), make_leg(leg_key="b")], {})
    d21 = date(2026, 7, 21)
    write_partitions(tmp_path, "legs", lf, [d21, DAY], pd.Series([d21, DAY]))
    assert list(read_partition(tmp_path, "legs", d21)["leg_key"]) == ["a"]
    assert list(read_partition(tmp_path, "legs", DAY)["leg_key"]) == ["b"]


def test_empty_day_writes_schema(tmp_path: Path) -> None:
    write_partitions(tmp_path, "legs", legs_frame([], {}), [DAY], pd.Series([], dtype=object))
    assert tuple(read_partition(tmp_path, "legs", DAY).columns) == LEG_COLUMNS
    write_partitions(tmp_path, "structures", structures_frame([]), [DAY], pd.Series([], dtype=object))
    assert tuple(read_partition(tmp_path, "structures", DAY).columns) == STRUCTURE_COLUMNS


def test_no_temp_files_left(tmp_path: Path) -> None:
    legs, _ = _sample()
    write_partitions(tmp_path, "legs", legs_frame(legs, {}), [DAY], pd.Series([DAY]))
    files = [p.name for p in (tmp_path / "legs" / "date=2026-07-22").iterdir()]
    assert files == ["part.parquet"]


def test_unknown_table_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        write_partitions(tmp_path, "nope", pd.DataFrame(), [DAY], pd.Series([], dtype=object))
