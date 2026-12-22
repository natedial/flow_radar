from __future__ import annotations

import json
from datetime import date, datetime, time, timezone
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from conftest import make_leg
from flow_radar.brief import (
    SECTORS,
    build_daily_brief,
    build_intraday_brief,
    load_sides,
    parse_as_of_time,
    parse_window_minutes,
    sector_for_end_years,
    session_for_ny_hour,
)
from flow_radar.cli import app
from flow_radar.dv01.static import StaticTenorDv01
from flow_radar.matchers.build import build_hit
from flow_radar.models import StructureType
from flow_radar.pipeline import default_dv01_path
from flow_radar.store import legs_frame, partition_date, structures_frame, write_partitions

D21 = date(2026, 7, 21)


def _ts_et(hour: int, minute: int = 0) -> datetime:
    # 2026-07-21 is EDT (UTC-4)
    return datetime(2026, 7, 21, hour + 4, minute, tzinfo=timezone.utc)


def _sample_store(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    """Build a synthetic 1-day store with outright, spread, fly, roll, and compression."""
    dv01 = StaticTenorDv01.from_yaml(default_dv01_path())

    # 09:00 ET: 10y outright ($300k/bp, capped)
    o10 = make_leg(
        leg_key="O10", execution_ts=_ts_et(9, 0), event_ts=_ts_et(9, 0),
        tenor_years=10.0, tenor_label="10y", notional_mm=353.0, notional_capped=True,
        rate=4.50, dv01=300_000.0,
    )
    hit_out = build_hit(StructureType.OUTRIGHT, [o10], dv01)

    # 10:30 ET: 2s10s spread ($250k/bp per leg)
    s2 = make_leg(
        leg_key="S2", execution_ts=_ts_et(10, 30), event_ts=_ts_et(10, 30),
        tenor_years=2.0, tenor_label="2y", notional_mm=1315.0, rate=4.30, dv01=250_000.0,
        package_indicator=True, package_id="pkg-s", package_legs=2,
    )
    s10 = make_leg(
        leg_key="S10", execution_ts=_ts_et(10, 30), event_ts=_ts_et(10, 30),
        tenor_years=10.0, tenor_label="10y", notional_mm=294.0, rate=4.50, dv01=250_000.0,
        package_indicator=True, package_id="pkg-s", package_legs=2,
    )
    hit_spr = build_hit(StructureType.CURVE, [s2, s10], dv01)

    # 11:15 ET: 5y10y30y fly ($100k wings, $200k belly)
    f5 = make_leg(
        leg_key="F5", execution_ts=_ts_et(11, 15), event_ts=_ts_et(11, 15),
        tenor_years=5.0, tenor_label="5y", notional_mm=222.0, rate=4.40, dv01=100_000.0,
        package_indicator=True, package_id="pkg-f", package_legs=3,
    )
    f10 = make_leg(
        leg_key="F10", execution_ts=_ts_et(11, 15), event_ts=_ts_et(11, 15),
        tenor_years=10.0, tenor_label="10y", notional_mm=235.0, rate=4.50, dv01=200_000.0,
        package_indicator=True, package_id="pkg-f", package_legs=3,
    )
    f30 = make_leg(
        leg_key="F30", execution_ts=_ts_et(11, 15), event_ts=_ts_et(11, 15),
        tenor_years=30.0, tenor_label="30y", notional_mm=59.0, rate=4.65, dv01=100_000.0,
        package_indicator=True, package_id="pkg-f", package_legs=3,
    )
    hit_fly = build_hit(StructureType.FLY, [f5, f10, f30], dv01)

    # 14:30 ET: 30y IMM roll (should be excluded from clean risk, reported in footer)
    r1 = make_leg(
        leg_key="R1", execution_ts=_ts_et(14, 30), event_ts=_ts_et(14, 30),
        tenor_years=30.0, tenor_label="30y", forward_start_years=0.0,
        effective_date=date(2026, 9, 16), expiration_date=date(2056, 9, 16),
        notional_mm=200.0, rate=4.65, dv01=340_000.0,
        package_indicator=True, package_id="pkg-r", package_legs=2,
    )
    r2 = make_leg(
        leg_key="R2", execution_ts=_ts_et(14, 30), event_ts=_ts_et(14, 30),
        tenor_years=30.0, tenor_label="30y", forward_start_years=0.25,
        effective_date=date(2026, 12, 16), expiration_date=date(2056, 12, 16),
        notional_mm=200.0, rate=4.66, dv01=340_000.0,
        package_indicator=True, package_id="pkg-r", package_legs=2,
    )
    hit_roll = build_hit(StructureType.CURVE, [r1, r2], dv01)

    # Compression leg (excluded from structures & clean risk)
    comp = make_leg(
        leg_key="COMP1", execution_ts=_ts_et(15, 0), event_ts=_ts_et(15, 0),
        tenor_years=10.0, tenor_label="10y", notional_mm=500.0, dv01=425_000.0,
        package_indicator=True, package_id="pkg-comp", package_legs=25, compression=True,
    )

    hits = [hit_out, hit_spr, hit_fly, hit_roll]
    legs = [l for h in hits for l in h.legs] + [comp]
    sk_map = {l.leg_key: h.structure_key for h in hits for l in h.legs}

    store = tmp_path / "data"
    lf = legs_frame(legs, sk_map)
    write_partitions(store, "legs", lf, [D21], lf["execution_ts"].map(partition_date))
    sf = structures_frame(hits)
    write_partitions(store, "structures", sf, [D21], sf["execution_ts"].map(partition_date))
    return store, {
        "outright": hit_out.structure_key,
        "curve": hit_spr.structure_key,
        "fly": hit_fly.structure_key,
        "roll": hit_roll.structure_key,
    }


def test_sector_and_session_helpers() -> None:
    assert sector_for_end_years(0.5) == SECTORS[0]
    assert sector_for_end_years(2.0) == SECTORS[0]
    assert sector_for_end_years(5.0) == SECTORS[1]
    assert sector_for_end_years(10.0) == SECTORS[2]
    assert sector_for_end_years(30.0) == SECTORS[3]

    assert session_for_ny_hour(7.5) == "Pre-8:30 (Asia/LDN)"
    assert session_for_ny_hour(9.0) == "08:30-10:00 (Data/Open)"
    assert session_for_ny_hour(11.0) == "10:00-12:00 (Late AM)"
    assert session_for_ny_hour(13.0) == "12:00-14:00 (Midday/Auct)"
    assert session_for_ny_hour(15.5) == "14:00-Close"

    assert parse_window_minutes("30m") == 30
    assert parse_window_minutes("2h") == 120
    assert parse_as_of_time("12:00") == time(12, 0)
    with pytest.raises(ValueError):
        parse_window_minutes("2d")


def test_daily_brief_gross_mode(tmp_path: Path) -> None:
    store, _ = _sample_store(tmp_path)
    md = build_daily_brief(store, D21, cutoff=200_000.0)
    assert "Mode:** Gross-only" in md
    # Clean DV01 = 300k + (250k + 250k) + (100k + 200k + 100k) = $1.2M
    assert "Clean Risk:** $1.2M/bp" in md
    assert "| Front (<=2y) | $0.2M |" in md or "| Front (<=2y) | $0.3M |" in md
    assert "`2s10s`" in md
    assert "`5y10y30y Fly`" in md
    # Roll is excluded from Top Meaningful Prints but listed in footer
    assert "Rolls (`<0.6y`):** $0.7M/bp across 1 curves" in md
    assert "1 compression/consolidation legs" in md


def test_daily_brief_net_mode_decomposes_structures_into_sectors(tmp_path: Path) -> None:
    store, keys = _sample_store(tmp_path)
    # Outright 10y: rec (-300k to 10y)
    # 2s10s curve: pay/steepener (-250k to Front, +250k to 10y)
    # 5y10y30y fly: pay belly (-100k to Belly, +200k to 10y, -100k to Long/Ultra)
    # Net by sector: Front=-250k (-$0.2M/-$0.3M), Belly=-100k (-$0.1M), 10y=-300+250+200=+150k (+$0.2M), Long=-100k (-$0.1M)
    # Total net = -300k (-$0.3M) -> exact conservation of duration! (curve & fly are duration-neutral)
    sides = pd.DataFrame(
        [
            {"structure_key": keys["outright"], "side": "rec", "edge_bp": -0.25},
            {"structure_key": keys["curve"], "side": "pay", "edge_bp": 0.15},
            {"structure_key": keys["fly"], "side": "pay", "edge_bp": 0.10},
        ]
    )
    md = build_daily_brief(store, D21, cutoff=200_000.0, sides=sides)
    assert "Mode:** Net (Cov 100%)" in md
    assert "Net Duration:** -$0.3M/bp (Net Received" in md
    assert "Steepener" in md
    assert "Paid belly" in md
    assert "| 10:30 | Curve | `2s10s" in md
    assert "Steep | +0.150bp" in md


def test_intraday_brief_windowing_and_cli(tmp_path: Path) -> None:
    store, keys = _sample_store(tmp_path)
    sides_path = tmp_path / "sides.json"
    sides_path.write_text(
        json.dumps(
            [
                {"structure_key": keys["curve"], "side": "rec", "edge_bp": -0.10},
                {"structure_key": keys["fly"], "side": "pay", "edge_bp": 0.05},
            ]
        )
    )
    loaded = load_sides(sides_path)
    assert len(loaded) == 2

    # As of 12:00 ET, last 2h (10:00-12:00) includes spread (10:30) and fly (11:15), excludes 09:00 outright & 14:30 roll
    md = build_intraday_brief(store, D21, as_of=time(12, 0), window_minutes=120, cutoff=200_000.0, sides=loaded)
    assert "As of 12:00 ET (Last 2h: 10:00-12:00)" in md
    assert "`2s10s`" in md and "Flattener" in md
    assert "`5y10y30y Fly`" in md and "Paid belly" in md
    assert "09:00" not in md  # outside last 2h notable prints

    # CLI smoke test (both EOD and intraday with -o output)
    out_file = tmp_path / "brief.md"
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "brief",
            "--date", D21.isoformat(),
            "--store", str(store),
            "--as-of", "12:00",
            "--window", "2h",
            "--sides", str(sides_path),
            "-o", str(out_file),
        ],
    )
    assert res.exit_code == 0, res.output
    assert out_file.read_text() == res.output
    assert "USD SOFR Intraday Flow" in out_file.read_text()


def test_history_average_excludes_the_briefed_day(tmp_path: Path) -> None:
    from flow_radar.brief import _history_sector_averages

    store, _ = _sample_store(tmp_path)
    # Only D21 is in the store, so there is no history before it.
    avg_sec, avg_total, avg_full_day, prior_days = _history_sector_averages(store, D21, 5)
    assert avg_total == 0.0
    assert avg_full_day == 0.0
    assert prior_days == []
    assert all(v == 0.0 for v in avg_sec.values())


def test_history_average_uses_prior_business_days(tmp_path: Path) -> None:
    import shutil

    from flow_radar.brief import _history_sector_averages

    store, _ = _sample_store(tmp_path)
    prior = date(2026, 7, 20)  # the Monday before D21
    for table in ("legs", "structures"):
        shutil.copytree(store / table / f"date={D21.isoformat()}", store / table / f"date={prior.isoformat()}")
    _, avg_d21, _, prior_d21 = _history_sector_averages(store, D21, 5)
    _, avg_d22, _, prior_d22 = _history_sector_averages(store, date(2026, 7, 22), 5)
    # From D22 both days are history and identical, so the average equals one day's clean risk;
    # from D21 only the Monday counts, so the averages match.
    assert avg_d21 > 0
    assert avg_d22 == pytest.approx(avg_d21)
    assert len(prior_d21) == 1
    assert len(prior_d22) == 2


def test_average_label_says_when_history_days_are_missing(tmp_path: Path) -> None:
    import shutil

    store, _ = _sample_store(tmp_path)
    for table in ("legs", "structures"):
        shutil.copytree(store / table / f"date={D21.isoformat()}", store / table / "date=2026-07-20")
    assert "vs 1 of 5d avg" in build_daily_brief(store, D21, cutoff=200_000.0)
    assert "| vs 1 of 5d Avg |" in build_daily_brief(store, D21, cutoff=200_000.0)
    assert "vs 1d avg" in build_daily_brief(store, D21, cutoff=200_000.0, history_days=1)
    intraday = build_intraday_brief(store, D21, as_of=time(12, 0), window_minutes=120, cutoff=200_000.0)
    assert "vs 1 of 5d 12:00" in intraday
