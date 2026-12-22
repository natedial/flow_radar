from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from conftest import TS, make_leg
from flow_radar.brief import load_sides
from flow_radar.cli import app
from flow_radar.compare import compare_structures, leg_mids, load_mids, validate_mids
from flow_radar.dv01.static import StaticTenorDv01
from flow_radar.matchers.build import build_hit
from flow_radar.models import StructureType
from flow_radar.pipeline import default_dv01_path
from flow_radar.store import legs_frame, partition_date, structures_frame, write_partitions

DV01 = StaticTenorDv01.from_yaml(default_dv01_path())
CURVE = {2.0: 3.50, 5.0: 3.70, 10.0: 4.00, 30.0: 4.20}


def mids(*snapshots) -> pd.DataFrame:
    snapshots = snapshots or ((TS - timedelta(seconds=30), 0.0),)
    return validate_mids(pd.DataFrame(
        [{"ts": ts, "tenor_years": t, "mid_pct": m + shift} for ts, shift in snapshots for t, m in CURVE.items()]
    ))


def leg(years: int, rate: float, **kw):
    return make_leg(**{
        "leg_key": f"L{years}", "tenor_years": float(years), "tenor_label": f"{years}y", "rate": rate,
        "expiration_date": date(2026 + years, 7, 23), "dv01": 100_000.0, **kw,
    })


def compare(stype: StructureType, *legs, curve=None) -> pd.Series:
    hit = build_hit(stype, list(legs), DV01)
    lf = legs_frame(legs, {l.leg_key: hit.structure_key for l in legs})
    return compare_structures(structures_frame([hit]), leg_mids(lf, mids() if curve is None else curve)).iloc[0]


@pytest.mark.parametrize(
    "stype, legs, mid_level, edge",
    [
        (StructureType.OUTRIGHT, [leg(10, 4.003)], 4.00, 0.3),
        (StructureType.OUTRIGHT, [leg(10, 3.997)], 4.00, -0.3),
        (StructureType.CURVE, [leg(2, 3.50), leg(10, 4.004)], 50.0, 0.4),
        (StructureType.CURVE, [leg(2, 3.504), leg(10, 4.00)], 50.0, -0.4),
        (StructureType.FLY, [leg(2, 3.50), leg(5, 3.702), leg(10, 4.00)], -10.0, 0.4),
    ],
)
def test_edge_is_traded_minus_mid_in_level_convention(stype, legs, mid_level, edge) -> None:
    row = compare(stype, *legs)
    assert row["mid_status"] == "ok"
    # quoted tenors differ from exact day counts by a fraction of a day
    assert row["mid_level"] == pytest.approx(mid_level, abs=0.05)
    assert row["edge_bp"] == pytest.approx(edge, abs=0.05)
    assert row["mid_age_s"] == 30


def test_mid_uses_last_snapshot_at_or_before_execution_never_later() -> None:
    curve = mids((TS - timedelta(minutes=4), 1.0), (TS, 0.0), (TS + timedelta(seconds=1), -1.0))
    row = compare(StructureType.OUTRIGHT, leg(10, 4.0), curve=curve)
    assert row["mid_ts"] == TS
    assert row["edge_bp"] == pytest.approx(0.0, abs=0.05)


@pytest.mark.parametrize("offset", [timedelta(minutes=-6), timedelta(seconds=1)])
def test_old_or_future_only_mid_is_stale(offset) -> None:
    row = compare(StructureType.OUTRIGHT, leg(10, 4.0), curve=mids((TS + offset, 0.0)))
    assert row["mid_status"] == "stale_mid"
    assert pd.isna(row["edge_bp"])


@pytest.mark.parametrize(
    "bad, status",
    [
        (leg(10, 4.0, upfront_type="UFRO", upfront_amount=1e5), "no_level"),
        (leg(10, 4.0, post_priced=True), "post_priced"),
        (leg(10, 4.0, forward_start_years=1.0, effective_date=date(2027, 7, 21)), "forward_start"),
        (leg(10, 4.0, effective_date=date(2025, 7, 23)), "seasoned"),
        (leg(40, 4.0), "outside_curve"),
        (leg(1, 4.0), "outside_curve"),
    ],
)
def test_what_a_spot_par_curve_cannot_mark_says_why(bad, status) -> None:
    row = compare(StructureType.OUTRIGHT, bad)
    assert row["mid_status"] == status
    assert pd.isna(row["edge_bp"]) and pd.isna(row["mid_level"])


def test_swap_spread_needs_a_treasury_mid() -> None:
    row = compare(StructureType.SPREAD, leg(10, 4.0, package_spread=-39.4, package_spread_notation=4))
    assert row["mid_status"] == "needs_treasury_mid"


def test_holiday_adjusted_end_date_past_last_tenor_still_marks() -> None:
    row = compare(StructureType.OUTRIGHT, leg(30, 4.2, expiration_date=date(2056, 7, 26)))
    assert row["mid_status"] == "ok"


def test_one_unmarkable_leg_blocks_the_whole_structure() -> None:
    row = compare(StructureType.CURVE, leg(10, 4.0), leg(40, 4.1))
    assert row["mid_status"] == "outside_curve"


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda d: d.drop(columns="mid_pct"), "missing required"),
        (lambda d: d.iloc[0:0], "no rows"),
        (lambda d: d.assign(ts=d["ts"].dt.tz_localize(None)), "time zone"),
        (lambda d: d.assign(ts="2026-07-21T14:30:00"), "time zone"),
        (lambda d: d.assign(mid_pct=d["mid_pct"] / 100), "decimals"),
        (lambda d: d.assign(mid_pct=d["mid_pct"] * 100), "basis points"),
        (lambda d: d.assign(mid_pct=float("inf")), "unreadable"),
        (lambda d: pd.concat([d, d]), "twice"),
        (lambda d: d.iloc[1:], "same tenors"),
    ],
)
def test_bad_mids_are_refused(change, message) -> None:
    good = mids((TS - timedelta(minutes=1), 0.0), (TS, 0.0))
    with pytest.raises(ValueError, match=message):
        validate_mids(change(good))


def test_compare_cli_round_trip_and_output_is_not_a_sides_file(tmp_path: Path) -> None:
    store, l = tmp_path / "data", leg(10, 4.003)
    hit = build_hit(StructureType.OUTRIGHT, [l], DV01)
    for table, df in (("legs", legs_frame([l], {l.leg_key: hit.structure_key})), ("structures", structures_frame([hit]))):
        write_partitions(store, table, df, [TS.date()], df["execution_ts"].map(partition_date))
    mids_path, out = tmp_path / "mids.csv", tmp_path / "out.csv"
    mids().to_csv(mids_path, index=False)
    assert len(load_mids(mids_path)) == len(CURVE)
    args = ["compare", "--store", str(store), "--mids", str(mids_path), "-o", str(out), "--date"]
    result = CliRunner().invoke(app, [*args, "2026-07-21"])
    assert result.exit_code == 0, result.output
    assert "Compared 1 of 1" in result.output
    assert pd.read_csv(out).loc[0, "edge_bp"] == pytest.approx(0.3, abs=0.05)
    with pytest.raises(ValueError, match="side"):
        load_sides(out)
    assert CliRunner().invoke(app, [*args, "2026-07-20"]).exit_code == 1  # no partition


def test_empty_day_compares_to_an_empty_table() -> None:
    out = compare_structures(structures_frame([]), leg_mids(legs_frame([], {}), mids()))
    assert out.empty and "edge_bp" in out.columns
