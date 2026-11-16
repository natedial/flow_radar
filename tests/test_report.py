from __future__ import annotations

from datetime import datetime, timezone

from flow_radar.models import Confidence, LevelSource, StructureHit, StructureType, SwapLeg
from flow_radar.report import build_report, format_report

from conftest import make_leg


def _hit(structure_type: StructureType, label: str, level: float | None = 0.0) -> StructureHit:
    ts = datetime(2026, 7, 21, 14, 30, tzinfo=timezone.utc)
    leg = make_leg(leg_key="a", event_ts=ts, notional_mm=100, rate=4.0)
    return StructureHit(
        structure_key="k",
        structure_type=structure_type,
        label=label,
        tenors=("10y",),
        size_mm=100,
        dv01=85_000.0,
        meaningful=True,
        level=level,
        level_source=LevelSource.LEG_RATES if level is not None else LevelSource.UNRECOVERED,
        raw_package_value=None,
        package_agrees=None,
        confidence=Confidence.HIGH,
        legs=(leg,),
        execution_ts=ts,
        event_ts=ts,
        status="active",
    )


def test_build_report_counts_and_top_labels() -> None:
    hits = [
        _hit(StructureType.OUTRIGHT, "10y SFR 100mm 4.00"),
        _hit(StructureType.OUTRIGHT, "5y SFR 50mm 3.90"),
        _hit(StructureType.SPREAD, "2s10s 100mm -12", -12.0),
        _hit(StructureType.FLY, "5y10y30y Fly 100mm -14", -14.0),
        _hit(StructureType.SPREAD, "5s10s 45mm", None),
    ]
    report = build_report(
        day="2026-07-21",
        rows_in_file=1000,
        legs_kept=10,
        rejects={"not_vanilla_sofr": 50, "missing_fixed_rate": 5},
        hits=hits,
        top_n=3,
    )
    assert report.structure_counts["outright"] == 2
    assert report.structure_counts["spread"] == 2
    assert report.structure_counts["fly"] == 1
    assert report.packages_without_level == 1
    assert report.rejects["not_vanilla_sofr"] == 50
    text = format_report(report)
    assert "2026-07-21" in text
    assert "outright" in text
    assert "not_vanilla_sofr" in text
