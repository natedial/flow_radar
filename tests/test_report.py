from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from flow_radar.cluster import cluster_by_timestamp
from flow_radar.dv01.static import StaticTenorDv01
from flow_radar.lifecycle import resolve_lifecycle
from flow_radar.matchers.registry import match_cluster
from flow_radar.normalize import normalize_frame
from flow_radar.report import RunReport, build_report, format_report

CONFIG = Path(__file__).resolve().parents[1] / "config" / "dv01_static.yaml"


@pytest.fixture
def fixture_report(sdr_sample) -> RunReport:
    dv01 = StaticTenorDv01.from_yaml(CONFIG)
    life = resolve_lifecycle(sdr_sample)
    norm = normalize_frame(life.trades, dv01=dv01)
    hits = []
    for cluster in cluster_by_timestamp([l for l in norm.legs if l.status == "active"]):
        hits.extend(match_cluster(cluster, dv01))
    return build_report(
        file_date=date(2026, 7, 22),
        files_loaded=[date(2026, 7, 22)],
        files_skipped=[date(2026, 7, 21)],
        partitions_written=[date(2026, 7, 22)],
        rows_in_window=len(sdr_sample),
        lifecycle=life,
        rejects=norm.rejects,
        legs=norm.legs,
        legs_late_report=0,
        hits=hits,
        meaningful_cutoff=dv01.meaningful_cutoff,
    )


def test_report_counts(fixture_report: RunReport) -> None:
    r = fixture_report
    assert r.level_source_counts["unrecovered_upfront"] >= 2
    assert r.level_source_counts["package_price"] >= 1
    assert r.package_checked >= 1
    assert r.package_agreed <= r.package_checked
    assert r.legs_capped >= 1
    assert r.amendments_applied >= 1
    assert r.lifecycle_dropped.get("not_new_trade", 0) >= 1
    assert r.structure_counts["fly"] >= 1
    assert r.rows_in_window == 30
    assert r.legs_kept >= 20


def test_worst_disagreements_list_leg_and_package_levels(fixture_report: RunReport) -> None:
    for label, leg_level, package_bp in fixture_report.worst_disagreements:
        assert isinstance(label, str)
        assert abs(abs(leg_level) - abs(package_bp)) > 0.5


def test_format_lists_skipped_files_and_agreement_share(fixture_report: RunReport) -> None:
    report = fixture_report
    report.package_checked, report.package_agreed = 4, 3
    text = format_report(report)
    assert "skipped: 2026-07-21" in text
    assert "3 of 4" in text
    assert "level sources" in text
    assert "package_price" in text
    assert "meaningful" in text


def test_report_excludes_swap_spread_boxes_from_disagreements() -> None:
    from conftest import make_leg
    from flow_radar.lifecycle import LifecycleResult
    import pandas as pd

    dv01 = StaticTenorDv01.from_yaml(CONFIG)
    box = [
        make_leg(leg_key="b5", tenor_label="5y", tenor_years=5.0, notional_mm=90, rate=4.55867, dv01=40_500.0,
                 package_indicator=True, package_key="pkg:b", package_id="pkg-b", package_legs=2,
                 package_spread=-0.0010375, package_spread_notation=3),
        make_leg(leg_key="b10", tenor_label="10y", tenor_years=10.0, notional_mm=50, rate=4.61736, dv01=42_500.0,
                 package_indicator=True, package_key="pkg:b", package_id="pkg-b", package_legs=2,
                 package_spread=-0.0010375, package_spread_notation=3),
    ]
    hits = match_cluster(box, dv01)
    r = build_report(
        file_date=date(2026, 7, 22),
        files_loaded=[date(2026, 7, 22)],
        files_skipped=[],
        partitions_written=[date(2026, 7, 22)],
        rows_in_window=2,
        lifecycle=LifecycleResult(trades=pd.DataFrame()),
        rejects={},
        legs=box,
        legs_late_report=0,
        hits=hits,
        meaningful_cutoff=dv01.meaningful_cutoff,
    )
    assert r.swap_spread_count == 1
    assert r.swap_spread_boxes == 1
    assert r.package_checked == 0
    assert r.worst_disagreements == []
    assert "swap spreads:      1 (0 single-leg, 1 curve boxes)" in format_report(r)
