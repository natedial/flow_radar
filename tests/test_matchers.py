from __future__ import annotations

from datetime import datetime, timezone

import pytest

from flow_radar.dv01.static import StaticTenorDv01
from flow_radar.matchers.registry import match_cluster
from flow_radar.models import Confidence, StructureType, SwapLeg


TS = datetime(2026, 7, 21, 14, 30, 0, tzinfo=timezone.utc)


def leg(
    leg_id: str,
    tenor_label: str,
    tenor_years: float,
    notional_mm: float,
    rate: float,
    pay_fixed_sign: int,
) -> SwapLeg:
    return SwapLeg(
        leg_id=leg_id,
        timestamp=TS,
        tenor_years=tenor_years,
        tenor_label=tenor_label,
        notional_mm=notional_mm,
        fixed_rate=rate,
        pay_fixed_sign=pay_fixed_sign,
    )


@pytest.fixture
def dv01() -> StaticTenorDv01:
    return StaticTenorDv01(
        {
            "2y": 1.90,
            "5y": 4.50,
            "10y": 8.50,
            "30y": 17.00,
        },
        tolerance=0.15,
    )


def test_outright_label(dv01: StaticTenorDv01) -> None:
    hits = match_cluster(
        [leg("a", "10y", 10, 250, 4.07, 1)],
        dv01,
    )
    assert len(hits) == 1
    assert hits[0].structure_type == StructureType.OUTRIGHT
    assert hits[0].label == "10y SFR 250mm 4.07"
    assert hits[0].size_mm == 250
    assert hits[0].level == pytest.approx(4.07)


def test_spread_2s10s(dv01: StaticTenorDv01) -> None:
    # DV01-neutral: N2 * 1.9 ≈ N10 * 8.5 → N10 ≈ N2 * 1.9/8.5
    n2 = 250.0
    n10 = n2 * 1.90 / 8.50
    hits = match_cluster(
        [
            leg("a", "2y", 2, n2, 3.80, 1),
            leg("b", "10y", 10, n10, 4.00, -1),
        ],
        dv01,
    )
    assert len(hits) == 1
    assert hits[0].structure_type == StructureType.SPREAD
    assert hits[0].label.startswith("2s10s")
    assert hits[0].size_mm == pytest.approx(250)
    assert "250mm" in hits[0].label
    # (3.80 - 4.00) * 100 = -20 bp
    assert hits[0].level == pytest.approx(-20.0)


def test_fly_5y10y30y_wing_size(dv01: StaticTenorDv01) -> None:
    # Wing DV01s ≈ half belly: N5*4.5 ≈ N30*17 ≈ 0.5 * N10*8.5
    n5 = 300.0
    n30 = n5 * 4.50 / 17.00
    n10 = 2.0 * (n5 * 4.50) / 8.50
    hits = match_cluster(
        [
            leg("a", "5y", 5, n5, 3.90, 1),
            leg("b", "10y", 10, n10, 4.00, -1),
            leg("c", "30y", 30, n30, 4.10, 1),
        ],
        dv01,
    )
    assert len(hits) == 1
    assert hits[0].structure_type == StructureType.FLY
    assert hits[0].label.startswith("5y10y30y Fly")
    # size = shorter-tenor wing (5y) = 300
    assert hits[0].size_mm == pytest.approx(300)
    assert "300mm" in hits[0].label
    # (3.90 - 2*4.00 + 4.10) * 100 = 0 bp
    assert hits[0].level == pytest.approx(0.0)


def test_fly_leftover_outright(dv01: StaticTenorDv01) -> None:
    n5 = 300.0
    n30 = n5 * 4.50 / 17.00
    n10 = 2.0 * (n5 * 4.50) / 8.50
    hits = match_cluster(
        [
            leg("a", "5y", 5, n5, 3.90, 1),
            leg("b", "10y", 10, n10, 4.00, -1),
            leg("c", "30y", 30, n30, 4.10, 1),
            leg("d", "2y", 2, 100, 3.70, 1),
        ],
        dv01,
    )
    types = {h.structure_type for h in hits}
    assert StructureType.FLY in types
    assert StructureType.OUTRIGHT in types
    assert sum(1 for h in hits if h.structure_type == StructureType.OUTRIGHT) == 1
    leftover = next(h for h in hits if h.structure_type == StructureType.OUTRIGHT)
    assert leftover.label == "2y SFR 100mm 3.70"


def test_non_dv01_neutral_not_forced_as_spread(dv01: StaticTenorDv01) -> None:
    hits = match_cluster(
        [
            leg("a", "2y", 2, 250, 3.80, 1),
            leg("b", "10y", 10, 250, 4.00, -1),  # far from DV01 neutral
        ],
        dv01,
    )
    assert all(h.structure_type == StructureType.OUTRIGHT for h in hits)
    assert len(hits) == 2


def test_confidence_high_when_tight(dv01: StaticTenorDv01) -> None:
    n2 = 250.0
    n10 = n2 * 1.90 / 8.50
    hits = match_cluster(
        [
            leg("a", "2y", 2, n2, 3.80, 1),
            leg("b", "10y", 10, n10, 4.00, -1),
        ],
        dv01,
    )
    assert hits[0].confidence == Confidence.HIGH
