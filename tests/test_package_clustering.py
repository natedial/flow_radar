from __future__ import annotations

from datetime import datetime, timezone

from flow_radar.dv01.static import StaticTenorDv01
from flow_radar.matchers.registry import match_cluster
from flow_radar.models import StructureType, SwapLeg


TS = datetime(2026, 7, 22, 20, 13, 59, tzinfo=timezone.utc)


def _leg(
    leg_id: str,
    tenor_label: str,
    tenor_years: float,
    notional_mm: float,
    rate: float,
    package_key: str | None = None,
) -> SwapLeg:
    return SwapLeg(
        leg_id=leg_id,
        timestamp=TS,
        tenor_years=tenor_years,
        tenor_label=tenor_label,
        notional_mm=notional_mm,
        fixed_rate=rate,
        pay_fixed_sign=1,
        package_key=package_key,
    )


def test_large_package_dump_emits_outrights_only() -> None:
    dv01 = StaticTenorDv01(
        {"2y": 1.9, "5y": 4.5, "7y": 6.1, "10y": 8.5, "20y": 14.0, "30y": 17.0},
        tolerance=0.15,
    )
    # Many DV01-plausible legs in one package key → must not invent flies/spreads
    legs = []
    for i in range(20):
        legs.append(_leg(f"a{i}", "5y", 5, 300, 4.0, package_key="dump:11531191"))
        legs.append(_leg(f"b{i}", "10y", 10, 320, 4.1, package_key="dump:11531191"))
        legs.append(_leg(f"c{i}", "30y", 30, 80, 4.2, package_key="dump:11531191"))
    hits = match_cluster(legs, dv01)
    assert all(h.structure_type == StructureType.OUTRIGHT for h in hits)
    assert len(hits) == len(legs)


def test_small_package_still_matches_fly() -> None:
    dv01 = StaticTenorDv01(
        {"5y": 4.5, "10y": 8.5, "30y": 17.0},
        tolerance=0.15,
    )
    n5 = 56.0
    n30 = n5 * 4.5 / 17.0
    n10 = 2.0 * (n5 * 4.5) / 8.5
    hits = match_cluster(
        [
            _leg("w1", "5y", 5, n5, 3.90, package_key="fly:-0.00043"),
            _leg("belly", "10y", 10, n10, 4.00, package_key="fly:-0.00043"),
            _leg("w2", "30y", 30, n30, 4.10, package_key="fly:-0.00043"),
        ],
        dv01,
    )
    assert len(hits) == 1
    assert hits[0].structure_type == StructureType.FLY


def test_separate_package_keys_do_not_cross_match() -> None:
    dv01 = StaticTenorDv01({"2y": 1.9, "10y": 8.5}, tolerance=0.15)
    n2 = 250.0
    n10 = n2 * 1.9 / 8.5
    hits = match_cluster(
        [
            _leg("a", "2y", 2, n2, 3.80, package_key="pkgA"),
            _leg("b", "10y", 10, n10, 4.00, package_key="pkgB"),
        ],
        dv01,
    )
    assert all(h.structure_type == StructureType.OUTRIGHT for h in hits)
    assert len(hits) == 2
