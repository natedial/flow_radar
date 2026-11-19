from __future__ import annotations

from datetime import datetime, timedelta, timezone

from flow_radar.dv01.static import StaticTenorDv01
from flow_radar.matchers.registry import match_cluster
from flow_radar.models import StructureType, SwapLeg

from conftest import make_leg


PER_MM = {"2y": 190.0, "5y": 450.0, "7y": 610.0, "10y": 850.0, "20y": 1400.0, "30y": 1700.0}

TS = datetime(2026, 7, 22, 20, 13, 59, tzinfo=timezone.utc)


def _leg(
    leg_id: str,
    tenor_label: str,
    tenor_years: float,
    notional_mm: float,
    rate: float,
    package_key: str | None = None,
) -> SwapLeg:
    return make_leg(
        leg_key=leg_id,
        event_ts=TS,
        tenor_years=tenor_years,
        tenor_label=tenor_label,
        notional_mm=notional_mm,
        rate=rate,
        dv01=notional_mm * PER_MM[tenor_label],
        package_key=package_key,
    )


def test_large_package_dump_emits_outrights_only() -> None:
    dv01 = StaticTenorDv01({2: 190, 5: 450, 7: 610, 10: 850, 20: 1400, 30: 1700}, tolerance=0.15)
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
    dv01 = StaticTenorDv01({2: 190, 5: 450, 7: 610, 10: 850, 20: 1400, 30: 1700}, tolerance=0.15)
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
    dv01 = StaticTenorDv01({2: 190, 5: 450, 7: 610, 10: 850, 20: 1400, 30: 1700}, tolerance=0.15)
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


def _pkg_leg(i: int, key: str | None, seconds: float = 0.0) -> SwapLeg:
    return make_leg(leg_key=f"P{i}", event_ts=TS + timedelta(seconds=seconds), package_key=key)


def test_size_packages_counts_a_package_split_across_seconds() -> None:
    from flow_radar.cluster import size_packages

    legs = [_pkg_leg(i, "pkg:876,962", 0) for i in range(15)]
    legs += [_pkg_leg(100 + i, "pkg:876,962", 1) for i in range(10)]
    sized = size_packages(legs)
    assert {leg.package_legs for leg in sized} == {25}


def test_size_packages_separates_same_key_far_apart_and_leaves_unlinked() -> None:
    from flow_radar.cluster import size_packages

    legs = [_pkg_leg(1, "pkg:0", 0), _pkg_leg(2, "pkg:0", 0), _pkg_leg(3, "pkg:0", 600), _pkg_leg(4, None)]
    sized = {leg.leg_key: leg.package_legs for leg in size_packages(legs)}
    assert sized == {"P1": 2, "P2": 2, "P3": 1, "P4": None}


def test_size_packages_gives_each_package_its_own_stable_id() -> None:
    from flow_radar.cluster import size_packages

    legs = [_pkg_leg(1, "pkg:0", 0), _pkg_leg(2, "pkg:0", 0), _pkg_leg(3, "pkg:0", 600), _pkg_leg(4, None)]
    ids = {leg.leg_key: leg.package_id for leg in size_packages(legs)}
    assert ids["P1"] == ids["P2"] is not None
    assert ids["P3"] not in (None, ids["P1"])  # same price key, different package
    assert ids["P4"] is None
    assert {leg.leg_key: leg.package_id for leg in size_packages(reversed(legs))} == ids


def test_split_compressions_excludes_packages_over_twenty_legs() -> None:
    from flow_radar.cluster import MAX_PACKAGE_LEGS, size_packages, split_compressions

    assert MAX_PACKAGE_LEGS == 20
    big = [_pkg_leg(i, "pkg:big") for i in range(21)]
    small = [_pkg_leg(100 + i, "pkg:small") for i in range(20)]
    kept, excluded = split_compressions(size_packages(big + small + [_pkg_leg(999, None)]))
    assert {leg.leg_key for leg in excluded} == {leg.leg_key for leg in big}
    assert len(kept) == 21
