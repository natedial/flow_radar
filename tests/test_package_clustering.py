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


def _pkg_leg(i: int, key: str | None, seconds: float = 0.0, exec_seconds: float | None = None) -> SwapLeg:
    ex_s = seconds if exec_seconds is None else exec_seconds
    return make_leg(
        leg_key=f"P{i}",
        event_ts=TS + timedelta(seconds=seconds),
        execution_ts=TS + timedelta(seconds=ex_s),
        package_key=key,
    )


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


def test_size_packages_joins_block_delayed_legs_sharing_execution_ts() -> None:
    from flow_radar.cluster import size_packages

    # Same execution_ts and package_key, but leg 2 disseminated 15 minutes later (block delay)
    legs = [_pkg_leg(1, "pkg:TWSF:p:3:0.001", seconds=0, exec_seconds=0), _pkg_leg(2, "pkg:TWSF:p:3:0.001", seconds=900, exec_seconds=0)]
    sized = size_packages(legs)
    assert {l.package_legs for l in sized} == {2}
    assert len({l.package_id for l in sized}) == 1


def test_cluster_for_matching_keeps_multi_second_fly_intact() -> None:
    from flow_radar.cluster import cluster_for_matching, size_packages

    dv01 = StaticTenorDv01({5: 450, 10: 850, 30: 1700}, tolerance=0.15)
    n5 = 56.0
    n30 = n5 * 4.5 / 17.0
    n10 = 2.0 * (n5 * 4.5) / 8.5
    legs = [
        make_leg(leg_key="w1", event_ts=TS, execution_ts=TS, tenor_years=5, tenor_label="5y", notional_mm=n5, rate=3.9, dv01=n5 * 450, package_key="pkg:BBSF:p:3:-0.00043"),
        make_leg(leg_key="belly", event_ts=TS + timedelta(seconds=1), execution_ts=TS, tenor_years=10, tenor_label="10y", notional_mm=n10, rate=4.0, dv01=n10 * 850, package_key="pkg:BBSF:p:3:-0.00043"),
        make_leg(leg_key="w2", event_ts=TS + timedelta(seconds=1), execution_ts=TS, tenor_years=30, tenor_label="30y", notional_mm=n30, rate=4.1, dv01=n30 * 1700, package_key="pkg:BBSF:p:3:-0.00043"),
    ]
    sized = size_packages(legs)
    hits = [h for cl in cluster_for_matching(sized) for h in match_cluster(cl, dv01)]
    assert len(hits) == 1
    assert hits[0].structure_type is StructureType.FLY


def test_unlinked_legs_with_different_execution_ts_or_platform_do_not_match() -> None:
    dv01 = StaticTenorDv01({2: 190, 10: 850}, tolerance=0.15)
    n2 = 250.0
    n10 = n2 * 1.9 / 8.5
    # Same event_ts, different execution_ts (1 hour apart)
    diff_exec = [
        make_leg(leg_key="a", event_ts=TS, execution_ts=TS, tenor_years=2, tenor_label="2y", notional_mm=n2, dv01=n2 * 190, platform="BILT"),
        make_leg(leg_key="b", event_ts=TS, execution_ts=TS + timedelta(hours=1), tenor_years=10, tenor_label="10y", notional_mm=n10, dv01=n10 * 850, platform="BILT"),
    ]
    assert all(h.structure_type is StructureType.OUTRIGHT for h in match_cluster(diff_exec, dv01))

    # Same execution_ts, different platforms
    diff_plat = [
        make_leg(leg_key="a", event_ts=TS, execution_ts=TS, tenor_years=2, tenor_label="2y", notional_mm=n2, dv01=n2 * 190, platform="TWSF"),
        make_leg(leg_key="b", event_ts=TS, execution_ts=TS, tenor_years=10, tenor_label="10y", notional_mm=n10, dv01=n10 * 850, platform="BBSF"),
    ]
    assert all(h.structure_type is StructureType.OUTRIGHT for h in match_cluster(diff_plat, dv01))


def test_split_compressions_excludes_packages_over_twenty_legs() -> None:
    from flow_radar.cluster import MAX_PACKAGE_LEGS, size_packages, split_compressions

    assert MAX_PACKAGE_LEGS == 20
    big = [_pkg_leg(i, "pkg:big") for i in range(21)]
    # 20-leg unseasoned multi-tenor package (spread across 2y..10y): not a consolidation
    small = [
        make_leg(
            leg_key=f"P{100 + i}",
            event_ts=TS,
            execution_ts=TS,
            tenor_years=float(2 + (i % 9)),
            tenor_label=f"{2 + (i % 9)}y",
            package_key="pkg:small",
        )
        for i in range(20)
    ]
    kept, excluded = split_compressions(size_packages(big + small + [_pkg_leg(999, None)]))
    assert {leg.leg_key for leg in excluded} == {leg.leg_key for leg in big}
    assert len(kept) == 21


def test_seasoned_consolidation_excluded_while_mac_fly_kept() -> None:
    from datetime import date
    from flow_radar.cluster import size_packages, split_compressions

    # 3 seasoned 10y IMMs rolled into 1 fresh 10y IMM (same sector, end_span = 1.0y) -> compression
    consol = [
        make_leg(leg_key="c1", event_ts=TS, execution_ts=TS, effective_date=date(2025, 12, 17),
                 tenor_years=9.0, tenor_label="9y", package_key="pkg:consol"),
        make_leg(leg_key="c2", event_ts=TS, execution_ts=TS, effective_date=date(2026, 3, 18),
                 tenor_years=9.3, tenor_label="9.3y", package_key="pkg:consol"),
        make_leg(leg_key="c3", event_ts=TS, execution_ts=TS, effective_date=date(2026, 6, 17),
                 tenor_years=9.8, tenor_label="9.8y", package_key="pkg:consol"),
        make_leg(leg_key="c4", event_ts=TS, execution_ts=TS, effective_date=date(2026, 7, 23),
                 tenor_years=10.0, tenor_label="10y", package_key="pkg:consol"),
    ]
    # 3-leg MAC fly across 5y / 7y / 30y (seasoned IMM effective date, but wide 25y end_span) -> KEPT
    mac_fly = [
        make_leg(leg_key="m1", event_ts=TS, execution_ts=TS, effective_date=date(2026, 6, 17),
                 tenor_years=5.0, tenor_label="5y", package_key="pkg:macfly"),
        make_leg(leg_key="m2", event_ts=TS, execution_ts=TS, effective_date=date(2026, 6, 17),
                 tenor_years=7.0, tenor_label="7y", package_key="pkg:macfly"),
        make_leg(leg_key="m3", event_ts=TS, execution_ts=TS, effective_date=date(2026, 6, 17),
                 tenor_years=29.9, tenor_label="29.9y", package_key="pkg:macfly"),
    ]
    kept, excluded = split_compressions(size_packages(consol + mac_fly))
    assert {l.leg_key for l in excluded} == {"c1", "c2", "c3", "c4"}
    assert all(l.compression is True for l in excluded)
    assert {l.leg_key for l in kept} == {"m1", "m2", "m3"}
    assert all(l.compression is False for l in kept)


def test_ufro_multi_coupon_imm_consolidation_excluded_while_allocated_roll_kept() -> None:
    from datetime import date
    from flow_radar.cluster import size_packages, split_compressions

    # Multi-tenor N-into-1 UFRO IMM roll consolidation (upcoming Dec IMM -> Mar IMM, multiple legacy coupons)
    consol = [
        make_leg(leg_key="u1", event_ts=TS, execution_ts=TS, effective_date=date(2026, 12, 16),
                 expiration_date=date(2036, 12, 16), tenor_years=10.0, tenor_label="10y",
                 forward_start_years=0.0, rate=4.67, upfront_type="UFRO", package_key="pkg:uconsol"),
        make_leg(leg_key="u2", event_ts=TS, execution_ts=TS, effective_date=date(2026, 12, 16),
                 expiration_date=date(2036, 12, 16), tenor_years=10.0, tenor_label="10y",
                 forward_start_years=0.0, rate=4.79, upfront_type="UFRO", package_key="pkg:uconsol"),
        make_leg(leg_key="u3", event_ts=TS, execution_ts=TS, effective_date=date(2027, 3, 17),
                 expiration_date=date(2037, 3, 17), tenor_years=10.0, tenor_label="10y",
                 forward_start_years=0.25, rate=4.62, upfront_type="UFRO", package_key="pkg:uconsol"),
        make_leg(leg_key="u4", event_ts=TS, execution_ts=TS, effective_date=date(2026, 12, 16),
                 expiration_date=date(2056, 12, 16), tenor_years=30.0, tenor_label="30y",
                 forward_start_years=0.0, rate=4.75, upfront_type="UFRO", package_key="pkg:uconsol"),
        make_leg(leg_key="u5", event_ts=TS, execution_ts=TS, effective_date=date(2026, 12, 16),
                 expiration_date=date(2056, 12, 16), tenor_years=30.0, tenor_label="30y",
                 forward_start_years=0.0, rate=4.85, upfront_type="UFRO", package_key="pkg:uconsol"),
        make_leg(leg_key="u6", event_ts=TS, execution_ts=TS, effective_date=date(2027, 3, 17),
                 expiration_date=date(2057, 3, 17), tenor_years=30.0, tenor_label="30y",
                 forward_start_years=0.25, rate=4.71, upfront_type="UFRO", package_key="pkg:uconsol"),
    ]
    # Clean 3-account allocated 1-rate IMM roll (same single coupon on Dec, same single coupon on Mar) -> KEPT
    alloc_roll = [
        make_leg(leg_key=f"ar_d{i}", event_ts=TS, execution_ts=TS, effective_date=date(2026, 12, 16),
                 expiration_date=date(2030, 12, 16), tenor_years=4.0, tenor_label="4y",
                 forward_start_years=0.0, notional_mm=n, rate=4.536, upfront_type="UFRO", package_key="pkg:aroll")
        for i, n in enumerate([10.0, 20.0, 40.0])
    ] + [
        make_leg(leg_key=f"ar_m{i}", event_ts=TS, execution_ts=TS, effective_date=date(2027, 3, 17),
                 expiration_date=date(2031, 3, 17), tenor_years=4.0, tenor_label="4y",
                 forward_start_years=0.25, notional_mm=n, rate=4.533, upfront_type="UFRO", package_key="pkg:aroll")
        for i, n in enumerate([10.0, 20.0, 40.0])
    ]
    kept, excluded = split_compressions(size_packages(consol + alloc_roll))
    assert {l.leg_key for l in excluded} == {l.leg_key for l in consol}
    assert {l.leg_key for l in kept} == {l.leg_key for l in alloc_roll}


def test_same_end_and_multi_tenor_ufro_compressions_excluded_while_allocated_fly_kept() -> None:
    from datetime import date
    from flow_radar.cluster import size_packages, split_compressions

    # 1. Same-end-date multi-coupon UFRO compression (6 legs on one 30y swap at 3 coupons) -> EXCLUDED
    same_end = [
        make_leg(
            leg_key=f"se{i}", event_ts=TS, execution_ts=TS,
            effective_date=date(2027, 4, 20), expiration_date=date(2057, 4, 20),
            tenor_years=30.0, tenor_label="30y", forward_start_years=0.75,
            rate=r, upfront_type="UFRO", package_key="pkg:same_end",
        )
        for i, r in enumerate([4.30, 4.30, 4.786, 4.786, 5.009, 5.009])
    ]

    # 2. Multi-tenor (>=4 mats) multi-coupon UFRO switch/compression (2y/5y/10y/30y x 2 coupons) -> EXCLUDED
    multi_tenor = [
        make_leg(
            leg_key=f"mt_{t}_{j}", event_ts=TS, execution_ts=TS,
            effective_date=date(2026, 12, 16), expiration_date=date(2026 + t, 12, 16),
            tenor_years=float(t), tenor_label=f"{t}y", forward_start_years=0.4,
            rate=r, upfront_type="UFRO", package_key="pkg:mt_switch",
        )
        for t, (r1, r2) in [(2, (4.01, 4.97)), (5, (4.03, 4.99)), (10, (4.20, 5.07)), (30, (4.39, 5.12))]
        for j, r in enumerate((r1, r2))
    ]

    # 3. Allocated 3-maturity Pod Shop UFRO fly (2 coupons per leg, only 3 maturities) -> KEPT
    alloc_fly = [
        make_leg(
            leg_key=f"af_{f}_{j}", event_ts=TS, execution_ts=TS,
            effective_date=date(2026 + f, 11, 28), expiration_date=date(2031 + f, 11, 28),
            tenor_years=5.0, tenor_label="5y", forward_start_years=float(f),
            rate=r, upfront_type="UFRO", package_key="pkg:alloc_fly",
        )
        for f, (r1, r2) in [(10, (4.938, 4.990)), (15, (4.925, 4.950)), (20, (4.542, 4.548))]
        for j, r in enumerate((r1, r2))
    ]

    kept, excluded = split_compressions(size_packages(same_end + multi_tenor + alloc_fly))
    assert {l.leg_key for l in excluded} == {l.leg_key for l in same_end + multi_tenor}
    assert {l.leg_key for l in kept} == {l.leg_key for l in alloc_fly}


def test_seasoned_multi_maturity_portfolio_excluded_while_half_seasoned_roll_kept() -> None:
    from datetime import date
    from flow_radar.cluster import size_packages, split_compressions

    # 1. 6-leg seasoned portfolio unwind (5/6 seasoned across 6 maturities) -> EXCLUDED
    seas_port = [
        make_leg(
            leg_key=f"sp{i}", event_ts=TS, execution_ts=TS,
            effective_date=date(2025, 1 + i, 15) if i < 5 else date(2026, 7, 23),
            expiration_date=date(2028 + i * 2, 1 + i, 15),
            tenor_years=float(3 + i * 2), tenor_label=f"{3 + i * 2}y",
            package_key="pkg:seas_port",
        )
        for i in range(6)
    ]

    # 2. 6-leg asymmetric IMM roll (3 seasoned + 3 new = 50%, NOT strict majority) -> KEPT
    imm_roll = [
        make_leg(
            leg_key=f"ir_old_{t}", event_ts=TS, execution_ts=TS,
            effective_date=date(2026, 6, 17), expiration_date=date(2026 + t, 6, 17),
            tenor_years=float(t), tenor_label=f"{t}y",
            upfront_type="UFRO", rate=4.60, package_key="pkg:imm_roll",
        )
        for t in (10, 15, 20)
    ] + [
        make_leg(
            leg_key=f"ir_new_{t}", event_ts=TS, execution_ts=TS,
            effective_date=date(2026, 9, 16), expiration_date=date(2026 + t, 9, 16),
            tenor_years=float(t), tenor_label=f"{t}y", forward_start_years=0.16,
            upfront_type="UFRO", rate=4.55, package_key="pkg:imm_roll",
        )
        for t in (10, 15, 20)
    ]

    kept, excluded = split_compressions(size_packages(seas_port + imm_roll))
    assert {l.leg_key for l in excluded} == {l.leg_key for l in seas_port}
    assert {l.leg_key for l in kept} == {l.leg_key for l in imm_roll}


