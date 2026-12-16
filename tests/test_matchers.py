from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path
import random

import pytest

from flow_radar.dv01.static import StaticTenorDv01
from flow_radar.lifecycle import resolve_lifecycle
from flow_radar.matchers.registry import match_cluster
from flow_radar.normalize import normalize_frame
from flow_radar.models import Confidence, LevelSource, StructureType, SwapLeg

from conftest import make_leg


PER_MM = {"2y": 190.0, "5y": 450.0, "7y": 610.0, "10y": 850.0, "20y": 1400.0, "30y": 1700.0}

TS = datetime(2026, 7, 21, 14, 30, 0, tzinfo=timezone.utc)


def leg(
    leg_id: str,
    tenor_label: str,
    tenor_years: float,
    notional_mm: float,
    rate: float,
) -> SwapLeg:
    return make_leg(
        leg_key=leg_id,
        event_ts=TS,
        tenor_years=tenor_years,
        tenor_label=tenor_label,
        notional_mm=notional_mm,
        rate=rate,
        dv01=notional_mm * PER_MM[tenor_label],
    )


@pytest.fixture
def dv01() -> StaticTenorDv01:
    return StaticTenorDv01({2: 190, 5: 450, 7: 610, 10: 850, 20: 1400, 30: 1700}, tolerance=0.15)


def test_outright_label(dv01: StaticTenorDv01) -> None:
    hits = match_cluster(
        [leg("a", "10y", 10, 250, 4.07)],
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
            leg("a", "2y", 2, n2, 3.80),
            leg("b", "10y", 10, n10, 4.00),
        ],
        dv01,
    )
    assert len(hits) == 1
    assert hits[0].structure_type == StructureType.CURVE
    assert hits[0].label.startswith("2s10s")
    assert hits[0].size_mm == pytest.approx(250)
    assert "250mm" in hits[0].label
    # long minus short: (4.00 - 3.80) * 100 = +20 bp
    assert hits[0].level == pytest.approx(20.0)


def test_fly_5y10y30y_wing_size(dv01: StaticTenorDv01) -> None:
    # Wing DV01s ≈ half belly: N5*4.5 ≈ N30*17 ≈ 0.5 * N10*8.5
    n5 = 300.0
    n30 = n5 * 4.50 / 17.00
    n10 = 2.0 * (n5 * 4.50) / 8.50
    hits = match_cluster(
        [
            leg("a", "5y", 5, n5, 3.90),
            leg("b", "10y", 10, n10, 4.00),
            leg("c", "30y", 30, n30, 4.10),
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
            leg("a", "5y", 5, n5, 3.90),
            leg("b", "10y", 10, n10, 4.00),
            leg("c", "30y", 30, n30, 4.10),
            leg("d", "2y", 2, 100, 3.70),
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
            leg("a", "2y", 2, 250, 3.80),
            leg("b", "10y", 10, 250, 4.00),  # far from DV01 neutral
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
            leg("a", "2y", 2, n2, 3.80),
            leg("b", "10y", 10, n10, 4.00),
        ],
        dv01,
    )
    assert hits[0].confidence == Confidence.HIGH


CONFIG = Path(__file__).resolve().parents[1] / "config" / "dv01_static.yaml"


@pytest.fixture
def config_dv01() -> StaticTenorDv01:
    return StaticTenorDv01.from_yaml(CONFIG)


@pytest.fixture
def fixture_hits(sdr_sample, config_dv01):
    from flow_radar.cluster import cluster_by_timestamp

    legs = normalize_frame(resolve_lifecycle(sdr_sample).trades, dv01=config_dv01).legs
    hits = []
    for cluster in cluster_by_timestamp([l for l in legs if l.status == "active"]):
        hits.extend(match_cluster(cluster, config_dv01))
    return hits


def one_hit(hits, leg_key: str):
    found = [h for h in hits if leg_key in h.leg_keys]
    assert len(found) == 1
    return found[0]


def test_fixture_decimal_fly(fixture_hits) -> None:
    hit = one_hit(fixture_hits, "4344048546000000701")
    assert hit.structure_type is StructureType.FLY
    assert hit.tenors == ("5y", "10y", "30y")
    assert hit.size_mm == 56
    assert hit.dv01 == pytest.approx(25_200)
    assert hit.level == pytest.approx(-4.336)
    assert hit.level_source is LevelSource.PACKAGE_PRICE
    assert hit.raw_package_value == -0.0004336
    assert hit.package_agrees is True
    assert hit.label == "5y10y30y Fly 56mm -4.3"
    assert hit.meaningful is False
    assert hit.execution_ts == datetime(2026, 7, 22, 20, 0, 47, tzinfo=timezone.utc)
    assert hit.status == "active"


def test_fixture_upfront_spread_has_no_level_and_forward_label(fixture_hits) -> None:
    hit = one_hit(fixture_hits, "4344105605000000301")
    assert hit.structure_type is StructureType.CURVE
    assert hit.level is None
    assert hit.level_source is LevelSource.UNRECOVERED_UPFRONT
    assert hit.label == "3s5s fwd 2m 50mm"
    assert hit.confidence is Confidence.MEDIUM


def test_large_dump_still_outrights(fixture_hits) -> None:
    dump = [h for h in fixture_hits if h.leg_keys[0].startswith("43428891") and h.leg_keys[0] <= "4342889169000000901"]
    assert len(dump) >= 9
    assert all(h.structure_type is StructureType.OUTRIGHT for h in dump)


def _pair(package_key, eff2=date(2026, 7, 23)):
    n6 = 100.0
    n10 = n6 * 530 / 850
    return [
        make_leg(leg_key="s", tenor_label="6y", tenor_years=6.0, notional_mm=n6, rate=3.9, dv01=n6 * 530, package_key=package_key),
        make_leg(leg_key="l", tenor_label="10y", tenor_years=10.0, notional_mm=n10, rate=4.0, dv01=n10 * 850,
                 package_key=package_key, effective_date=eff2),
    ]


def test_odd_tenor_matches_inside_linked_package_only(config_dv01) -> None:
    linked = match_cluster(_pair("pkg:x"), config_dv01)
    assert [h.structure_type for h in linked] == [StructureType.CURVE]
    assert linked[0].label == "6s10s 100mm 10"
    unlinked = match_cluster(_pair(None), config_dv01)
    assert all(h.structure_type is StructureType.OUTRIGHT for h in unlinked)


def test_unlinked_pool_requires_equal_effective_date(config_dv01) -> None:
    n2 = 250.0
    n10 = n2 * 190 / 850
    def legs(eff10):
        return [
            make_leg(leg_key="a", tenor_label="2y", tenor_years=2.0, notional_mm=n2, rate=3.8, dv01=n2 * 190),
            make_leg(leg_key="b", tenor_label="10y", tenor_years=10.0, notional_mm=n10, rate=4.0, dv01=n10 * 850,
                     effective_date=eff10),
        ]
    assert [h.structure_type for h in match_cluster(legs(date(2026, 7, 23)), config_dv01)] == [StructureType.CURVE]
    assert all(h.structure_type is StructureType.OUTRIGHT for h in match_cluster(legs(date(2026, 9, 16)), config_dv01))


def test_structure_key_is_order_independent_and_stable(config_dv01) -> None:
    n5 = 300.0
    legs = [
        make_leg(leg_key="a", tenor_label="5y", tenor_years=5, notional_mm=n5, rate=3.9, dv01=n5 * 450),
        make_leg(leg_key="b", tenor_label="10y", tenor_years=10, notional_mm=2 * n5 * 450 / 850, rate=4.0, dv01=2 * n5 * 450),
        make_leg(leg_key="c", tenor_label="30y", tenor_years=30, notional_mm=n5 * 450 / 1700, rate=4.1, dv01=n5 * 450),
    ]
    first = match_cluster(legs, config_dv01)[0].structure_key
    shuffled = legs[:]
    random.Random(1).shuffle(shuffled)
    assert match_cluster(shuffled, config_dv01)[0].structure_key == first
    assert len(first) == 16


def test_meaningful_flag(config_dv01) -> None:
    hit = match_cluster([make_leg(notional_mm=600, dv01=510_000.0)], config_dv01)[0]
    assert hit.dv01 == 510_000 and hit.meaningful is True


def test_forward_outright_label(config_dv01) -> None:
    hit = match_cluster(
        [make_leg(tenor_label="5y", tenor_years=5.0, forward_start_years=1.0, notional_mm=100, rate=4.10, dv01=43_500.0)],
        config_dv01,
    )[0]
    assert hit.label == "1y5y SFR 100mm 4.10"


def test_upfront_outright_has_no_rate_in_label(config_dv01) -> None:
    hit = match_cluster([make_leg(notional_mm=10, rate=3.25, upfront_type="UFRO", upfront_amount=1.0, dv01=8_500.0)], config_dv01)[0]
    assert hit.label == "10y SFR 10mm"
    assert hit.level is None and hit.confidence is Confidence.MEDIUM


def test_capped_notional_spread_and_fly_in_linked_package(config_dv01) -> None:
    # 2y capped at 1100mm+ ($209k floor) vs uncapped 5y 650mm ($292.5k): matches & uses uncapped DV01
    spread_legs = [
        make_leg(leg_key="s2", tenor_label="2y", tenor_years=2.0, notional_mm=1100, notional_capped=True,
                 rate=4.71, dv01=209_000.0, package_key="pkg:cap25", package_id="pkg-cap25", package_legs=2),
        make_leg(leg_key="s5", tenor_label="5y", tenor_years=5.0, notional_mm=650, notional_capped=False,
                 rate=4.54, dv01=292_500.0, package_key="pkg:cap25", package_id="pkg-cap25", package_legs=2),
    ]
    hits = match_cluster(spread_legs, config_dv01)
    assert len(hits) == 1
    assert hits[0].structure_type is StructureType.CURVE
    assert hits[0].dv01 == pytest.approx(292_500.0)
    assert hits[0].meaningful is True
    assert hits[0].confidence is Confidence.MEDIUM

    # 3y/4y/5y fly where 4y belly is capped at 650mm+ ($237.25k floor) while wings are uncapped ~$138k each
    fly_legs = [
        make_leg(leg_key="f3", tenor_label="3y", tenor_years=3.0, notional_mm=490, rate=4.5981,
                 dv01=137_200.0, package_key="pkg:capfly", package_id="pkg-capfly", package_legs=3,
                 package_spread=-0.0002, package_spread_notation=3),
        make_leg(leg_key="f4", tenor_label="4y", tenor_years=4.0, notional_mm=650, notional_capped=True, rate=4.5569,
                 dv01=237_250.0, package_key="pkg:capfly", package_id="pkg-capfly", package_legs=3,
                 package_spread=-0.0002, package_spread_notation=3),
        make_leg(leg_key="f5", tenor_label="5y", tenor_years=5.0, notional_mm=310, rate=4.5356,
                 dv01=139_500.0, package_key="pkg:capfly", package_id="pkg-capfly", package_legs=3,
                 package_spread=-0.0002, package_spread_notation=3),
    ]
    fhits = match_cluster(fly_legs, config_dv01)
    assert len(fhits) == 1
    assert fhits[0].structure_type is StructureType.FLY
    assert fhits[0].level == pytest.approx(-2.0)
    assert fhits[0].confidence is Confidence.MEDIUM


def test_same_tenor_imm_roll_and_forward_spread_match_in_package(config_dv01) -> None:
    # 10y Dec IMM vs 3m10y Mar IMM roll inside a linked package
    roll_legs = [
        make_leg(leg_key="r1", tenor_label="10y", tenor_years=10.0, forward_start_years=0.0,
                 effective_date=date(2026, 12, 16), expiration_date=date(2036, 12, 16),
                 notional_mm=250, rate=4.60, dv01=212_500.0, package_key="pkg:imm", package_id="pkg-imm", package_legs=2),
        make_leg(leg_key="r2", tenor_label="10y", tenor_years=10.0, forward_start_years=0.25,
                 effective_date=date(2027, 3, 17), expiration_date=date(2037, 3, 17),
                 notional_mm=250, rate=4.62, dv01=210_000.0, package_key="pkg:imm", package_id="pkg-imm", package_legs=2),
    ]
    hits = match_cluster(roll_legs, config_dv01)
    assert len(hits) == 1
    assert hits[0].structure_type is StructureType.CURVE
    assert hits[0].label == "10y/3m10y 250mm 2"

    # Same dates (coupon switch) MUST NOT match as a spread
    switch_legs = [
        make_leg(leg_key="sw1", tenor_label="10y", tenor_years=10.0,
                 effective_date=date(2026, 12, 16), expiration_date=date(2036, 12, 16),
                 notional_mm=250, rate=4.25, dv01=212_500.0, package_key="pkg:sw", package_id="pkg-sw", package_legs=2),
        make_leg(leg_key="sw2", tenor_label="10y", tenor_years=10.0,
                 effective_date=date(2026, 12, 16), expiration_date=date(2036, 12, 16),
                 notional_mm=250, rate=4.50, dv01=212_500.0, package_key="pkg:sw", package_id="pkg-sw", package_legs=2),
    ]
    assert [h.structure_type for h in match_cluster(switch_legs, config_dv01)] == [StructureType.OUTRIGHT, StructureType.OUTRIGHT]


def test_weighted_3leg_fly_and_4leg_two_spreads(config_dv01) -> None:
    # 4y/6y/7y weighted fly: w1=$20k + w3=$67k ≈ belly=$85k, package_spread agrees with 2*belly-wings
    wfly = [
        make_leg(leg_key="w1", tenor_label="4y", tenor_years=4.0, notional_mm=55, rate=4.55, dv01=20_075.0,
                 package_key="pkg:wf", package_id="pkg-wf", package_legs=3, package_spread=-0.0295, package_spread_notation=3),
        make_leg(leg_key="b", tenor_label="6y", tenor_years=6.0, notional_mm=160, rate=4.57, dv01=84_800.0,
                 package_key="pkg:wf", package_id="pkg-wf", package_legs=3, package_spread=-0.0295, package_spread_notation=3),
        make_leg(leg_key="w3", tenor_label="7y", tenor_years=7.0, notional_mm=110, rate=4.6195, dv01=67_100.0,
                 package_key="pkg:wf", package_id="pkg-wf", package_legs=3, package_spread=-0.0295, package_spread_notation=3),
    ]
    whits = match_cluster(wfly, config_dv01)
    assert len(whits) == 1
    assert whits[0].structure_type is StructureType.FLY
    assert whits[0].level == pytest.approx(-2.95)
    assert whits[0].confidence is Confidence.MEDIUM

    # 4-leg package: 2 clean spreads (prefer 2 spreads over 1 fly + 1 orphan outright)
    box = [
        make_leg(leg_key="a", tenor_label="1y", tenor_years=1.0, forward_start_years=3.0,
                 effective_date=date(2029, 12, 16), expiration_date=date(2030, 12, 16),
                 notional_mm=180, dv01=15_300.0, package_key="pkg:box", package_id="pkg-box", package_legs=4),
        make_leg(leg_key="b", tenor_label="2y", tenor_years=2.0, forward_start_years=4.0,
                 effective_date=date(2030, 12, 16), expiration_date=date(2032, 12, 16),
                 notional_mm=190, dv01=31_324.0, package_key="pkg:box", package_id="pkg-box", package_legs=4),
        make_leg(leg_key="c", tenor_label="2y", tenor_years=2.0, forward_start_years=6.0,
                 effective_date=date(2032, 12, 16), expiration_date=date(2034, 12, 16),
                 notional_mm=210, dv01=33_600.0, package_key="pkg:box", package_id="pkg-box", package_legs=4),
        make_leg(leg_key="d", tenor_label="10y", tenor_years=10.0, forward_start_years=3.0,
                 effective_date=date(2029, 12, 16), expiration_date=date(2039, 12, 16),
                 notional_mm=21, dv01=15_872.0, package_key="pkg:box", package_id="pkg-box", package_legs=4),
    ]
    bhits = match_cluster(box, config_dv01)
    assert [h.structure_type for h in bhits] == [StructureType.CURVE, StructureType.CURVE]


def test_swap_spread_flag_on_single_leg_and_curve_box(config_dv01) -> None:
    single_ss = make_leg(
        leg_key="ss1", tenor_label="30y", tenor_years=30.0, notional_mm=25, rate=4.72, dv01=42_500.0,
        package_indicator=True, package_key="pkg:ss", package_id="pkg-ss", package_legs=1,
        package_spread=-0.00645, package_spread_notation=3,
    )
    h1 = match_cluster([single_ss], config_dv01)[0]
    assert h1.structure_type is StructureType.SPREAD
    assert h1.swap_spread is True
    assert h1.level == pytest.approx(-64.5)

    # 5s10s swap-spread curve box: legs +5.9bp, package_spread -10.375bp (disagrees -> swap_spread box)
    box_legs = [
        make_leg(leg_key="b5", tenor_label="5y", tenor_years=5.0, notional_mm=90, rate=4.55867, dv01=40_500.0,
                 package_indicator=True, package_key="pkg:ssb", package_id="pkg-ssb", package_legs=2,
                 package_spread=-0.0010375, package_spread_notation=3),
        make_leg(leg_key="b10", tenor_label="10y", tenor_years=10.0, notional_mm=50, rate=4.61736, dv01=42_500.0,
                 package_indicator=True, package_key="pkg:ssb", package_id="pkg-ssb", package_legs=2,
                 package_spread=-0.0010375, package_spread_notation=3),
    ]
    h2 = match_cluster(box_legs, config_dv01)[0]
    assert h2.structure_type is StructureType.CURVE
    assert h2.swap_spread is True
    assert h2.spread_kind == "box"
    assert h2.level_source is LevelSource.LEG_RATES


def test_roll_plus_distant_leg_matches_as_roll_spread_and_outright(config_dv01) -> None:
    # 1m7y + 3m7y (IMM roll) + 1m15y (all capped) in one package -> roll spread + outright, NOT a fly
    legs = [
        make_leg(leg_key="r1", tenor_label="7y", tenor_years=7.0, forward_start_years=0.02,
                 effective_date=date(2026, 12, 16), expiration_date=date(2033, 12, 16),
                 notional_mm=470, notional_capped=True, dv01=286_000.0,
                 package_key="pkg:r15", package_id="pkg-r15", package_legs=3),
        make_leg(leg_key="r2", tenor_label="7y", tenor_years=7.0, forward_start_years=0.27,
                 effective_date=date(2027, 3, 17), expiration_date=date(2034, 3, 17),
                 notional_mm=470, notional_capped=True, dv01=283_000.0,
                 package_key="pkg:r15", package_id="pkg-r15", package_legs=3),
        make_leg(leg_key="d15", tenor_label="15y", tenor_years=15.0, forward_start_years=0.02,
                 effective_date=date(2026, 12, 16), expiration_date=date(2041, 12, 16),
                 notional_mm=250, notional_capped=True, dv01=287_000.0,
                 package_key="pkg:r15", package_id="pkg-r15", package_legs=3),
    ]
    hits = match_cluster(legs, config_dv01)
    assert sorted(h.structure_type.value for h in hits) == ["curve", "outright"]


def test_split_fill_swap_spread_tagged_in_match_cluster(config_dv01) -> None:
    fills = [
        make_leg(leg_key="f1", tenor_label="10y", tenor_years=10.0, notional_mm=50, rate=4.586, dv01=42_500.0,
                 package_indicator=True, package_key="pkg:ssfill", package_id="pkg-ssfill", package_legs=2,
                 package_spread=-0.0039, package_spread_notation=3),
        make_leg(leg_key="f2", tenor_label="10y", tenor_years=10.0, notional_mm=50, rate=4.586, dv01=42_500.0,
                 package_indicator=True, package_key="pkg:ssfill", package_id="pkg-ssfill", package_legs=2,
                 package_spread=-0.0039, package_spread_notation=3),
    ]
    hits = match_cluster(fills, config_dv01)
    assert len(hits) == 2
    assert all(h.structure_type is StructureType.SPREAD and h.swap_spread is True for h in hits)


def test_allocated_block_fly_9_legs(config_dv01) -> None:
    # 3 accounts trading the same 5y6y7y fly, largest account has a capped 6y belly
    sizes = [
        (40.0, 68.0, 30.0, False),
        (120.0, 204.0, 88.0, False),
        (360.0, 470.0, 265.0, True),  # 6y capped at 470mm+ (~$249k floor vs $324k true belly)
    ]
    legs = []
    for i, (n5, n6, n7, belly_cap) in enumerate(sizes):
        legs.extend([
            make_leg(
                leg_key=f"a5_{i}", tenor_label="5y", tenor_years=5.0,
                effective_date=date(2026, 12, 14), expiration_date=date(2031, 12, 14),
                notional_mm=n5, rate=4.50, dv01=n5 * 450.0,
                package_indicator=True, package_key="pkg:allocfly", package_id="pkg-allocfly", package_legs=9,
            ),
            make_leg(
                leg_key=f"a6_{i}", tenor_label="6y", tenor_years=6.0,
                effective_date=date(2026, 12, 14), expiration_date=date(2032, 12, 14),
                notional_mm=n6, notional_capped=belly_cap, rate=4.52, dv01=n6 * 530.0,
                package_indicator=True, package_key="pkg:allocfly", package_id="pkg-allocfly", package_legs=9,
            ),
            make_leg(
                leg_key=f"a7_{i}", tenor_label="7y", tenor_years=7.0,
                effective_date=date(2026, 12, 14), expiration_date=date(2033, 12, 14),
                notional_mm=n7, rate=4.56, dv01=n7 * 610.0,
                package_indicator=True, package_key="pkg:allocfly", package_id="pkg-allocfly", package_legs=9,
            ),
        ])
    hits = match_cluster(legs, config_dv01)
    assert len(hits) == 3
    assert all(h.structure_type is StructureType.FLY for h in hits)
    assert [h.tenors for h in hits] == [("5y", "6y", "7y")] * 3


def test_allocated_block_spread_12_legs(config_dv01) -> None:
    # 6 accounts trading the same 2s5s spread
    legs = []
    for i, n5 in enumerate([20.0, 40.0, 80.0, 120.0, 200.0, 450.0]):
        n2 = n5 * 450.0 / 190.0
        legs.extend([
            make_leg(
                leg_key=f"s2_{i}", tenor_label="2y", tenor_years=2.0,
                effective_date=date(2026, 12, 14), expiration_date=date(2028, 12, 14),
                notional_mm=n2, rate=4.70, dv01=n2 * 190.0,
                package_indicator=True, package_key="pkg:allocspr", package_id="pkg-allocspr", package_legs=12,
            ),
            make_leg(
                leg_key=f"s5_{i}", tenor_label="5y", tenor_years=5.0,
                effective_date=date(2026, 12, 14), expiration_date=date(2031, 12, 14),
                notional_mm=n5, rate=4.55, dv01=n5 * 450.0,
                package_indicator=True, package_key="pkg:allocspr", package_id="pkg-allocspr", package_legs=12,
            ),
        ])
    hits = match_cluster(legs, config_dv01)
    assert len(hits) == 6
    assert all(h.structure_type is StructureType.CURVE and h.tenors == ("2y", "5y") for h in hits)


def test_multi_tenor_imm_roll_bundle_10_legs(config_dv01) -> None:
    # 10-leg Dec26 -> Mar27 IMM roll bundle across 1y/2y/5y/10y/30y
    specs = [
        ("1y", 1.0, 500.0, 95.0),
        ("2y", 2.0, 400.0, 190.0),
        ("5y", 5.0, 300.0, 450.0),
        ("10y", 10.0, 250.0, 850.0),
        ("30y", 30.0, 100.0, 1700.0),
    ]
    legs = []
    for label, yrs, n_mm, per_mm in specs:
        y = int(yrs)
        legs.extend([
            make_leg(
                leg_key=f"dec_{label}", tenor_label=label, tenor_years=yrs, forward_start_years=0.0,
                effective_date=date(2026, 12, 16), expiration_date=date(2026 + y, 12, 16),
                notional_mm=n_mm, rate=4.50, dv01=n_mm * per_mm,
                package_indicator=True, package_key="pkg:roll10", package_id="pkg-roll10", package_legs=10,
            ),
            make_leg(
                leg_key=f"mar_{label}", tenor_label=label, tenor_years=yrs, forward_start_years=0.25,
                effective_date=date(2027, 3, 17), expiration_date=date(2027 + y, 3, 17),
                notional_mm=n_mm, rate=4.52, dv01=n_mm * per_mm * 0.99,
                package_indicator=True, package_key="pkg:roll10", package_id="pkg-roll10", package_legs=10,
            ),
        ])
    hits = match_cluster(legs, config_dv01)
    assert len(hits) == 5
    assert all(h.structure_type is StructureType.CURVE for h in hits)
    assert {h.tenors for h in hits} == {(s[0], s[0]) for s in specs}


def test_unstructured_10_leg_package_stays_outrights(config_dv01) -> None:
    # 10 distinct maturities with no IMM roll pairs -> must stay 10 outrights
    tenors = [1, 2, 3, 4, 5, 7, 10, 15, 20, 30]
    legs = [
        make_leg(
            leg_key=f"u_{y}", tenor_label=f"{y}y", tenor_years=float(y),
            effective_date=date(2026, 12, 14), expiration_date=date(2026 + y, 12, 14),
            notional_mm=100.0, rate=4.50, dv01=100.0 * y * 80.0,
            package_indicator=True, package_key="pkg:unstruct10", package_id="pkg-unstruct10", package_legs=10,
        )
        for y in tenors
    ]
    hits = match_cluster(legs, config_dv01)
    assert len(hits) == 10
    assert all(h.structure_type is StructureType.OUTRIGHT for h in hits)


def test_six_leg_imm_roll_bundle_matches_as_rolls_not_fake_flies(config_dv01) -> None:
    # 5y/10y/30y Dec26 -> Mar27 IMM roll bundle where 5y+30y DV01s happen to match 10y belly;
    # must match as 3 roll spreads (5y, 10y, 30y), NOT 2 cross-IMM flies.
    specs = [
        ("5y", 5.0, 460.0, 450.0),
        ("10y", 10.0, 480.0, 850.0),
        ("30y", 30.0, 120.0, 1700.0),
    ]
    legs = []
    for label, yrs, n_mm, per_mm in specs:
        y = int(yrs)
        legs.extend([
            make_leg(
                leg_key=f"d_{label}", tenor_label=label, tenor_years=yrs, forward_start_years=0.0,
                effective_date=date(2026, 12, 16), expiration_date=date(2026 + y, 12, 16),
                notional_mm=n_mm, rate=4.60, dv01=n_mm * per_mm, upfront_type="UFRO",
                package_indicator=True, package_key="pkg:imm6", package_id="pkg-imm6", package_legs=6,
            ),
            make_leg(
                leg_key=f"m_{label}", tenor_label=label, tenor_years=yrs, forward_start_years=0.25,
                effective_date=date(2027, 3, 17), expiration_date=date(2027 + y, 3, 17),
                notional_mm=n_mm, rate=4.62, dv01=n_mm * per_mm * 0.99, upfront_type="UFRO",
                package_indicator=True, package_key="pkg:imm6", package_id="pkg-imm6", package_legs=6,
            ),
        ])
    hits = match_cluster(legs, config_dv01)
    assert len(hits) == 3
    assert all(h.structure_type is StructureType.CURVE for h in hits)
    assert {h.tenors for h in hits} == {("5y", "5y"), ("10y", "10y"), ("30y", "30y")}


def test_seven_leg_month_end_ladder_stays_outrights(config_dv01) -> None:
    # 7-leg month-end maturity ladder with package_price=0 must stay 7 outrights (no artificial spreads)
    specs = [
        (2.9, "2.9y", date(2029, 11, 15), 150.0, 41_048.0),
        (3.7, "3.7y", date(2030, 8, 31), 250.0, 85_316.0),
        (4.0, "4y", date(2030, 12, 31), 250.0, 91_250.0),
        (4.4, "4.4y", date(2031, 4, 30), 250.0, 99_395.0),
        (4.6, "4.6y", date(2031, 7, 31), 250.0, 104_748.0),
        (4.7, "4.7y", date(2031, 8, 31), 500.0, 213_102.0),
        (4.8, "4.8y", date(2031, 9, 30), 650.0, 281_571.0),
    ]
    legs = [
        make_leg(
            leg_key=f"lad_{i}", tenor_label=lbl, tenor_years=yrs,
            effective_date=date(2026, 12, 11), expiration_date=exp,
            notional_mm=n_mm, rate=4.52, dv01=dv,
            package_indicator=True, package_price=0.0, package_price_notation=1,
            package_key="pkg:lad7", package_id="pkg-lad7", package_legs=7,
        )
        for i, (yrs, lbl, exp, n_mm, dv) in enumerate(specs)
    ]
    hits = match_cluster(legs, config_dv01)
    assert len(hits) == 7
    assert all(h.structure_type is StructureType.OUTRIGHT for h in hits)


def test_allocated_block_spread_tie_breaks_equal_dv01_by_rate(config_dv01) -> None:
    # Equal-DV01 250mm+ allocations with reversed leg_key order must align by rate (-5.75bp each),
    # and package_spread=0.0 placeholder must not flag swap_spread=True.
    legs = [
        make_leg(leg_key="a_20_hi", tenor_label="20y", tenor_years=20.0,
                 effective_date=date(2026, 12, 15), expiration_date=date(2046, 12, 15),
                 notional_mm=250.0, notional_capped=True, rate=4.6675, dv01=350_000.0,
                 package_indicator=True, package_spread=0.0, package_spread_notation=3,
                 package_key="pkg:iswv8", package_id="pkg-iswv8", package_legs=6),
        make_leg(leg_key="b_20_lo", tenor_label="20y", tenor_years=20.0,
                 effective_date=date(2026, 12, 15), expiration_date=date(2046, 12, 15),
                 notional_mm=250.0, notional_capped=True, rate=4.6510, dv01=350_000.0,
                 package_indicator=True, package_spread=0.0, package_spread_notation=3,
                 package_key="pkg:iswv8", package_id="pkg-iswv8", package_legs=6),
        make_leg(leg_key="c_20_sm", tenor_label="20y", tenor_years=20.0,
                 effective_date=date(2026, 12, 15), expiration_date=date(2046, 12, 15),
                 notional_mm=62.0, rate=4.6675, dv01=86_800.0,
                 package_indicator=True, package_spread=0.0, package_spread_notation=3,
                 package_key="pkg:iswv8", package_id="pkg-iswv8", package_legs=6),
        make_leg(leg_key="a_30_lo", tenor_label="30y", tenor_years=30.0,
                 effective_date=date(2026, 12, 15), expiration_date=date(2056, 12, 15),
                 notional_mm=250.0, notional_capped=True, rate=4.5935, dv01=425_000.0,
                 package_indicator=True, package_spread=0.0, package_spread_notation=3,
                 package_key="pkg:iswv8", package_id="pkg-iswv8", package_legs=6),
        make_leg(leg_key="b_30_hi", tenor_label="30y", tenor_years=30.0,
                 effective_date=date(2026, 12, 15), expiration_date=date(2056, 12, 15),
                 notional_mm=250.0, notional_capped=True, rate=4.6100, dv01=425_000.0,
                 package_indicator=True, package_spread=0.0, package_spread_notation=3,
                 package_key="pkg:iswv8", package_id="pkg-iswv8", package_legs=6),
        make_leg(leg_key="c_30_sm", tenor_label="30y", tenor_years=30.0,
                 effective_date=date(2026, 12, 15), expiration_date=date(2056, 12, 15),
                 notional_mm=50.0, rate=4.6100, dv01=85_000.0,
                 package_indicator=True, package_spread=0.0, package_spread_notation=3,
                 package_key="pkg:iswv8", package_id="pkg-iswv8", package_legs=6),
    ]
    hits = match_cluster(legs, config_dv01)
    assert len(hits) == 3
    assert all(h.structure_type is StructureType.CURVE for h in hits)
    assert all(h.level == pytest.approx(-5.75) for h in hits)
    assert all(h.swap_spread is False for h in hits)


def test_fly_rejects_duplicate_expiration_dates(config_dv01) -> None:
    # Two legs sharing expiration_date=2052-11-15 must not match as a weighted butterfly
    legs = [
        make_leg(leg_key="f1", tenor_label="25.1y", tenor_years=25.1, forward_start_years=0.08,
                 effective_date=date(2026, 12, 31), expiration_date=date(2052, 2, 15),
                 notional_mm=130.0, rate=4.861, dv01=201_092.0, upfront_type="UFRO",
                 package_indicator=True, package_key="pkg:dupexp", package_id="pkg-dupexp", package_legs=3),
        make_leg(leg_key="f2", tenor_label="25.9y", tenor_years=25.9, forward_start_years=0.08,
                 effective_date=date(2026, 12, 31), expiration_date=date(2052, 11, 15),
                 notional_mm=170.0, rate=4.624, dv01=266_792.0, upfront_type="UFRO",
                 package_indicator=True, package_key="pkg:dupexp", package_id="pkg-dupexp", package_legs=3),
        make_leg(leg_key="f3", tenor_label="26y", tenor_years=26.0, forward_start_years=0.0,
                 effective_date=date(2026, 9, 30), expiration_date=date(2052, 11, 15),
                 notional_mm=36.0, rate=4.485, dv01=56_880.0, upfront_type="UFRO",
                 package_indicator=True, package_key="pkg:dupexp", package_id="pkg-dupexp", package_legs=3),
    ]
    hits = match_cluster(legs, config_dv01)
    assert all(h.structure_type is not StructureType.FLY for h in hits)


def test_semiannual_dec_jun_imm_roll_bundle_matches(config_dv01) -> None:
    # 6-leg Dec26 -> Jun27 (0.5y) IMM roll bundle across 2y/7y/25y
    specs = [("2y", 2.0, 1000.0, 190.0), ("7y", 7.0, 370.0, 610.0), ("25y", 25.0, 250.0, 1550.0)]
    legs = []
    for label, yrs, n_mm, per_mm in specs:
        y = int(yrs)
        legs.extend([
            make_leg(
                leg_key=f"d6_{label}", tenor_label=label, tenor_years=yrs, forward_start_years=0.06,
                effective_date=date(2026, 12, 16), expiration_date=date(2026 + y, 12, 16),
                notional_mm=n_mm, rate=4.50, dv01=n_mm * per_mm, upfront_type="UFRO",
                package_indicator=True, package_key="pkg:decjun", package_id="pkg-decjun", package_legs=6,
            ),
            make_leg(
                leg_key=f"j6_{label}", tenor_label=label, tenor_years=yrs, forward_start_years=0.56,
                effective_date=date(2027, 6, 16), expiration_date=date(2027 + y, 6, 16),
                notional_mm=n_mm, rate=4.52, dv01=n_mm * per_mm * 0.98, upfront_type="UFRO",
                package_indicator=True, package_key="pkg:decjun", package_id="pkg-decjun", package_legs=6,
            ),
        ])
    hits = match_cluster(legs, config_dv01)
    assert len(hits) == 3
    assert all(h.structure_type is StructureType.CURVE for h in hits)
    assert {h.tenors for h in hits} == {("2y", "2y"), ("7y", "7y"), ("25y", "25y")}




