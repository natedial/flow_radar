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
    assert hits[0].structure_type == StructureType.SPREAD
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
    assert hit.structure_type is StructureType.SPREAD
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
    assert [h.structure_type for h in linked] == [StructureType.SPREAD]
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
    assert [h.structure_type for h in match_cluster(legs(date(2026, 7, 23)), config_dv01)] == [StructureType.SPREAD]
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
