from __future__ import annotations

import pytest

from flow_radar.level import LEVEL_CONVENTION, LevelSource, source_level
from flow_radar.models import StructureType

from conftest import make_leg

TENOR_YEARS = {"2y": 2.0, "3y": 3.0, "5y": 5.0, "10y": 10.0, "30y": 30.0}


def _legs(tenors, rates, *, upfront=None, **pkg):
    upfront = upfront or (None,) * len(tenors)
    return [
        make_leg(
            leg_key=f"L{i}",
            tenor_label=t,
            tenor_years=TENOR_YEARS[t],
            rate=r,
            upfront_type=u,
            package_price=pkg.get("pkg_price"),
            package_price_notation=pkg.get("pkg_price_notation"),
            package_spread=pkg.get("pkg_spread"),
            package_spread_notation=pkg.get("pkg_spread_notation"),
        )
        for i, (t, r, u) in enumerate(zip(tenors, rates, upfront))
    ]


def fly(rates, **kw):
    return _legs(("5y", "10y", "30y"), rates, **kw)


def spread(rates, tenors=("3y", "5y"), **kw):
    return _legs(tenors, rates, **kw)


def test_convention_is_stated() -> None:
    assert LEVEL_CONVENTION == "spread=long-short; fly=2*belly-wings; bp"


def test_decimal_price_fly_uses_package_magnitude_and_leg_sign() -> None:
    legs = fly((4.12203, 4.23623, 4.39379), pkg_price=-0.0004336, pkg_price_notation=3)
    r = source_level(StructureType.FLY, legs)
    assert r.source is LevelSource.PACKAGE_PRICE
    # 2*4.23623 - 4.12203 - 4.39379 = -0.04336% = -4.336bp
    assert r.level == pytest.approx(-4.336)
    assert r.raw_package_value == -0.0004336
    assert r.package_agrees is True


def test_package_sign_never_overrides_leg_sign() -> None:
    # same fly, package reported with the opposite sign: level keeps the leg-rate sign
    legs = fly((4.12203, 4.23623, 4.39379), pkg_price=0.0004336, pkg_price_notation=3)
    r = source_level(StructureType.FLY, legs)
    assert r.level == pytest.approx(-4.336)
    assert r.raw_package_value == 0.0004336


def test_upfront_spread_has_no_level() -> None:
    legs = spread((3.25, 3.25), pkg_price=12003.0, pkg_price_notation=1, upfront=("UFRO", "UFRO"))
    r = source_level(StructureType.SPREAD, legs)
    assert r.level is None
    assert r.source is LevelSource.UNRECOVERED_UPFRONT
    assert r.raw_package_value == 12003.0


def test_monetary_package_price_alone_means_upfront() -> None:
    legs = spread((3.00, 3.25), tenors=("2y", "5y"), pkg_price=277050.15, pkg_price_notation=1)
    r = source_level(StructureType.SPREAD, legs)
    assert r.level is None and r.source is LevelSource.UNRECOVERED_UPFRONT


def test_spread_convention_long_minus_short() -> None:
    r = source_level(StructureType.SPREAD, spread((4.2344, 4.3928), tenors=("10y", "30y")))
    assert r.source is LevelSource.LEG_RATES
    assert r.level == pytest.approx(15.84)
    assert r.package_agrees is None


def test_disagreeing_package_spread_falls_back_to_leg_rates() -> None:
    legs = spread((4.081875, 4.0775), pkg_spread=-0.00014375, pkg_spread_notation=3)
    r = source_level(StructureType.SPREAD, legs)
    assert r.source is LevelSource.LEG_RATES
    assert r.level == pytest.approx(-0.4375)
    assert r.package_agrees is False
    assert r.raw_package_value == -0.00014375


def test_out_of_band_package_value_ignored() -> None:
    legs = spread((4.0, 4.1), pkg_spread=0.2958, pkg_spread_notation=3)  # 2958bp
    r = source_level(StructureType.SPREAD, legs)
    assert r.source is LevelSource.LEG_RATES
    assert r.package_agrees is None


def test_all_nines_placeholder_ignored() -> None:
    legs = spread((4.0, 4.1), pkg_price=9.9999999999, pkg_price_notation=3)
    assert source_level(StructureType.SPREAD, legs).package_agrees is None


def test_bp_notation_spread() -> None:
    legs = spread((4.2344, 4.3928), tenors=("10y", "30y"), pkg_spread=15.8, pkg_spread_notation=4)
    r = source_level(StructureType.SPREAD, legs)
    assert r.source is LevelSource.PACKAGE_SPREAD
    assert r.level == pytest.approx(15.8)


def test_unknown_notation_is_not_a_rate() -> None:
    legs = spread((4.2344, 4.3928), tenors=("10y", "30y"), pkg_spread=0.001584, pkg_spread_notation=7)
    r = source_level(StructureType.SPREAD, legs)
    assert r.source is LevelSource.LEG_RATES
    assert r.package_agrees is None


def test_legs_reporting_different_package_values_give_no_candidate() -> None:
    legs = spread((4.2344, 4.3928), tenors=("10y", "30y"), pkg_spread=0.001584, pkg_spread_notation=3)
    legs[1] = make_leg(**{**legs[1].__dict__, "package_spread": 0.0016})
    r = source_level(StructureType.SPREAD, legs)
    assert r.source is LevelSource.LEG_RATES and r.package_agrees is None


def test_near_zero_keeps_leg_level_when_package_agrees() -> None:
    legs = spread((4.000, 4.002), pkg_spread=0.0000250, pkg_spread_notation=3)  # leg 0.2bp, pkg 0.25bp
    r = source_level(StructureType.SPREAD, legs)
    assert r.source is LevelSource.LEG_RATES
    assert r.level == pytest.approx(0.2)
    assert r.package_agrees is True


def test_outright_fixed_rate_and_upfront() -> None:
    r = source_level(StructureType.OUTRIGHT, [make_leg(rate=4.07)])
    assert r.source is LevelSource.FIXED_RATE and r.level == pytest.approx(4.07)
    r = source_level(StructureType.OUTRIGHT, [make_leg(rate=4.07, upfront_type="UFRO", upfront_amount=1000.0)])
    assert r.source is LevelSource.UNRECOVERED_UPFRONT and r.level is None


def test_missing_rate_unrecovered() -> None:
    legs = spread((4.0, 4.1))
    legs[0] = make_leg(**{**legs[0].__dict__, "fixed_rate_pct": None})
    r = source_level(StructureType.SPREAD, legs)
    assert r.source is LevelSource.UNRECOVERED and r.level is None


def test_percent_filed_package_spread_confirms_leg_level() -> None:
    # -0.028 filed as decimal reads -280bp; it is -0.028%, i.e. 2.8bp
    legs = spread((4.0, 4.028), pkg_spread=-0.028, pkg_spread_notation=3)
    r = source_level(StructureType.SPREAD, legs)
    assert r.source is LevelSource.PACKAGE_SPREAD_PERCENT
    assert r.level == pytest.approx(2.8)
    assert r.package_agrees is True
    assert r.raw_package_value == -0.028


def test_percent_filed_package_spread_over_three_bp_is_still_checked() -> None:
    # 0.10 as decimal is 1000bp (outside the band), as percent 10bp
    legs = fly((4.0, 4.10, 4.10), pkg_spread=0.10, pkg_spread_notation=3)
    r = source_level(StructureType.FLY, legs)
    assert r.source is LevelSource.PACKAGE_SPREAD_PERCENT
    assert r.level == pytest.approx(10.0)


def test_bp_notation_is_never_rescaled() -> None:
    legs = spread((4.0, 4.10), pkg_spread=1000, pkg_spread_notation=4)
    r = source_level(StructureType.SPREAD, legs)
    assert r.source is LevelSource.LEG_RATES
    assert r.package_agrees is None


def test_percent_reading_needs_relative_agreement() -> None:
    # 0.005 filed is 50bp as decimal; as percent 0.5bp, within 0.5bp of a 0.9bp
    # leg level but nearly half of it: no confirmation
    legs = spread((4.0, 4.009), pkg_spread=0.005, pkg_spread_notation=3)
    r = source_level(StructureType.SPREAD, legs)
    assert r.source is LevelSource.LEG_RATES


def test_percent_reading_does_not_remove_a_near_zero_leg_level() -> None:
    # 0.003 filed reads 30bp; as percent 0.3bp matches the 0.3bp legs, but under
    # 0.5bp the percent reading adds nothing and must not cost the level
    legs = spread((4.0, 4.003), pkg_spread=0.003, pkg_spread_notation=3)
    r = source_level(StructureType.SPREAD, legs)
    assert r.source is LevelSource.LEG_RATES
    assert r.level == pytest.approx(0.3)
    # the percent reading still confirms it, so the report counts it as agreeing
    assert r.package_agrees is True


def test_zero_package_placeholder_on_nonzero_spread_is_not_disagreement() -> None:
    legs = spread((4.6675, 4.6100), pkg_spread=0.0, pkg_spread_notation=3)
    r = source_level(StructureType.SPREAD, legs)
    assert r.source is LevelSource.LEG_RATES
    assert r.level == pytest.approx(-5.75)
    assert r.package_agrees is None

