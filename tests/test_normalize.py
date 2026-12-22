from __future__ import annotations

import dataclasses
from datetime import date, datetime, timezone

import pandas as pd
import pytest

from flow_radar.cluster import cluster_by_timestamp
from flow_radar.lifecycle import resolve_lifecycle
from flow_radar.models import SwapLeg
from flow_radar.normalize import normalize_frame

from conftest import make_leg


def _row(**kw) -> dict:
    row = {
        "Dissemination Identifier": "1",
        "Original Dissemination Identifier": None,
        "Action type": "NEWT",
        "Event type": "TRAD",
        "Event timestamp": kw.pop("event", "2026-07-22T20:00:47Z"),
        "Execution Timestamp": kw.pop("execution", "2026-07-22T20:00:47Z"),
        "Notional amount-Leg 1": kw.pop("notional", "50,000,000"),
        "Notional currency-Leg 1": "USD",
        "Fixed rate-Leg 1": kw.pop("rate", "0.0407"),
        "Effective Date": kw.pop("eff", "2026-07-24"),
        "Expiration Date": kw.pop("exp", "2036-07-24"),
        "UPI Underlier Name": "USD-SOFR-OIS Compound",
        "Package indicator": kw.pop("pkg", "FALSE"),
        "Package transaction price": kw.pop("pkg_price", None),
        "Package transaction price notation": kw.pop("pkg_price_notation", None),
        "Package transaction spread": kw.pop("pkg_spread", None),
        "Package transaction spread notation": kw.pop("pkg_spread_notation", None),
        "Other payment type": kw.pop("other_type", None),
        "Other payment amount": kw.pop("other_amount", None),
        "Cleared": "I",
        "Block trade election indicator": "FALSE",
        "Platform identifier": "TWSF",
        "source_file_date": date(2026, 7, 22),
    }
    row.update(kw)
    return row


def _normalize(*rows: dict):
    df = pd.DataFrame(list(rows)).astype(object)
    df = df.where(df.notna(), pd.NA)
    return normalize_frame(resolve_lifecycle(df).trades)


def one_leg(**kw) -> SwapLeg:
    result = _normalize(_row(**kw))
    assert len(result.legs) == 1, result.rejects
    return result.legs[0]


def test_basic_leg_fields() -> None:
    leg = one_leg()
    assert leg.leg_key == "1"
    assert leg.tenor_label == "10y" and leg.tenor_years == 10.0
    assert leg.notional == 50_000_000 and leg.notional_mm == 50
    assert leg.fixed_rate_pct == pytest.approx(4.07)
    assert leg.execution_ts == datetime(2026, 7, 22, 20, 0, 47, tzinfo=timezone.utc)
    assert leg.effective_date == date(2026, 7, 24)
    assert leg.platform == "TWSF" and leg.cleared == "I" and leg.block is False
    assert leg.source_file_date == date(2026, 7, 22)


def test_capped_notional_flagged() -> None:
    leg = one_leg(notional="250,000,000+")
    assert leg.notional == 250_000_000
    assert leg.notional_capped is True


def test_package_fields_parsed() -> None:
    leg = one_leg(pkg="TRUE", pkg_price="277,050.15", pkg_price_notation="1.0")
    assert leg.package_indicator is True
    assert leg.package_price == 277050.15
    assert leg.package_price_notation == 1
    assert leg.has_upfront
    assert one_leg(pkg="TRUE", pkg_price="-0.0004336", pkg_price_notation=None).package_price_notation is None
    assert one_leg(pkg="TRUE", pkg_price="12", pkg_price_notation="abc").package_price_notation is None
    spread = one_leg(pkg="TRUE", pkg_spread="-0.00014375", pkg_spread_notation="3")
    assert spread.package_spread == -0.00014375 and spread.package_spread_notation == 3
    assert not spread.has_upfront


def test_upfront_parsed() -> None:
    leg = one_leg(other_type="UFRO", other_amount="1247320.00000")
    assert leg.upfront_type == "UFRO"
    assert leg.upfront_amount == 1247320.0
    assert leg.has_upfront
    assert one_leg(other_type="UFRO;UFRO", other_amount="100;250.5").upfront_amount == 350.5


@pytest.mark.parametrize(
    "eff,exp,label",
    [
        ("2026-07-24", "2036-07-24", "10y"),
        ("2026-07-24", "2035-11-10", "9.3y"),
        ("2026-07-24", "2032-07-24", "6y"),
        ("2026-07-24", "2027-01-24", "6m"),
        ("2026-07-24", "2028-01-24", "18m"),
    ],
)
def test_tenor_labels(eff: str, exp: str, label: str) -> None:
    assert one_leg(eff=eff, exp=exp).tenor_label == label


def test_forward_start() -> None:
    fwd = one_leg(execution="2026-07-22T20:07:36Z", eff="2026-09-16", exp="2029-09-16")
    assert fwd.forward_start_years == pytest.approx(56 / 365.25)
    assert fwd.tenor_label == "3y"
    spot = one_leg(execution="2026-07-22T20:00:47Z", eff="2026-07-24", exp="2031-07-24")
    assert spot.forward_start_years == 0.0


def test_seasoned_trade_measured_from_execution() -> None:
    # effective five months before execution: remaining maturity, not the original tenor
    leg = one_leg(eff="2026-02-24", exp="2036-02-24")
    assert leg.forward_start_years == 0.0
    assert leg.tenor_years == pytest.approx((date(2036, 2, 24) - date(2026, 7, 22)).days / 365.25)
    assert leg.tenor_label == "9.6y"


def test_execution_date_is_new_york() -> None:
    # 01:30 UTC on the 23rd is the evening of the 22nd in New York
    leg = one_leg(execution="2026-07-23T01:30:00Z", event="2026-07-23T01:30:00Z", eff="2026-07-30", exp="2031-07-30")
    assert leg.forward_start_years == pytest.approx(8 / 365.25)


def test_amended_leg_keeps_first_times_and_both_notionals() -> None:
    first = _row(**{"Dissemination Identifier": "A"})
    amend = _row(
        **{"Dissemination Identifier": "B", "Original Dissemination Identifier": "A", "Action type": "MODI"},
        event="2026-07-22T21:00:00Z",
        notional="40,000,000",
    )
    result = _normalize(first, amend)
    assert len(result.legs) == 1
    leg = result.legs[0]
    assert leg.leg_key == "A" and leg.dissemination_id == "B" and leg.original_dissemination_id == "A"
    assert leg.notional == 50_000_000 and leg.current_notional == 40_000_000
    assert leg.event_ts == datetime(2026, 7, 22, 20, 0, 47, tzinfo=timezone.utc)


def test_rejects() -> None:
    result = _normalize(
        _row(**{"Dissemination Identifier": "1"}),
        _row(**{"Dissemination Identifier": "2", "Notional currency-Leg 1": "EUR"}),
        _row(**{"Dissemination Identifier": "3", "UPI Underlier Name": "USD-SOFR-COMPOUND vs USD-FEDFUNDS"}),
        _row(**{"Dissemination Identifier": "4"}, rate=None),
        _row(**{"Dissemination Identifier": "5"}, rate="0.5"),  # 50% -> out of range
    )
    assert [l.leg_key for l in result.legs] == ["1"]
    assert result.rejects == {
        "not_usd": 1,
        "not_vanilla_sofr": 1,
        "missing_fixed_rate": 1,
        "rate_out_of_range": 1,
    }


def test_fixture_filters(sdr_sample) -> None:
    result = normalize_frame(resolve_lifecycle(sdr_sample).trades)
    assert result.rejects.get("not_usd", 0) >= 1
    assert all(leg.underlier.upper().startswith("USD-SOFR") for leg in result.legs)
    keys = {leg.leg_key for leg in result.legs}
    assert {"4344048546000000701", "4344048545000000601", "4344048547000000801"} <= keys


def test_leg_has_no_direction_field() -> None:
    names = [f.name for f in dataclasses.fields(SwapLeg)]
    assert not any("pay" in n or "sign" in n for n in names)


def test_cluster_by_event_timestamp() -> None:
    t1 = datetime(2026, 7, 21, 14, 30, tzinfo=timezone.utc)
    t2 = datetime(2026, 7, 21, 14, 31, tzinfo=timezone.utc)
    clusters = cluster_by_timestamp(
        [make_leg(leg_key="a", event_ts=t1), make_leg(leg_key="b", event_ts=t2), make_leg(leg_key="c", event_ts=t1)]
    )
    assert [[l.leg_key for l in c] for c in clusters] == [["a", "c"], ["b"]]


def test_fixed_rate_on_leg_two_is_used() -> None:
    # real SDR rows: leg 1 floating (Spread-Leg 1 = 0), fixed rate reported on leg 2
    result = _normalize(_row(rate=None, **{"Fixed rate-Leg 2": "0.0405", "Spread-Leg 1": "0"}))
    assert [leg.fixed_rate_pct for leg in result.legs] == [pytest.approx(4.05)]


def test_all_nines_placeholder_price_is_not_a_package_link() -> None:
    result = _normalize(
        _row(pkg="TRUE", pkg_price="9.9999999999", pkg_price_notation="3"),
        _row(**{"Dissemination Identifier": "2"}, pkg="TRUE", pkg_price="-14,596", pkg_price_notation="1"),
    )
    keys = {leg.leg_key: leg.package_key for leg in result.legs}
    assert keys["1"] == "pkg:TWSF:noprice:2026-07-22T20:00:47+00:00"
    assert keys["2"] == "pkg:TWSF:p:1:-14596"


def test_package_key_uses_spread_and_isolates_platforms() -> None:
    result = _normalize(
        _row(**{"Dissemination Identifier": "1", "Platform identifier": "BBSF"}, pkg="TRUE", pkg_spread="0.00129", pkg_spread_notation="3"),
        _row(**{"Dissemination Identifier": "2", "Platform identifier": "BBSF"}, pkg="TRUE", pkg_spread="0.001290", pkg_spread_notation="3"),
        _row(**{"Dissemination Identifier": "3", "Platform identifier": "BBSF"}, pkg="TRUE", pkg_spread="0.00200", pkg_spread_notation="3"),
        _row(**{"Dissemination Identifier": "4", "Platform identifier": "TWSF"}, pkg="TRUE", pkg_spread="0.00129", pkg_spread_notation="3"),
    )
    keys = {leg.leg_key: leg.package_key for leg in result.legs}
    assert keys["1"] == keys["2"]
    assert keys["1"] != keys["3"]
    assert keys["1"] != keys["4"]


def test_non_vanilla_rejects_and_vanilla_exceptions() -> None:
    result = _normalize(
        # Rejected: cross-currency leg 2
        _row(**{"Dissemination Identifier": "1", "Notional currency-Leg 2": "CHF"}),
        # Rejected: non-vanilla UPI FISN (swaption)
        _row(**{"Dissemination Identifier": "2", "UPI FISN": "NA/O Nstd OIS USD"}),
        # Rejected: option fields (First exercise date)
        _row(**{"Dissemination Identifier": "3", "UPI FISN": "NA/Swap OIS USD", "First exercise date": "2027-01-15"}),
        # Rejected: cancellable embedded option
        _row(**{"Dissemination Identifier": "4", "UPI FISN": "NA/Swap OIS USD", "Embedded Option type": "CANC"}),
        # Rejected: non-zero floating spread
        _row(**{"Dissemination Identifier": "5", "Spread-Leg 2": "0.00351"}),
        # Rejected: varying amortizing notional schedule
        _row(**{"Dissemination Identifier": "6", "Notional amount in effect on associated effective date-Leg 1": "50000000;45000000;40000000"}),
        # Rejected: uneven leg notionals
        _row(**{"Dissemination Identifier": "7", "Notional amount-Leg 2": "40,000,000"}),
        # Rejected: multi-year zero-coupon (EXPI)
        _row(**{"Dissemination Identifier": "8", "Fixed rate payment frequency period-Leg 1": "EXPI"}),
        # Kept: IDB OIS echoing fixed rate into Strike Price + constant notional schedule + MDET + PB + post-priced
        _row(
            **{
                "Dissemination Identifier": "9",
                "UPI FISN": "NA/Swap OIS USD",
                "Strike Price": "0.0407",
                "Spread-Leg 2": "0",
                "Embedded Option type": "MDET",
                "Prime brokerage transaction indicator": "TRUE",
                "Post-priced swap indicator": "true",
                "Notional amount in effect on associated effective date-Leg 1": "50000000;50000000",
            }
        ),
        # Kept: sub-1y EXPI OIS is standard convention
        _row(
            **{"Dissemination Identifier": "10", "Fixed rate payment frequency period-Leg 1": "EXPI"},
            eff="2026-07-24",
            exp="2027-01-24",
        ),
    )
    by_key = {l.leg_key: l for l in result.legs}
    assert set(by_key) == {"9", "10"}
    assert result.rejects == {
        "not_usd": 1,
        "not_vanilla_sofr": 1,
        "option_or_cancellable": 2,
        "nonzero_float_spread": 1,
        "amortizing": 1,
        "uneven_leg_notionals": 1,
        "zero_coupon": 1,
    }
    kept = by_key["9"]
    assert kept.embedded_option_type == "MDET"
    assert kept.prime_brokerage is True
    assert kept.post_priced is True


def test_non_finite_numbers_read_as_missing() -> None:
    from flow_radar.normalize import _parse_float, _parse_notation

    for bad in ("inf", "-Infinity", "1e999", "+nan", float("inf"), float("nan")):
        assert _parse_float(bad) is None
        assert _parse_notation(bad) is None
    assert _parse_float("1,000,000+") == 1_000_000.0
    assert _parse_notation("3") == 3
