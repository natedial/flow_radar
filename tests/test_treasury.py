from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from conftest import make_leg
from flow_radar.brief import build_daily_brief
from flow_radar.dv01.static import StaticTenorDv01
from flow_radar.manifest import build_manifest
from flow_radar.matchers.registry import match_cluster
from flow_radar.models import LevelSource, StructureType
from flow_radar.pipeline import default_dv01_path
from flow_radar.store import legs_frame, partition_date, structures_frame, write_partitions
from flow_radar.treasury import (
    TreasuryCalendar,
    TreasurySecurity,
    delivery_dates_for_month,
    first_business_day,
    last_business_day,
)

D15 = date(2026, 12, 15)


def _ts_est(day: date, hour: int, minute: int = 0) -> datetime:
    return datetime(day.year, day.month, day.day, hour + 5, minute, tzinfo=timezone.utc)


def _dec2026_calendar() -> TreasuryCalendar:
    """Synthetic Dec 2026 Treasury catalog covering OTRs and Mar 2027 CBOT CTDs."""
    return TreasuryCalendar(
        [
            # OTRs as of Dec 15, 2026
            TreasurySecurity("91282CRY9", "Note", "2-Year", "2y", date(2026, 11, 30), date(2028, 11, 30), 4.625),
            TreasurySecurity("91282CSB8", "Note", "3-Year", "3y", date(2026, 12, 15), date(2029, 12, 15), 4.750),
            TreasurySecurity("91282CRZ6", "Note", "5-Year", "5y", date(2026, 11, 30), date(2031, 11, 30), 4.625),
            TreasurySecurity("91282CSA0", "Note", "7-Year", "7y", date(2026, 11, 30), date(2033, 11, 30), 4.625),
            TreasurySecurity("91282CRX1", "Note", "10-Year", "10y", date(2026, 11, 16), date(2036, 11, 15), 5.000),
            TreasurySecurity("912810UZ9", "Bond", "20-Year", "20y", date(2026, 11, 30), date(2046, 11, 15), 5.375),
            TreasurySecurity("912810UY2", "Bond", "30-Year", "30y", date(2026, 11, 16), date(2056, 11, 15), 5.375),
            # Mar 2027 CBOT CTDs (off-the-run Notes & Bonds)
            TreasurySecurity("91282CJR3", "Note", "5-Year", "5y", date(2023, 12, 31), date(2028, 12, 31), 3.750),
            TreasurySecurity("91282CQU8", "Note", "5-Year", "5y", date(2026, 5, 31), date(2031, 5, 31), 4.500),
            TreasurySecurity("91282CJJ1", "Note", "10-Year", "10y", date(2023, 11, 15), date(2033, 11, 15), 4.500),
            TreasurySecurity("91282CRF0", "Note", "10-Year", "10y", date(2026, 8, 15), date(2036, 8, 15), 4.625),
            TreasurySecurity("912810RJ9", "Bond", "30-Year", "30y", date(2014, 11, 15), date(2044, 11, 15), 3.000),
            TreasurySecurity("912810TL2", "Bond", "30-Year", "30y", date(2022, 11, 15), date(2052, 11, 15), 4.000),
        ]
    )


def test_cbot_delivery_dates_and_basket_matching() -> None:
    cal = _dec2026_calendar()
    assert first_business_day(2027, 3) == date(2027, 3, 1)
    assert last_business_day(2027, 3) == date(2027, 3, 31)
    # 2026-09-07 is Labor Day, 2026-09-01 is Tuesday -> Sep 1 is first business day
    assert first_business_day(2026, 9) == date(2026, 9, 1)
    assert date(2027, 3, 1) in delivery_dates_for_month(2027, 3)
    assert date(2027, 3, 31) in delivery_dates_for_month(2027, 3)

    assert cal.match_invoice(D15, date(2027, 3, 1), date(2028, 12, 31)).ref == "TUH7 Invoice"
    assert cal.match_invoice(D15, date(2027, 3, 1), date(2031, 5, 31)).ref == "FVH7 Invoice"
    assert cal.match_invoice(D15, date(2027, 3, 31), date(2033, 11, 15)).ref == "TYH7 Invoice"
    # UXY takes precedence over TY for >= 9y5m 10y notes
    assert cal.match_invoice(D15, date(2027, 3, 31), date(2036, 8, 15)).ref == "UXYH7 Invoice"
    assert cal.match_invoice(D15, date(2027, 3, 31), date(2044, 11, 15)).ref == "USH7 Invoice"
    assert cal.match_invoice(D15, date(2027, 3, 31), date(2052, 11, 15)).ref == "WNH7 Invoice"
    # Non-delivery effective date does not match
    assert cal.match_invoice(D15, date(2027, 3, 17), date(2033, 11, 15)) is None


def test_spread_classification_hl_mms_invoice_placeholder_and_candidates(tmp_path: Path) -> None:
    dv01 = StaticTenorDv01.from_yaml(default_dv01_path())
    cal = _dec2026_calendar()

    # 1. Confirmed 10y HL spread (decimal package_spread = -0.0039375 -> -39.375bp)
    hl = make_leg(
        leg_key="HL10",
        execution_ts=_ts_est(D15, 9, 0),
        event_ts=_ts_est(D15, 9, 0),
        effective_date=date(2026, 12, 17),
        expiration_date=date(2036, 12, 17),
        tenor_years=10.0,
        tenor_label="10y",
        notional_mm=300.0,
        rate=4.60,
        dv01=255_000.0,
        package_indicator=True,
        package_id="pkg-hl",
        package_legs=1,
        package_spread=-0.0039375,
        package_spread_notation=3,
    )

    # 2. Confirmed 2y MMS spread (percent-filed package_spread = -0.143 -> -14.3bp)
    mms = make_leg(
        leg_key="MMS2",
        execution_ts=_ts_est(D15, 9, 15),
        event_ts=_ts_est(D15, 9, 15),
        effective_date=date(2026, 12, 17),
        expiration_date=date(2028, 11, 30),
        tenor_years=1.95,
        tenor_label="2y",
        notional_mm=1000.0,
        rate=4.50,
        dv01=190_000.0,
        package_indicator=True,
        package_id="pkg-mms",
        package_legs=1,
        package_spread=-0.143,
        package_spread_notation=3,
    )

    # 3. Confirmed TYH7 Invoice spread filed with BILT placeholder package_price=10.0 (no package_spread!)
    inv_bilt = make_leg(
        leg_key="INV_TY",
        execution_ts=_ts_est(D15, 10, 0),
        event_ts=_ts_est(D15, 10, 0),
        effective_date=date(2027, 3, 31),
        expiration_date=date(2033, 11, 15),
        forward_start_years=0.29,
        tenor_years=6.6,
        tenor_label="6.6y",
        notional_mm=350.0,
        rate=4.52,
        dv01=210_000.0,
        package_indicator=True,
        package_id="pkg-inv",
        package_legs=1,
        package_price=10.0,
        package_price_notation=3,
        platform="BILT",
    )

    # 4. Unflagged outright on TYH7 CTD dates -> stays OUTRIGHT with spread_kind="candidate_invoice"
    cand_inv = make_leg(
        leg_key="CAND_TY",
        execution_ts=_ts_est(D15, 11, 0),
        event_ts=_ts_est(D15, 11, 0),
        effective_date=date(2027, 3, 31),
        expiration_date=date(2033, 11, 15),
        forward_start_years=0.29,
        tenor_years=6.6,
        tenor_label="6.6y",
        notional_mm=300.0,
        rate=4.65,
        dv01=180_000.0,
        package_indicator=False,
    )

    # 5. Unflagged spot outright on 10y OTR maturity -> stays OUTRIGHT with spread_kind="candidate_mms"
    cand_mms = make_leg(
        leg_key="CAND_10",
        execution_ts=_ts_est(D15, 11, 30),
        event_ts=_ts_est(D15, 11, 30),
        effective_date=date(2026, 12, 17),
        expiration_date=date(2036, 11, 15),
        tenor_years=9.9,
        tenor_label="9.9y",
        notional_mm=250.0,
        rate=4.55,
        dv01=212_000.0,
        package_indicator=False,
    )

    hits = []
    for leg in (hl, mms, inv_bilt, cand_inv, cand_mms):
        hits.extend(match_cluster([leg], dv01, treasury=cal))
    by_leg = {h.legs[0].leg_key: h for h in hits}

    # Verify confirmed spreads
    assert by_leg["HL10"].structure_type is StructureType.SPREAD
    assert by_leg["HL10"].swap_spread is True
    assert by_leg["HL10"].spread_kind == "hl"
    assert by_leg["HL10"].spread_ref == "10y HL"
    assert by_leg["HL10"].level == pytest.approx(-39.375)
    assert by_leg["HL10"].level_source is LevelSource.PACKAGE_SPREAD
    assert by_leg["HL10"].label == "10y HL 300mm -39.4"

    assert by_leg["MMS2"].structure_type is StructureType.SPREAD
    assert by_leg["MMS2"].spread_kind == "mms"
    assert by_leg["MMS2"].spread_ref == "2y MMS (Nov28)"
    assert by_leg["MMS2"].level == pytest.approx(-14.3)
    assert by_leg["MMS2"].level_source is LevelSource.PACKAGE_SPREAD_PERCENT

    assert by_leg["INV_TY"].structure_type is StructureType.SPREAD
    assert by_leg["INV_TY"].swap_spread is True
    assert by_leg["INV_TY"].spread_kind == "invoice"
    assert by_leg["INV_TY"].spread_ref == "TYH7 Invoice"
    assert by_leg["INV_TY"].level is None
    assert by_leg["INV_TY"].label == "TYH7 Invoice 350mm"

    # Verify unflagged candidates remain OUTRIGHT until EOD EFP/TRACE reconciliation
    assert by_leg["CAND_TY"].structure_type is StructureType.OUTRIGHT
    assert by_leg["CAND_TY"].swap_spread is False
    assert by_leg["CAND_TY"].spread_kind == "candidate_invoice"
    assert by_leg["CAND_TY"].spread_ref == "TYH7"

    assert by_leg["CAND_10"].structure_type is StructureType.OUTRIGHT
    assert by_leg["CAND_10"].swap_spread is False
    assert by_leg["CAND_10"].spread_kind == "candidate_mms"
    assert by_leg["CAND_10"].spread_ref == "10y MMS (Nov36)"

    # Verify manifest and daily brief surface the breakdown
    store = tmp_path / "store"
    all_legs = [hl, mms, inv_bilt, cand_inv, cand_mms]
    lf = legs_frame(all_legs, {h.legs[0].leg_key: h.structure_key for h in hits})
    sf = structures_frame(hits)
    write_partitions(store, "legs", lf, [D15], lf["execution_ts"].map(partition_date))
    write_partitions(store, "structures", sf, [D15], sf["execution_ts"].map(partition_date))

    m = build_manifest(store, D15, cutoff=100_000.0)
    assert m["counts"]["structures"] == {"outright": 2, "spread": 3}
    assert m["counts"]["swap_spreads_by_kind"] == {"hl": 1, "invoice": 1, "mms": 1}
    assert m["counts"]["spread_candidates"] == {"candidate_invoice": 1, "candidate_mms": 1}

    md = build_daily_brief(store, D15, cutoff=100_000.0)
    assert "HL: $0.3M/1, MMS: $0.2M/1, Invoice: $0.2M/1" in md
    assert "EOD candidates:** 1 invoice, 1 MMS" in md
    assert "| 09:00 | Spread | `10y HL 300mm -39.4`" in md
