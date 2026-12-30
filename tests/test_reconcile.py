from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from conftest import make_leg
from flow_radar.cli import app
from flow_radar.dv01.static import StaticTenorDv01
from flow_radar.matchers.build import build_hit
from flow_radar.models import StructureType
from flow_radar.pipeline import default_dv01_path
from flow_radar.reconcile import (
    MATCHED,
    NO_FEED,
    NO_MATCH,
    clean_efp,
    clean_trace,
    reconcile_candidates,
)
from flow_radar.store import legs_frame, partition_date, structures_frame, write_partitions
from flow_radar.treasury import TreasuryCalendar, TreasurySecurity

DV01 = StaticTenorDv01.from_yaml(default_dv01_path())
DAY = date(2026, 12, 15)
T0 = datetime(2026, 12, 15, 15, 0, 0, tzinfo=timezone.utc)


def _calendar() -> TreasuryCalendar:
    return TreasuryCalendar(
        [
            TreasurySecurity(
                cusip="912828TY7",
                security_type="Note",
                original_term="10-Year",
                tenor_label="10y",
                issue_date=date(2023, 11, 15),
                maturity_date=date(2033, 11, 15),
                coupon_pct=4.5,
            ),
            TreasurySecurity(
                cusip="912828OTR",
                security_type="Note",
                original_term="10-Year",
                tenor_label="10y",
                issue_date=date(2026, 11, 15),
                maturity_date=date(2036, 11, 15),
                coupon_pct=4.375,
            ),
        ]
    )


def _sample_candidates():
    cal = _calendar()
    inv_leg = make_leg(
        leg_key="C_INV_1",
        execution_ts=T0,
        event_ts=T0,
        effective_date=date(2027, 3, 31),
        expiration_date=date(2033, 11, 15),
        forward_start_years=0.29,
        tenor_years=6.6,
        tenor_label="6.6y",
        notional_mm=340.0,
        rate=4.3746,
        dv01=195_000.0,
    )
    inv_capped = make_leg(
        leg_key="C_INV_CAP",
        execution_ts=T0 + timedelta(minutes=30),
        event_ts=T0 + timedelta(minutes=30),
        effective_date=date(2027, 3, 31),
        expiration_date=date(2033, 11, 15),
        forward_start_years=0.29,
        tenor_years=6.6,
        tenor_label="6.6y",
        notional_mm=470.0,
        notional_capped=True,
        rate=4.3800,
        dv01=270_000.0,
    )
    mms_leg = make_leg(
        leg_key="C_MMS_1",
        execution_ts=T0 + timedelta(minutes=10),
        event_ts=T0 + timedelta(minutes=10),
        effective_date=date(2026, 12, 17),
        expiration_date=date(2036, 11, 15),
        forward_start_years=0.0,
        tenor_years=9.9,
        tenor_label="9.9y",
        notional_mm=250.0,
        rate=4.1120,
        dv01=210_000.0,
    )
    hits = [build_hit(StructureType.OUTRIGHT, [l], DV01, treasury=cal) for l in (inv_leg, inv_capped, mms_leg)]
    assert [h.spread_kind for h in hits] == ["candidate_invoice", "candidate_invoice", "candidate_mms"]
    legs = [inv_leg, inv_capped, mms_leg]
    lf = legs_frame(legs, {l.leg_key: h.structure_key for l, h in zip(legs, hits)})
    sf = structures_frame(hits)
    return hits, lf, sf


def test_reconcile_matches_invoice_efp_and_mms_trace_and_respects_capped_floor() -> None:
    hits, lf, sf = _sample_candidates()

    # EFP: contract count for C_INV_1 (~3,150 TYH7 * $62 = $195.3k) and larger block for C_INV_CAP ($450k >= $270k cap)
    efp = pd.DataFrame(
        [
            {"ts": T0 + timedelta(seconds=15), "contract": "TYH7", "contracts": 3150, "yield_pct": 4.7500},
            {"ts": T0 + timedelta(minutes=30, seconds=-10), "contract": "TYH7", "contracts": 7250, "yield_pct": 4.7600},
        ]
    )
    # TRACE: exact 10y OTR maturity_date with par_mm=250 matching C_MMS_1
    trace = pd.DataFrame(
        [
            {"ts": T0 + timedelta(minutes=10, seconds=5), "maturity_date": "2036-11-15", "par_mm": 250.0, "yield_pct": 4.5000},
        ]
    )

    out = reconcile_candidates(sf, lf, efp=efp, trace=trace).set_index("structure_key")
    assert len(out) == 3

    r_inv = out.loc[hits[0].structure_key]
    assert bool(r_inv["reconciled"]) is True
    assert (r_inv["reconciled_kind"], r_inv["reconciled_ref"], r_inv["reconcile_source"]) == ("invoice", "TYH7 Invoice", "efp")
    assert r_inv["reconcile_status"] == MATCHED
    assert r_inv["match_time_diff_s"] == pytest.approx(15.0)
    assert r_inv["reconciled_spread_bp"] == pytest.approx(-37.54, abs=1e-2)

    r_cap = out.loc[hits[1].structure_key]
    assert bool(r_cap["reconciled"]) is True
    assert r_cap["match_size_ratio"] > 1.5  # capped floor accepted larger EFP block

    r_mms = out.loc[hits[2].structure_key]
    assert bool(r_mms["reconciled"]) is True
    assert (r_mms["reconciled_kind"], r_mms["reconciled_ref"], r_mms["reconcile_source"]) == ("mms", "10y MMS (Nov36)", "trace")
    assert r_mms["reconciled_spread_bp"] == pytest.approx(-38.80, abs=1e-2)


def test_reconcile_is_one_to_one_and_reports_no_match_or_no_feed() -> None:
    hits, lf, sf = _sample_candidates()

    # Only ONE EFP print near T0; no TRACE feed provided
    efp = pd.DataFrame(
        [{"ts": T0 + timedelta(seconds=5), "contract": "TYH7", "dv01": 195_000.0}]
    )
    out = reconcile_candidates(sf, lf, efp=efp, trace=None).set_index("structure_key")
    assert out.loc[hits[0].structure_key, "reconcile_status"] == MATCHED
    assert out.loc[hits[1].structure_key, "reconcile_status"] == NO_MATCH
    assert out.loc[hits[2].structure_key, "reconcile_status"] == NO_FEED


def test_reconcile_input_validation_rejects_bad_feeds() -> None:
    with pytest.raises(ValueError, match="time zone"):
        clean_efp(pd.DataFrame([{"ts": "2026-12-15T15:00:00", "contract": "TYH7", "dv01": 100_000.0}]))
    with pytest.raises(ValueError, match="unrecognized CBOT"):
        clean_efp(pd.DataFrame([{"ts": T0, "contract": "ZZH7", "contracts": 100}]))
    with pytest.raises(ValueError, match="needs one of"):
        clean_trace(pd.DataFrame([{"ts": T0, "maturity_date": "2036-11-15"}]))


def test_reconcile_cli_feeds_brief_and_promotes_candidates(tmp_path: Path) -> None:
    hits, lf, sf = _sample_candidates()
    store = tmp_path / "store"
    write_partitions(store, "legs", lf, [DAY], lf["execution_ts"].map(partition_date))
    write_partitions(store, "structures", sf, [DAY], sf["execution_ts"].map(partition_date))

    efp_path = tmp_path / "efp.csv"
    pd.DataFrame(
        [{"ts": (T0 + timedelta(seconds=10)).isoformat(), "contract": "TYH7", "dv01": 195_000.0}]
    ).to_csv(efp_path, index=False)
    trace_path = tmp_path / "trace.csv"
    pd.DataFrame(
        [{"ts": (T0 + timedelta(minutes=10)).isoformat(), "maturity_date": "2036-11-15", "par_mm": 250.0}]
    ).to_csv(trace_path, index=False)
    rec_out = tmp_path / "reconciled.parquet"

    res = CliRunner().invoke(
        app,
        ["reconcile", "--date", "2026-12-15", "--store", str(store), "--efp", str(efp_path), "--trace", str(trace_path), "-o", str(rec_out)],
    )
    assert res.exit_code == 0, res.output
    assert "Reconciled 2 of 3 spread candidates (1 invoice, 1 MMS)" in res.output

    # Before reconciliation: 0 Swap Spreads, 2 invoice + 1 MMS EOD candidates ($0.7M/bp)
    before = CliRunner().invoke(app, ["brief", "--date", "2026-12-15", "--store", str(store)])
    assert before.exit_code == 0, before.output
    assert "EOD candidates:** 2 invoice, 1 MMS ($0.7M/bp)" in before.output

    # After reconciliation: 2 promoted into Swap Spreads (Invoice + MMS), only 1 invoice candidate remains
    after = CliRunner().invoke(
        app, ["brief", "--date", "2026-12-15", "--store", str(store), "--reconciled", str(rec_out)]
    )
    assert after.exit_code == 0, after.output
    assert "Reconciled:** $0.4M/2" in after.output
    assert "EOD candidates:** 1 invoice ($0.3M/bp)" in after.output
    assert "Invoice: $0.2M/1" in after.output
    assert "MMS: $0.2M/1" in after.output
