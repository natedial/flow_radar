from __future__ import annotations

import pandas as pd

from flow_radar.lifecycle import resolve_lifecycle

COLS = [
    "Dissemination Identifier",
    "Original Dissemination Identifier",
    "Action type",
    "Event type",
    "Event timestamp",
    "Execution Timestamp",
    "Notional amount-Leg 1",
    "Fixed rate-Leg 1",
    "Package transaction price",
]


def frame(*rows: tuple) -> pd.DataFrame:
    return pd.DataFrame([dict(zip(COLS, r)) for r in rows], columns=COLS).astype(object).where(
        lambda d: d.notna(), pd.NA
    )


def test_correction_replaces_terms_and_traded_notional_keeps_first_times() -> None:
    df = frame(
        ("A", None, "NEWT", "TRAD", "2026-07-22T20:00:00Z", "2026-07-22T19:59:59Z", "50,000,000", "0.0400", "-0.0001"),
        ("B", "A", "CORR", "TRAD", "2026-07-22T20:05:00Z", "2026-07-22T20:04:00Z", "40,000,000", "0.0410", None),
    )
    r = resolve_lifecycle(df)
    assert len(r.trades) == 1
    row = r.trades.iloc[0]
    assert row["leg_key"] == "A"
    assert row["Fixed rate-Leg 1"] == "0.0410"
    assert row["Notional amount-Leg 1"] == "40,000,000"
    # a correction fixes the report, so its notional is what traded (spec: only a MODI keeps the first)
    assert row["first_notional"] == "40,000,000"
    assert row["first_event_ts"] == "2026-07-22T20:00:00Z"
    assert row["first_execution_ts"] == "2026-07-22T19:59:59Z"
    # a field the amendment omits is filled from the earlier report
    assert row["Package transaction price"] == "-0.0001"
    assert row["status"] == "active"
    assert r.amendments_applied == 1


def test_chain_of_two_amendments_resolves_to_root() -> None:
    df = frame(
        ("C", "B", "MODI", "TRAD", "2026-07-22T20:10:00Z", "2026-07-22T20:00:00Z", "30,000,000", "0.0420", None),
        ("A", None, "NEWT", "TRAD", "2026-07-22T20:00:00Z", "2026-07-22T20:00:00Z", "50,000,000", "0.0400", None),
        ("B", "A", "MODI", "TRAD", "2026-07-22T20:05:00Z", "2026-07-22T20:00:00Z", "40,000,000", "0.0410", None),
    )
    r = resolve_lifecycle(df)
    assert len(r.trades) == 1
    row = r.trades.iloc[0]
    assert row["leg_key"] == "A"
    assert row["Fixed rate-Leg 1"] == "0.0420"
    assert row["first_notional"] == "50,000,000"


def test_error_cancels() -> None:
    df = frame(
        ("A", None, "NEWT", "TRAD", "2026-07-22T20:00:00Z", "2026-07-22T20:00:00Z", "50,000,000", "0.0400", None),
        ("B", "A", "EROR", "TRAD", "2026-07-22T20:05:00Z", "2026-07-22T20:00:00Z", None, None, None),
    )
    row = resolve_lifecycle(df).trades.iloc[0]
    assert row["status"] == "cancelled"


def test_termination_annotates_but_keeps_trade() -> None:
    df = frame(
        ("A", None, "NEWT", "TRAD", "2026-07-22T20:00:00Z", "2026-07-22T20:00:00Z", "50,000,000", "0.0400", None),
        ("B", "A", "TERM", "ETRM", "2026-07-22T21:00:00Z", "2026-07-22T21:00:00Z", "0", None, None),
    )
    r = resolve_lifecycle(df)
    row = r.trades.iloc[0]
    assert row["status"] == "active"
    assert row["termination_event"] == "ETRM"
    assert row["terminated_ts"] == "2026-07-22T21:00:00Z"
    assert row["Notional amount-Leg 1"] == "50,000,000"
    assert r.amendments_applied == 0


def test_orphan_lifecycle_row_dropped() -> None:
    df = frame(
        ("B", "Z", "MODI", "TRAD", "2026-07-22T20:05:00Z", "2026-07-22T20:00:00Z", "40,000,000", "0.0410", None),
    )
    r = resolve_lifecycle(df)
    assert r.trades.empty
    assert r.dropped == {"lifecycle_orphan": 1}


def test_root_not_a_new_trade_dropped() -> None:
    df = frame(
        ("A", None, "NEWT", "COMP", "2026-07-22T20:00:00Z", "2026-07-22T20:00:00Z", "50,000,000", "0.0400", None),
    )
    r = resolve_lifecycle(df)
    assert r.trades.empty
    assert r.dropped == {"not_new_trade": 1}


def test_cycle_does_not_hang() -> None:
    df = frame(
        ("A", "B", "MODI", "TRAD", "2026-07-22T20:00:00Z", "2026-07-22T20:00:00Z", "1", "0.04", None),
        ("B", "A", "MODI", "TRAD", "2026-07-22T20:01:00Z", "2026-07-22T20:00:00Z", "1", "0.04", None),
    )
    r = resolve_lifecycle(df)
    assert r.trades.empty


def test_fixture_modi_and_term(sdr_sample) -> None:
    trades = resolve_lifecycle(sdr_sample).trades.set_index("leg_key")
    # MODI 4345438573000001101 amends 4342889174000001401
    assert "4342889174000001401" in trades.index
    assert "4345438573000001101" not in trades.index
    # TERM 4339938084000001601 ends 4339933242000001301
    term = trades.loc["4339933242000001301"]
    assert term["status"] == "active"
    assert term["termination_event"] == "ETRM"
    assert trades.index.is_unique


def test_modi_after_correction_keeps_corrected_traded_notional() -> None:
    df = frame(
        ("A", None, "NEWT", "TRAD", "2026-07-22T20:00:00Z", "2026-07-22T20:00:00Z", "50,000,000", "0.0400", None),
        ("B", "A", "CORR", "TRAD", "2026-07-22T20:05:00Z", "2026-07-22T20:00:00Z", "65,000,000", "0.0400", None),
        ("C", "B", "MODI", "TRAD", "2026-07-22T20:10:00Z", "2026-07-22T20:00:00Z", "30,000,000", "0.0400", None),
    )
    row = resolve_lifecycle(df).trades.iloc[0]
    assert row["first_notional"] == "65,000,000"
    assert row["Notional amount-Leg 1"] == "30,000,000"


def test_mixed_fractional_second_timestamps_sort_chronologically() -> None:
    # ASCII "." < "Z", so string sort would put 20:00:00.500Z BEFORE 20:00:00Z!
    df = frame(
        ("A", None, "NEWT", "TRAD", "2026-07-22T20:00:00Z", "2026-07-22T20:00:00Z", "50,000,000", "0.0400", None),
        ("B", "A", "CORR", "TRAD", "2026-07-22T20:00:00.500Z", "2026-07-22T20:00:00Z", "50,000,000", "0.0415", None),
    )
    row = resolve_lifecycle(df).trades.iloc[0]
    assert row["Fixed rate-Leg 1"] == "0.0415"


def test_older_vintage_notional_column_is_accepted() -> None:
    df = frame(
        ("1", None, "NEWT", "TRAD", "2026-01-05T15:00:00Z", "2026-01-05T15:00:00Z", "100000000", "0.04", None),
        ("2", "1", "CORR", "TRAD", "2026-01-05T15:05:00Z", "2026-01-05T15:00:00Z", "150000000", "0.04", None),
    ).rename(columns={"Notional amount-Leg 1": "Notional Amount 1"})
    out = resolve_lifecycle(df).trades
    assert len(out) == 1
    assert out.loc[0, "first_notional"] == "150000000"


def test_missing_notional_column_does_not_crash() -> None:
    df = frame(
        ("1", None, "NEWT", "TRAD", "2026-01-05T15:00:00Z", "2026-01-05T15:00:00Z", "100000000", "0.04", None),
    ).drop(columns=["Notional amount-Leg 1"])
    out = resolve_lifecycle(df).trades
    assert len(out) == 1
    assert pd.isna(out.loc[0, "first_notional"])


FULL = {
    "Notional amount-Leg 1": "100000000", "Notional currency-Leg 1": "USD", "Effective Date": "2026-01-07",
    "Expiration Date": "2036-01-07", "UPI Underlier Name": "USD-SOFR-OIS Compound",
    "Execution Timestamp": "2026-01-05T15:00:00Z", "Cleared": "I", "Fixed rate-Leg 1": "0.04",
}
PKG = ["Package transaction price", "Package transaction spread", "Other payment type", "Other payment amount"]


def chain(*reports: dict) -> pd.Series:
    """Resolve one trade: each report names the one before it, a minute later."""
    rows = [
        {**dict.fromkeys([*FULL, *PKG]), "Dissemination Identifier": str(i + 1),
         "Original Dissemination Identifier": str(i) if i else None,
         "Event timestamp": f"2026-01-05T15:0{i}:00Z", **r}
        for i, r in enumerate(reports)
    ]
    out = resolve_lifecycle(pd.DataFrame(rows).astype(object).where(lambda d: d.notna(), pd.NA)).trades
    assert len(out) == 1
    return out.iloc[0]


NEW = {**FULL, "Action type": "NEWT", "Event type": "TRAD"}


def test_full_correction_clears_what_it_leaves_blank() -> None:
    priced = {**NEW, "Package transaction price": "741,524", "Other payment type": "UFRO", "Other payment amount": "5"}
    trade = chain(priced, {**FULL, "Action type": "CORR", "Package transaction spread": "741,674"})
    assert pd.isna(trade["Package transaction price"])  # refiled as a spread
    assert trade["Package transaction spread"] == "741,674"
    assert pd.isna(trade["Other payment type"]) and pd.isna(trade["Other payment amount"])
    assert trade["Event type"] == "TRAD"  # omitted on corrections, not cleared


def test_partial_report_fills_back_only_to_the_last_full_report() -> None:
    trade = chain(
        {**NEW, "Package transaction price": "1"},
        {**FULL, "Action type": "CORR", "Fixed rate-Leg 1": "0.041"},
        {"Action type": "MODI", "Notional amount-Leg 1": "50000000"},
    )
    assert trade["Fixed rate-Leg 1"] == "0.041"
    assert trade["Expiration Date"] == "2036-01-07"
    assert pd.isna(trade["Package transaction price"])
