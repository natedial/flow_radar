from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd
import pytest

from flow_radar.cluster import cluster_by_timestamp
from flow_radar.models import SwapLeg
from flow_radar.normalize import normalize_frame


def _base_row(**overrides):
    row = {
        "Event timestamp": "2026-07-21T14:30:00Z",
        "Dissemination Identifier": "1",
        "Event type": "TRAD",
        "Notional amount-Leg 1": 250_000_000,
        "Notional currency-Leg 1": "USD",
        "Fixed rate-Leg 1": 0.0407,
        "Effective Date": "2026-07-23",
        "Expiration Date": "2036-07-23",
        "UPI Underlier Name": "USD-SOFR-OIS Compound",
        "Direction": "PAYER",
    }
    row.update(overrides)
    return row


def test_normalize_keeps_usd_sofr_trad() -> None:
    df = pd.DataFrame(
        [
            _base_row(),
            _base_row(
                **{
                    "Dissemination Identifier": "2",
                    "Notional currency-Leg 1": "EUR",
                    "UPI Underlier Name": "EUR-EuroSTR-OIS Compound",
                    "Fixed rate-Leg 1": 0.03,
                    "Expiration Date": "2031-07-23",
                }
            ),
            _base_row(
                **{
                    "Dissemination Identifier": "3",
                    "Event type": "TERM",
                    "Event timestamp": "2026-07-21T15:00:00Z",
                }
            ),
        ]
    )
    result = normalize_frame(df)
    assert len(result.legs) == 1
    assert result.legs[0].tenor_label == "10y"
    assert result.legs[0].notional_mm == 250
    assert result.legs[0].fixed_rate == pytest.approx(4.07)
    assert result.legs[0].pay_fixed_sign == 1
    assert result.rejects["not_usd"] == 1
    assert result.rejects["not_trad"] == 1


def test_normalize_rejects_basis_and_term_sofr() -> None:
    df = pd.DataFrame(
        [
            _base_row(**{"Dissemination Identifier": "a"}),
            _base_row(
                **{
                    "Dissemination Identifier": "b",
                    "UPI Underlier Name": "EUR-EuroSTR-OIS Compound vs USD-SOFR-OIS Compound",
                }
            ),
            _base_row(
                **{
                    "Dissemination Identifier": "c",
                    "UPI Underlier Name": "USD-SOFR CME Term",
                }
            ),
            _base_row(
                **{
                    "Dissemination Identifier": "d",
                    "UPI Underlier Name": "USD-SOFR ICE Swap Rate",
                }
            ),
        ]
    )
    result = normalize_frame(df)
    assert len(result.legs) == 1
    assert result.rejects["not_vanilla_sofr"] == 3


def test_normalize_rejects_missing_or_wild_rates() -> None:
    df = pd.DataFrame(
        [
            _base_row(**{"Dissemination Identifier": "ok"}),
            _base_row(
                **{
                    "Dissemination Identifier": "missing",
                    "Fixed rate-Leg 1": None,
                }
            ),
            _base_row(
                **{
                    "Dissemination Identifier": "wild",
                    "Fixed rate-Leg 1": 0.50,  # 50% after scale — reject
                }
            ),
        ]
    )
    result = normalize_frame(df)
    assert len(result.legs) == 1
    assert result.rejects["missing_fixed_rate"] == 1
    assert result.rejects["rate_out_of_range"] == 1


def test_normalize_rejects_seasoned_keeps_forward() -> None:
    df = pd.DataFrame(
        [
            # Spot-ish (T+2)
            _base_row(**{"Dissemination Identifier": "spot"}),
            # Forward start — keep
            _base_row(
                **{
                    "Dissemination Identifier": "fwd",
                    "Effective Date": "2027-01-15",
                    "Expiration Date": "2037-01-15",
                }
            ),
            # Seasoned (effective years before event) — drop
            _base_row(
                **{
                    "Dissemination Identifier": "old",
                    "Effective Date": "2021-10-22",
                    "Expiration Date": "2026-10-27",
                    "Fixed rate-Leg 1": 0.0128,
                }
            ),
            # Slightly before event within 14d lag — keep
            _base_row(
                **{
                    "Dissemination Identifier": "tplus",
                    "Effective Date": "2026-07-10",
                    "Expiration Date": "2036-07-10",
                }
            ),
        ]
    )
    result = normalize_frame(df)
    ids = {leg.leg_id for leg in result.legs}
    assert ids == {"spot", "fwd", "tplus"}
    assert result.rejects["seasoned"] == 1


def test_cluster_by_exact_timestamp() -> None:
    ts1 = datetime(2026, 7, 21, 14, 30, tzinfo=timezone.utc)
    ts2 = datetime(2026, 7, 21, 14, 31, tzinfo=timezone.utc)
    legs = [
        SwapLeg("a", ts1, 10, "10y", 100, 4.0, 1),
        SwapLeg("b", ts1, 5, "5y", 100, 3.9, 1),
        SwapLeg("c", ts2, 2, "2y", 50, 3.8, 1),
    ]
    clusters = cluster_by_timestamp(legs)
    assert len(clusters) == 2
    assert len(clusters[0]) == 2
    assert len(clusters[1]) == 1
