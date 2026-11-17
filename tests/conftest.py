from __future__ import annotations

import io
import zipfile
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from flow_radar.fetch.dtcc import read_rates_csv
from flow_radar.models import SwapLeg

TS = datetime(2026, 7, 21, 14, 30, 0, tzinfo=timezone.utc)


def make_leg(**overrides) -> SwapLeg:
    """A spot 10y USD SOFR leg; override any field. `notional_mm=` and `rate=` are shortcuts."""
    if "notional_mm" in overrides:
        overrides["notional"] = overrides.pop("notional_mm") * 1_000_000
    if "rate" in overrides:
        overrides["fixed_rate_pct"] = overrides.pop("rate")
    fields = dict(
        leg_key="L1",
        dissemination_id="L1",
        original_dissemination_id=None,
        status="active",
        action_type="NEWT",
        event_type="TRAD",
        execution_ts=TS,
        event_ts=TS,
        source_file_date=date(2026, 7, 21),
        terminated_ts=None,
        termination_event=None,
        effective_date=date(2026, 7, 23),
        expiration_date=date(2036, 7, 23),
        tenor_years=10.0,
        tenor_label="10y",
        forward_start_years=0.0,
        notional=100_000_000.0,
        current_notional=None,
        notional_capped=False,
        fixed_rate_pct=4.0,
        upfront_amount=None,
        upfront_type=None,
        dv01=0.0,
        package_indicator=False,
        package_price=None,
        package_price_notation=None,
        package_spread=None,
        package_spread_notation=None,
        cleared="I",
        block=False,
        platform=None,
        underlier="USD-SOFR-OIS Compound",
        package_key=None,
    )
    fields.update(overrides)
    if fields["current_notional"] is None:
        fields["current_notional"] = fields["notional"]
    if "dissemination_id" not in overrides:
        fields["dissemination_id"] = fields["leg_key"]
    return SwapLeg(**fields)

FIXTURE_CSV = Path(__file__).parent / "fixtures" / "sdr_sample.csv"
FIXTURE_DATE = date(2026, 7, 22)


@pytest.fixture
def sdr_sample() -> pd.DataFrame:
    df = read_rates_csv(FIXTURE_CSV)
    df["source_file_date"] = FIXTURE_DATE
    return df


def write_zip(cache_dir: Path, day: date, csv_bytes: bytes) -> Path:
    """Write csv_bytes as a DTCC-style cumulative zip for `day` into cache_dir."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    name = f"CFTC_CUMULATIVE_RATES_{day.strftime('%Y_%m_%d')}"
    path = cache_dir / f"{name}.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(f"{name}.csv", csv_bytes)
    return path


def zip_bytes(day: date, csv_bytes: bytes) -> bytes:
    name = f"CFTC_CUMULATIVE_RATES_{day.strftime('%Y_%m_%d')}"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(f"{name}.csv", csv_bytes)
    return buf.getvalue()
