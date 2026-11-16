from __future__ import annotations

import io
import zipfile
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from flow_radar.fetch.dtcc import read_rates_csv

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
