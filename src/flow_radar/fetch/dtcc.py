from __future__ import annotations

import io
import zipfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import httpx
import pandas as pd

EOD_BASE = "https://kgc0418-tdw-data-0.s3.amazonaws.com/cftc/eod/"


def cumulative_rates_filename(day: date) -> str:
    return f"CFTC_CUMULATIVE_RATES_{day.strftime('%Y_%m_%d')}.zip"


def cumulative_rates_url(day: date) -> str:
    return f"{EOD_BASE}{cumulative_rates_filename(day)}"


def default_cache_dir() -> Path:
    return Path.home() / ".cache" / "flow_radar" / "dtcc"


def resolve_latest_business_day(today: date | None = None) -> date:
    """Prefer prior weekday for --latest (EOD files land after the session)."""
    day = today or datetime.now(timezone.utc).date()
    # Start from yesterday; skip weekends
    candidate = day - timedelta(days=1)
    while candidate.weekday() >= 5:  # Sat/Sun
        candidate -= timedelta(days=1)
    return candidate


def download_rates_zip(
    day: date,
    cache_dir: Path | None = None,
    client: httpx.Client | None = None,
) -> Path:
    cache = cache_dir or default_cache_dir()
    cache.mkdir(parents=True, exist_ok=True)
    dest = cache / cumulative_rates_filename(day)
    if dest.exists() and dest.stat().st_size > 0:
        return dest

    url = cumulative_rates_url(day)
    own_client = client is None
    client = client or httpx.Client(timeout=120.0, follow_redirects=True)
    try:
        resp = client.get(url)
        if resp.status_code == 404:
            raise FileNotFoundError(f"No DTCC rates file for {day}: {url}")
        resp.raise_for_status()
        dest.write_bytes(resp.content)
    finally:
        if own_client:
            client.close()
    return dest


def load_rates_csv(zip_path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(zip_path) as zf:
        csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not csv_names:
            raise ValueError(f"No CSV inside {zip_path}")
        with zf.open(csv_names[0]) as fh:
            return pd.read_csv(io.BytesIO(fh.read()), low_memory=False)


def fetch_rates_frame(
    day: date,
    cache_dir: Path | None = None,
    client: httpx.Client | None = None,
) -> pd.DataFrame:
    zip_path = download_rates_zip(day, cache_dir=cache_dir, client=client)
    return load_rates_csv(zip_path)
