from __future__ import annotations

import io
import re
import zipfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import IO

import httpx
import pandas as pd

EOD_BASE = "https://kgc0418-tdw-data-0.s3.amazonaws.com/cftc/eod/"
_FILE_DATE_RE = re.compile(r"CFTC_CUMULATIVE_RATES_(\d{4})_(\d{2})_(\d{2})")


def cumulative_rates_filename(day: date) -> str:
    return f"CFTC_CUMULATIVE_RATES_{day.strftime('%Y_%m_%d')}.zip"


def cumulative_rates_url(day: date) -> str:
    return f"{EOD_BASE}{cumulative_rates_filename(day)}"


def default_cache_dir() -> Path:
    return Path.home() / ".cache" / "flow_radar" / "dtcc"


def resolve_latest_business_day(today: date | None = None) -> date:
    """Prefer prior weekday for --latest (EOD files land after the session)."""
    day = today or datetime.now(timezone.utc).date()
    candidate = day - timedelta(days=1)
    while candidate.weekday() >= 5:
        candidate -= timedelta(days=1)
    return candidate


def business_days_ending(day: date, n: int) -> list[date]:
    """The n weekdays ending at `day` (inclusive), ascending."""
    out: list[date] = []
    candidate = day
    while len(out) < n:
        if candidate.weekday() < 5:
            out.append(candidate)
        candidate -= timedelta(days=1)
    return sorted(out)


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
            raise FileNotFoundError(f"No DTCC rates file for {day.isoformat()}: {url}")
        resp.raise_for_status()
        dest.write_bytes(resp.content)
    finally:
        if own_client:
            client.close()
    return dest


def read_rates_csv(source: Path | IO[bytes]) -> pd.DataFrame:
    """Read an SDR CSV with every column as a string; blanks become NA.

    Identifiers are 19-digit integers that lose precision as floats, so nothing
    is type-inferred here.
    """
    df = pd.read_csv(source, dtype=str, keep_default_na=False)
    return df.replace("", pd.NA)


def _file_date(zip_path: Path) -> date:
    match = _FILE_DATE_RE.search(zip_path.name)
    if not match:
        raise ValueError(f"Cannot read a file date from {zip_path.name}")
    y, m, d = (int(g) for g in match.groups())
    return date(y, m, d)


def load_rates_csv(zip_path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(zip_path) as zf:
        csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not csv_names:
            raise ValueError(f"No CSV inside {zip_path}")
        with zf.open(csv_names[0]) as fh:
            df = read_rates_csv(io.BytesIO(fh.read()))
    df["source_file_date"] = _file_date(zip_path)
    return df


def fetch_rates_frame(
    day: date,
    cache_dir: Path | None = None,
    client: httpx.Client | None = None,
) -> pd.DataFrame:
    zip_path = download_rates_zip(day, cache_dir=cache_dir, client=client)
    return load_rates_csv(zip_path)


def load_window(
    day: date,
    *,
    lookback: int = 5,
    cache_dir: Path | None = None,
    client: httpx.Client | None = None,
) -> tuple[pd.DataFrame, list[date], list[date]]:
    """Load the files for the `lookback` weekdays ending at `day`.

    Returns (frame, file dates loaded, file dates skipped). A missing file for
    `day` raises FileNotFoundError; a missing earlier file is skipped. Files
    already cached for the next `lookback` weekdays after `day` are also
    loaded (never downloaded) so later amendments are not lost on a re-run.
    Rows repeated across files are kept once, from the earliest file.
    """
    cache = cache_dir or default_cache_dir()
    loaded: list[date] = []
    skipped: list[date] = []
    frames: list[pd.DataFrame] = []

    for file_day in business_days_ending(day, lookback):
        try:
            path = download_rates_zip(file_day, cache_dir=cache, client=client)
        except FileNotFoundError:
            if file_day == day:
                raise
            skipped.append(file_day)
            continue
        frames.append(load_rates_csv(path))
        loaded.append(file_day)

    later = day
    for _ in range(lookback):
        later += timedelta(days=1)
        while later.weekday() >= 5:
            later += timedelta(days=1)
        path = cache / cumulative_rates_filename(later)
        if path.exists() and path.stat().st_size > 0:
            frames.append(load_rates_csv(path))
            loaded.append(later)

    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values("source_file_date", kind="stable")
    df = df.drop_duplicates(subset="Dissemination Identifier", keep="first")
    return df.reset_index(drop=True), loaded, skipped
