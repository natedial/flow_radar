from datetime import date

import httpx
import pytest

from conftest import write_zip, zip_bytes
from flow_radar.fetch.dtcc import (
    business_days_ending,
    cumulative_rates_filename,
    cumulative_rates_url,
    load_window,
)

TINY_CSV = (
    b"Dissemination Identifier,Original Dissemination Identifier,Action type\n"
    b"4344048546000000701,,NEWT\n"
)


def test_cumulative_rates_url() -> None:
    day = date(2026, 7, 21)
    assert cumulative_rates_filename(day) == "CFTC_CUMULATIVE_RATES_2026_07_21.zip"
    assert cumulative_rates_url(day).endswith("/cftc/eod/CFTC_CUMULATIVE_RATES_2026_07_21.zip")


def test_ids_are_strings(sdr_sample) -> None:
    ids = sdr_sample["Original Dissemination Identifier"].dropna()
    assert len(ids) > 0
    assert all(isinstance(v, str) and v.isdigit() for v in ids)
    # originals are present with every digit intact
    assert "4342889174000001401" in set(ids)
    assert "4342889174000001401" in set(sdr_sample["Dissemination Identifier"])


def test_business_days_ending_skips_weekend() -> None:
    assert business_days_ending(date(2026, 7, 21), 3) == [
        date(2026, 7, 17),
        date(2026, 7, 20),
        date(2026, 7, 21),
    ]


def _client(available: dict[str, bytes], forbidden: set[str] = frozenset()) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        name = request.url.path.rsplit("/", 1)[-1]
        if name in forbidden:
            raise AssertionError(f"unexpected download of {name}")
        if name in available:
            return httpx.Response(200, content=available[name])
        return httpx.Response(404)

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_load_window_skips_missing_earlier_file_and_fails_on_target(tmp_path) -> None:
    d21, d22 = date(2026, 7, 21), date(2026, 7, 22)
    client = _client(
        {
            cumulative_rates_filename(d21): zip_bytes(d21, TINY_CSV),
            cumulative_rates_filename(d22): zip_bytes(d22, TINY_CSV),
        }
    )
    df, loaded, skipped = load_window(d22, lookback=3, cache_dir=tmp_path, client=client)
    assert loaded == [d21, d22]
    assert skipped == [date(2026, 7, 20)]
    # identical rows across files are de-duplicated, keeping the earliest file
    assert len(df) == 1
    assert df["source_file_date"].iloc[0] == d21
    with pytest.raises(FileNotFoundError, match="2026-07-20"):
        load_window(date(2026, 7, 20), lookback=1, cache_dir=tmp_path, client=client)


def test_load_window_picks_up_cached_later_files_without_downloading(tmp_path) -> None:
    d22, d23 = date(2026, 7, 22), date(2026, 7, 23)
    write_zip(tmp_path, d22, TINY_CSV)
    write_zip(tmp_path, d23, TINY_CSV)
    client = _client({}, forbidden={cumulative_rates_filename(d23)})
    _, loaded, skipped = load_window(d22, lookback=1, cache_dir=tmp_path, client=client)
    assert loaded == [d22, d23]
    assert skipped == []
