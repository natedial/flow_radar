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


def test_load_window_treats_s3_403_as_missing(tmp_path) -> None:
    # DTCC's S3 bucket answers 403 Forbidden, not 404, for an unpublished file
    d21, d22 = date(2026, 7, 21), date(2026, 7, 22)
    present = {cumulative_rates_filename(d22): zip_bytes(d22, TINY_CSV)}

    def handler(request: httpx.Request) -> httpx.Response:
        name = request.url.path.rsplit("/", 1)[-1]
        return httpx.Response(200, content=present[name]) if name in present else httpx.Response(403)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    _, loaded, skipped = load_window(d22, lookback=2, cache_dir=tmp_path, client=client)
    assert loaded == [d22] and d21 in skipped
    with pytest.raises(FileNotFoundError, match="2026-07-23"):
        load_window(date(2026, 7, 23), lookback=1, cache_dir=tmp_path, client=client)


def test_load_window_reads_weekend_files(tmp_path) -> None:
    # DTCC publishes a file every calendar day; a Sunday file can carry Friday trades
    fri, sun, mon = date(2026, 7, 17), date(2026, 7, 19), date(2026, 7, 20)
    for day in (fri, sun, mon):
        write_zip(tmp_path, day, f"Dissemination Identifier\n{day.isoformat()}\n".encode())
    df, loaded, skipped = load_window(mon, lookback=2, cache_dir=tmp_path, client=_client({}))
    assert loaded == [fri, sun, mon]
    assert skipped == [date(2026, 7, 18)]
    assert sorted(df["Dissemination Identifier"]) == ["2026-07-17", "2026-07-19", "2026-07-20"]


def test_window_days_spans_calendar_days() -> None:
    from flow_radar.fetch.dtcc import window_days

    assert window_days(date(2026, 7, 20), 2) == [date(2026, 7, d) for d in (17, 18, 19, 20)]


def test_broken_cached_zip_is_downloaded_again(tmp_path) -> None:
    d22 = date(2026, 7, 22)
    (tmp_path / cumulative_rates_filename(d22)).write_bytes(b"PK\x03\x04 truncated")
    client = _client({cumulative_rates_filename(d22): zip_bytes(d22, TINY_CSV)})
    df, loaded, _ = load_window(d22, lookback=1, cache_dir=tmp_path, client=client)
    assert loaded == [d22] and len(df) > 0



def test_broken_later_cached_zip_is_ignored(tmp_path) -> None:
    d22, d23 = date(2026, 7, 22), date(2026, 7, 23)
    write_zip(tmp_path, d22, TINY_CSV)
    (tmp_path / cumulative_rates_filename(d23)).write_bytes(b"PK\x03\x04 truncated")
    _, loaded, _ = load_window(d22, lookback=1, cache_dir=tmp_path, client=_client({}))
    assert loaded == [d22]
