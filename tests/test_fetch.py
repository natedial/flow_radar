from datetime import date

from flow_radar.fetch.dtcc import (
    cumulative_rates_filename,
    cumulative_rates_url,
    resolve_latest_business_day,
)


def test_cumulative_rates_url() -> None:
    day = date(2026, 7, 21)
    assert cumulative_rates_filename(day) == "CFTC_CUMULATIVE_RATES_2026_07_21.zip"
    assert cumulative_rates_url(day).endswith("/cftc/eod/CFTC_CUMULATIVE_RATES_2026_07_21.zip")


def test_resolve_latest_skips_weekend() -> None:
    # Sunday → Friday
    assert resolve_latest_business_day(date(2026, 7, 19)) == date(2026, 7, 17)
