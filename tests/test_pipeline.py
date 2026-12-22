from __future__ import annotations

import csv
import io
from datetime import date
from pathlib import Path

import httpx
import pandas as pd
import pytest
from typer.testing import CliRunner

from conftest import FIXTURE_CSV, write_zip
from flow_radar.cli import app
from flow_radar.fetch.dtcc import cumulative_rates_filename
from flow_radar.pipeline import build_window, resolve_latest_file_date
from flow_radar.report import format_report
from flow_radar.store import read_partition

D21, D22 = date(2026, 7, 21), date(2026, 7, 22)

COLS = [
    "Dissemination Identifier",
    "Original Dissemination Identifier",
    "Action type",
    "Event type",
    "Event timestamp",
    "Execution Timestamp",
    "Notional amount-Leg 1",
    "Notional currency-Leg 1",
    "Fixed rate-Leg 1",
    "Effective Date",
    "Expiration Date",
    "UPI Underlier Name",
    "Package indicator",
]


def _csv(*rows: dict) -> bytes:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=COLS)
    writer.writeheader()
    for row in rows:
        base = {
            "Original Dissemination Identifier": "",
            "Action type": "NEWT",
            "Event type": "TRAD",
            "Notional amount-Leg 1": "100,000,000",
            "Notional currency-Leg 1": "USD",
            "Fixed rate-Leg 1": "0.04",
            "UPI Underlier Name": "USD-SOFR-OIS Compound",
            "Package indicator": "FALSE",
        }
        base.update(row)
        writer.writerow(base)
    return buf.getvalue().encode()


def _trade(disc: str, executed: str, *, eff: str, exp: str, **kw) -> dict:
    return {
        "Dissemination Identifier": disc,
        "Event timestamp": executed,
        "Execution Timestamp": executed,
        "Effective Date": eff,
        "Expiration Date": exp,
        **kw,
    }


def _offline() -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(404)))


@pytest.fixture
def fixture_cache(tmp_path: Path) -> Path:
    cache = tmp_path / "cache"
    write_zip(cache, D22, FIXTURE_CSV.read_bytes())
    return cache


def test_build_window_writes_partitions_and_report(tmp_path: Path, fixture_cache: Path) -> None:
    store = tmp_path / "data"
    res = build_window(D22, store_root=store, cache_dir=fixture_cache, client=_offline())
    s = read_partition(store, "structures", D22)
    assert "5y10y30y Fly 56mm -4.3" in set(s["label"])
    assert s["structure_key"].is_unique
    legs = read_partition(store, "legs", D22)
    assert legs["leg_key"].is_unique
    # 4342889174000001401 (+ MODI 4345438573000001101) is an option (NA/O Nstd Oth USD) and is rejected
    assert "4342889174000001401" not in set(legs["leg_key"])
    assert "4345438573000001101" not in set(legs["leg_key"])
    assert (store / "reports" / "file_date=2026-07-22.txt").exists()
    window = [f"2026-07-{d}" for d in range(16, 23)]
    assert res.report.files_skipped == window[:-1]  # weekend files are part of the window
    # every window calendar day gets a partition, even when empty, and each leg
    # sits in its New York execution date (the 07-22 file carries 07-21 trades)
    for day in window:
        assert (store / "legs" / f"date={day}" / "part.parquet").exists()
    for day in (D21, D22):
        executed = read_partition(store, "legs", day)["execution_ts"].dt.tz_convert("America/New_York").dt.date
        assert (executed == day).all()


def test_rerun_is_identical(tmp_path: Path, fixture_cache: Path) -> None:
    store = tmp_path / "data"
    build_window(D22, store_root=store, cache_dir=fixture_cache, client=_offline())
    first = (read_partition(store, "legs", D22), read_partition(store, "structures", D22))
    build_window(D22, store_root=store, cache_dir=fixture_cache, client=_offline())
    pd.testing.assert_frame_equal(first[0], read_partition(store, "legs", D22))
    pd.testing.assert_frame_equal(first[1], read_partition(store, "structures", D22))


def test_missing_target_file_fails_clearly(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="2026-07-22"):
        build_window(D22, store_root=tmp_path / "data", cache_dir=tmp_path / "cache", client=_offline())


def test_rerun_of_older_date_keeps_later_amendment(tmp_path: Path) -> None:
    cache, store = tmp_path / "cache", tmp_path / "data"
    write_zip(cache, D21, _csv(_trade("A", "2026-07-21T15:00:00Z", eff="2026-07-23", exp="2036-07-23")))
    write_zip(
        cache,
        D22,
        _csv(
            _trade(
                "B", "2026-07-21T15:00:00Z", eff="2026-07-23", exp="2036-07-23",
                **{"Original Dissemination Identifier": "A", "Action type": "CORR",
                   "Event timestamp": "2026-07-22T14:00:00Z", "Fixed rate-Leg 1": "0.0410"},
            )
        ),
    )
    build_window(D22, store_root=store, lookback=2, cache_dir=cache, client=_offline())
    assert read_partition(store, "legs", D21)["fixed_rate_pct"].tolist() == pytest.approx([4.10])
    build_window(D21, store_root=store, lookback=2, cache_dir=cache, client=_offline())
    legs = read_partition(store, "legs", D21)
    assert legs["leg_key"].tolist() == ["A"]
    assert legs["fixed_rate_pct"].tolist() == pytest.approx([4.10])


def test_cancelled_leg_stored_but_not_in_structures(tmp_path: Path) -> None:
    cache, store = tmp_path / "cache", tmp_path / "data"
    write_zip(
        cache,
        D22,
        _csv(
            _trade("A", "2026-07-22T15:00:00Z", eff="2026-07-24", exp="2036-07-24"),
            _trade("B", "2026-07-22T15:00:00Z", eff="2026-07-24", exp="2036-07-24",
                   **{"Original Dissemination Identifier": "A", "Action type": "EROR",
                      "Event timestamp": "2026-07-22T15:05:00Z"}),
        ),
    )
    res = build_window(D22, store_root=store, lookback=1, cache_dir=cache, client=_offline())
    legs = read_partition(store, "legs", D22)
    assert legs["status"].tolist() == ["cancelled"]
    assert legs["structure_key"].isna().all()
    assert len(read_partition(store, "structures", D22)) == 0
    assert res.report.legs_cancelled == 1


def test_late_report_dropped_and_counted(tmp_path: Path) -> None:
    cache, store = tmp_path / "cache", tmp_path / "data"
    write_zip(
        cache,
        D22,
        _csv(
            _trade("A", "2026-07-22T15:00:00Z", eff="2026-07-24", exp="2036-07-24"),
            _trade("Z", "2026-07-08T15:00:00Z", eff="2026-07-10", exp="2036-07-10"),
        ),
    )
    res = build_window(D22, store_root=store, lookback=1, cache_dir=cache, client=_offline())
    assert read_partition(store, "legs", D22)["leg_key"].tolist() == ["A"]
    assert res.report.legs_late_report == 1
    assert not (store / "legs" / "date=2026-07-08").exists()


def test_cli_run_with_export(tmp_path: Path, fixture_cache: Path) -> None:
    out = tmp_path / "out.csv"
    result = CliRunner().invoke(
        app,
        ["run", "--date", "2026-07-22", "--store", str(tmp_path / "data"), "--lookback", "1",
         "--cache-dir", str(fixture_cache), "-o", str(out), "--report"],
    )
    assert result.exit_code == 0, result.output
    assert "level sources" in result.output
    df = pd.read_csv(out)
    assert {"structure_key", "level_source", "level_convention"} <= set(df.columns)
    assert len(df) > 0


def test_resolve_latest_file_date_steps_back_over_missing_day(tmp_path: Path) -> None:
    write_zip(tmp_path, D22, b"Dissemination Identifier\n1\n")
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path.rsplit("/", 1)[-1])
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    # Friday 24th: Thursday 23rd is not published, Wednesday 22nd is cached
    assert resolve_latest_file_date(date(2026, 7, 24), cache_dir=tmp_path, client=client) == D22
    assert seen == [cumulative_rates_filename(date(2026, 7, 23))]


def test_package_over_twenty_legs_stored_but_not_matched(tmp_path: Path) -> None:
    cache, store = tmp_path / "cache", tmp_path / "data"
    ts = "2026-07-22T15:30:09Z"
    package = [
        _trade(f"K{i:02d}", ts, eff="2026-07-24", exp=f"20{30 + i % 10}-07-24", **{"Package indicator": "TRUE"})
        for i in range(21)
    ]
    single = _trade("S", "2026-07-22T16:00:00Z", eff="2026-07-24", exp="2036-07-24")
    write_zip(cache, D22, _csv(*package, single))
    res = build_window(D22, store_root=store, lookback=1, cache_dir=cache, client=_offline())
    legs = read_partition(store, "legs", D22).set_index("leg_key")
    assert (legs.loc[[f"K{i:02d}" for i in range(21)], "package_legs"] == 21).all()
    assert legs.loc[[f"K{i:02d}" for i in range(21)], "structure_key"].isna().all()
    assert pd.isna(legs.loc["S", "package_legs"])
    assert legs.loc[[f"K{i:02d}" for i in range(21)], "package_id"].nunique() == 1
    assert pd.isna(legs.loc["S", "package_id"])
    assert read_partition(store, "structures", D22)["label"].tolist() == ["10y SFR 100mm 4.00"]
    assert res.report.legs_in_large_packages == 21
    assert res.report.large_packages == 1
    assert "over 20 legs" in format_report(res.report)


def test_cli_missing_file_exits_cleanly(tmp_path: Path, monkeypatch) -> None:
    import flow_radar.pipeline as pipeline

    real = pipeline.build_window
    monkeypatch.setattr(
        "flow_radar.cli.build_window", lambda day, **kw: real(day, **kw, client=_offline())
    )
    result = CliRunner().invoke(
        app, ["run", "--date", "2026-07-22", "--store", str(tmp_path / "data"), "--cache-dir", str(tmp_path / "c")]
    )
    assert result.exit_code == 1
    assert "No DTCC rates file for 2026-07-22" in result.output
    assert result.exception is None or isinstance(result.exception, SystemExit)


def test_build_window_writes_a_manifest_per_rewritten_date(tmp_path: Path, fixture_cache: Path) -> None:
    import json

    store = tmp_path / "data"
    build_window(D22, store_root=store, lookback=2, cache_dir=fixture_cache, client=_offline())
    for day in ("2026-07-21", "2026-07-22"):
        manifest = json.loads((store / "manifest" / f"date={day}.json").read_text())
        assert manifest["date"] == day
        assert manifest["meaningful_cutoff_usd"] == 200_000


def test_bad_cli_input_is_a_usage_error_not_a_traceback() -> None:
    for args in (
        ["run", "--date", "2026-13-01"],
        ["manifest", "--date", "yesterday"],
        ["run", "--date", "2026-07-22", "--lookback", "0"],
    ):
        result = CliRunner().invoke(app, args)
        assert result.exit_code == 2, (args, result.output)
        assert isinstance(result.exception, SystemExit)
