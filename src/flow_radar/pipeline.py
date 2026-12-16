"""One run: load a window of DTCC files, resolve, match, and rewrite its partitions."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import httpx

from flow_radar.cluster import MAX_PACKAGE_LEGS, cluster_for_matching, size_packages, split_compressions
from flow_radar.dv01.static import StaticTenorDv01
from flow_radar.fetch.dtcc import (
    window_days,
    cumulative_rates_filename,
    cumulative_rates_url,
    default_cache_dir,
    load_window,
)
from flow_radar.manifest import build_manifest, write_manifest
from flow_radar.lifecycle import resolve_lifecycle
from flow_radar.matchers.registry import match_cluster
from flow_radar.models import StructureHit, SwapLeg
from flow_radar.normalize import normalize_frame
from flow_radar.report import RunReport, build_report, format_report
from flow_radar.store import legs_frame, partition_date, structures_frame, write_partitions
from flow_radar.treasury import TreasuryCalendar, load_treasury_calendar

DEFAULT_LOOKBACK = 5
LATEST_SEARCH_DAYS = 5


def default_dv01_path() -> Path:
    repo_config = Path(__file__).resolve().parents[2] / "config" / "dv01_static.yaml"
    if repo_config.exists():
        return repo_config
    return Path(__file__).resolve().parent / "data" / "dv01_static.yaml"


@dataclass
class RunResult:
    hits: list[StructureHit]
    legs: list[SwapLeg]
    report: RunReport
    day: date


def build_window(
    day: date,
    *,
    store_root: Path = Path("data"),
    lookback: int = DEFAULT_LOOKBACK,
    dv01_path: Path | None = None,
    cache_dir: Path | None = None,
    client: httpx.Client | None = None,
    treasury: TreasuryCalendar | None = None,
) -> RunResult:
    """Rebuild every execution-date partition in the `lookback` weekdays ending at `day`."""
    store_root = Path(store_root)
    frame, loaded, skipped = load_window(day, lookback=lookback, cache_dir=cache_dir, client=client)
    lifecycle = resolve_lifecycle(frame)
    dv01 = StaticTenorDv01.from_yaml(dv01_path or default_dv01_path())
    normalized = normalize_frame(lifecycle.trades, dv01=dv01)

    window = window_days(day, lookback)
    start = window[0]
    legs: list[SwapLeg] = []
    late = 0
    for leg in normalized.legs:
        executed = partition_date(leg.execution_ts)
        if executed < start:
            late += 1
        elif executed <= day:
            legs.append(leg)
        # executed after `day`: belongs to a later run

    legs = size_packages(legs)
    active, compressions = split_compressions([leg for leg in legs if leg.status == "active"])
    cal = treasury if treasury is not None else load_treasury_calendar(
        cache_dir or default_cache_dir(),
        min_maturity=start,
        client=client,
    )
    hits: list[StructureHit] = []
    for cluster in cluster_for_matching(active):
        hits.extend(match_cluster(cluster, dv01, treasury=cal))

    # every calendar day, so a weekend that no longer has legs is rewritten empty
    dates = sorted(set(window) | {partition_date(leg.execution_ts) for leg in legs})
    structure_of = {key: hit.structure_key for hit in hits for key in hit.leg_keys}
    lf = legs_frame(legs, structure_of)
    sf = structures_frame(hits)
    write_partitions(store_root, "legs", lf, dates, lf["execution_ts"].map(partition_date))
    write_partitions(store_root, "structures", sf, dates, sf["execution_ts"].map(partition_date))

    report = build_report(
        file_date=day,
        files_loaded=loaded,
        files_skipped=skipped,
        partitions_written=dates,
        rows_in_window=len(frame),
        lifecycle=lifecycle,
        rejects=normalized.rejects,
        legs=legs,
        legs_late_report=late,
        hits=hits,
        compressions=compressions,
        max_package_legs=MAX_PACKAGE_LEGS,
        meaningful_cutoff=dv01.meaningful_cutoff,
    )
    for d in dates:
        write_manifest(store_root, d, build_manifest(store_root, d, cutoff=dv01.meaningful_cutoff))

    reports = store_root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / f"file_date={day.isoformat()}.txt").write_text(format_report(report))
    return RunResult(hits=hits, legs=legs, report=report, day=day)


def resolve_latest_file_date(
    today: date | None = None,
    *,
    cache_dir: Path | None = None,
    client: httpx.Client | None = None,
) -> date:
    """Most recent of the last few weekdays before `today` whose file is cached or published."""
    today = today or datetime.now(timezone.utc).date()
    cache = cache_dir or default_cache_dir()
    own_client = client is None
    client = client or httpx.Client(timeout=30.0, follow_redirects=True)
    try:
        candidate = today
        for _ in range(LATEST_SEARCH_DAYS):
            candidate -= timedelta(days=1)
            while candidate.weekday() >= 5:
                candidate -= timedelta(days=1)
            cached = cache / cumulative_rates_filename(candidate)
            if cached.exists() and cached.stat().st_size > 0:
                return candidate
            if client.head(cumulative_rates_url(candidate)).status_code == 200:
                return candidate
    finally:
        if own_client:
            client.close()
    raise FileNotFoundError(f"No DTCC rates file found in the {LATEST_SEARCH_DAYS} weekdays before {today.isoformat()}")
