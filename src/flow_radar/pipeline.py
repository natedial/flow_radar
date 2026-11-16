from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

from flow_radar.cluster import cluster_by_timestamp
from flow_radar.dv01.static import StaticTenorDv01
from flow_radar.emit import write_hits
from flow_radar.fetch.dtcc import fetch_rates_frame, resolve_latest_business_day
from flow_radar.lifecycle import resolve_lifecycle
from flow_radar.matchers.registry import match_cluster
from flow_radar.models import StructureHit
from flow_radar.normalize import NormalizeResult, normalize_frame
from flow_radar.report import RunReport, build_report


def default_dv01_path() -> Path:
    repo_config = Path(__file__).resolve().parents[2] / "config" / "dv01_static.yaml"
    if repo_config.exists():
        return repo_config
    return Path(__file__).resolve().parent / "data" / "dv01_static.yaml"


@dataclass
class IdentifyResult:
    hits: list[StructureHit]
    normalize: NormalizeResult
    report: RunReport
    day: date


def identify_structures(
    day: date,
    *,
    dv01_path: Path | None = None,
    cache_dir: Path | None = None,
) -> IdentifyResult:
    df = fetch_rates_frame(day, cache_dir=cache_dir)
    dv01 = StaticTenorDv01.from_yaml(dv01_path or default_dv01_path())
    normalize = normalize_frame(resolve_lifecycle(df).trades, dv01=dv01)
    hits: list[StructureHit] = []
    active = [leg for leg in normalize.legs if leg.status == "active"]
    for cluster in cluster_by_timestamp(active):
        hits.extend(match_cluster(cluster, dv01))
    report = build_report(
        day=day.isoformat(),
        rows_in_file=normalize.rows_seen,
        legs_kept=len(normalize.legs),
        rejects=normalize.rejects,
        hits=hits,
    )
    return IdentifyResult(hits=hits, normalize=normalize, report=report, day=day)


def run(
    *,
    day: date | None = None,
    latest: bool = False,
    output: Path,
    dv01_path: Path | None = None,
    cache_dir: Path | None = None,
) -> IdentifyResult:
    if latest and day is not None:
        raise ValueError("Pass either --date or --latest, not both")
    if not latest and day is None:
        raise ValueError("Provide --date YYYY-MM-DD or --latest")
    target = resolve_latest_business_day() if latest else day
    assert target is not None
    result = identify_structures(target, dv01_path=dv01_path, cache_dir=cache_dir)
    write_hits(result.hits, output)
    return result
