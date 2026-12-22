from __future__ import annotations

from datetime import date as Date, datetime, timedelta
from pathlib import Path
from typing import Optional

import typer

from flow_radar.brief import (
    build_daily_brief,
    build_intraday_brief,
    load_sides,
    parse_as_of_time,
    parse_window_minutes,
)
from flow_radar.compare import OK, compare_structures, leg_mids, load_mids
from flow_radar.emit import write_hits
from flow_radar.dv01.static import StaticTenorDv01
from flow_radar.manifest import build_manifest, write_manifest
from flow_radar.pipeline import DEFAULT_LOOKBACK, build_window, default_dv01_path, resolve_latest_file_date
from flow_radar.report import format_report
from flow_radar.store import partition_date, read_partition

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="DTCC SDR USD SOFR swap flow record",
)


def _parse_day(value: str) -> Date:
    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError:
        raise typer.BadParameter(f"Invalid date {value!r}; expected YYYY-MM-DD") from None


@app.callback()
def _root() -> None:
    """Record USD SOFR swap structures from DTCC SDR prints."""


@app.command("run")
def run_cmd(
    date: Optional[str] = typer.Option(None, "--date", help="DTCC file date YYYY-MM-DD"),
    latest: bool = typer.Option(False, "--latest", help="Use the most recent published file"),
    store: Path = typer.Option(Path("data"), "--store", help="Store root for legs/structures partitions"),
    lookback: int = typer.Option(DEFAULT_LOOKBACK, "--lookback", min=1, help="Weekdays of files to load and rewrite"),
    dv01: Optional[Path] = typer.Option(None, "--dv01", help="DV01 YAML (default: config/dv01_static.yaml)"),
    cache_dir: Optional[Path] = typer.Option(None, "--cache-dir", help="DTCC zip cache directory"),
    output: Optional[Path] = typer.Option(
        None, "-o", "--output", help="Also export this file date's structures to .csv or .parquet"
    ),
    report: bool = typer.Option(False, "--report", help="Print the validation report"),
) -> None:
    """Load a window of DTCC files, identify structures, rewrite the store's partitions."""
    if latest and date:
        raise typer.BadParameter("Pass either --date or --latest, not both")
    if not latest and not date:
        raise typer.BadParameter("Provide --date YYYY-MM-DD or --latest")
    try:
        day = resolve_latest_file_date(cache_dir=cache_dir) if latest else _parse_day(date)
        result = build_window(day, store_root=store, lookback=lookback, dv01_path=dv01, cache_dir=cache_dir)
    except FileNotFoundError as exc:
        typer.echo(f"flow-radar: {exc}", err=True)
        raise typer.Exit(1) from None
    typer.echo(f"Wrote {len(result.legs)} legs, {len(result.hits)} structures → {store}")
    if output is not None:
        todays = [h for h in result.hits if partition_date(h.execution_ts) == day]
        write_hits(todays, output)
        typer.echo(f"Exported {len(todays)} structures for {day.isoformat()} → {output}")
    if report:
        typer.echo(format_report(result.report), nl=False)


@app.command("manifest")
def manifest_cmd(
    date: str = typer.Option(..., "--date", help="New York execution date YYYY-MM-DD"),
    store: Path = typer.Option(Path("data"), "--store", help="Store root"),
    dv01: Optional[Path] = typer.Option(None, "--dv01", help="DV01 YAML holding the meaningful cutoff"),
) -> None:
    """Rebuild one day's agent-readable manifest from the store."""
    day = _parse_day(date)
    cutoff = StaticTenorDv01.from_yaml(dv01 or default_dv01_path()).meaningful_cutoff
    try:
        manifest = build_manifest(store, day, cutoff=cutoff)
    except FileNotFoundError as exc:
        typer.echo(f"flow-radar: {exc}", err=True)
        raise typer.Exit(1) from None
    path = write_manifest(store, day, manifest)
    typer.echo(f"Wrote {path}: {manifest['counts']['meaningful']} meaningful structures (DV01 >= ${cutoff:,.0f}/bp)")


@app.command("brief")
def brief_cmd(
    date: str = typer.Option(..., "--date", help="New York execution date YYYY-MM-DD"),
    store: Path = typer.Option(Path("data"), "--store", help="Store root"),
    dv01: Optional[Path] = typer.Option(None, "--dv01", help="DV01 YAML holding the meaningful cutoff"),
    as_of: Optional[str] = typer.Option(None, "--as-of", help="Intraday cutoff HH:MM (New York ET); omit for EOD brief"),
    window: str = typer.Option("2h", "--window", help="Intraday lookback window (e.g. 30m, 1h, 2h)"),
    sides: Optional[Path] = typer.Option(None, "--sides", help="Optional side-enrichment file (.parquet/.csv/.json)"),
    history: int = typer.Option(5, "--history", help="Business days for pace/average context"),
    output: Optional[Path] = typer.Option(None, "-o", "--output", help="Write Markdown brief to file"),
) -> None:
    """Render a Daily EOD or Intraday USD SOFR flow briefing in Markdown."""
    try:
        day = datetime.strptime(date, "%Y-%m-%d").date()
        cutoff = StaticTenorDv01.from_yaml(dv01 or default_dv01_path()).meaningful_cutoff
        side_df = load_sides(sides) if sides is not None else None
        if as_of is not None:
            text = build_intraday_brief(
                store,
                day,
                as_of=parse_as_of_time(as_of),
                window_minutes=parse_window_minutes(window),
                cutoff=cutoff,
                history_days=history,
                sides=side_df,
            )
        else:
            text = build_daily_brief(
                store,
                day,
                cutoff=cutoff,
                history_days=history,
                sides=side_df,
            )
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(f"flow-radar: {exc}", err=True)
        raise typer.Exit(1) from None
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text)
    typer.echo(text, nl=False)


@app.command("compare")
def compare_cmd(
    date: str = typer.Option(..., "--date", help="New York execution date YYYY-MM-DD"),
    mids: Path = typer.Option(..., "--mids", help="Par SOFR curve snapshots (.csv/.parquet): ts, tenor_years, mid_pct"),
    output: Path = typer.Option(..., "-o", "--output", help="Write the comparison to .csv or .parquet"),
    store: Path = typer.Option(Path("data"), "--store", help="Store root"),
    max_age: int = typer.Option(300, "--max-age", min=0, help="Oldest usable snapshot, in seconds before execution"),
) -> None:
    """Compare traded levels with the mid at execution. Reports a signed edge, never a side."""
    day = _parse_day(date)
    if output.suffix.lower() not in {".csv", ".parquet"}:
        raise typer.BadParameter("--output must end in .csv or .parquet")
    try:
        curve = load_mids(mids)
        structures, legs = read_partition(store, "structures", day), read_partition(store, "legs", day)
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(f"flow-radar: {exc}", err=True)
        raise typer.Exit(1) from None
    result = compare_structures(structures, leg_mids(legs, curve, max_age=timedelta(seconds=max_age)))
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix.lower() == ".parquet":
        result.to_parquet(output, index=False)
    else:
        result.to_csv(output, index=False)
    counts = result["mid_status"].value_counts()
    typer.echo(f"Compared {int(counts.get(OK, 0))} of {len(result)} structures → {output}")
    for status, n in counts.items():
        if status != OK:
            typer.echo(f"  {status}: {n}")


if __name__ == "__main__":
    app()
