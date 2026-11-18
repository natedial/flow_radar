from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional

import typer

from flow_radar.emit import write_hits
from flow_radar.pipeline import DEFAULT_LOOKBACK, build_window, resolve_latest_file_date
from flow_radar.report import format_report
from flow_radar.store import partition_date

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="DTCC SDR USD SOFR swap flow record",
)


@app.callback()
def _root() -> None:
    """Record USD SOFR swap structures from DTCC SDR prints."""


@app.command("run")
def run_cmd(
    date: Optional[str] = typer.Option(None, "--date", help="DTCC file date YYYY-MM-DD"),
    latest: bool = typer.Option(False, "--latest", help="Use the most recent published file"),
    store: Path = typer.Option(Path("data"), "--store", help="Store root for legs/structures partitions"),
    lookback: int = typer.Option(DEFAULT_LOOKBACK, "--lookback", help="Weekdays of files to load and rewrite"),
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
        day = resolve_latest_file_date(cache_dir=cache_dir) if latest else datetime.strptime(date, "%Y-%m-%d").date()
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


if __name__ == "__main__":
    app()
