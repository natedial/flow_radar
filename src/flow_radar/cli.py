from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional

import typer

from flow_radar.pipeline import run
from flow_radar.report import format_report

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="DTCC SDR USD SOFR IRS structure radar",
)


@app.callback()
def _root() -> None:
    """Identify USD SOFR IRS structures from DTCC SDR prints."""


@app.command("run")
def run_cmd(
    date: Optional[str] = typer.Option(
        None, "--date", help="Trade date YYYY-MM-DD (DTCC EOD cumulative file)"
    ),
    latest: bool = typer.Option(False, "--latest", help="Use latest weekday EOD file"),
    output: Path = typer.Option(..., "-o", "--output", help="Output .csv or .parquet"),
    dv01: Optional[Path] = typer.Option(
        None, "--dv01", help="Path to static DV01 YAML (default: config/dv01_static.yaml)"
    ),
    cache_dir: Optional[Path] = typer.Option(
        None, "--cache-dir", help="DTCC zip cache directory"
    ),
    report: bool = typer.Option(
        False, "--report", help="Print QA summary (counts, rejects, top labels)"
    ),
    report_file: Optional[Path] = typer.Option(
        None, "--report-file", help="Write QA summary to this path"
    ),
) -> None:
    """Fetch DTCC rates prints, identify structures, write labeled output."""
    day = datetime.strptime(date, "%Y-%m-%d").date() if date else None
    result = run(
        day=day,
        latest=latest,
        output=output,
        dv01_path=dv01,
        cache_dir=cache_dir,
    )
    typer.echo(f"Wrote {len(result.hits)} structures → {output}")
    if report or report_file is not None:
        text = format_report(result.report)
        if report:
            typer.echo(text, nl=False)
        if report_file is not None:
            report_file.write_text(text)
            typer.echo(f"Wrote report → {report_file}")


if __name__ == "__main__":
    app()
