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
from flow_radar.compare import compare_structures, leg_mids, load_mids
from flow_radar.direction import UNKNOWN, BidOffer, add_sides, default_bid_offer_path
from flow_radar.emit import write_hits
from flow_radar.dv01.static import StaticTenorDv01
from flow_radar.manifest import build_manifest, write_manifest
from flow_radar.pipeline import DEFAULT_LOOKBACK, build_window, default_dv01_path, resolve_latest_file_date
from flow_radar.reconcile import (
    DEFAULT_MAX_TIME_DIFF,
    DEFAULT_SIZE_TOL,
    load_efp,
    load_reconciled,
    load_trace,
    reconcile_candidates,
)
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
    reconciled: Optional[Path] = typer.Option(
        None, "--reconciled", help="Optional EOD spread-reconciliation file from `flow-radar reconcile`"
    ),
    history: int = typer.Option(5, "--history", help="Business days for pace/average context"),
    output: Optional[Path] = typer.Option(None, "-o", "--output", help="Write Markdown brief to file"),
) -> None:
    """Render a Daily EOD or Intraday USD SOFR flow briefing in Markdown."""
    try:
        day = datetime.strptime(date, "%Y-%m-%d").date()
        cutoff = StaticTenorDv01.from_yaml(dv01 or default_dv01_path()).meaningful_cutoff
        side_df = load_sides(sides) if sides is not None else None
        rec_df = load_reconciled(reconciled) if reconciled is not None else None
        if as_of is not None:
            text = build_intraday_brief(
                store,
                day,
                as_of=parse_as_of_time(as_of),
                window_minutes=parse_window_minutes(window),
                cutoff=cutoff,
                history_days=history,
                sides=side_df,
                reconciled=rec_df,
            )
        else:
            text = build_daily_brief(
                store,
                day,
                cutoff=cutoff,
                history_days=history,
                sides=side_df,
                reconciled=rec_df,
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
    mids: Path = typer.Option(
        ..., "--mids", help="Par SOFR mid ticks: a file or a directory of .parquet (ts, tenor_years, mid_pct)"
    ),
    output: Path = typer.Option(..., "-o", "--output", help="Write the comparison to .csv or .parquet"),
    spread_mids: Optional[Path] = typer.Option(
        None, "--spread-mids", help="Headline swap-spread mid ticks (ts, tenor_years, mid_bp)"
    ),
    store: Path = typer.Option(Path("data"), "--store", help="Store root"),
    bid_offer: Optional[Path] = typer.Option(None, "--bid-offer", help="YAML (default: config/bid_offer.yaml)"),
    max_age: int = typer.Option(60, "--max-age", min=0, help="Oldest usable tick, in seconds before execution"),
    derive_forwards: bool = typer.Option(
        True, "--derive-forwards/--no-derive-forwards", help="Bootstrap implied forward par mids from spot ticks"
    ),
    recover_upfronts: bool = typer.Option(
        True, "--recover-upfronts/--no-recover-upfronts", help="Recover unambiguous UFRO par-equivalent rates"
    ),
) -> None:
    """Compare traded levels with the mid at execution and infer a side with a confidence."""
    day = _parse_day(date)
    if output.suffix.lower() not in {".csv", ".parquet"}:
        raise typer.BadParameter("--output must end in .csv or .parquet")
    age = timedelta(seconds=max_age)
    try:
        widths = BidOffer.from_yaml(bid_offer or default_bid_offer_path())
        structures, legs = read_partition(store, "structures", day), read_partition(store, "legs", day)
        curve = load_mids(mids)
        spreads = load_mids(spread_mids, value="mid_bp") if spread_mids is not None else None
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(f"flow-radar: {exc}", err=True)
        raise typer.Exit(1) from None
    comparison = compare_structures(
        structures,
        legs,
        leg_mids(legs, curve, max_age=age, derive_forwards=derive_forwards),
        spread_mids=spreads,
        max_age=age,
        recover_upfronts=recover_upfronts,
    )
    result = add_sides(comparison, widths)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix.lower() == ".parquet":
        result.to_parquet(output, index=False)
    else:
        result.to_csv(output, index=False)
    sided = result["side"] != UNKNOWN
    typer.echo(f"Assigned a side to {int(sided.sum())} of {len(result)} structures → {output}")
    for reason, n in result.loc[~sided, "side_reason"].value_counts().items():
        typer.echo(f"  {reason}: {n}")


@app.command("reconcile")
def reconcile_cmd(
    date: str = typer.Option(..., "--date", help="New York execution date YYYY-MM-DD"),
    output: Path = typer.Option(..., "-o", "--output", help="Write reconciliation sidecar to .csv or .parquet"),
    efp: Optional[Path] = typer.Option(None, "--efp", help="CME Treasury futures EFP/block prints (.parquet/.csv)"),
    trace: Optional[Path] = typer.Option(None, "--trace", help="FINRA TRACE Treasury prints (.parquet/.csv)"),
    store: Path = typer.Option(Path("data"), "--store", help="Store root"),
    max_time_diff: int = typer.Option(
        int(DEFAULT_MAX_TIME_DIFF.total_seconds()),
        "--max-time-diff",
        min=0,
        help="Max seconds between SDR execution_ts and EFP/TRACE print",
    ),
    size_tol: float = typer.Option(
        DEFAULT_SIZE_TOL, "--size-tol", min=0.0, max=1.0, help="Relative DV01/notional tolerance for matching"
    ),
) -> None:
    """Reconcile unflagged candidate_invoice / candidate_mms outrights against EFP and TRACE prints."""
    day = _parse_day(date)
    if output.suffix.lower() not in {".csv", ".parquet"}:
        raise typer.BadParameter("--output must end in .csv or .parquet")
    if efp is None and trace is None:
        raise typer.BadParameter("Provide at least one of --efp or --trace")
    try:
        structures, legs = read_partition(store, "structures", day), read_partition(store, "legs", day)
        efp_df = load_efp(efp) if efp is not None else None
        trace_df = load_trace(trace) if trace is not None else None
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(f"flow-radar: {exc}", err=True)
        raise typer.Exit(1) from None
    result = reconcile_candidates(
        structures,
        legs,
        efp=efp_df,
        trace=trace_df,
        max_time_diff=timedelta(seconds=max_time_diff),
        size_tol=size_tol,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix.lower() == ".parquet":
        result.to_parquet(output, index=False)
    else:
        result.to_csv(output, index=False)
    matched = result[result["reconciled"]] if not result.empty else result
    n_inv = int((matched["reconciled_kind"] == "invoice").sum()) if not matched.empty else 0
    n_mms = int((matched["reconciled_kind"] == "mms").sum()) if not matched.empty else 0
    typer.echo(
        f"Reconciled {len(matched)} of {len(result)} spread candidates ({n_inv} invoice, {n_mms} MMS) → {output}"
    )


if __name__ == "__main__":
    app()
