"""Validation report printed and saved on every run."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from typing import Mapping, Sequence

from flow_radar.level import package_candidate_bp
from flow_radar.lifecycle import LifecycleResult
from flow_radar.models import StructureHit, StructureType, SwapLeg

_TYPE_ORDER = ("fly", "curve", "spread", "outright")
_SOURCE_ORDER = (
    "package_price",
    "package_spread",
    "package_spread_percent",
    "leg_rates",
    "fixed_rate",
    "unrecovered_upfront",
    "unrecovered_sign",
    "unrecovered",
)


@dataclass
class RunReport:
    file_date: str
    files_loaded: list[str] = field(default_factory=list)
    files_skipped: list[str] = field(default_factory=list)
    partitions_written: list[str] = field(default_factory=list)
    rows_in_window: int = 0
    lifecycle_dropped: dict[str, int] = field(default_factory=dict)
    amendments_applied: int = 0
    legs_kept: int = 0
    legs_cancelled: int = 0
    legs_capped: int = 0
    legs_late_report: int = 0
    rejects: dict[str, int] = field(default_factory=dict)
    structure_counts: dict[str, int] = field(default_factory=dict)
    level_source_counts: dict[str, int] = field(default_factory=dict)
    package_checked: int = 0
    package_agreed: int = 0
    worst_disagreements: list[tuple[str, float, float]] = field(default_factory=list)
    swap_spread_count: int = 0
    swap_spread_boxes: int = 0
    meaningful_count: int = 0
    meaningful_cutoff: float = 0.0
    legs_in_large_packages: int = 0
    large_packages: int = 0
    max_package_legs: int = 0


def build_report(
    *,
    file_date: date,
    files_loaded: Sequence[date],
    files_skipped: Sequence[date],
    partitions_written: Sequence[date],
    rows_in_window: int,
    lifecycle: LifecycleResult,
    rejects: Mapping[str, int],
    legs: Sequence[SwapLeg],
    legs_late_report: int,
    hits: Sequence[StructureHit],
    meaningful_cutoff: float,
    compressions: Sequence[SwapLeg] = (),
    max_package_legs: int = 0,
    top_n: int = 10,
) -> RunReport:
    # Swap-spread curve boxes carry the UST swap-spread differential in package_spread,
    # not the SOFR curve spread, so track them separately from unexpected disagreements.
    checked = [h for h in hits if h.package_agrees is not None and not h.swap_spread]
    disagreements: list[tuple[str, float, float]] = []
    for h in checked:
        if h.package_agrees is False and h.level is not None:
            package_bp, _ = package_candidate_bp(h.legs)
            if package_bp is not None:
                disagreements.append((h.label, h.level, package_bp))
    disagreements.sort(key=lambda d: -abs(abs(d[1]) - abs(d[2])))

    return RunReport(
        file_date=file_date.isoformat(),
        files_loaded=[d.isoformat() for d in files_loaded],
        files_skipped=[d.isoformat() for d in files_skipped],
        partitions_written=[d.isoformat() for d in partitions_written],
        rows_in_window=rows_in_window,
        lifecycle_dropped=dict(lifecycle.dropped),
        amendments_applied=lifecycle.amendments_applied,
        legs_kept=len(legs),
        legs_cancelled=sum(1 for leg in legs if leg.status == "cancelled"),
        legs_capped=sum(1 for leg in legs if leg.notional_capped),
        legs_late_report=legs_late_report,
        rejects=dict(rejects),
        structure_counts=dict(Counter(h.structure_type.value for h in hits)),
        level_source_counts=dict(Counter(h.level_source.value for h in hits)),
        package_checked=len(checked),
        package_agreed=sum(1 for h in checked if h.package_agrees),
        worst_disagreements=disagreements[:top_n],
        swap_spread_count=sum(1 for h in hits if h.swap_spread),
        swap_spread_boxes=sum(
            1 for h in hits if h.swap_spread and h.structure_type not in (StructureType.SPREAD, StructureType.OUTRIGHT)
        ),
        meaningful_count=sum(1 for h in hits if h.meaningful),
        meaningful_cutoff=meaningful_cutoff,
        legs_in_large_packages=len(compressions),
        # count distinct packages (package_id distinguishes unrelated packages at the same price)
        large_packages=len({leg.package_id or leg.package_key for leg in compressions}),
        max_package_legs=max_package_legs,
    )


def _ordered(counts: Mapping[str, int], order: Sequence[str]) -> list[tuple[str, int]]:
    known = [(k, counts[k]) for k in order if k in counts]
    rest = sorted((k, v) for k, v in counts.items() if k not in order)
    return known + rest


def format_report(report: RunReport) -> str:
    lines = [f"Flow Radar report — file date {report.file_date}"]
    lines.append(f"  files loaded:      {', '.join(report.files_loaded) or 'none'}")
    if report.files_skipped:
        lines.append(f"  files skipped: {', '.join(report.files_skipped)}")
    lines.append(f"  partitions:        {', '.join(report.partitions_written) or 'none'}")
    lines.append(f"  rows in window:    {report.rows_in_window}")
    lines.append(f"  amendments:        {report.amendments_applied}")
    for reason, n in sorted(report.lifecycle_dropped.items()):
        lines.append(f"  dropped {reason + ':':18s}{n}")
    lines.append(f"  legs kept:         {report.legs_kept}")
    lines.append(f"    cancelled:       {report.legs_cancelled}")
    lines.append(f"    capped notional: {report.legs_capped}")
    lines.append(f"    late reports:    {report.legs_late_report} (dropped)")
    if report.legs_in_large_packages:
        lines.append(
            f"    compressions/consolidations (incl. over {report.max_package_legs} legs): {report.legs_in_large_packages}"
            f" legs in {report.large_packages} packages (stored, not matched)"
        )
    if report.rejects:
        lines.append("  rejects:")
        for reason, n in sorted(report.rejects.items(), key=lambda kv: (-kv[1], kv[0])):
            lines.append(f"    {reason:20s} {n}")
    lines.append(f"  structures:        {sum(report.structure_counts.values())}")
    for key, n in _ordered(report.structure_counts, _TYPE_ORDER):
        lines.append(f"    {key:20s} {n}")
    if report.swap_spread_count:
        single_leg = report.swap_spread_count - report.swap_spread_boxes
        lines.append(
            f"  swap spreads:      {report.swap_spread_count} ({single_leg} single-leg, {report.swap_spread_boxes} curve boxes)"
        )
    lines.append("  level sources:")
    for key, n in _ordered(report.level_source_counts, _SOURCE_ORDER):
        lines.append(f"    {key:20s} {n}")
    if report.package_checked:
        share = report.package_agreed / report.package_checked
        suffix = f" ({report.swap_spread_boxes} swap-spread boxes excluded)" if report.swap_spread_boxes else ""
        lines.append(
            f"  package vs leg rates: {report.package_agreed} of {report.package_checked} agree ({share:.0%}){suffix}"
        )
    else:
        lines.append("  package vs leg rates: none to check")
    for label, leg_level, package_bp in report.worst_disagreements:
        lines.append(f"    {label:32s} legs {leg_level:+.2f}bp  package {package_bp:+.2f}bp")
    lines.append(f"  meaningful (DV01 >= ${report.meaningful_cutoff:,.0f}/bp): {report.meaningful_count}")
    return "\n".join(lines) + "\n"
