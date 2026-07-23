from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Mapping, Sequence

from flow_radar.models import StructureHit, StructureType


@dataclass
class RunReport:
    day: str
    rows_in_file: int
    legs_kept: int
    rejects: dict[str, int] = field(default_factory=dict)
    structure_counts: dict[str, int] = field(default_factory=dict)
    packages_without_level: int = 0
    top_labels: list[tuple[str, int]] = field(default_factory=list)


def build_report(
    *,
    day: str,
    rows_in_file: int,
    legs_kept: int,
    rejects: Mapping[str, int],
    hits: Sequence[StructureHit],
    top_n: int = 10,
) -> RunReport:
    counts = Counter(hit.structure_type.value for hit in hits)
    packages_without_level = sum(
        1
        for hit in hits
        if hit.structure_type in {StructureType.SPREAD, StructureType.FLY}
        and hit.level is None
    )
    label_counts = Counter(hit.label for hit in hits)
    return RunReport(
        day=day,
        rows_in_file=rows_in_file,
        legs_kept=legs_kept,
        rejects=dict(rejects),
        structure_counts=dict(counts),
        packages_without_level=packages_without_level,
        top_labels=label_counts.most_common(top_n),
    )


def format_report(report: RunReport) -> str:
    lines = [
        f"Flow Radar report — {report.day}",
        f"  rows in file:     {report.rows_in_file}",
        f"  legs kept:        {report.legs_kept}",
        f"  structures:       {sum(report.structure_counts.values())}",
    ]
    if report.structure_counts:
        lines.append("  by type:")
        for key in ("fly", "spread", "outright", "unmatched"):
            if key in report.structure_counts:
                lines.append(f"    {key:10s} {report.structure_counts[key]}")
        for key, value in sorted(report.structure_counts.items()):
            if key not in {"fly", "spread", "outright", "unmatched"}:
                lines.append(f"    {key:10s} {value}")
    lines.append(f"  packages w/o lvl: {report.packages_without_level}")
    if report.rejects:
        lines.append("  rejects:")
        for reason, count in sorted(
            report.rejects.items(), key=lambda kv: (-kv[1], kv[0])
        ):
            lines.append(f"    {reason:20s} {count}")
    if report.top_labels:
        lines.append("  top labels:")
        for label, count in report.top_labels:
            lines.append(f"    {count:4d}  {label}")
    return "\n".join(lines) + "\n"
