"""Turn matched legs into a StructureHit: one place for size, DV01, level and keys."""

from __future__ import annotations

import hashlib
from typing import Optional, Sequence

from flow_radar.dv01.base import Dv01Provider
from flow_radar.labels import fly_label, outright_label, spread_label
from flow_radar.level import source_level
from flow_radar.models import Confidence, LevelSource, StructureHit, StructureType, SwapLeg

_UNRECOVERED = {
    LevelSource.UNRECOVERED,
    LevelSource.UNRECOVERED_SIGN,
    LevelSource.UNRECOVERED_UPFRONT,
}


def structure_key(leg_keys: Sequence[str]) -> str:
    return hashlib.sha1("|".join(sorted(leg_keys)).encode()).hexdigest()[:16]


def _ratio_confidence(error: float, tolerance: float) -> Confidence:
    if error <= tolerance / 3:
        return Confidence.HIGH
    if error <= tolerance:
        return Confidence.MEDIUM
    return Confidence.LOW


def _cap(confidence: Confidence) -> Confidence:
    return Confidence.MEDIUM if confidence is Confidence.HIGH else confidence


def build_hit(
    structure_type: StructureType,
    legs: Sequence[SwapLeg],
    dv01: Dv01Provider,
    ratio_error: Optional[float] = None,
) -> StructureHit:
    ordered = tuple(sorted(legs, key=lambda leg: leg.tenor_years))
    sizing = ordered[0]  # outright leg, short leg of a spread, shorter wing of a fly
    level = source_level(structure_type, ordered)

    if ratio_error is None:
        confidence = Confidence.HIGH
    else:
        confidence = _ratio_confidence(ratio_error, dv01.tolerance)
    if level.package_agrees is False or level.source in _UNRECOVERED:
        confidence = _cap(confidence)

    tenors = tuple(leg.tenor_label for leg in ordered)
    if structure_type is StructureType.OUTRIGHT:
        label = outright_label(sizing, level.level)
    elif structure_type is StructureType.SPREAD:
        label = spread_label(ordered, level.level)
    else:
        label = fly_label(ordered, level.level)

    return StructureHit(
        structure_key=structure_key([leg.leg_key for leg in ordered]),
        structure_type=structure_type,
        label=label,
        tenors=tenors,
        size_mm=sizing.notional_mm,
        dv01=sizing.dv01,
        meaningful=sizing.dv01 >= dv01.meaningful_cutoff,
        level=level.level,
        level_source=level.source,
        raw_package_value=level.raw_package_value,
        package_agrees=level.package_agrees,
        confidence=confidence,
        legs=ordered,
        execution_ts=min(leg.execution_ts for leg in ordered),
        event_ts=min(leg.event_ts for leg in ordered),
        status="active",
    )
