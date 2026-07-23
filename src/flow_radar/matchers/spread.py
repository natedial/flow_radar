from __future__ import annotations

from itertools import combinations

from flow_radar.dv01.base import Dv01Provider
from flow_radar.labels import spread_label
from flow_radar.models import Confidence, StructureHit, StructureType, SwapLeg


def _abs_dv01(leg: SwapLeg, dv01: Dv01Provider) -> float | None:
    try:
        return abs(dv01.signed_dv01(leg.tenor_label, leg.notional_mm, 1))
    except KeyError:
        return None


def _confidence(error: float, tolerance: float) -> Confidence:
    if error <= tolerance / 3:
        return Confidence.HIGH
    if error <= tolerance:
        return Confidence.MEDIUM
    return Confidence.LOW


def try_match_spread(
    legs: list[SwapLeg], dv01: Dv01Provider
) -> StructureHit | None:
    if len(legs) < 2:
        return None

    best: StructureHit | None = None
    best_error = float("inf")

    for pair in combinations(legs, 2):
        if pair[0].tenor_label == pair[1].tenor_label:
            continue

        ordered = tuple(sorted(pair, key=lambda x: x.tenor_years))
        short, long = ordered

        opposite = short.pay_fixed_sign != long.pay_fixed_sign
        same = short.pay_fixed_sign == long.pay_fixed_sign
        if not opposite and not same:
            continue

        d_short, d_long = _abs_dv01(short, dv01), _abs_dv01(long, dv01)
        if d_short is None or d_long is None:
            continue
        actual = [d_short, d_long]
        target = [1.0, 1.0]
        if not dv01.ratios_match(actual, target):
            continue

        error = dv01.ratio_error(actual, target)
        size_mm = short.notional_mm
        level: float | None
        if short.fixed_rate is None or long.fixed_rate is None:
            level = None
        else:
            level = (short.fixed_rate - long.fixed_rate) * 100

        hit = StructureHit(
            structure_type=StructureType.SPREAD,
            label=spread_label(short.tenor_label, long.tenor_label, size_mm, level),
            tenors=(short.tenor_label, long.tenor_label),
            size_mm=size_mm,
            level=level,
            confidence=_confidence(error, dv01.tolerance),
            legs=ordered,
            timestamp=short.timestamp,
        )
        if error < best_error:
            best_error = error
            best = hit

    return best
