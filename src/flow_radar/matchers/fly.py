from __future__ import annotations

from itertools import combinations

from flow_radar.dv01.base import Dv01Provider
from flow_radar.labels import fly_label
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


def try_match_fly(
    legs: list[SwapLeg], dv01: Dv01Provider
) -> StructureHit | None:
    if len(legs) < 3:
        return None

    best: StructureHit | None = None
    best_error = float("inf")

    for trio in combinations(legs, 3):
        tenors = {leg.tenor_label for leg in trio}
        if len(tenors) != 3:
            continue
        ordered = tuple(sorted(trio, key=lambda x: x.tenor_years))
        w1, belly, w3 = ordered

        signs_ok = (
            w1.pay_fixed_sign == w3.pay_fixed_sign
            and w1.pay_fixed_sign != belly.pay_fixed_sign
        )
        all_same_sign = (
            w1.pay_fixed_sign == belly.pay_fixed_sign == w3.pay_fixed_sign
        )
        if not signs_ok and not all_same_sign:
            continue

        d1, d2, d3 = _abs_dv01(w1, dv01), _abs_dv01(belly, dv01), _abs_dv01(w3, dv01)
        if d1 is None or d2 is None or d3 is None:
            continue
        actual = [d1, d2, d3]
        target = [1.0, 2.0, 1.0]
        if not dv01.ratios_match(actual, target):
            continue

        error = dv01.ratio_error(actual, target)
        size_mm = w1.notional_mm
        rates = [w1.fixed_rate, belly.fixed_rate, w3.fixed_rate]
        level: float | None
        if any(r is None for r in rates):
            level = None
        else:
            level = (rates[0] - 2 * rates[1] + rates[2]) * 100  # type: ignore[operator]

        tenors_t = (w1.tenor_label, belly.tenor_label, w3.tenor_label)
        hit = StructureHit(
            structure_type=StructureType.FLY,
            label=fly_label(tenors_t, size_mm, level),
            tenors=tenors_t,
            size_mm=size_mm,
            level=level,
            confidence=_confidence(error, dv01.tolerance),
            legs=ordered,
            timestamp=w1.timestamp,
        )
        if error < best_error:
            best_error = error
            best = hit

    return best
