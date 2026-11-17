from __future__ import annotations

from itertools import combinations

from flow_radar.dv01.base import Dv01Provider
from flow_radar.matchers.build import build_hit
from flow_radar.models import StructureHit, StructureType, SwapLeg


def try_match_spread(
    legs: list[SwapLeg], dv01: Dv01Provider, *, same_start: bool = False
) -> StructureHit | None:
    """Best DV01-neutral pair of distinct tenors (1 : 1 within tolerance)."""
    best: tuple[float, tuple[SwapLeg, ...]] | None = None
    for pair in combinations(legs, 2):
        short, long = sorted(pair, key=lambda leg: leg.tenor_years)
        if short.tenor_label == long.tenor_label:
            continue
        if same_start and short.effective_date != long.effective_date:
            continue
        if not short.dv01 or not long.dv01:
            continue
        actual = [abs(short.dv01), abs(long.dv01)]
        if not dv01.ratios_match(actual, [1.0, 1.0]):
            continue
        error = dv01.ratio_error(actual, [1.0, 1.0])
        if best is None or error < best[0]:
            best = (error, (short, long))
    if best is None:
        return None
    return build_hit(StructureType.SPREAD, best[1], dv01, ratio_error=best[0])
