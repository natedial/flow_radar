from __future__ import annotations

from itertools import combinations

from flow_radar.dv01.base import Dv01Provider
from flow_radar.matchers.build import build_hit
from flow_radar.models import StructureHit, StructureType, SwapLeg


def try_match_fly(
    legs: list[SwapLeg], dv01: Dv01Provider, *, same_start: bool = False
) -> StructureHit | None:
    """Best trio of distinct tenors with DV01 ≈ 1 : 2 : 1 within tolerance."""
    best: tuple[float, tuple[SwapLeg, ...]] | None = None
    for trio in combinations(legs, 3):
        if len({leg.tenor_label for leg in trio}) != 3:
            continue
        if same_start and len({leg.effective_date for leg in trio}) != 1:
            continue
        ordered = tuple(sorted(trio, key=lambda leg: leg.tenor_years))
        if any(not leg.dv01 for leg in ordered):
            continue
        actual = [abs(leg.dv01) for leg in ordered]
        if not dv01.ratios_match(actual, [1.0, 2.0, 1.0]):
            continue
        error = dv01.ratio_error(actual, [1.0, 2.0, 1.0])
        if best is None or error < best[0]:
            best = (error, ordered)
    if best is None:
        return None
    return build_hit(StructureType.FLY, best[1], dv01, ratio_error=best[0])
