from __future__ import annotations

from flow_radar.dv01.base import Dv01Provider
from flow_radar.matchers.build import build_hit
from flow_radar.models import StructureHit, StructureType, SwapLeg


def match_outrights(
    legs: list[SwapLeg], dv01: Dv01Provider, *, force_swap_spread: bool = False
) -> list[StructureHit]:
    return [
        build_hit(StructureType.OUTRIGHT, [leg], dv01, force_swap_spread=force_swap_spread)
        for leg in legs
    ]
