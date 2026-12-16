from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from flow_radar.dv01.base import Dv01Provider
from flow_radar.matchers.build import build_hit
from flow_radar.models import StructureHit, StructureType, SwapLeg

if TYPE_CHECKING:
    from flow_radar.treasury import TreasuryCalendar


def match_outrights(
    legs: list[SwapLeg],
    dv01: Dv01Provider,
    *,
    force_swap_spread: bool = False,
    treasury: Optional[TreasuryCalendar] = None,
) -> list[StructureHit]:
    return [
        build_hit(
            StructureType.OUTRIGHT,
            [leg],
            dv01,
            force_swap_spread=force_swap_spread,
            treasury=treasury,
        )
        for leg in legs
    ]
