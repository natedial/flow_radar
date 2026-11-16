from __future__ import annotations

from flow_radar.labels import outright_label
from flow_radar.models import Confidence, StructureHit, StructureType, SwapLeg


def match_outrights(legs: list[SwapLeg]) -> list[StructureHit]:
    hits: list[StructureHit] = []
    for leg in legs:
        hits.append(
            StructureHit(
                structure_type=StructureType.OUTRIGHT,
                label=outright_label(leg),
                tenors=(leg.tenor_label,),
                size_mm=leg.notional_mm,
                level=leg.fixed_rate_pct,
                confidence=Confidence.HIGH,
                legs=(leg,),
                timestamp=leg.event_ts,
            )
        )
    return hits
