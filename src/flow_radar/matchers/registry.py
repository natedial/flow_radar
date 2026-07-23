from __future__ import annotations

from flow_radar.dv01.base import Dv01Provider
from flow_radar.matchers.fly import try_match_fly
from flow_radar.matchers.outright import match_outrights
from flow_radar.matchers.spread import try_match_spread
from flow_radar.models import StructureHit, SwapLeg
from flow_radar.normalize import is_benchmark_tenor


def match_cluster(legs: list[SwapLeg], dv01: Dv01Provider) -> list[StructureHit]:
    """Identify structures within one timestamp cluster (richest first).

    Only benchmark tenors participate in fly/spread matching; non-benchmark
    legs always emit as outrights.
    """
    package_pool = [leg for leg in legs if is_benchmark_tenor(leg.tenor_label)]
    leftovers = [leg for leg in legs if not is_benchmark_tenor(leg.tenor_label)]
    remaining = list(package_pool)
    hits: list[StructureHit] = []

    while True:
        fly = try_match_fly(remaining, dv01)
        if fly is not None:
            hits.append(fly)
            used = {id(leg) for leg in fly.legs}
            remaining = [leg for leg in remaining if id(leg) not in used]
            continue

        spread = try_match_spread(remaining, dv01)
        if spread is not None:
            hits.append(spread)
            used = {id(leg) for leg in spread.legs}
            remaining = [leg for leg in remaining if id(leg) not in used]
            continue

        break

    hits.extend(match_outrights(remaining + leftovers))
    return hits
