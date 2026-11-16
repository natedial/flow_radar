from __future__ import annotations

from collections import defaultdict

from flow_radar.dv01.base import Dv01Provider
from flow_radar.matchers.fly import try_match_fly
from flow_radar.matchers.outright import match_outrights
from flow_radar.matchers.spread import try_match_spread
from flow_radar.models import StructureHit, SwapLeg
from flow_radar.normalize import is_benchmark_tenor

# Above this leg count, combinatorial fly/spread matching invents false packages
# (e.g. SDR compression dumps stamped with one Package transaction price).
MAX_PACKAGE_MATCH_LEGS = 8


def _partition_by_package(legs: list[SwapLeg]) -> list[list[SwapLeg]]:
    """Split a timestamp cluster into package-linked groups.

    Legs with the same non-null package_key stay together. Non-package legs
    (package_key is None) form one shared pool so coincidental same-timestamp
    multi-legs can still match.
    """
    groups: dict[str, list[SwapLeg]] = defaultdict(list)
    unlinked: list[SwapLeg] = []
    for leg in legs:
        if leg.package_key is None:
            unlinked.append(leg)
        else:
            groups[leg.package_key].append(leg)
    result = list(groups.values())
    if unlinked:
        result.append(unlinked)
    return result


def _match_small_cluster(
    legs: list[SwapLeg], dv01: Dv01Provider
) -> list[StructureHit]:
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


def match_cluster(
    legs: list[SwapLeg],
    dv01: Dv01Provider,
    *,
    max_package_match_legs: int = MAX_PACKAGE_MATCH_LEGS,
) -> list[StructureHit]:
    """Identify structures within one timestamp cluster (richest first).

    Legs are first partitioned by SDR package_key. Groups larger than
    max_package_match_legs emit as outrights only (compression/book dumps).
    Only benchmark tenors participate in fly/spread matching.
    """
    hits: list[StructureHit] = []
    for group in _partition_by_package(legs):
        if len(group) > max_package_match_legs:
            hits.extend(match_outrights(group))
        else:
            hits.extend(_match_small_cluster(group, dv01))
    return hits
