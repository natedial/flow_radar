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
    legs: list[SwapLeg], dv01: Dv01Provider, *, linked: bool
) -> list[StructureHit]:
    """Inside an SDR-linked package every tenor may pair (the link is the
    evidence). In the unlinked same-timestamp pool only benchmark tenors with
    the same start date may pair, because coincidence is too likely."""
    if linked:
        remaining, leftovers = list(legs), []
    else:
        remaining = [leg for leg in legs if is_benchmark_tenor(leg.tenor_label)]
        leftovers = [leg for leg in legs if not is_benchmark_tenor(leg.tenor_label)]
    same_start = not linked
    hits: list[StructureHit] = []

    while True:
        hit = try_match_fly(remaining, dv01, same_start=same_start) or try_match_spread(
            remaining, dv01, same_start=same_start
        )
        if hit is None:
            break
        hits.append(hit)
        used = {id(leg) for leg in hit.legs}
        remaining = [leg for leg in remaining if id(leg) not in used]

    hits.extend(match_outrights(remaining + leftovers, dv01))
    return hits


def match_cluster(
    legs: list[SwapLeg],
    dv01: Dv01Provider,
    *,
    max_package_match_legs: int = MAX_PACKAGE_MATCH_LEGS,
) -> list[StructureHit]:
    """Identify structures within one timestamp cluster (richest first).

    Legs are partitioned by SDR package_key. Groups larger than
    max_package_match_legs emit as outrights only (compression/book dumps).
    """
    hits: list[StructureHit] = []
    for group in _partition_by_package(legs):
        linked = group[0].package_key is not None
        if len(group) > max_package_match_legs:
            hits.extend(match_outrights(group, dv01))
        else:
            hits.extend(_match_small_cluster(group, dv01, linked=linked))
    return hits
