from __future__ import annotations

from collections import defaultdict

from flow_radar.dv01.base import Dv01Provider
from flow_radar.matchers.build import build_hit
from flow_radar.matchers.fly import try_match_fly
from flow_radar.matchers.outright import match_outrights
from flow_radar.matchers.spread import match_spread_pair, try_match_spread
from flow_radar.models import StructureHit, StructureType, SwapLeg
from flow_radar.normalize import is_benchmark_tenor

# Above this leg count, combinatorial fly/spread matching invents false packages
# (e.g. SDR compression dumps stamped with one Package transaction price).
MAX_PACKAGE_MATCH_LEGS = 8

_FOUR_LEG_PAIRINGS = (
    ((0, 1), (2, 3)),
    ((0, 2), (1, 3)),
    ((0, 3), (1, 2)),
)


def _partition_by_package(legs: list[SwapLeg]) -> list[tuple[bool, list[SwapLeg]]]:
    """Split a cluster into package-linked groups and unlinked same-execution pools.

    Linked legs share a `package_id` (or `package_key` when not pre-sized).
    Unlinked legs must share exact `(execution_ts, platform, cleared)` to pair,
    preventing unrelated trades reported in the same second from cross-matching.
    """
    linked_groups: dict[str, list[SwapLeg]] = defaultdict(list)
    unlinked_groups: dict[tuple, list[SwapLeg]] = defaultdict(list)
    for leg in legs:
        key = leg.package_id or leg.package_key
        if key is None:
            unlinked_groups[(leg.execution_ts, leg.platform, leg.cleared)].append(leg)
        else:
            linked_groups[key].append(leg)
    result: list[tuple[bool, list[SwapLeg]]] = [(True, grp) for grp in linked_groups.values()]
    result.extend((False, grp) for grp in unlinked_groups.values())
    return result


def _try_match_two_spreads(legs: list[SwapLeg], dv01: Dv01Provider) -> list[StructureHit] | None:
    """Partition a 4-leg linked package into two valid spreads if possible (0 orphans)."""
    best: tuple[int, float, tuple, tuple] | None = None
    for (i, j), (k, l) in _FOUR_LEG_PAIRINGS:
        m1 = match_spread_pair((legs[i], legs[j]), dv01, same_start=False, allow_capped=True)
        if m1 is None:
            continue
        m2 = match_spread_pair((legs[k], legs[l]), dv01, same_start=False, allow_capped=True)
        if m2 is None:
            continue
        score = (int(m1[1]) + int(m2[1]), m1[0] + m2[0])
        if best is None or score < (best[0], best[1]):
            best = (score[0], score[1], m1, m2)
    if best is None:
        return None
    _, _, m1, m2 = best
    return [
        build_hit(StructureType.SPREAD, m1[2], dv01, ratio_error=m1[0], cap_confidence=m1[1]),
        build_hit(StructureType.SPREAD, m2[2], dv01, ratio_error=m2[0], cap_confidence=m2[1]),
    ]


def _is_split_swap_spread(legs: list[SwapLeg]) -> bool:
    """Multiple fills of one swap spread: identical dates & fixed rate with a non-zero package_spread."""
    if len(legs) < 2:
        return False
    if len({(l.effective_date, l.expiration_date, l.fixed_rate_pct) for l in legs}) != 1:
        return False
    return all(
        l.package_spread is not None
        and abs(l.package_spread) > 1e-9
        and l.package_spread_notation in (3, 4)
        for l in legs
    )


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

    if linked and _is_split_swap_spread(remaining):
        return match_outrights(remaining, dv01, force_swap_spread=True)

    if linked and len(remaining) == 4:
        two_spreads = _try_match_two_spreads(remaining, dv01)
        if two_spreads is not None:
            return two_spreads

    hits: list[StructureHit] = []
    while True:
        hit = try_match_fly(
            remaining,
            dv01,
            same_start=same_start,
            allow_capped=linked,
            allow_all_capped=False,
            allow_weighted=linked and len(remaining) == 3,
        ) or try_match_spread(
            remaining,
            dv01,
            same_start=same_start,
            allow_capped=linked,
            allow_all_capped=linked and len(remaining) == 2,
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
    """Identify structures within one cluster (richest first).

    Legs are partitioned by SDR package_id/package_key (linked) or by
    (execution_ts, platform, cleared) (unlinked). Groups larger than
    max_package_match_legs emit as outrights only (compression/book dumps).
    """
    hits: list[StructureHit] = []
    for linked, group in _partition_by_package(legs):
        effective_size = (
            max(len(group), max((leg.package_legs or 0) for leg in group))
            if linked
            else len(group)
        )
        if effective_size > max_package_match_legs:
            hits.extend(match_outrights(group, dv01))
        else:
            hits.extend(_match_small_cluster(group, dv01, linked=linked))
    return hits
