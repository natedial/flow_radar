from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from typing import TYPE_CHECKING, Optional

from flow_radar.cluster import MAX_PACKAGE_LEGS
from flow_radar.dv01.base import Dv01Provider
from flow_radar.matchers.build import build_hit, leg_order_key
from flow_radar.matchers.fly import try_match_fly
from flow_radar.matchers.outright import match_outrights
from flow_radar.matchers.curve import match_curve_pair, try_match_curve
from flow_radar.models import StructureHit, StructureType, SwapLeg
from flow_radar.normalize import is_benchmark_tenor

if TYPE_CHECKING:
    from flow_radar.treasury import TreasuryCalendar

# Above this leg count, general combinatorial fly/curve matching invents false
# packages (e.g. cross-IMM flies out of roll bundles or arbitrary curves out of
# maturity ladders); structured 5-20 leg packages (allocated blocks and IMM roll
# bundles) are handled deterministically without combinatorial search.
MAX_PACKAGE_MATCH_LEGS = 4
_ROLL_MAX_GAP_YEARS = 0.6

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


def _try_match_two_curves(legs: list[SwapLeg], dv01: Dv01Provider) -> list[StructureHit] | None:
    """Partition a 4-leg linked package into two valid curves if possible (0 orphans)."""
    best: tuple[int, float, tuple, tuple] | None = None
    for (i, j), (k, l) in _FOUR_LEG_PAIRINGS:
        m1 = match_curve_pair((legs[i], legs[j]), dv01, same_start=False, allow_capped=True)
        if m1 is None:
            continue
        m2 = match_curve_pair((legs[k], legs[l]), dv01, same_start=False, allow_capped=True)
        if m2 is None:
            continue
        score = (int(m1[1]) + int(m2[1]), m1[0] + m2[0])
        if best is None or score < (best[0], best[1]):
            best = (score[0], score[1], m1, m2)
    if best is None:
        return None
    _, _, m1, m2 = best
    return [
        build_hit(StructureType.CURVE, m1[2], dv01, ratio_error=m1[0], cap_confidence=m1[1]),
        build_hit(StructureType.CURVE, m2[2], dv01, ratio_error=m2[0], cap_confidence=m2[1]),
    ]


def _match_allocated_block(group: list[SwapLeg], dv01: Dv01Provider) -> list[StructureHit] | None:
    """Match an allocated block curve/fly: 2 or 3 exact maturities each repeated k times."""
    by_mat: dict[tuple, list[SwapLeg]] = defaultdict(list)
    for leg in group:
        by_mat[(leg.effective_date, leg.expiration_date)].append(leg)
    if len(by_mat) not in (2, 3):
        return None
    counts = {len(bucket) for bucket in by_mat.values()}
    if len(counts) != 1:
        return None
    (k,) = counts
    if k < 2:
        return None

    buckets = sorted(by_mat.values(), key=lambda b: leg_order_key(b[0]))
    for bucket in buckets:
        bucket.sort(key=lambda leg: (leg.dv01, leg.fixed_rate_pct or 0.0, leg.leg_key))

    hits: list[StructureHit] = []
    leftovers: list[SwapLeg] = []
    for i in range(k):
        slice_legs = [bucket[i] for bucket in buckets]
        if len(buckets) == 3:
            hit = try_match_fly(
                slice_legs, dv01, same_start=False, allow_capped=True, allow_all_capped=False, allow_weighted=True
            )
        else:
            hit = try_match_curve(
                slice_legs, dv01, same_start=False, allow_capped=True, allow_all_capped=True
            )
        if hit is not None:
            hits.append(hit)
        else:
            leftovers.extend(slice_legs)

    if len(hits) < 2:
        return None
    hits.extend(match_outrights(leftovers, dv01))
    return hits


def _match_roll_bundle(group: list[SwapLeg], dv01: Dv01Provider) -> list[StructureHit] | None:
    """Match a multi-tenor IMM roll bundle: same-sector pairs ending < 0.6y apart."""
    ordered_legs = sorted(group, key=lambda l: (l.forward_start_years + l.tenor_years, l.leg_key))
    bands: list[list[SwapLeg]] = []
    for leg in ordered_legs:
        end_y = leg.forward_start_years + leg.tenor_years
        if bands and (end_y - (bands[-1][-1].forward_start_years + bands[-1][-1].tenor_years)) < _ROLL_MAX_GAP_YEARS:
            bands[-1].append(leg)
        else:
            bands.append([leg])

    roll_hits: list[StructureHit] = []
    leftovers: list[SwapLeg] = []
    for bucket in bands:
        remaining = list(bucket)
        while len(remaining) >= 2:
            best: tuple[bool, float, tuple[SwapLeg, SwapLeg]] | None = None
            for pair in combinations(remaining, 2):
                if pair[0].effective_date == pair[1].effective_date:
                    continue
                end0 = pair[0].forward_start_years + pair[0].tenor_years
                end1 = pair[1].forward_start_years + pair[1].tenor_years
                if abs(end0 - end1) >= _ROLL_MAX_GAP_YEARS:
                    continue
                if abs(pair[0].tenor_years - pair[1].tenor_years) >= _ROLL_MAX_GAP_YEARS:
                    continue
                res = match_curve_pair(
                    pair, dv01, same_start=False, allow_capped=True, allow_all_capped=True
                )
                if res is None:
                    continue
                err, used_cap, ordered = res
                if best is None or (used_cap, err) < (best[0], best[1]):
                    best = (used_cap, err, ordered)
            if best is None:
                break
            used_cap, err, ordered = best
            roll_hits.append(
                build_hit(StructureType.CURVE, ordered, dv01, ratio_error=err, cap_confidence=used_cap)
            )
            used = {id(leg) for leg in ordered}
            remaining = [leg for leg in remaining if id(leg) not in used]
        leftovers.extend(remaining)

    if len(roll_hits) < 2:
        return None
    roll_hits.extend(match_outrights(leftovers, dv01))
    return roll_hits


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
    legs: list[SwapLeg],
    dv01: Dv01Provider,
    *,
    linked: bool,
    treasury: Optional[TreasuryCalendar] = None,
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
        return match_outrights(remaining, dv01, force_swap_spread=True, treasury=treasury)

    if linked and len(remaining) == 4:
        two_curves = _try_match_two_curves(remaining, dv01)
        if two_curves is not None:
            return two_curves

    hits: list[StructureHit] = []
    while True:
        hit = try_match_fly(
            remaining,
            dv01,
            same_start=same_start,
            allow_capped=linked,
            allow_all_capped=False,
            allow_weighted=linked and len(remaining) == 3,
        ) or try_match_curve(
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

    hits.extend(match_outrights(remaining + leftovers, dv01, treasury=treasury))
    return hits


def match_cluster(
    legs: list[SwapLeg],
    dv01: Dv01Provider,
    *,
    max_package_match_legs: int = MAX_PACKAGE_MATCH_LEGS,
    treasury: Optional[TreasuryCalendar] = None,
) -> list[StructureHit]:
    """Identify structures within one cluster (richest first).

    Legs are partitioned by SDR package_id/package_key (linked) or by
    (execution_ts, platform, cleared) (unlinked). Linked packages of 5-20 legs
    check for allocated 2/3-maturity blocks or multi-tenor IMM roll bundles
    before falling back to outrights; packages over 20 legs emit as outrights only.
    """
    hits: list[StructureHit] = []
    for linked, group in _partition_by_package(legs):
        effective_size = (
            max(len(group), max((leg.package_legs or 0) for leg in group))
            if linked
            else len(group)
        )
        if effective_size > max_package_match_legs:
            structured = (
                (_match_allocated_block(group, dv01) or _match_roll_bundle(group, dv01))
                if linked and effective_size <= MAX_PACKAGE_LEGS
                else None
            )
            if structured is not None:
                hits.extend(structured)
            else:
                hits.extend(match_outrights(group, dv01, treasury=treasury))
        else:
            hits.extend(_match_small_cluster(group, dv01, linked=linked, treasury=treasury))
    return hits
