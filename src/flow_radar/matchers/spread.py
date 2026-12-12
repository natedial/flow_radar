from __future__ import annotations

from itertools import combinations

from flow_radar.dv01.base import Dv01Provider
from flow_radar.matchers.build import build_hit, evaluate_ratios, leg_order_key, legs_distinct
from flow_radar.models import StructureHit, StructureType, SwapLeg


def match_spread_pair(
    pair: tuple[SwapLeg, SwapLeg],
    dv01: Dv01Provider,
    *,
    same_start: bool = False,
    allow_capped: bool = False,
    allow_all_capped: bool = False,
) -> tuple[float, bool, tuple[SwapLeg, SwapLeg]] | None:
    """Return `(error, used_cap_floor, ordered_pair)` if the two legs form a valid spread."""
    ordered = tuple(sorted(pair, key=leg_order_key))
    if not legs_distinct(ordered, same_start=same_start):
        return None
    if same_start and ordered[0].effective_date != ordered[1].effective_date:
        return None
    matched, err, used_cap = evaluate_ratios(
        ordered,
        [1.0, 1.0],
        dv01,
        allow_capped=allow_capped,
        allow_all_capped=allow_all_capped,
    )
    if not matched:
        return None
    return err, used_cap, ordered  # type: ignore[return-value]


def try_match_spread(
    legs: list[SwapLeg],
    dv01: Dv01Provider,
    *,
    same_start: bool = False,
    allow_capped: bool = False,
    allow_all_capped: bool = False,
) -> StructureHit | None:
    """Best DV01-neutral pair of distinct maturities (1 : 1 within tolerance)."""
    best: tuple[bool, float, tuple[SwapLeg, SwapLeg]] | None = None
    for pair in combinations(legs, 2):
        res = match_spread_pair(
            pair,
            dv01,
            same_start=same_start,
            allow_capped=allow_capped,
            allow_all_capped=allow_all_capped,
        )
        if res is None:
            continue
        err, used_cap, ordered = res
        key = (used_cap, err)
        if best is None or key < (best[0], best[1]):
            best = (used_cap, err, ordered)
    if best is None:
        return None
    used_cap, err, ordered = best
    return build_hit(StructureType.SPREAD, ordered, dv01, ratio_error=err, cap_confidence=used_cap)
