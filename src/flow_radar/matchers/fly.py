from __future__ import annotations

from itertools import combinations

from flow_radar.dv01.base import Dv01Provider
from flow_radar.matchers.build import build_hit, evaluate_ratios, leg_order_key, legs_distinct
from flow_radar.models import StructureHit, StructureType, SwapLeg

# Each wing in a weighted (regression/duration-weighted) fly must carry at least
# this fraction of belly DV01 so a dust leg + spread cannot masquerade as a fly.
_MIN_WEIGHTED_WING_SHARE = 0.20
_ASYMMETRIC_WING_DIFF_CAP = 0.25


def _is_roll_plus_distant(ordered: tuple[SwapLeg, ...]) -> bool:
    """Reject a roll (<0.3y) + distant leg (>=1.5y), or >=1y legs sharing an end maturity (<0.15y gap)."""
    ends = [leg.forward_start_years + leg.tenor_years for leg in ordered]
    gap1, gap2 = ends[1] - ends[0], ends[2] - ends[1]
    if min(gap1, gap2) < 0.3 and max(gap1, gap2) >= 1.5:
        return True
    return all(leg.tenor_years >= 1.0 for leg in ordered) and min(gap1, gap2) < 0.15


def try_match_fly(
    legs: list[SwapLeg],
    dv01: Dv01Provider,
    *,
    same_start: bool = False,
    allow_capped: bool = False,
    allow_all_capped: bool = False,
    allow_weighted: bool = False,
) -> StructureHit | None:
    """Best trio of distinct maturities with DV01 ≈ 1 : 2 : 1 (or w1 + w3 ≈ belly when weighted)."""
    best: tuple[bool, float, tuple[SwapLeg, ...]] | None = None
    for trio in combinations(legs, 3):
        if not legs_distinct(trio, same_start=same_start):
            continue
        if same_start and len({leg.effective_date for leg in trio}) != 1:
            continue
        ordered = tuple(sorted(trio, key=leg_order_key))
        if _is_roll_plus_distant(ordered):
            continue
        matched, err, used_cap = evaluate_ratios(
            ordered,
            [1.0, 2.0, 1.0],
            dv01,
            allow_capped=allow_capped,
            allow_all_capped=allow_all_capped,
        )
        if not matched:
            continue
        key = (used_cap, err)
        if best is None or key < (best[0], best[1]):
            best = (used_cap, err, ordered)
    if best is not None:
        used_cap, err, ordered = best
        return build_hit(StructureType.FLY, ordered, dv01, ratio_error=err, cap_confidence=used_cap)

    if not allow_weighted:
        return None

    best_w: tuple[float, bool, tuple[SwapLeg, ...]] | None = None
    for trio in combinations(legs, 3):
        if not legs_distinct(trio, same_start=same_start):
            continue
        if same_start and len({leg.effective_date for leg in trio}) != 1:
            continue
        ordered = tuple(sorted(trio, key=leg_order_key))
        if _is_roll_plus_distant(ordered):
            continue
        if any(not leg.dv01 or leg.notional_capped for leg in ordered):
            continue
        w1, belly, w3 = (abs(leg.dv01) for leg in ordered)
        err = abs((w1 + w3) - belly) / belly
        if err > dv01.tolerance or min(w1, w3) / belly < _MIN_WEIGHTED_WING_SHARE:
            continue
        asymmetric = abs(w1 - w3) / belly > _ASYMMETRIC_WING_DIFF_CAP
        if best_w is None or err < best_w[0]:
            best_w = (err, asymmetric, ordered)
    if best_w is None:
        return None
    err, asymmetric, ordered = best_w
    return build_hit(StructureType.FLY, ordered, dv01, ratio_error=err, cap_confidence=asymmetric)
