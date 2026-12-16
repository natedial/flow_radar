"""Turn matched legs into a StructureHit: one place for size, DV01, level and keys."""

from __future__ import annotations

import hashlib
from itertools import combinations
from typing import TYPE_CHECKING, Optional, Sequence

from flow_radar.dv01.base import Dv01Provider
from flow_radar.labels import curve_label, fly_label, outright_label, swap_spread_label
from flow_radar.level import NOTATION_BP, NOTATION_DECIMAL, LevelResult, source_level
from flow_radar.models import Confidence, LevelSource, StructureHit, StructureType, SwapLeg

if TYPE_CHECKING:
    from flow_radar.treasury import TreasuryCalendar

_UNRECOVERED = {
    LevelSource.UNRECOVERED,
    LevelSource.UNRECOVERED_SIGN,
    LevelSource.UNRECOVERED_UPFRONT,
}

# Minimum date separation (days) for two legs with the same tenor_label to count
# as distinct maturities inside a linked package (distinguishes IMM/forward rolls
# from same-swap coupon switches or T+1/T+2 settlement quirks).
_SAME_TENOR_MIN_DATE_GAP_DAYS = 7


def structure_key(leg_keys: Sequence[str]) -> str:
    return hashlib.sha1("|".join(sorted(leg_keys)).encode()).hexdigest()[:16]


def leg_order_key(leg: SwapLeg) -> tuple:
    """Sort legs by end maturity, then tenor length and exact dates."""
    return (
        leg.forward_start_years + leg.tenor_years,
        leg.tenor_years,
        leg.expiration_date,
        leg.effective_date,
    )


def legs_distinct(legs: Sequence[SwapLeg], *, same_start: bool) -> bool:
    """Whether legs represent distinct points on the curve.

    In the unlinked pool (`same_start=True`), require distinct `tenor_label`.
    Inside a linked SDR package (`same_start=False`), same-tenor legs with
    distinct dates (e.g. IMM rolls `10y` vs `3m10y`, forward curves `5y` vs
    `5y5y`, or forward flies `3y1y/4y1y/5y1y`) are distinct points, while
    same-date pairs (coupon/CCP switches) are not.
    """
    if same_start:
        return len({leg.tenor_label for leg in legs}) == len(legs)
    for a, b in combinations(legs, 2):
        if a.tenor_label != b.tenor_label:
            continue
        exp_gap = abs((a.expiration_date - b.expiration_date).days)
        eff_gap = abs((a.effective_date - b.effective_date).days)
        if exp_gap <= _SAME_TENOR_MIN_DATE_GAP_DAYS and eff_gap <= _SAME_TENOR_MIN_DATE_GAP_DAYS:
            return False
    return True


def evaluate_ratios(
    legs: Sequence[SwapLeg],
    target: Sequence[float],
    dv01: Dv01Provider,
    *,
    allow_capped: bool = False,
    allow_all_capped: bool = False,
) -> tuple[bool, float, bool]:
    """Check whether leg DV01s fit `target` ratios, accounting for capped-notional floors.

    Returns `(matched, error, used_cap_floor)`.
    When `allow_capped=True` (inside an SDR-linked package), capped legs act as
    DV01 lower bounds: their implied unit DV01 may sit below the uncapped legs'
    scale, but cannot exceed it by more than `dv01.tolerance`.
    """
    actual = [abs(leg.dv01) for leg in legs]
    if any(a <= 0 for a in actual):
        return False, float("inf"), False

    exact_err = dv01.ratio_error(actual, target)
    if exact_err <= dv01.tolerance:
        return True, exact_err, False

    if not allow_capped or not any(leg.notional_capped for leg in legs):
        return False, exact_err, False

    uncapped = [i for i, leg in enumerate(legs) if not leg.notional_capped]
    capped = [i for i, leg in enumerate(legs) if leg.notional_capped]
    if not uncapped:
        return (True, 0.0, True) if allow_all_capped else (False, exact_err, False)

    if len(uncapped) >= 2:
        u_err = dv01.ratio_error([actual[i] for i in uncapped], [target[i] for i in uncapped])
        if u_err > dv01.tolerance:
            return False, u_err, False
    else:
        u_err = 0.0

    scale = sum(actual[i] for i in uncapped) / sum(target[i] for i in uncapped)
    cap_overshoot = max(max(0.0, (actual[i] / target[i] - scale) / scale) for i in capped)
    if cap_overshoot > dv01.tolerance:
        return False, cap_overshoot, False
    return True, max(u_err, cap_overshoot), True


def _ratio_confidence(error: float, tolerance: float) -> Confidence:
    if error <= tolerance / 3:
        return Confidence.HIGH
    if error <= tolerance:
        return Confidence.MEDIUM
    return Confidence.LOW


def _cap(confidence: Confidence) -> Confidence:
    return Confidence.MEDIUM if confidence is Confidence.HIGH else confidence


def _structure_dv01(structure_type: StructureType, ordered: Sequence[SwapLeg]) -> float:
    """DV01 of the sizing leg, falling back to an uncapped sibling if the sizing leg is capped."""
    sizing = ordered[0]
    if not sizing.notional_capped:
        return sizing.dv01
    if structure_type is StructureType.CURVE and not ordered[1].notional_capped:
        return ordered[1].dv01
    if structure_type is StructureType.FLY:
        if not ordered[2].notional_capped:
            return ordered[2].dv01
        if not ordered[1].notional_capped:
            return ordered[1].dv01 / 2.0
    return sizing.dv01


def _has_valid_package_spread(leg: SwapLeg) -> bool:
    if leg.package_spread is None or leg.package_spread_notation not in (NOTATION_DECIMAL, NOTATION_BP):
        return False
    # Exclude CFTC all-9s unknown placeholders (9.9999999999 decimal or 99999 bp)
    limit = 9.0 if leg.package_spread_notation == NOTATION_DECIMAL else 500.0
    return abs(leg.package_spread) < limit


def _is_hl_anniversary(leg: SwapLeg) -> bool:
    """Spot-starting whole-year anniversary swap (>=1.5y) characteristic of headline swap spreads."""
    if leg.forward_start_years >= 0.05 or leg.tenor_years < 1.5:
        return False
    return (
        leg.effective_date.month == leg.expiration_date.month
        and abs(leg.effective_date.day - leg.expiration_date.day) <= 3
    )


def _classify_spread(
    structure_type: StructureType,
    ordered: Sequence[SwapLeg],
    level: LevelResult,
    *,
    force_swap_spread: bool = False,
    treasury: Optional[TreasuryCalendar] = None,
) -> tuple[StructureType, bool, Optional[str], Optional[str]]:
    """Classify swap-vs-Treasury spreads and unflagged candidates.

    Returns ``(resolved_type, swap_spread, spread_kind, spread_ref)``.
    Confirmed single-leg swap spreads are promoted from ``OUTRIGHT`` to
    ``StructureType.SPREAD`` with ``spread_kind`` in ``{hl, mms, invoice, other}``.
    Multi-leg swap-spread curve/fly boxes keep their curve/fly type with
    ``swap_spread=True`` and ``spread_kind="box"``.
    Unflagged ``package_indicator=False`` outrights landing on exact CBOT
    delivery/CTD or active OTR maturity dates stay ``OUTRIGHT`` with
    ``spread_kind`` in ``{candidate_invoice, candidate_mms}`` pending EOD
    EFP/TRACE reconciliation.
    """
    if structure_type is not StructureType.OUTRIGHT:
        is_box = force_swap_spread or (
            level.package_agrees is False and all(_has_valid_package_spread(leg) for leg in ordered)
        )
        if not is_box:
            return structure_type, False, None, None
        tenors_str = "/".join(leg.tenor_label for leg in ordered)
        return structure_type, True, "box", f"{tenors_str} Box"

    (leg,) = ordered
    as_of = leg.execution_ts.date()
    is_spot = leg.forward_start_years < 0.05
    is_hl = _is_hl_anniversary(leg)
    inv = treasury.match_invoice(as_of, leg.effective_date, leg.expiration_date) if treasury is not None else None
    mms_otr = (
        treasury.match_mms(as_of, leg.expiration_date, allow_ootr=False)
        if (treasury is not None and is_spot and not is_hl)
        else None
    )
    mms_any = mms_otr or (
        treasury.match_mms(as_of, leg.expiration_date, allow_ootr=True)
        if (treasury is not None and is_spot and not is_hl)
        else None
    )

    confirmed = (
        force_swap_spread
        or (leg.package_legs == 1 and _has_valid_package_spread(leg))
        or (
            leg.package_indicator
            and leg.package_legs == 1
            and leg.upfront_type is None
            and (inv is not None or mms_otr is not None)
        )
    )
    if confirmed:
        if inv is not None:
            return StructureType.SPREAD, True, "invoice", inv.ref
        if mms_any is not None:
            return StructureType.SPREAD, True, "mms", mms_any.ref
        if is_hl:
            return StructureType.SPREAD, True, "hl", f"{leg.tenor_label} HL"
        return StructureType.SPREAD, True, "other", f"{leg.tenor_label} Spread"

    # Unflagged outrights landing on exact CBOT CTD or active OTR maturity dates:
    # keep as OUTRIGHT (preserving e.g. West Coast swaption-delta detection) and
    # tag as candidates for EOD EFP/TRACE reconciliation.
    if not leg.package_indicator:
        if inv is not None:
            return StructureType.OUTRIGHT, False, "candidate_invoice", inv.contract
        if mms_otr is not None:
            return StructureType.OUTRIGHT, False, "candidate_mms", mms_otr.ref
    return StructureType.OUTRIGHT, False, None, None


def build_hit(
    structure_type: StructureType,
    legs: Sequence[SwapLeg],
    dv01: Dv01Provider,
    ratio_error: Optional[float] = None,
    *,
    cap_confidence: bool = False,
    force_swap_spread: bool = False,
    treasury: Optional[TreasuryCalendar] = None,
) -> StructureHit:
    ordered = tuple(sorted(legs, key=leg_order_key))
    sizing = ordered[0]  # outright/spread leg, short leg of a curve, shorter wing of a fly
    level = source_level(structure_type, ordered)
    resolved_type, is_ss, spread_kind, spread_ref = _classify_spread(
        structure_type,
        ordered,
        level,
        force_swap_spread=force_swap_spread,
        treasury=treasury,
    )
    if resolved_type is StructureType.SPREAD and structure_type is not StructureType.SPREAD:
        level = source_level(StructureType.SPREAD, ordered)

    struct_dv01 = _structure_dv01(resolved_type, ordered)

    if ratio_error is None:
        confidence = Confidence.HIGH
    else:
        confidence = _ratio_confidence(ratio_error, dv01.tolerance)
    if cap_confidence or level.package_agrees is False or level.source in _UNRECOVERED:
        confidence = _cap(confidence)

    tenors = tuple(leg.tenor_label for leg in ordered)
    if resolved_type is StructureType.SPREAD:
        label = swap_spread_label(sizing, spread_ref, level.level)
    elif resolved_type is StructureType.OUTRIGHT:
        label = outright_label(sizing, level.level)
    elif resolved_type is StructureType.CURVE:
        label = curve_label(ordered, level.level)
    else:
        label = fly_label(ordered, level.level)

    return StructureHit(
        structure_key=structure_key([leg.leg_key for leg in ordered]),
        structure_type=resolved_type,
        label=label,
        tenors=tenors,
        size_mm=sizing.notional_mm,
        dv01=struct_dv01,
        meaningful=struct_dv01 >= dv01.meaningful_cutoff,
        level=level.level,
        level_source=level.source,
        raw_package_value=level.raw_package_value,
        package_agrees=level.package_agrees,
        confidence=confidence,
        legs=ordered,
        execution_ts=min(leg.execution_ts for leg in ordered),
        event_ts=min(leg.event_ts for leg in ordered),
        status="active",
        swap_spread=is_ss,
        spread_kind=spread_kind,
        spread_ref=spread_ref,
        capped=any(leg.notional_capped for leg in ordered),
    )
