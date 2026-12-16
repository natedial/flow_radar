"""Where a structure's level comes from, and what it is.

Notation codes for `Package transaction price notation` and `Package
transaction spread notation`, confirmed against the CFTC Parts 43 and 45
Technical Specification v3.3 (13 Dec 2023), data elements "Package transaction
price notation" and "Package transaction spread notation":

    1 = Monetary amount
    3 = Decimal          (0.0257 means 2.57%)
    4 = Basis points     (spread only; integer, 257 means 2.57%)

The same spec allows all-9s placeholders when the value is unknown
("9.9999999999" for decimal, "99999" for basis points); PACKAGE_BAND_BP
rejects them along with other implausible values.

Many filers put a decimal-notation package spread in percent (-0.028 meaning
-0.028%, i.e. 2.8bp, which reads as 280bp). A decimal spread that disagrees as
filed but agrees with the leg rates once divided by 100 is used with source
PACKAGE_SPREAD_PERCENT. Basis-point notation is never rescaled.

The level is always in LEVEL_CONVENTION. A package field supplies only the
magnitude, and only when it agrees with the leg rates; the sign always comes
from the leg rates, because the package's own sign may encode side, which is
not this tool's to interpret. The raw package value is kept untouched.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

from flow_radar.models import LevelSource, StructureType, SwapLeg

LEVEL_CONVENTION = "curve=long-short; fly=2*belly-wings; bp"
PACKAGE_BAND_BP = 300.0
AGREEMENT_BAND_BP = 0.5
# a percent reading must also be this close in relative terms, so tiny values
# near zero cannot "agree" by both being small
PERCENT_RELATIVE_BAND = 0.10

NOTATION_MONETARY = 1
NOTATION_DECIMAL = 3
NOTATION_BP = 4

__all__ = ["LEVEL_CONVENTION", "LevelResult", "LevelSource", "package_candidate_bp", "source_level"]


@dataclass(frozen=True)
class LevelResult:
    level: Optional[float]
    source: LevelSource
    raw_package_value: Optional[float]
    package_agrees: Optional[bool]


def _shared(values: Sequence[Optional[float]]) -> Optional[float]:
    present = {v for v in values if v is not None}
    return present.pop() if len(present) == 1 and all(v is not None for v in values) else None


def _raw_package_value(legs: Sequence[SwapLeg]) -> Optional[float]:
    for leg in legs:
        if leg.package_price is not None:
            return leg.package_price
    for leg in legs:
        if leg.package_spread is not None:
            return leg.package_spread
    return None


def package_candidate_bp(legs: Sequence[SwapLeg]) -> tuple[Optional[float], Optional[LevelSource]]:
    """The package field as a level in bp, if usable (same on every leg, known notation, in band)."""
    price = _shared([leg.package_price for leg in legs])
    price_notation = _shared([leg.package_price_notation for leg in legs])
    if price is not None and price_notation == NOTATION_DECIMAL:
        value, source = price * 10_000, LevelSource.PACKAGE_PRICE
    else:
        spread = _shared([leg.package_spread for leg in legs])
        notation = _shared([leg.package_spread_notation for leg in legs])
        if spread is None or notation not in (NOTATION_DECIMAL, NOTATION_BP):
            return None, None
        value = spread * 10_000 if notation == NOTATION_DECIMAL else spread
        source = LevelSource.PACKAGE_SPREAD
    if abs(value) > PACKAGE_BAND_BP:
        return None, None
    return value, source


def _percent_spread_bp(legs: Sequence[SwapLeg]) -> Optional[float]:
    """A decimal-notation package spread read as percent, in bp, if in band."""
    spread = _shared([leg.package_spread for leg in legs])
    if spread is None or _shared([leg.package_spread_notation for leg in legs]) != NOTATION_DECIMAL:
        return None
    value = spread * 100
    return value if abs(value) <= PACKAGE_BAND_BP else None


def _agrees(candidate: Optional[float], leg_level: float) -> bool:
    return candidate is not None and abs(abs(candidate) - abs(leg_level)) <= AGREEMENT_BAND_BP


def _leg_level_bp(structure_type: StructureType, rates: Sequence[float]) -> float:
    if structure_type is StructureType.CURVE:
        short, long = rates
        return (long - short) * 100
    w1, belly, w3 = rates
    return (2 * belly - w1 - w3) * 100


def swap_spread_level(leg: SwapLeg) -> LevelResult:
    """Recover swap-vs-Treasury spread level in bp from a single-leg package_spread field.

    DTCC filers report decimal spreads as either raw decimals (`-0.00394` -> `-39.4bp`)
    or percentages (`-0.394` -> `-39.4bp`), or directly in basis points (`notation=4`).
    """
    raw = leg.package_spread if leg.package_spread is not None else leg.package_price
    spr = leg.package_spread
    notation = leg.package_spread_notation
    if spr is None or notation not in (NOTATION_DECIMAL, NOTATION_BP):
        return LevelResult(None, LevelSource.UNRECOVERED, raw, None)
    if notation == NOTATION_BP:
        if abs(spr) <= 200.0:
            return LevelResult(round(spr, 4), LevelSource.PACKAGE_SPREAD, spr, True)
        return LevelResult(None, LevelSource.UNRECOVERED, spr, None)
    # NOTATION_DECIMAL
    if abs(spr) < 1e-9:
        return LevelResult(0.0, LevelSource.PACKAGE_SPREAD, spr, True)
    if abs(spr) <= 0.015:
        return LevelResult(round(spr * 10_000.0, 4), LevelSource.PACKAGE_SPREAD, spr, True)
    if abs(spr) <= 2.0:
        return LevelResult(round(spr * 100.0, 4), LevelSource.PACKAGE_SPREAD_PERCENT, spr, True)
    return LevelResult(None, LevelSource.UNRECOVERED, spr, None)


def source_level(structure_type: StructureType, legs: Sequence[SwapLeg]) -> LevelResult:
    """Level for a structure whose legs are sorted by tenor_years ascending."""
    raw = _raw_package_value(legs)

    if structure_type is StructureType.SPREAD:
        (leg,) = legs
        return swap_spread_level(leg)

    if structure_type is StructureType.OUTRIGHT:
        (leg,) = legs
        if leg.has_upfront:
            return LevelResult(None, LevelSource.UNRECOVERED_UPFRONT, raw, None)
        if leg.fixed_rate_pct is None:
            return LevelResult(None, LevelSource.UNRECOVERED, raw, None)
        return LevelResult(leg.fixed_rate_pct, LevelSource.FIXED_RATE, raw, None)

    if any(leg.has_upfront for leg in legs):
        return LevelResult(None, LevelSource.UNRECOVERED_UPFRONT, raw, None)
    rates = [leg.fixed_rate_pct for leg in legs]
    if any(r is None for r in rates):
        return LevelResult(None, LevelSource.UNRECOVERED, raw, None)

    leg_level = _leg_level_bp(structure_type, rates)  # type: ignore[arg-type]
    candidate, source = package_candidate_bp(legs)
    if not _agrees(candidate, leg_level):
        percent = _percent_spread_bp(legs)
        if percent is not None and _agrees(percent, leg_level) and (
            abs(abs(percent) - abs(leg_level)) <= PERCENT_RELATIVE_BAND * abs(leg_level)
        ):
            if abs(leg_level) < AGREEMENT_BAND_BP:
                # confirmed, but too small to take the package magnitude: keep the leg level
                return LevelResult(leg_level, LevelSource.LEG_RATES, raw, True)
            candidate, source = percent, LevelSource.PACKAGE_SPREAD_PERCENT
    if candidate is None:
        return LevelResult(leg_level, LevelSource.LEG_RATES, raw, None)

    if not _agrees(candidate, leg_level):
        # Exact 0.0 on a non-zero spread/fly is a common SDR placeholder (e.g. ISWV/BILT/TREU),
        # not a swap-spread quote or rate disagreement.
        if abs(candidate) <= 1e-9:
            return LevelResult(leg_level, LevelSource.LEG_RATES, raw, None)
        return LevelResult(leg_level, LevelSource.LEG_RATES, raw, False)
    if abs(leg_level) < AGREEMENT_BAND_BP:
        # confirmed, but too close to zero to take package magnitude with leg sign: keep the exact leg level
        return LevelResult(leg_level, LevelSource.LEG_RATES, raw, True)
    assert source is not None
    return LevelResult(math.copysign(abs(candidate), leg_level), source, raw, True)
