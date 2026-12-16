from __future__ import annotations

from typing import Optional, Sequence

from flow_radar.models import StructureType, SwapLeg


def format_rate(rate: float) -> str:
    """Market-style fixed rate: at least 2 decimals, trim excess zeros."""
    text = f"{rate:.4f}".rstrip("0")
    if "." not in text:
        return f"{text}.00"
    decimals = text.split(".", 1)[1]
    if len(decimals) < 2:
        text += "0" * (2 - len(decimals))
    return text


def format_level_bp(level: float) -> str:
    if abs(level - round(level)) < 1e-6:
        return str(int(round(level)))
    return f"{level:.1f}".rstrip("0").rstrip(".")


def format_size_mm(size_mm: float) -> str:
    if abs(size_mm - round(size_mm)) < 1e-6:
        return str(int(round(size_mm)))
    return f"{size_mm:.2f}".rstrip("0").rstrip(".")


def format_start(forward_start_years: float) -> str:
    """Forward start: months under a year (2m), else years (1y, 1.5y)."""
    if forward_start_years < 1:
        return f"{max(1, round(forward_start_years * 12))}m"
    if abs(forward_start_years - round(forward_start_years)) < 0.05:
        return f"{round(forward_start_years)}y"
    return f"{forward_start_years:.1f}y"


def _spread_point(tenor_label: str) -> str:
    return tenor_label[:-1] if tenor_label.endswith("y") else tenor_label


def _shared_start(legs: Sequence[SwapLeg]) -> Optional[str]:
    starts = {round(leg.forward_start_years, 4) for leg in legs}
    if len(starts) != 1:
        return None
    (start,) = starts
    return format_start(start) if start > 0 else None


def _has_mixed_starts(legs: Sequence[SwapLeg]) -> bool:
    return len({round(leg.forward_start_years, 4) for leg in legs}) > 1


def _leg_point(leg: SwapLeg) -> str:
    if leg.forward_start_years > 0:
        return f"{format_start(leg.forward_start_years)}{leg.tenor_label}"
    return leg.tenor_label


def outright_label(leg: SwapLeg, level: Optional[float]) -> str:
    tenor = _leg_point(leg)
    base = f"{tenor} SFR {format_size_mm(leg.notional_mm)}mm"
    if level is None:
        return base
    return f"{base} {format_rate(level)}"


def swap_spread_label(leg: SwapLeg, spread_ref: Optional[str], level_bp: Optional[float]) -> str:
    head = spread_ref or f"{_leg_point(leg)} Spread"
    base = f"{head} {format_size_mm(leg.notional_mm)}mm"
    if level_bp is None:
        return base
    return f"{base} {format_level_bp(level_bp)}"


def curve_label(legs: Sequence[SwapLeg], level_bp: Optional[float]) -> str:
    short, long = legs
    if _has_mixed_starts(legs):
        tenors = f"{_leg_point(short)}/{_leg_point(long)}"
    else:
        tenors = f"{_spread_point(short.tenor_label)}s{_spread_point(long.tenor_label)}s"
        start = _shared_start(legs)
        if start:
            tenors += f" fwd {start}"
    base = f"{tenors} {format_size_mm(short.notional_mm)}mm"
    if level_bp is None:
        return base
    return f"{base} {format_level_bp(level_bp)}"


def fly_label(legs: Sequence[SwapLeg], level_bp: Optional[float]) -> str:
    if _has_mixed_starts(legs):
        tenors = "/".join(_leg_point(leg) for leg in legs)
    else:
        tenors = "".join(leg.tenor_label for leg in legs)
        start = _shared_start(legs)
        if start:
            tenors += f" fwd {start}"
    base = f"{tenors} Fly {format_size_mm(legs[0].notional_mm)}mm"
    if level_bp is None:
        return base
    return f"{base} {format_level_bp(level_bp)}"


def structure_type_name(structure_type: StructureType) -> str:
    return structure_type.value
