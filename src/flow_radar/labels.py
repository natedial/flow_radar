from __future__ import annotations

from typing import Optional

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
    # Integer-ish bp when close; else one decimal
    if abs(level - round(level)) < 1e-6:
        return str(int(round(level)))
    return f"{level:.1f}".rstrip("0").rstrip(".")


def format_size_mm(size_mm: float) -> str:
    if abs(size_mm - round(size_mm)) < 1e-6:
        return str(int(round(size_mm)))
    return f"{size_mm:.2f}".rstrip("0").rstrip(".")


def outright_label(leg: SwapLeg) -> str:
    size = format_size_mm(leg.notional_mm)
    base = f"{leg.tenor_label} SFR {size}mm"
    if leg.fixed_rate_pct is None:
        return base
    return f"{base} {format_rate(leg.fixed_rate_pct)}"


def spread_label(
    short_label: str, long_label: str, size_mm: float, level_bp: Optional[float]
) -> str:
    short_n = short_label.rstrip("y")
    long_n = long_label.rstrip("y")
    size = format_size_mm(size_mm)
    base = f"{short_n}s{long_n}s {size}mm"
    if level_bp is None:
        return base
    return f"{base} {format_level_bp(level_bp)}"


def fly_label(
    tenors: tuple[str, str, str], size_mm: float, level_bp: Optional[float]
) -> str:
    joined = "".join(tenors)
    size = format_size_mm(size_mm)
    base = f"{joined} Fly {size}mm"
    if level_bp is None:
        return base
    return f"{base} {format_level_bp(level_bp)}"


def structure_type_name(structure_type: StructureType) -> str:
    return structure_type.value
