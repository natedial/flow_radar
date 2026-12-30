"""Assign a side and a confidence from the signed edge to mid.

A trade at the offer was most likely paid, one at the bid received, and one at
mid says nothing. So confidence is the edge as a share of the standard distance
from mid to the bid or offer, from 0 at mid to 1 at or beyond either.

This is an inference about who crossed the spread, never a reported fact. When
the edge is not good enough evidence, side is "unknown" and `side_reason` says why.
Sides use the brief's convention: "pay" is paid fixed, a steepener, or paid belly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional

import pandas as pd
import yaml

from flow_radar.compare import FORWARD_INTERPOLATED, INTERPOLATED, OK
from flow_radar.models import StructureType

PAY, REC, UNKNOWN = "pay", "rec", "unknown"

INTERPOLATED_MID = "interpolated_mid"  # interpolation error can exceed the bid/offer
PACKAGE_LEG = "package_leg"            # priced as part of a package, so its own rate shows no side
LEVEL_CONFLICT = "level_conflict"      # package price and leg rates disagree by more than mid-to-side
OFF_MARKET = "off_market"              # too far from mid to be a market trade
NEAR_MID = "near_mid"                  # below min_confidence

_STRUCTURES = {t.value for t in StructureType} - {StructureType.UNMATCHED.value}


@dataclass(frozen=True)
class BidOffer:
    mid_to_side_bp: Mapping[str, float]
    min_confidence: float
    off_market_bp: float

    def __post_init__(self) -> None:
        if set(self.mid_to_side_bp) != _STRUCTURES:
            raise ValueError(f"mid_to_side_bp needs exactly these structure types: {sorted(_STRUCTURES)}")
        if not all(math.isfinite(w) and w > 0 for w in self.mid_to_side_bp.values()):
            raise ValueError("mid_to_side_bp values must be positive")
        if not 0 < self.min_confidence <= 1:
            raise ValueError("min_confidence must be above 0 and at most 1")
        if not self.off_market_bp > max(self.mid_to_side_bp.values()):
            raise ValueError("off_market_bp must be larger than every mid_to_side_bp")

    @classmethod
    def from_yaml(cls, path: Path | str) -> BidOffer:
        data = yaml.safe_load(Path(path).read_text())
        try:
            return cls(
                mid_to_side_bp={str(k): float(v) for k, v in data["mid_to_side_bp"].items()},
                min_confidence=float(data["min_confidence"]),
                off_market_bp=float(data["off_market_bp"]),
            )
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError(f"{path}: expected mid_to_side_bp, min_confidence and off_market_bp ({exc!r})") from None


def default_bid_offer_path() -> Path:
    repo_config = Path(__file__).resolve().parents[2] / "config" / "bid_offer.yaml"
    if repo_config.exists():
        return repo_config
    return Path(__file__).resolve().parent / "data" / "bid_offer.yaml"


def _call(row, bid_offer: BidOffer) -> tuple[str, Optional[float], str]:
    if row.mid_status != OK:
        return UNKNOWN, None, row.mid_status
    if row.in_package:
        return UNKNOWN, None, PACKAGE_LEG
    if row.mid_method in (INTERPOLATED, FORWARD_INTERPOLATED):
        return UNKNOWN, None, INTERPOLATED_MID
    to_side = bid_offer.mid_to_side_bp[row.structure_type]
    if not pd.isna(row.leg_edge_bp) and round(abs(row.edge_bp - row.leg_edge_bp), 6) > to_side:
        return UNKNOWN, None, LEVEL_CONFLICT
    edge = round(row.edge_bp, 6)
    if abs(edge) > bid_offer.off_market_bp:
        return UNKNOWN, None, OFF_MARKET
    confidence = round(min(abs(edge) / to_side, 1.0), 4)
    if confidence < bid_offer.min_confidence:
        return UNKNOWN, confidence, NEAR_MID
    return (PAY if edge > 0 else REC), confidence, OK


def add_sides(comparison: pd.DataFrame, bid_offer: BidOffer) -> pd.DataFrame:
    """The comparison plus `side`, `side_confidence` and `side_reason`, ready for `brief --sides`."""
    calls = [_call(row, bid_offer) for row in comparison.itertuples(index=False)]
    out = comparison.copy()
    out["side"] = pd.Series([c[0] for c in calls], index=out.index, dtype=object)
    out["side_confidence"] = pd.Series([c[1] for c in calls], index=out.index, dtype=float)
    out["side_reason"] = pd.Series([c[2] for c in calls], index=out.index, dtype=object)
    return out
