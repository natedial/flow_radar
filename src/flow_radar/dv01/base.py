from __future__ import annotations

from typing import Protocol, Sequence


class Dv01Provider(Protocol):
    tolerance: float
    meaningful_cutoff: float

    def dv01_per_mm_at(self, years: float) -> float: ...

    def leg_dv01(self, notional: float, tenor_years: float, forward_start_years: float = 0.0) -> float: ...

    def ratios_match(self, actual: Sequence[float], target: Sequence[float]) -> bool: ...

    def ratio_error(self, actual: Sequence[float], target: Sequence[float]) -> float: ...
