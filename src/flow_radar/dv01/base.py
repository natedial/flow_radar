from __future__ import annotations

from typing import Protocol, Sequence


class Dv01Provider(Protocol):
    tolerance: float

    def dv01_per_mm(self, tenor_label: str) -> float: ...

    def signed_dv01(
        self, tenor_label: str, notional_mm: float, pay_fixed_sign: int
    ) -> float: ...

    def ratios_match(
        self, actual: Sequence[float], target: Sequence[float]
    ) -> bool: ...

    def ratio_error(
        self, actual: Sequence[float], target: Sequence[float]
    ) -> float: ...
