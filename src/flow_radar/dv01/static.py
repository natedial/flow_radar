from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import yaml


class StaticTenorDv01:
    """Hard-coded DV01 per mm by tenor label."""

    def __init__(self, table: Mapping[str, float], tolerance: float = 0.15) -> None:
        self._table = {k.lower(): float(v) for k, v in table.items()}
        self.tolerance = float(tolerance)

    @classmethod
    def from_yaml(cls, path: Path | str) -> StaticTenorDv01:
        data = yaml.safe_load(Path(path).read_text())
        return cls(data["dv01_per_mm"], tolerance=float(data.get("tolerance", 0.15)))

    def dv01_per_mm(self, tenor_label: str) -> float:
        key = tenor_label.lower()
        if key not in self._table:
            raise KeyError(f"No DV01 configured for tenor {tenor_label!r}")
        return self._table[key]

    def signed_dv01(
        self, tenor_label: str, notional_mm: float, pay_fixed_sign: int
    ) -> float:
        return pay_fixed_sign * notional_mm * self.dv01_per_mm(tenor_label)

    def ratio_error(
        self, actual: Sequence[float], target: Sequence[float]
    ) -> float:
        if len(actual) != len(target) or not actual:
            raise ValueError("actual and target must be same non-empty length")
        # Scale-invariant: compare actual/sum vs target/sum
        a = [abs(x) for x in actual]
        t = [abs(x) for x in target]
        a_sum = sum(a) or 1.0
        t_sum = sum(t) or 1.0
        return max(abs(ai / a_sum - ti / t_sum) for ai, ti in zip(a, t))

    def ratios_match(
        self, actual: Sequence[float], target: Sequence[float]
    ) -> bool:
        # Also require each component within tolerance of scaled target
        if len(actual) != len(target) or not actual:
            return False
        a = [abs(x) for x in actual]
        t = [abs(x) for x in target]
        # Find scale s minimizing error using first non-zero target
        for ti, ai in zip(t, a):
            if ti > 0 and ai > 0:
                scale = ai / ti
                break
        else:
            return False
        for ai, ti in zip(a, t):
            expected = scale * ti
            if expected == 0:
                if ai != 0:
                    return False
                continue
            if abs(ai - expected) / expected > self.tolerance:
                return False
        return True
