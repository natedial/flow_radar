from __future__ import annotations

from bisect import bisect_left
from pathlib import Path
from typing import Mapping, Sequence

import yaml

DEFAULT_MEANINGFUL_CUTOFF = 50_000.0


class StaticTenorDv01:
    """Table DV01 (USD per bp per 1mm notional) by maturity, linearly interpolated."""

    def __init__(
        self,
        table: Mapping[float, float],
        tolerance: float = 0.15,
        meaningful_cutoff: float = DEFAULT_MEANINGFUL_CUTOFF,
    ) -> None:
        points = sorted((float(k), float(v)) for k, v in table.items())
        if not points:
            raise ValueError("DV01 table is empty")
        if points[0][0] > 0:
            points.insert(0, (0.0, 0.0))
        self._years = [p[0] for p in points]
        self._values = [p[1] for p in points]
        self.tolerance = float(tolerance)
        self.meaningful_cutoff = float(meaningful_cutoff)

    @classmethod
    def from_yaml(cls, path: Path | str) -> StaticTenorDv01:
        data = yaml.safe_load(Path(path).read_text())
        if "dv01_usd_per_mm" not in data:
            raise ValueError(f"{path}: expected a 'dv01_usd_per_mm' table (USD per bp per 1mm, keyed by years)")
        return cls(
            data["dv01_usd_per_mm"],
            tolerance=float(data.get("tolerance", 0.15)),
            meaningful_cutoff=float(data.get("meaningful_cutoff_usd", DEFAULT_MEANINGFUL_CUTOFF)),
        )

    def dv01_per_mm_at(self, years: float) -> float:
        xs, ys = self._years, self._values
        if years <= 0:
            return 0.0
        if len(xs) == 1:
            return ys[0]
        i = bisect_left(xs, years)
        if i < len(xs) and xs[i] == years:
            return ys[i]
        if i >= len(xs):
            i = len(xs) - 1  # extend the last segment's slope
        x0, x1, y0, y1 = xs[i - 1], xs[i], ys[i - 1], ys[i]
        return y0 + (y1 - y0) * (years - x0) / (x1 - x0)

    def leg_dv01(self, notional: float, tenor_years: float, forward_start_years: float = 0.0) -> float:
        end = self.dv01_per_mm_at(forward_start_years + tenor_years)
        start = self.dv01_per_mm_at(forward_start_years)
        return notional / 1_000_000.0 * (end - start)

    def ratio_error(self, actual: Sequence[float], target: Sequence[float]) -> float:
        if len(actual) != len(target) or not actual:
            raise ValueError("actual and target must be same non-empty length")
        a = [abs(x) for x in actual]
        t = [abs(x) for x in target]
        a_sum = sum(a) or 1.0
        t_sum = sum(t) or 1.0
        return max(abs(ai / a_sum - ti / t_sum) for ai, ti in zip(a, t))

    def ratios_match(self, actual: Sequence[float], target: Sequence[float]) -> bool:
        if len(actual) != len(target) or not actual:
            return False
        a = [abs(x) for x in actual]
        t = [abs(x) for x in target]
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
