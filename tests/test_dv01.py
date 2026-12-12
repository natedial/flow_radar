from pathlib import Path

import pandas as pd
import pytest

from flow_radar.dv01.static import StaticTenorDv01
from flow_radar.lifecycle import resolve_lifecycle
from flow_radar.normalize import normalize_frame

CONFIG = Path(__file__).resolve().parents[1] / "config" / "dv01_static.yaml"


@pytest.fixture
def dv01() -> StaticTenorDv01:
    return StaticTenorDv01.from_yaml(CONFIG)


def test_table_points_and_interpolation(dv01) -> None:
    assert dv01.dv01_per_mm_at(10) == 850
    assert dv01.dv01_per_mm_at(6) == pytest.approx(530)  # midway 5y..7y
    assert dv01.dv01_per_mm_at(0.125) == pytest.approx(12.5)  # toward (0, 0)
    assert dv01.dv01_per_mm_at(60) == pytest.approx(2350)  # last slope extended


def test_leg_dv01_spot_and_forward(dv01) -> None:
    assert dv01.leg_dv01(50_000_000, 2.0) == pytest.approx(9_500)
    assert dv01.leg_dv01(100_000_000, 5.0, 1.0) == pytest.approx(100 * (530 - 95))  # 1y5y


def test_cutoff_and_tolerance_loaded(dv01) -> None:
    assert dv01.meaningful_cutoff == 200_000
    assert dv01.tolerance == 0.15


def test_ratio_checks_unchanged(dv01) -> None:
    assert dv01.ratios_match([100, 200, 100], [1, 2, 1])
    assert not dv01.ratios_match([100, 300, 100], [1, 2, 1])


def test_ratio_checks_are_symmetric_and_calibrated(dv01) -> None:
    # Symmetric fly slightly off on both wings: 95/200/105 -> error 0.10 <= 0.15
    assert dv01.ratios_match([95, 200, 105], [1, 2, 1])
    assert dv01.ratio_error([100, 114], [1, 1]) == pytest.approx(dv01.ratio_error([114, 100], [1, 1]))
    # Spread near tolerance edge (14% mismatch) has ratio_error > tol/3 (0.05) -> MEDIUM confidence
    assert dv01.ratios_match([100, 114], [1, 1])
    assert dv01.ratio_error([100, 114], [1, 1]) > dv01.tolerance / 3


def test_normalize_fills_leg_dv01(dv01, sdr_sample) -> None:
    legs = {l.leg_key: l for l in normalize_frame(resolve_lifecycle(sdr_sample).trades, dv01=dv01).legs}
    # 56mm spot 5y wing of the 16:00:47 fly
    assert legs["4344048546000000701"].dv01 == pytest.approx(25_200)
