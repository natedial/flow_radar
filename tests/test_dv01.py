from flow_radar.dv01.static import StaticTenorDv01


def test_signed_dv01() -> None:
    provider = StaticTenorDv01({"10y": 8.50}, tolerance=0.15)
    assert provider.dv01_per_mm("10y") == 8.50
    assert provider.signed_dv01("10y", notional_mm=100, pay_fixed_sign=1) == 850.0
    assert provider.signed_dv01("10y", notional_mm=100, pay_fixed_sign=-1) == -850.0


def test_ratio_within_tolerance() -> None:
    provider = StaticTenorDv01({"5y": 4.50, "10y": 8.50}, tolerance=0.15)
    assert provider.ratios_match([100.0, 200.0], [1.0, 2.0])
    assert not provider.ratios_match([100.0, 50.0], [1.0, 2.0])
