from __future__ import annotations

from datetime import date, datetime, time, timezone
from pathlib import Path

import pandas as pd
import pytest

from conftest import make_leg
from flow_radar.brief import build_daily_brief, build_intraday_brief
from flow_radar.dv01.static import StaticTenorDv01
from flow_radar.manifest import build_manifest
from flow_radar.matchers.build import build_hit
from flow_radar.models import StructureType
from flow_radar.patterns import (
    detect_patterns,
    detect_pod_shop,
    detect_west_coast,
    is_imm_wednesday,
    is_standard_mac_imm,
)
from flow_radar.pipeline import default_dv01_path
from flow_radar.store import legs_frame, partition_date, structures_frame, write_partitions

D1 = date(2026, 12, 11)
D2 = date(2026, 12, 15)


def _ts_est(day: date, hour: int, minute: int = 0) -> datetime:
    # December is EST (UTC-5)
    return datetime(day.year, day.month, day.day, hour + 5, minute, tzinfo=timezone.utc)


def _write_day(store: Path, day: date, hits: list) -> None:
    legs = [l for h in hits for l in h.legs]
    sk_map = {l.leg_key: h.structure_key for h in hits for l in h.legs}
    lf = legs_frame(legs, sk_map)
    sf = structures_frame(hits)
    write_partitions(store, "legs", lf, [day], lf["execution_ts"].map(partition_date))
    write_partitions(store, "structures", sf, [day], sf["execution_ts"].map(partition_date))


def test_imm_mac_helpers() -> None:
    # 2026-12-16 is the 3rd Wednesday of December
    assert is_imm_wednesday(date(2026, 12, 16))
    assert not is_imm_wednesday(date(2026, 12, 11))
    assert not is_imm_wednesday(date(2026, 11, 18))

    assert is_standard_mac_imm(date(2026, 12, 16), date(2036, 12, 16), 4.25)
    assert is_standard_mac_imm(date(2027, 3, 17), date(2037, 3, 17), 4.00)
    # Non-quarter-point coupon on IMM dates is NOT a standard MAC swap
    assert not is_standard_mac_imm(date(2027, 3, 17), date(2037, 3, 17), 4.5078)
    # Off-IMM dates with quarter-point coupon is NOT a standard MAC swap
    assert not is_standard_mac_imm(date(2027, 3, 31), date(2033, 11, 15), 4.65)


def test_west_coast_detects_repeat_coupon_and_excludes_mac_and_short_end() -> None:
    dv01 = StaticTenorDv01.from_yaml(default_dv01_path())

    # Prior day (D1): 2 clips of the same 10y 4.4670% coupon -> tests multi-day cumulative tracking
    prior_hits = [
        build_hit(
            StructureType.OUTRIGHT,
            [
                make_leg(
                    leg_key="P1",
                    execution_ts=_ts_est(D1, 10, 0),
                    event_ts=_ts_est(D1, 10, 0),
                    effective_date=date(2026, 12, 11),
                    expiration_date=date(2036, 12, 11),
                    tenor_years=10.0,
                    tenor_label="10y",
                    notional_mm=300.0,
                    rate=4.4670,
                    dv01=250_000.0,
                    upfront_type="UFRO",
                    platform="BBSF",
                )
            ],
            dv01,
        ),
        build_hit(
            StructureType.OUTRIGHT,
            [
                make_leg(
                    leg_key="P2",
                    execution_ts=_ts_est(D1, 11, 0),
                    event_ts=_ts_est(D1, 11, 0),
                    effective_date=date(2026, 12, 11),
                    expiration_date=date(2036, 12, 11),
                    tenor_years=10.0,
                    tenor_label="10y",
                    notional_mm=300.0,
                    rate=4.4670,
                    dv01=250_000.0,
                    upfront_type="UFRO",
                    platform="BBSF",
                )
            ],
            dv01,
        ),
    ]
    prior_legs = legs_frame(
        [l for h in prior_hits for l in h.legs],
        {l.leg_key: h.structure_key for h in prior_hits for l in h.legs},
    )
    prior_structs = structures_frame(prior_hits)

    # Today (D2):
    # 1. Valid West Coast: 3 clips of 10y 4.4670% (2026-12-11->2036-12-11), total $650k/bp
    wc_hits = [
        build_hit(
            StructureType.OUTRIGHT,
            [
                make_leg(
                    leg_key=f"WC{i}",
                    execution_ts=_ts_est(D2, 9 + i, 15),
                    event_ts=_ts_est(D2, 9 + i, 15),
                    effective_date=date(2026, 12, 11),
                    expiration_date=date(2036, 12, 11),
                    tenor_years=10.0,
                    tenor_label="10y",
                    notional_mm=250.0,
                    rate=4.4670,
                    dv01=dv,
                    upfront_type="UFRO",
                    platform="TWSF" if i == 2 else "BBSF",
                    notional_capped=(i == 1),
                )
            ],
            dv01,
        )
        for i, dv in enumerate([250_000.0, 250_000.0, 150_000.0], start=1)
    ]

    # 2. Standard MAC IMM 10y 4.25% on 3rd Wednesday -> must be EXCLUDED
    mac_hits = [
        build_hit(
            StructureType.OUTRIGHT,
            [
                make_leg(
                    leg_key=f"MAC{i}",
                    execution_ts=_ts_est(D2, 10, 10 * i),
                    event_ts=_ts_est(D2, 10, 10 * i),
                    effective_date=date(2026, 12, 16),
                    expiration_date=date(2036, 12, 16),
                    tenor_years=10.0,
                    tenor_label="10y",
                    notional_mm=300.0,
                    rate=4.25,
                    dv01=250_000.0,
                )
            ],
            dv01,
        )
        for i in range(1, 4)
    ]

    # 3. Short-end (<1y) 3m IMM FRA repeat clips -> must be EXCLUDED
    fra_hits = [
        build_hit(
            StructureType.OUTRIGHT,
            [
                make_leg(
                    leg_key=f"FRA{i}",
                    execution_ts=_ts_est(D2, 11, 5 * i),
                    event_ts=_ts_est(D2, 11, 5 * i),
                    effective_date=date(2026, 12, 16),
                    expiration_date=date(2027, 3, 17),
                    tenor_years=0.25,
                    tenor_label="3m",
                    notional_mm=10_000.0,
                    rate=4.7373,
                    dv01=250_000.0,
                )
            ],
            dv01,
        )
        for i in range(1, 4)
    ]

    # 4. Swap-spread outrights with identical coupon -> must be EXCLUDED
    ss_hits = [
        build_hit(
            StructureType.OUTRIGHT,
            [
                make_leg(
                    leg_key=f"SS{i}",
                    execution_ts=_ts_est(D2, 12, 5 * i),
                    event_ts=_ts_est(D2, 12, 5 * i),
                    effective_date=date(2026, 12, 17),
                    expiration_date=date(2036, 12, 17),
                    tenor_years=10.0,
                    tenor_label="10y",
                    notional_mm=250.0,
                    rate=4.3125,
                    dv01=210_000.0,
                    package_indicator=True,
                    package_id=f"ss-{i}",
                    package_legs=1,
                    package_spread=-45.0,
                    package_spread_notation=4,
                )
            ],
            dv01,
        )
        for i in range(1, 4)
    ]

    all_hits = [*wc_hits, *mac_hits, *fra_hits, *ss_hits]
    legs_df = legs_frame(
        [l for h in all_hits for l in h.legs],
        {l.leg_key: h.structure_key for h in all_hits for l in h.legs},
    )
    structs_df = structures_frame(all_hits)

    hits = detect_west_coast(legs_df, structs_df, prior_days=[(prior_legs, prior_structs)])
    assert len(hits) == 1
    h = hits[0]
    assert h.pattern == "west_coast"
    assert h.label == "10y 4.4670% (2026-12-11->2036-12-11)"
    assert h.clips == 3
    assert h.dv01 == pytest.approx(650_000.0)
    assert h.first_ts == "10:15"
    assert h.last_ts == "12:15"
    assert h.capped is True
    assert "3/3 >=100k" in h.detail
    assert "UFRO" in h.detail
    assert "BBSF/TWSF" in h.detail
    assert h.multi_day_days == 2
    assert h.multi_day_dv01 == pytest.approx(1_150_000.0)


def test_pod_shop_detects_staggered_forward_structures_and_excludes_same_start() -> None:
    dv01 = StaticTenorDv01.from_yaml(default_dv01_path())

    # 1. 3y2y/5y5y spread (2 prints, $60k each = $120k total) -> SHOULD FIRE
    pod_3y2y_hits = []
    for i, lvl_r2 in enumerate([4.50, 4.52], start=1):
        l1 = make_leg(
            leg_key=f"P3Y_{i}_A",
            execution_ts=_ts_est(D2, 9, 10 * i),
            event_ts=_ts_est(D2, 9, 10 * i),
            effective_date=date(2029, 12, 17),
            expiration_date=date(2031, 12, 17),
            forward_start_years=3.0,
            tenor_years=2.0,
            tenor_label="2y",
            notional_mm=320.0,
            rate=4.20,
            dv01=60_000.0,
            package_indicator=True,
            package_id=f"pod-3y-{i}",
            package_legs=2,
            platform="BILT",
        )
        l2 = make_leg(
            leg_key=f"P3Y_{i}_B",
            execution_ts=_ts_est(D2, 9, 10 * i),
            event_ts=_ts_est(D2, 9, 10 * i),
            effective_date=date(2031, 12, 17),
            expiration_date=date(2036, 12, 17),
            forward_start_years=5.0,
            tenor_years=5.0,
            tenor_label="5y",
            notional_mm=140.0,
            rate=lvl_r2,
            dv01=60_000.0,
            package_indicator=True,
            package_id=f"pod-3y-{i}",
            package_legs=2,
            platform="BILT",
        )
        pod_3y2y_hits.append(build_hit(StructureType.SPREAD, [l1, l2], dv01))

    # 2. 10y10y/20y20y spread (1 print, $90k) -> SHOULD FIRE
    l_10y10y = make_leg(
        leg_key="P10Y_A",
        execution_ts=_ts_est(D2, 11, 5),
        event_ts=_ts_est(D2, 11, 5),
        effective_date=date(2036, 12, 17),
        expiration_date=date(2046, 12, 17),
        forward_start_years=10.0,
        tenor_years=10.0,
        tenor_label="10y",
        notional_mm=120.0,
        rate=4.70,
        dv01=90_000.0,
        package_indicator=True,
        package_id="pod-10y20y",
        package_legs=2,
        platform="TWSF",
    )
    l_20y20y = make_leg(
        leg_key="P10Y_B",
        execution_ts=_ts_est(D2, 11, 5),
        event_ts=_ts_est(D2, 11, 5),
        effective_date=date(2046, 12, 17),
        expiration_date=date(2066, 12, 17),
        forward_start_years=20.0,
        tenor_years=20.0,
        tenor_label="20y",
        notional_mm=70.0,
        rate=4.40,
        dv01=90_000.0,
        package_indicator=True,
        package_id="pod-10y20y",
        package_legs=2,
        platform="TWSF",
    )
    pod_long_hit = build_hit(StructureType.SPREAD, [l_10y10y, l_20y20y], dv01)

    # 3. 6y2y/8y2y/10y2y Fly ($100k belly) -> SHOULD FIRE
    fly_legs = [
        make_leg(
            leg_key="PF1",
            execution_ts=_ts_est(D2, 13, 0),
            event_ts=_ts_est(D2, 13, 0),
            effective_date=date(2032, 12, 17),
            expiration_date=date(2034, 12, 17),
            forward_start_years=6.0,
            tenor_years=2.0,
            tenor_label="2y",
            notional_mm=300.0,
            rate=4.40,
            dv01=50_000.0,
            package_indicator=True,
            package_id="pod-fly",
            package_legs=3,
        ),
        make_leg(
            leg_key="PF2",
            execution_ts=_ts_est(D2, 13, 0),
            event_ts=_ts_est(D2, 13, 0),
            effective_date=date(2034, 12, 17),
            expiration_date=date(2036, 12, 17),
            forward_start_years=8.0,
            tenor_years=2.0,
            tenor_label="2y",
            notional_mm=600.0,
            rate=4.55,
            dv01=100_000.0,
            package_indicator=True,
            package_id="pod-fly",
            package_legs=3,
        ),
        make_leg(
            leg_key="PF3",
            execution_ts=_ts_est(D2, 13, 0),
            event_ts=_ts_est(D2, 13, 0),
            effective_date=date(2036, 12, 17),
            expiration_date=date(2038, 12, 17),
            forward_start_years=10.0,
            tenor_years=2.0,
            tenor_label="2y",
            notional_mm=300.0,
            rate=4.60,
            dv01=50_000.0,
            package_indicator=True,
            package_id="pod-fly",
            package_legs=3,
        ),
    ]
    pod_fly_hit = build_hit(StructureType.FLY, fly_legs, dv01)

    # 4. Same-start forward curve spread (2y fwd 2s10s, fmin=2.0, fmax=2.0) -> must be EXCLUDED
    same_start_hit = build_hit(
        StructureType.SPREAD,
        [
            make_leg(
                leg_key="SS_A",
                execution_ts=_ts_est(D2, 14, 0),
                event_ts=_ts_est(D2, 14, 0),
                effective_date=date(2028, 12, 17),
                expiration_date=date(2030, 12, 17),
                forward_start_years=2.0,
                tenor_years=2.0,
                tenor_label="2y",
                notional_mm=600.0,
                rate=4.20,
                dv01=100_000.0,
                package_indicator=True,
                package_id="same-fwd",
                package_legs=2,
            ),
            make_leg(
                leg_key="SS_B",
                execution_ts=_ts_est(D2, 14, 0),
                event_ts=_ts_est(D2, 14, 0),
                effective_date=date(2028, 12, 17),
                expiration_date=date(2038, 12, 17),
                forward_start_years=2.0,
                tenor_years=10.0,
                tenor_label="10y",
                notional_mm=130.0,
                rate=4.50,
                dv01=100_000.0,
                package_indicator=True,
                package_id="same-fwd",
                package_legs=2,
            ),
        ],
        dv01,
    )

    all_hits = [*pod_3y2y_hits, pod_long_hit, pod_fly_hit, same_start_hit]
    legs_df = legs_frame(
        [l for h in all_hits for l in h.legs],
        {l.leg_key: h.structure_key for h in all_hits for l in h.legs},
    )
    structs_df = structures_frame(all_hits)

    hits = detect_pod_shop(legs_df, structs_df)
    by_label = {h.label: h for h in hits}
    assert set(by_label) == {"3y2y/5y5y", "10y10y/20y20y", "6y2y/8y2y/10y2y Fly"}
    assert by_label["3y2y/5y5y"].clips == 2
    assert by_label["3y2y/5y5y"].dv01 == pytest.approx(120_000.0)
    assert "30.0..32.0bp" in by_label["3y2y/5y5y"].detail
    assert by_label["10y10y/20y20y"].dv01 == pytest.approx(90_000.0)
    assert by_label["6y2y/8y2y/10y2y Fly"].dv01 == pytest.approx(50_000.0)


def test_patterns_surfaced_in_daily_intraday_brief_and_manifest(tmp_path: Path) -> None:
    dv01 = StaticTenorDv01.from_yaml(default_dv01_path())
    store = tmp_path / "store"

    # Prior day D1: 1 clip of 6.6y 4.6500% so multi-day continuation fires on D2
    p_hit = build_hit(
        StructureType.OUTRIGHT,
        [
            make_leg(
                leg_key="PRIOR_66",
                execution_ts=_ts_est(D1, 11, 0),
                event_ts=_ts_est(D1, 11, 0),
                effective_date=date(2027, 3, 31),
                expiration_date=date(2033, 11, 15),
                tenor_years=6.6,
                tenor_label="6.6y",
                notional_mm=300.0,
                rate=4.6500,
                dv01=200_000.0,
                platform="BILT",
            )
        ],
        dv01,
    )
    _write_day(store, D1, [p_hit])

    # Today D2: 3 clips of 6.6y 4.6500% (08:30, 10:15, 11:30 ET) + 1 clip of 3y2y/5y5y at 11:45 ET
    wc_hits = [
        build_hit(
            StructureType.OUTRIGHT,
            [
                make_leg(
                    leg_key=f"WC66_{i}",
                    execution_ts=_ts_est(D2, hr, mn),
                    event_ts=_ts_est(D2, hr, mn),
                    effective_date=date(2027, 3, 31),
                    expiration_date=date(2033, 11, 15),
                    tenor_years=6.6,
                    tenor_label="6.6y",
                    notional_mm=300.0,
                    rate=4.6500,
                    dv01=200_000.0,
                    platform="BILT",
                )
            ],
            dv01,
        )
        for i, (hr, mn) in enumerate([(8, 30), (10, 15), (11, 30)], start=1)
    ]
    pod_hit = build_hit(
        StructureType.SPREAD,
        [
            make_leg(
                leg_key="POD_A",
                execution_ts=_ts_est(D2, 11, 45),
                event_ts=_ts_est(D2, 11, 45),
                effective_date=date(2029, 12, 17),
                expiration_date=date(2031, 12, 17),
                forward_start_years=3.0,
                tenor_years=2.0,
                tenor_label="2y",
                notional_mm=400.0,
                rate=4.20,
                dv01=80_000.0,
                package_indicator=True,
                package_id="pod-1",
                package_legs=2,
                platform="BILT",
            ),
            make_leg(
                leg_key="POD_B",
                execution_ts=_ts_est(D2, 11, 45),
                event_ts=_ts_est(D2, 11, 45),
                effective_date=date(2031, 12, 17),
                expiration_date=date(2036, 12, 17),
                forward_start_years=5.0,
                tenor_years=5.0,
                tenor_label="5y",
                notional_mm=180.0,
                rate=4.45,
                dv01=80_000.0,
                package_indicator=True,
                package_id="pod-1",
                package_legs=2,
                platform="BILT",
            ),
        ],
        dv01,
    )
    _write_day(store, D2, [*wc_hits, pod_hit])

    # 1. Manifest surfaces both patterns with multi-day context on West Coast
    m = build_manifest(store, D2, cutoff=200_000.0)
    pats = {p["pattern"]: p for p in m["patterns"]}
    assert set(pats) == {"west_coast", "pod_shop"}
    assert pats["west_coast"]["label"] == "6.6y 4.6500% (2027-03-31->2033-11-15)"
    assert pats["west_coast"]["multi_day_days"] == 2
    assert pats["west_coast"]["multi_day_dv01"] == pytest.approx(800_000.0)
    assert pats["pod_shop"]["label"] == "3y2y/5y5y"

    # 2. Daily EOD brief with --sides surfaces net bias and multi-day continuation
    sides = pd.DataFrame(
        [
            {"structure_key": wc_hits[0].structure_key, "side": "rec"},
            {"structure_key": wc_hits[1].structure_key, "side": "rec"},
            {"structure_key": wc_hits[2].structure_key, "side": "rec"},
            {"structure_key": pod_hit.structure_key, "side": "pay"},
        ]
    )
    daily_md = build_daily_brief(store, D2, cutoff=200_000.0, sides=sides)
    assert "### 3. Client Flow Patterns" in daily_md
    assert "West Coast (Repeat-Coupon Clips)" in daily_md
    assert "6.6y 4.6500% (2027-03-31->2033-11-15)" in daily_md
    assert "net -$600k Rec" in daily_md
    assert "cum $0.8M/2d" in daily_md
    assert "Pod Shop (Forward-Space Structures)" in daily_md
    assert "`3y2y/5y5y`" in daily_md
    assert "net +$80k Steepener" in daily_md

    # 3. Intraday brief as of 12:00 ET (last 2h = 10:00-12:00) calls out recent-window clips
    intra_md = build_intraday_brief(store, D2, as_of=time(12, 0), window_minutes=120, cutoff=200_000.0, sides=sides)
    assert "### Client Flow Patterns (Session to 12:00 ET)" in intra_md
    assert "2 in last 2h: $400k" in intra_md  # 10:15 and 11:30 clips in last 2h, out of 3 session clips
    assert "1 in last 2h: $80k" in intra_md
