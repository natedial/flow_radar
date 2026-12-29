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
        pod_3y2y_hits.append(build_hit(StructureType.CURVE, [l1, l2], dv01))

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
    pod_long_hit = build_hit(StructureType.CURVE, [l_10y10y, l_20y20y], dv01)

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
        StructureType.CURVE,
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
        StructureType.CURVE,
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


def _pack_hits(hits: list) -> tuple[pd.DataFrame, pd.DataFrame]:
    legs_df = legs_frame(
        [l for h in hits for l in h.legs],
        {l.leg_key: h.structure_key for h in hits for l in h.legs},
    )
    return legs_df, structures_frame(hits)


def test_west_coast_excludes_package_legs_and_spread_candidates() -> None:
    dv01 = StaticTenorDv01.from_yaml(default_dv01_path())

    # 1. Unmatched legs from multi-leg SDR packages -> must be EXCLUDED
    pkg_hits = [
        build_hit(
            StructureType.OUTRIGHT,
            [
                make_leg(
                    leg_key=f"PKG_{i}",
                    execution_ts=_ts_est(D2, 10 + i, 0),
                    event_ts=_ts_est(D2, 10 + i, 0),
                    effective_date=date(2027, 3, 17),
                    expiration_date=date(2047, 3, 17),
                    tenor_years=20.0,
                    tenor_label="20y",
                    notional_mm=250.0,
                    rate=4.87,
                    dv01=340_000.0,
                    upfront_type="UFRO",
                    upfront_amount=6_000_000.0 + i * 500_000.0,
                    package_indicator=True,
                    package_id=f"pkg-roll-{i}",
                    package_legs=10,
                    platform="TWSF",
                )
            ],
            dv01,
        )
        for i in range(1, 4)
    ]

    # 2. Unflagged candidate_invoice & candidate_mms outrights -> must be EXCLUDED
    from flow_radar.treasury import TreasuryCalendar, TreasurySecurity

    cal = TreasuryCalendar(
        [
            TreasurySecurity(
                cusip="912828TY7",
                security_type="Note",
                original_term="10-Year",
                tenor_label="10y",
                issue_date=date(2023, 11, 15),
                maturity_date=date(2033, 11, 15),
                coupon_pct=4.5,
            ),
            TreasurySecurity(
                cusip="912828OTR",
                security_type="Note",
                original_term="10-Year",
                tenor_label="10y",
                issue_date=date(2026, 11, 15),
                maturity_date=date(2036, 11, 15),
                coupon_pct=4.375,
            ),
        ]
    )
    cand_inv_hits = [
        build_hit(
            StructureType.OUTRIGHT,
            [
                make_leg(
                    leg_key=f"CINV_{i}",
                    execution_ts=_ts_est(D2, 9 + i, 0),
                    event_ts=_ts_est(D2, 9 + i, 0),
                    effective_date=date(2027, 3, 31),
                    expiration_date=date(2033, 11, 15),
                    forward_start_years=0.29,
                    tenor_years=6.6,
                    tenor_label="6.6y",
                    notional_mm=400.0,
                    rate=4.65,
                    dv01=230_000.0,
                    upfront_type="UFRO",
                    upfront_amount=5_500_000.0 + i * 250_000.0,
                    platform="TWSF",
                )
            ],
            dv01,
            treasury=cal,
        )
        for i in range(1, 4)
    ]
    cand_mms_hits = [
        build_hit(
            StructureType.OUTRIGHT,
            [
                make_leg(
                    leg_key=f"CMMS_{i}",
                    execution_ts=_ts_est(D2, 12 + i, 0),
                    event_ts=_ts_est(D2, 12 + i, 0),
                    effective_date=date(2026, 12, 17),
                    expiration_date=date(2036, 11, 15),
                    forward_start_years=0.0,
                    tenor_years=9.9,
                    tenor_label="9.9y",
                    notional_mm=300.0,
                    rate=4.5125,
                    dv01=250_000.0,
                    upfront_type="UFRO",
                    upfront_amount=1_000_000.0 + i * 150_000.0,
                    platform="TWSF",
                )
            ],
            dv01,
            treasury=cal,
        )
        for i in range(1, 4)
    ]
    assert all(h.spread_kind == "candidate_invoice" for h in cand_inv_hits)
    assert all(h.spread_kind == "candidate_mms" for h in cand_mms_hits)

    legs_df, structs_df = _pack_hits([*pkg_hits, *cand_inv_hits, *cand_mms_hits])
    assert detect_west_coast(legs_df, structs_df) == []


def test_west_coast_wave_collapsing_and_hybrid_ufro_bar() -> None:
    dv01 = StaticTenorDv01.from_yaml(default_dv01_path())

    # 1. Single-burst bilateral allocation (6 clips over 5 min + 1 tiny stray clip 1h later) -> EXCLUDED
    burst_hits = [
        build_hit(
            StructureType.OUTRIGHT,
            [
                make_leg(
                    leg_key=f"BURST_{i}",
                    execution_ts=_ts_est(D2, 10, i),
                    event_ts=_ts_est(D2, 10, i),
                    effective_date=date(2027, 2, 17),
                    expiration_date=date(2057, 2, 17),
                    tenor_years=30.0,
                    tenor_label="30y",
                    notional_mm=150.0,
                    rate=4.6340,
                    dv01=250_000.0,
                    platform="BILT",
                )
            ],
            dv01,
        )
        for i in range(6)
    ]
    burst_stray = build_hit(
        StructureType.OUTRIGHT,
        [
            make_leg(
                leg_key="BURST_STRAY",
                execution_ts=_ts_est(D2, 11, 30),
                event_ts=_ts_est(D2, 11, 30),
                effective_date=date(2027, 2, 17),
                expiration_date=date(2057, 2, 17),
                tenor_years=30.0,
                tenor_label="30y",
                notional_mm=5.0,
                rate=4.6340,
                dv01=8_500.0,
                platform="BILT",
            )
        ],
        dv01,
    )

    # 2. Two-wave par-rate (no-UFRO) coincidence 30m apart -> EXCLUDED (needs >= 3 waves)
    par_two_hits = [
        build_hit(
            StructureType.OUTRIGHT,
            [
                make_leg(
                    leg_key=f"PAR2_{i}",
                    execution_ts=_ts_est(D2, 11, 30 * i),
                    event_ts=_ts_est(D2, 11, 30 * i),
                    effective_date=date(2026, 12, 17),
                    expiration_date=date(2036, 12, 17),
                    tenor_years=10.0,
                    tenor_label="10y",
                    notional_mm=250.0,
                    rate=4.8400,
                    dv01=212_000.0,
                    platform="BILT",
                )
            ],
            dv01,
        )
        for i in range(2)
    ]

    # 3. Three-wave par-rate (no-UFRO) sustained repeat -> FIRES under hybrid rule
    par_three_hits = [
        build_hit(
            StructureType.OUTRIGHT,
            [
                make_leg(
                    leg_key=f"PAR3_{i}",
                    execution_ts=_ts_est(D2, 9 + i, 0),
                    event_ts=_ts_est(D2, 9 + i, 0),
                    effective_date=date(2027, 1, 13),
                    expiration_date=date(2037, 1, 13),
                    tenor_years=10.0,
                    tenor_label="10y",
                    notional_mm=200.0,
                    rate=4.4710,
                    dv01=170_000.0,
                    platform="BILT",
                )
            ],
            dv01,
        )
        for i in range(3)
    ]

    # 4. Two-wave UFRO with DISTINCT upfront amounts (10m apart) -> FIRES
    ufro_two_distinct = [
        build_hit(
            StructureType.OUTRIGHT,
            [
                make_leg(
                    leg_key=f"UFRO_OK_{i}",
                    execution_ts=_ts_est(D2, 13, 10 * i),
                    event_ts=_ts_est(D2, 13, 10 * i),
                    effective_date=date(2026, 11, 25),
                    expiration_date=date(2036, 11, 25),
                    tenor_years=10.0,
                    tenor_label="10y",
                    notional_mm=250.0,
                    rate=4.7250,
                    dv01=212_000.0,
                    upfront_type="UFRO",
                    upfront_amount=4_789_729.19 if i == 0 else 4_812_500.00,
                    platform="TWSF",
                )
            ],
            dv01,
        )
        for i in range(2)
    ]

    # 5. Two-wave UFRO with IDENTICAL upfront amounts (clearing/novation pair) -> EXCLUDED
    ufro_two_identical = [
        build_hit(
            StructureType.OUTRIGHT,
            [
                make_leg(
                    leg_key=f"UFRO_DUP_{i}",
                    execution_ts=_ts_est(D2, 10 + 2 * i, 7),
                    event_ts=_ts_est(D2, 10 + 2 * i, 7),
                    effective_date=date(2025, 3, 14),
                    expiration_date=date(2034, 3, 14),
                    tenor_years=7.2,
                    tenor_label="7.2y",
                    notional_mm=470.0,
                    rate=3.5650,
                    dv01=296_000.0,
                    upfront_type="UFRO",
                    upfront_amount=26_696_000.0,
                    platform="BILT",
                )
            ],
            dv01,
        )
        for i in range(2)
    ]

    legs_df, structs_df = _pack_hits(
        [*burst_hits, burst_stray, *par_two_hits, *par_three_hits, *ufro_two_distinct, *ufro_two_identical]
    )
    hits = detect_west_coast(legs_df, structs_df)
    by_label = {h.label: h for h in hits}
    assert set(by_label) == {
        "10y 4.4710% (2027-01-13->2037-01-13)",
        "10y 4.7250% (2026-11-25->2036-11-25)",
    }
    assert "3 waves" in by_label["10y 4.4710% (2027-01-13->2037-01-13)"].detail
    assert "2 waves" in by_label["10y 4.7250% (2026-11-25->2036-11-25)"].detail


def test_west_coast_excludes_same_day_etrm_but_keeps_later_day_etrm_and_filters_history() -> None:
    dv01 = StaticTenorDv01.from_yaml(default_dv01_path())

    # 1. Same-day ETRM rebook: clip 1 terminated same NY day -> only 1 leg remains -> EXCLUDED
    same_day_etrm_hits = [
        build_hit(
            StructureType.OUTRIGHT,
            [
                make_leg(
                    leg_key="ETRM_SAME_1",
                    execution_ts=_ts_est(D2, 11, 1),
                    event_ts=_ts_est(D2, 11, 1),
                    terminated_ts=_ts_est(D2, 11, 12),
                    termination_event="ETRM",
                    effective_date=date(2026, 12, 17),
                    expiration_date=date(2046, 12, 17),
                    tenor_years=20.0,
                    tenor_label="20y",
                    notional_mm=150.0,
                    rate=5.0590,
                    dv01=210_000.0,
                    upfront_type="UFRO",
                    upfront_amount=1_000_000.0,
                    platform="BILT",
                )
            ],
            dv01,
        ),
        build_hit(
            StructureType.OUTRIGHT,
            [
                make_leg(
                    leg_key="ETRM_SAME_2",
                    execution_ts=_ts_est(D2, 11, 12),
                    event_ts=_ts_est(D2, 11, 12),
                    effective_date=date(2026, 12, 17),
                    expiration_date=date(2046, 12, 17),
                    tenor_years=20.0,
                    tenor_label="20y",
                    notional_mm=150.0,
                    rate=5.0590,
                    dv01=210_000.0,
                    upfront_type="UFRO",
                    upfront_amount=1_050_000.0,
                    platform="BILT",
                )
            ],
            dv01,
        ),
    ]

    # 2. Later-day ETRM (unwound on a subsequent day): still counts on execution day -> FIRES
    later_day_etrm_hits = [
        build_hit(
            StructureType.OUTRIGHT,
            [
                make_leg(
                    leg_key="ETRM_LATER_1",
                    execution_ts=_ts_est(D2, 14, 0),
                    event_ts=_ts_est(D2, 14, 0),
                    terminated_ts=_ts_est(date(2026, 12, 16), 9, 0),
                    termination_event="ETRM",
                    effective_date=date(2026, 12, 11),
                    expiration_date=date(2036, 12, 11),
                    tenor_years=10.0,
                    tenor_label="10y",
                    notional_mm=250.0,
                    rate=4.4670,
                    dv01=212_000.0,
                    upfront_type="UFRO",
                    upfront_amount=450_000.0,
                    platform="TWSF",
                )
            ],
            dv01,
        ),
        build_hit(
            StructureType.OUTRIGHT,
            [
                make_leg(
                    leg_key="ETRM_LATER_2",
                    execution_ts=_ts_est(D2, 14, 15),
                    event_ts=_ts_est(D2, 14, 15),
                    effective_date=date(2026, 12, 11),
                    expiration_date=date(2036, 12, 11),
                    tenor_years=10.0,
                    tenor_label="10y",
                    notional_mm=250.0,
                    rate=4.4670,
                    dv01=212_000.0,
                    upfront_type="UFRO",
                    upfront_amount=495_000.0,
                    platform="TWSF",
                )
            ],
            dv01,
        ),
    ]

    # Prior day D1 has one package leg on the same coupon -> must NOT inflate multi-day history
    prior_pkg = build_hit(
        StructureType.OUTRIGHT,
        [
            make_leg(
                leg_key="PRIOR_PKG",
                execution_ts=_ts_est(D1, 10, 0),
                event_ts=_ts_est(D1, 10, 0),
                effective_date=date(2026, 12, 11),
                expiration_date=date(2036, 12, 11),
                tenor_years=10.0,
                tenor_label="10y",
                notional_mm=300.0,
                rate=4.4670,
                dv01=255_000.0,
                upfront_type="UFRO",
                upfront_amount=400_000.0,
                package_indicator=True,
                package_id="pkg-prior",
                package_legs=6,
                platform="TWSF",
            )
        ],
        dv01,
    )
    prior_legs, prior_structs = _pack_hits([prior_pkg])
    legs_df, structs_df = _pack_hits([*same_day_etrm_hits, *later_day_etrm_hits])

    hits = detect_west_coast(legs_df, structs_df, prior_days=[(prior_legs, prior_structs)])
    assert len(hits) == 1
    assert hits[0].label == "10y 4.4670% (2026-12-11->2036-12-11)"
    assert hits[0].multi_day_days == 1
    assert hits[0].multi_day_dv01 is None

