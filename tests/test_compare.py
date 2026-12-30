from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from conftest import TS, make_leg
from flow_radar.cli import app
from flow_radar.compare import compare_structures, leg_mids, load_mids, tick_mids
from flow_radar.direction import BidOffer, add_sides, default_bid_offer_path
from flow_radar.dv01.static import StaticTenorDv01
from flow_radar.matchers.build import build_hit
from flow_radar.models import StructureType
from flow_radar.pipeline import default_dv01_path
from flow_radar.store import legs_frame, partition_date, structures_frame, write_partitions

DV01 = StaticTenorDv01.from_yaml(default_dv01_path())
WIDTHS = BidOffer.from_yaml(default_bid_offer_path())
CURVE = {2.0: 3.50, 5.0: 3.70, 10.0: 4.00, 30.0: 4.20}
OUTRIGHT, CURVE_T, FLY = StructureType.OUTRIGHT, StructureType.CURVE, StructureType.FLY


def ticks(*snapshots) -> pd.DataFrame:
    snapshots = snapshots or ((TS - timedelta(seconds=30), 0.0),)
    return pd.DataFrame(
        [{"ts": ts, "tenor_years": t, "mid_pct": m + shift} for ts, shift in snapshots for t, m in CURVE.items()]
    )


def leg(years: int, rate: float, **kw):
    return make_leg(**{
        "leg_key": f"L{years}", "tenor_years": float(years), "tenor_label": f"{years}y", "rate": rate,
        "expiration_date": date(2026 + years, 7, 23), "dv01": 100_000.0, **kw,
    })


def run(stype: StructureType, *legs, mids=None, spread_mids=None, **changes) -> pd.Series:
    hit = build_hit(stype, list(legs), DV01)
    lf = legs_frame(legs, {l.leg_key: hit.structure_key for l in legs})
    sf = structures_frame([hit]).assign(**changes)
    curve = tick_mids(ticks() if mids is None else mids)
    return add_sides(compare_structures(sf, lf, leg_mids(lf, curve), spread_mids=spread_mids), WIDTHS).iloc[0]


@pytest.mark.parametrize(
    "stype, legs, mid_level, edge, side, confidence",
    [
        (OUTRIGHT, [leg(10, 4.0005)], 4.00, 0.05, "pay", 1.0),    # at the offer
        (OUTRIGHT, [leg(10, 3.9995)], 4.00, -0.05, "rec", 1.0),   # at the bid
        (OUTRIGHT, [leg(10, 4.0003)], 4.00, 0.03, "pay", 0.6),
        (OUTRIGHT, [leg(10, 4.0030)], 4.00, 0.3, "pay", 1.0),       # through the offer
        (OUTRIGHT, [leg(10, 4.0002)], 4.00, 0.02, "unknown", 0.4),
        (OUTRIGHT, [leg(10, 4.00)], 4.00, 0.0, "unknown", 0.0),
        (CURVE_T, [leg(2, 3.50), leg(10, 4.0008)], 50.0, 0.08, "pay", 0.8),
        (CURVE_T, [leg(2, 3.501), leg(10, 4.00)], 50.0, -0.1, "rec", 1.0),
        (FLY, [leg(2, 3.50), leg(5, 3.7005), leg(10, 4.00)], -10.0, 0.1, "pay", 0.5),
    ],
)
def test_side_and_confidence_scale_from_mid_to_the_bid_or_offer(stype, legs, mid_level, edge, side, confidence) -> None:
    row = run(stype, *legs)
    assert row["mid_status"] == "ok" and row["mid_method"] == "quoted"
    assert row["mid_level"] == pytest.approx(mid_level)
    assert row["edge_bp"] == pytest.approx(edge, abs=1e-9)
    assert (row["side"], row["side_confidence"]) == (side, pytest.approx(confidence))
    assert row["side_reason"] == ("near_mid" if side == "unknown" else "ok")


def test_mid_is_the_last_tick_at_or_before_execution_never_later() -> None:
    mids = ticks((TS - timedelta(seconds=40), 1.0), (TS, 0.0), (TS + timedelta(milliseconds=1), -1.0))
    row = run(OUTRIGHT, leg(10, 4.0), mids=mids.sample(frac=1, random_state=1))
    assert row["mid_ts"] == TS
    assert row["edge_bp"] == pytest.approx(0.0)


def test_tenors_tick_independently() -> None:
    mids = pd.DataFrame(
        [(TS - timedelta(seconds=20), 2.0, 3.50), (TS - timedelta(seconds=5), 10.0, 4.00),
         (TS - timedelta(seconds=50), 10.0, 3.00)],
        columns=["ts", "tenor_years", "mid_pct"],
    )
    row = run(CURVE_T, leg(2, 3.50), leg(10, 4.0005), mids=mids)
    assert row["mid_level"] == pytest.approx(50.0)
    assert row["mid_age_s"] == 20  # the older of the two
    assert row["side"] == "pay"


def test_last_of_several_ticks_at_one_instant_stands() -> None:
    row = run(OUTRIGHT, leg(10, 4.0), mids=ticks((TS, 0.5), (TS, 0.0)))
    assert row["mid_level"] == pytest.approx(4.0)


@pytest.mark.parametrize("offset", [timedelta(seconds=-61), timedelta(seconds=1)])
def test_old_or_future_only_mid_is_stale(offset) -> None:
    row = run(OUTRIGHT, leg(10, 4.01), mids=ticks((TS + offset, 0.0)))
    assert (row["side"], row["side_reason"]) == ("unknown", "stale_mid")
    assert pd.isna(row["edge_bp"])


@pytest.mark.parametrize(
    "bad, reason",
    [
        (leg(10, 4.0, upfront_type="UFRO", upfront_amount=None), "no_level"),
        (leg(10, 4.0, upfront_type="UFRO", upfront_amount=1e5), "ambiguous_upfront"),
        (leg(10, 4.5, upfront_type="UFRO", upfront_amount=4e6, notional_capped=True), "capped_upfront"),
        (leg(10, 4.0, post_priced=True), "post_priced"),
        (leg(10, 4.0, forward_start_years=1.0, effective_date=date(2027, 7, 21)), "forward_start"),
        (leg(10, 4.0, effective_date=date(2025, 7, 23)), "seasoned"),
        (leg(40, 4.0), "outside_curve"),
        (leg(1, 4.0), "outside_curve"),
    ],
)
def test_what_a_spot_par_curve_cannot_mark_says_why(bad, reason) -> None:
    row = run(OUTRIGHT, bad)
    assert (row["side"], row["side_reason"], row["mid_status"]) == ("unknown", reason, reason)
    assert pd.isna(row["edge_bp"]) and pd.isna(row["side_confidence"])


def test_rolled_end_date_uses_the_quote_not_an_interpolated_point() -> None:
    for end in (date(2036, 7, 21), date(2036, 7, 26)):
        assert run(OUTRIGHT, leg(10, 4.0, expiration_date=end))["mid_level"] == 4.0
    assert run(OUTRIGHT, leg(30, 4.2, expiration_date=date(2056, 7, 26)))["mid_status"] == "ok"


def test_interpolated_mid_gives_an_edge_but_no_side() -> None:
    row = run(OUTRIGHT, leg(7, 3.83))
    assert row["mid_method"] == "interpolated"
    assert row["edge_bp"] == pytest.approx(1.0, abs=0.05)
    assert (row["side"], row["side_reason"]) == ("unknown", "interpolated_mid")
    assert run(CURVE_T, leg(5, 3.70), leg(7, 3.83))["side_reason"] == "interpolated_mid"


def test_edges_that_are_weak_evidence_get_no_side() -> None:
    assert run(OUTRIGHT, leg(10, 4.25))["side_reason"] == "off_market"
    assert run(OUTRIGHT, leg(10, 4.001, package_legs=1))["side_reason"] == "package_leg"
    # the package field sets the level within 0.5bp of the leg rates, which is wider than the bid/offer
    conflict = run(CURVE_T, leg(2, 3.50), leg(10, 4.00), level=50.3)
    assert conflict["edge_bp"] == pytest.approx(0.3) and conflict["leg_edge_bp"] == pytest.approx(0.0)
    assert conflict["side_reason"] == "level_conflict"


def test_headline_swap_spread_uses_spread_mids() -> None:
    l = leg(10, 4.0, package_spread=-39.4, package_spread_notation=4, package_legs=1)
    mids = tick_mids(
        pd.DataFrame({"ts": [TS], "tenor_years": [10.0], "mid_bp": [-39.44]}), value="mid_bp"
    )
    hl = {"spread_kind": "hl", "spread_ref": "10y HL"}
    row = run(StructureType.SPREAD, l, spread_mids=mids, **hl)
    assert row["edge_bp"] == pytest.approx(0.04)
    assert (row["side"], row["side_confidence"]) == ("pay", pytest.approx(0.8))
    assert run(StructureType.SPREAD, l, **hl)["side_reason"] == "needs_treasury_mid"
    mms = run(StructureType.SPREAD, l, spread_mids=mids, spread_kind="mms", spread_ref="10y MMS (Nov36)")
    assert mms["side_reason"] == "needs_treasury_mid"


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda d: d.drop(columns="mid_pct"), "missing required"),
        (lambda d: d.iloc[0:0], "no rows"),
        (lambda d: d.assign(ts=d["ts"].dt.tz_localize(None)), "time zone"),
        (lambda d: d.assign(ts="2026-07-21T14:30:00"), "time zone"),
        (lambda d: d.assign(mid_pct=d["mid_pct"] / 100), "decimals"),
        (lambda d: d.assign(mid_pct=d["mid_pct"] * 100_000), "basis points or finer"),
        (lambda d: d.assign(mid_pct=float("inf")), "unreadable"),
        (lambda d: d.assign(tenor_years=0), "positive"),
    ],
)
def test_bad_mids_are_refused(change, message) -> None:
    with pytest.raises(ValueError, match=message):
        tick_mids(change(ticks()))


def test_bad_bid_offer_config_is_refused(tmp_path: Path) -> None:
    good = dict(WIDTHS.mid_to_side_bp)
    with pytest.raises(ValueError, match="exactly"):
        BidOffer({"outright": 0.05}, 0.5, 2.0)
    with pytest.raises(ValueError, match="positive"):
        BidOffer({**good, "fly": 0.0}, 0.5, 2.0)
    with pytest.raises(ValueError, match="min_confidence"):
        BidOffer(good, 0.0, 2.0)
    path = tmp_path / "w.yaml"
    path.write_text("min_confidence: 0.5\n")
    with pytest.raises(ValueError, match="expected mid_to_side_bp"):
        BidOffer.from_yaml(path)


def test_compare_cli_feeds_the_brief(tmp_path: Path) -> None:
    store, l = tmp_path / "data", leg(10, 4.0004, dv01=300_000.0)
    hit = build_hit(OUTRIGHT, [l], DV01)
    for table, df in (("legs", legs_frame([l], {l.leg_key: hit.structure_key})), ("structures", structures_frame([hit]))):
        write_partitions(store, table, df, [TS.date()], df["execution_ts"].map(partition_date))
    mids_dir, out = tmp_path / "ticks", tmp_path / "sides.parquet"
    mids_dir.mkdir()
    ticks((TS - timedelta(seconds=30), 1.0)).to_parquet(mids_dir / "a.parquet", index=False)
    ticks((TS - timedelta(seconds=3), 0.0)).to_parquet(mids_dir / "b.parquet", index=False)
    args = ["compare", "--store", str(store), "--mids", str(mids_dir), "-o", str(out), "--date"]
    result = CliRunner().invoke(app, [*args, "2026-07-21"])
    assert result.exit_code == 0, result.output
    assert "Assigned a side to 1 of 1" in result.output
    brief = CliRunner().invoke(app, ["brief", "--date", "2026-07-21", "--store", str(store), "--sides", str(out)])
    assert brief.exit_code == 0, brief.output
    assert "| Paid | +0.040bp |" in brief.output
    assert CliRunner().invoke(app, [*args, "2026-07-20"]).exit_code == 1  # no partition
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError):
        load_mids(tmp_path / "empty")


def test_empty_day_gives_an_empty_table() -> None:
    legs = legs_frame([], {})
    out = add_sides(compare_structures(structures_frame([]), legs, leg_mids(legs, tick_mids(ticks()))), WIDTHS)
    assert out.empty and {"side", "edge_bp"} <= set(out.columns)


def test_shipped_distances_are_mid_to_one_side() -> None:
    assert dict(WIDTHS.mid_to_side_bp) == {"outright": 0.05, "spread": 0.05, "curve": 0.10, "fly": 0.20}


def test_a_pricing_service_can_supply_leg_mids_directly() -> None:
    legs = [leg(5, 3.70), leg(7, 3.8308)]
    hit = build_hit(CURVE_T, legs, DV01)
    supplied = pd.DataFrame(
        {"leg_key": ["L5", "L7"], "mid_pct": [3.70, 3.83], "mid_ts": [TS, TS],
         "mid_method": ["quoted"] * 2, "mid_status": ["ok"] * 2}
    )
    lf = legs_frame(legs, {l.leg_key: hit.structure_key for l in legs})
    row = add_sides(compare_structures(structures_frame([hit]), lf, supplied), WIDTHS).iloc[0]
    assert row["edge_bp"] == pytest.approx(0.08)
    assert (row["side"], row["side_confidence"]) == ("pay", pytest.approx(0.8))


def test_bootstrap_discount_curve_reprices_spot_and_flat_forwards() -> None:
    import numpy as np
    from flow_radar.compare import bootstrap_discount_curve

    # Flat 4% par curve -> every forward swap must equal 4.000000%
    tenors = np.array([1.0, 2.0, 5.0, 10.0, 30.0])
    flat = bootstrap_discount_curve(tenors, np.full_like(tenors, 4.0))
    for s, e in ((0.0, 2.0), (0.0, 10.0), (2.0, 5.0), (5.0, 10.0), (10.0, 30.0)):
        assert flat.forward_par_rate_pct(s, e) == pytest.approx(4.0, abs=1e-9)

    # Upward-sloping CURVE -> reprices every spot tenor exactly and yields steeper 5y5y forward
    sloped = bootstrap_discount_curve(np.array(list(CURVE)), np.array(list(CURVE.values())))
    for t, r in CURVE.items():
        assert sloped.forward_par_rate_pct(0.0, t) == pytest.approx(r, abs=1e-9)
    assert sloped.forward_par_rate_pct(5.0, 10.0) > CURVE[10.0]


def test_forward_quoted_outright_and_pod_curve_infer_side() -> None:
    import numpy as np
    from flow_radar.compare import bootstrap_discount_curve

    dc = bootstrap_discount_curve(np.array(list(CURVE)), np.array(list(CURVE.values())))
    f_2y3y = dc.forward_par_rate_pct(2.0, 5.0)
    f_5y5y = dc.forward_par_rate_pct(5.0, 10.0)

    # 1. Forward-quoted 5y5y outright trading +0.04bp above bootstrapped mid -> pay (conf 0.8)
    l_5y5y = make_leg(
        leg_key="F5Y5Y", forward_start_years=5.0, tenor_years=5.0, tenor_label="5y",
        effective_date=date(2031, 7, 21), expiration_date=date(2036, 7, 21),
        rate=f_5y5y + 0.0004, dv01=100_000.0,
    )
    row = run(OUTRIGHT, l_5y5y)
    assert row["mid_status"] == "ok"
    assert row["mid_method"] == "forward_quoted"
    assert row["mid_level"] == pytest.approx(f_5y5y, abs=1e-9)
    assert row["edge_bp"] == pytest.approx(0.04, abs=1e-6)
    assert (row["side"], row["side_confidence"]) == ("pay", pytest.approx(0.8))

    # 2. Pod Shop staggered forward curve (2y3y / 5y5y) trading -0.10bp flatter -> rec (conf 1.0)
    l_a = make_leg(
        leg_key="PA", forward_start_years=2.0, tenor_years=3.0, tenor_label="3y",
        effective_date=date(2028, 7, 21), expiration_date=date(2031, 7, 21),
        rate=f_2y3y + 0.0010, dv01=100_000.0, package_indicator=True, package_id="p1", package_legs=2,
    )
    l_b = make_leg(
        leg_key="PB", forward_start_years=5.0, tenor_years=5.0, tenor_label="5y",
        effective_date=date(2031, 7, 21), expiration_date=date(2036, 7, 21),
        rate=f_5y5y, dv01=100_000.0, package_indicator=True, package_id="p1", package_legs=2,
    )
    pod_row = run(CURVE_T, l_a, l_b)
    assert pod_row["mid_method"] == "forward_quoted"
    assert pod_row["edge_bp"] == pytest.approx(-0.10, abs=1e-6)
    assert (pod_row["side"], pod_row["side_confidence"]) == ("rec", pytest.approx(1.0))

    # 3. Forward-interpolated 3y5y (neither 3y nor 8y quoted) -> computes edge, side_reason=interpolated_mid
    l_interp = make_leg(
        leg_key="F3Y5Y", forward_start_years=3.0, tenor_years=5.0, tenor_label="5y",
        effective_date=date(2029, 7, 21), expiration_date=date(2034, 7, 21),
        rate=dc.forward_par_rate_pct(3.0, 8.0) + 0.0005, dv01=100_000.0,
    )
    irow = run(OUTRIGHT, l_interp)
    assert irow["mid_status"] == "ok" and irow["mid_method"] == "forward_interpolated"
    assert irow["edge_bp"] == pytest.approx(0.05, abs=0.01)
    assert (irow["side"], irow["side_reason"]) == ("unknown", "interpolated_mid")

    # 4. Stale 5y tick makes 5y5y stale_mid (never silently interpolates across a stale quoted node)
    stale_5y = ticks((TS - timedelta(seconds=10), 0.0))
    stale_5y.loc[stale_5y["tenor_years"] == 5.0, "ts"] = TS - timedelta(seconds=120)
    assert run(OUTRIGHT, l_5y5y, mids=stale_5y)["side_reason"] == "stale_mid"


def test_unambiguous_ufro_recovers_par_level_and_side_for_outright_and_curve() -> None:
    import numpy as np
    from flow_radar.compare import bootstrap_discount_curve

    dc = bootstrap_discount_curve(np.array(list(CURVE)), np.array(list(CURVE.values())))
    ann10 = dc.annuity(0.0, 10.0)
    ann5 = dc.annuity(0.0, 5.0)

    # 1. Spot 10y UFRO with coupon 3.50% (50bp below 4.00% mid), traded at 4.0005% (+0.05bp offer)
    # Upfront = |3.50% - 4.0005%| * $100M * ann10
    upfront10 = (0.040005 - 0.0350) * 100_000_000.0 * ann10
    l_ufro = leg(10, 3.50, notional_mm=100.0, upfront_type="UFRO", upfront_amount=upfront10)
    row = run(OUTRIGHT, l_ufro)
    assert row["mid_status"] == "ok"
    assert row["level"] == pytest.approx(4.0005, abs=1e-6)
    assert row["edge_bp"] == pytest.approx(0.05, abs=1e-5)
    assert (row["side"], row["side_confidence"]) == ("pay", pytest.approx(1.0))

    # 2. Curve 5s10s where both legs carry UFRO (5y traded at 3.7000%, 10y traded at 3.9990% -> -0.10bp rec)
    upfront5 = (0.0420 - 0.0370) * 200_000_000.0 * ann5
    upfront10_rec = (0.039990 - 0.0350) * 100_000_000.0 * ann10
    l5 = leg(5, 4.20, notional_mm=200.0, upfront_type="UFRO", upfront_amount=upfront5,
             package_indicator=True, package_id="uc1", package_legs=2)
    l10 = leg(10, 3.50, notional_mm=100.0, upfront_type="UFRO", upfront_amount=upfront10_rec,
              package_indicator=True, package_id="uc1", package_legs=2)
    crow = run(CURVE_T, l5, l10)
    assert crow["mid_status"] == "ok"
    assert crow["edge_bp"] == pytest.approx(-0.10, abs=1e-4)
    assert (crow["side"], crow["side_confidence"]) == ("rec", pytest.approx(1.0))

    # 3. Opting out via recover_upfronts=False returns no_level
    hit = build_hit(OUTRIGHT, [l_ufro], DV01)
    lf = legs_frame([l_ufro], {l_ufro.leg_key: hit.structure_key})
    sf = structures_frame([hit])
    cmp = compare_structures(sf, lf, leg_mids(lf, tick_mids(ticks())), recover_upfronts=False)
    assert cmp.iloc[0]["mid_status"] == "no_level"

