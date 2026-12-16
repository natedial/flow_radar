from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import httpx
import pytest

from conftest import FIXTURE_CSV, make_leg, write_zip
from flow_radar.manifest import TENOR_POINTS, build_manifest, manifest_path, tenor_point, write_manifest
from flow_radar.pipeline import build_window
from flow_radar.store import legs_frame, partition_date, read_partition, structures_frame, write_partitions

D21, D22 = date(2026, 7, 21), date(2026, 7, 22)


def _offline() -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(404)))


@pytest.fixture
def fixture_store(tmp_path: Path) -> Path:
    cache, store = tmp_path / "cache", tmp_path / "data"
    write_zip(cache, D22, FIXTURE_CSV.read_bytes())
    build_window(D22, store_root=store, lookback=1, cache_dir=cache, client=_offline())
    return store


def _legs_only_store(tmp_path: Path, legs) -> Path:
    store = tmp_path / "data"
    lf = legs_frame(legs, {})
    write_partitions(store, "legs", lf, [D21], lf["execution_ts"].map(partition_date))  # make_leg trades on 07-21
    sf = structures_frame([])
    write_partitions(store, "structures", sf, [D21], sf["execution_ts"].map(partition_date))
    return store


def _point(manifest: dict, tenor: str) -> dict:
    (point,) = [p for p in manifest["risk_by_tenor"]["points"] if p["tenor"] == tenor]
    return point


def test_tenor_grid() -> None:
    assert TENOR_POINTS[0] == "<1y" and TENOR_POINTS[-1] == "50y"
    assert tenor_point(0.5) == "<1y"
    assert tenor_point(6.0) == "6y"
    assert tenor_point(7.3) == "7y"
    assert tenor_point(11.0) == "10y"  # ties go to the shorter point
    assert tenor_point(13.4) == "12y"
    assert tenor_point(13.6) == "15y"
    assert tenor_point(60.0) == "50y"


def test_manifest_from_fixture_store(fixture_store: Path) -> None:
    m = build_manifest(fixture_store, D22, cutoff=10_000)
    assert m["schema_version"] == 1
    assert m["date"] == "2026-07-22"
    assert m["meaningful_cutoff_usd"] == 10_000

    rows = m["meaningful_structures"]
    assert rows, "fixture has structures over $10k/bp"
    dv01s = [r["dv01"] for r in rows]
    assert dv01s == sorted(dv01s, reverse=True) and min(dv01s) >= 10_000
    assert "5y10y30y Fly 56mm -4.3" in {r["label"] for r in rows}
    stored = set(read_partition(fixture_store, "structures", D22)["structure_key"])
    assert {r["structure_key"] for r in rows} <= stored
    assert {"label", "structure_type", "tenors", "size_mm", "dv01", "level", "level_source",
            "confidence", "execution_ts", "structure_key", "upfront_legs"} <= set(rows[0])

    risk = m["risk_by_tenor"]
    assert risk["dates"] == ["2026-07-16", "2026-07-17", "2026-07-20", "2026-07-21", "2026-07-22"]
    legs = read_partition(fixture_store, "legs", D22)
    counted = legs[(legs["status"] == "active") & ~(legs["package_legs"].fillna(0) > 20)]
    assert sum(p["dv01"][-1] for p in risk["points"]) == pytest.approx(counted["dv01"].sum())
    assert sum(p["legs"][-1] for p in risk["points"]) == len(counted)
    # earlier days have no partition in a one-day store: unknown, not zero
    assert all(p["dv01"][0] is None for p in risk["points"])
    for p in risk["points"]:
        assert p["meaningful_dv01"][-1] <= p["dv01"][-1] + 1e-6

    assert m["counts"]["structures"]["fly"] >= 1
    assert sum(m["counts"]["level_sources"].values()) == sum(m["counts"]["structures"].values())
    assert isinstance(m["patterns"], list)


def test_forward_start_lands_at_its_end_date(tmp_path: Path) -> None:
    fwd = make_leg(leg_key="F", tenor_years=5.0, tenor_label="5y", forward_start_years=1.0, dv01=43_500.0)
    m = build_manifest(_legs_only_store(tmp_path, [fwd]), D21, cutoff=200_000)
    assert _point(m, "6y")["dv01"][-1] == pytest.approx(43_500.0)
    assert _point(m, "5y")["dv01"][-1] == 0


def test_compressions_and_cancelled_left_out_and_counted(tmp_path: Path) -> None:
    legs = [
        make_leg(leg_key="A", dv01=8_500.0),
        make_leg(leg_key="C", dv01=8_500.0, status="cancelled"),
        *[make_leg(leg_key=f"K{i}", dv01=1_000.0, package_key="pkg:x", package_legs=21) for i in range(21)],
    ]
    m = build_manifest(_legs_only_store(tmp_path, legs), D21, cutoff=200_000)
    assert _point(m, "10y")["dv01"][-1] == pytest.approx(8_500.0)
    assert m["counts"]["excluded"] == {"compression_legs": 21, "cancelled_legs": 1}


def test_write_manifest_is_json_at_its_path(tmp_path: Path, fixture_store: Path) -> None:
    m = build_manifest(fixture_store, D22, cutoff=200_000)
    path = write_manifest(fixture_store, D22, m)
    assert path == manifest_path(fixture_store, D22) == fixture_store / "manifest" / "date=2026-07-22.json"
    assert json.loads(path.read_text()) == m


def test_cli_manifest_rebuilds_from_store(fixture_store: Path) -> None:
    from typer.testing import CliRunner

    from flow_radar.cli import app

    manifest_path(fixture_store, D22).unlink()
    result = CliRunner().invoke(app, ["manifest", "--date", "2026-07-22", "--store", str(fixture_store)])
    assert result.exit_code == 0, result.output
    assert json.loads(manifest_path(fixture_store, D22).read_text())["date"] == "2026-07-22"
    assert "meaningful" in result.output


def test_cli_manifest_missing_partition_exits_cleanly(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from flow_radar.cli import app

    result = CliRunner().invoke(app, ["manifest", "--date", "2026-07-22", "--store", str(tmp_path)])
    assert result.exit_code == 1
    assert "No store partition for 2026-07-22" in result.output


def _store_with_spreads(tmp_path: Path) -> Path:
    from flow_radar.dv01.static import StaticTenorDv01
    from flow_radar.matchers.build import build_hit
    from flow_radar.models import StructureType
    from flow_radar.pipeline import default_dv01_path

    dv01 = StaticTenorDv01.from_yaml(default_dv01_path())

    def leg(key: str, years: float, label: str) -> object:
        return make_leg(leg_key=key, tenor_years=years, tenor_label=label, notional_mm=250,
                        dv01=dv01.leg_dv01(250_000_000, years))

    roll = build_hit(StructureType.SPREAD, [leg("R1", 29.8, "29.8y"), leg("R2", 30.0, "30y")], dv01)
    short_curve = build_hit(StructureType.SPREAD, [leg("S1", 2.0, "2y"), leg("S2", 3.0, "3y")], dv01)
    curve = build_hit(StructureType.SPREAD, [leg("C1", 2.0, "2y"), leg("C2", 10.0, "10y")], dv01)
    hits = [roll, short_curve, curve]
    legs = [l for h in hits for l in h.legs]
    store = tmp_path / "data"
    lf = legs_frame(legs, {l.leg_key: h.structure_key for h in hits for l in h.legs})
    write_partitions(store, "legs", lf, [D21], lf["execution_ts"].map(partition_date))
    sf = structures_frame(hits)
    write_partitions(store, "structures", sf, [D21], sf["execution_ts"].map(partition_date))
    return store




def test_roll_spread_tagged_in_structures_tenor_totals_and_counts(tmp_path: Path) -> None:
    m = build_manifest(_store_with_spreads(tmp_path), D21, cutoff=1_000)
    by_label = {r["label"].split()[0]: r for r in m["meaningful_structures"]}
    assert by_label["29.8s30s"]["roll"] is True
    assert by_label["2s3s"]["roll"] is False
    assert by_label["2s10s"]["roll"] is False
    thirty = _point(m, "30y")
    assert thirty["roll_dv01"][-1] == pytest.approx(thirty["dv01"][-1])  # both roll legs land at 30y
    assert _point(m, "10y")["roll_dv01"][-1] == 0
    assert _point(m, "3y")["roll_dv01"][-1] == 0
    assert m["counts"]["rolls"] == 1


def _store_with_outrights(tmp_path: Path, legs) -> Path:
    from flow_radar.dv01.static import StaticTenorDv01
    from flow_radar.matchers.build import build_hit
    from flow_radar.models import StructureType
    from flow_radar.pipeline import default_dv01_path

    dv01 = StaticTenorDv01.from_yaml(default_dv01_path())
    hits = [build_hit(StructureType.OUTRIGHT, [leg], dv01) for leg in legs]
    store = tmp_path / "data"
    lf = legs_frame(legs, {h.legs[0].leg_key: h.structure_key for h in hits})
    write_partitions(store, "legs", lf, [D21], lf["execution_ts"].map(partition_date))
    sf = structures_frame(hits)
    write_partitions(store, "structures", sf, [D21], sf["execution_ts"].map(partition_date))
    return store


def test_same_maturity_two_leg_package_tagged_as_switch(tmp_path: Path) -> None:
    def leg(key: str, rate: float, notional_mm: float, package_id) -> object:
        return make_leg(leg_key=key, rate=rate, notional_mm=notional_mm, package_id=package_id,
                        package_legs=None if package_id is None else 2,
                        package_indicator=package_id is not None, upfront_type="UFRO",
                        dv01=notional_mm * 850.0)

    legs = [
        leg("S1", 4.61, 250, "A"), leg("S2", 4.92, 250, "A"),  # coupon switch: same dates, same size
        leg("T1", 4.50, 250, "B"), leg("T2", 4.80, 250, "B"),  # another switch in the same second
        leg("U1", 4.10, 250, "C"), leg("U2", 4.30, 100, "C"),  # same dates, different size: real risk
        leg("O", 4.00, 250, None),                              # plain outright
    ]
    m = build_manifest(_store_with_outrights(tmp_path, legs), D21, cutoff=1_000)
    assert all(r["roll"] is False for r in m["meaningful_structures"])
    assert sum(r["switch"] for r in m["meaningful_structures"]) == 4
    assert m["counts"]["switches"] == 2
    ten = _point(m, "10y")
    assert ten["switch_dv01"][-1] == pytest.approx(4 * 250 * 850.0)
    assert ten["dv01"][-1] == pytest.approx((250 * 6 + 100) * 850.0)


def test_switches_found_in_partitions_written_before_package_id(tmp_path: Path) -> None:
    from flow_radar.manifest import switch_keys

    legs = [make_leg(leg_key=k, rate=r, package_legs=2, package_id="A", dv01=85_000.0) for k, r in (("S1", 4.6), ("S2", 4.9))]
    store = _store_with_outrights(tmp_path, legs)
    old = read_partition(store, "legs", D21).drop(columns="package_id")
    assert len(switch_keys(old)) == 2


def test_switch_allows_cftc_notional_rounding(tmp_path: Path) -> None:
    # 30y CCP switch with 130mm vs 120mm (8% rounding difference <= 15% tol) -> tagged as switch
    legs = [
        make_leg(leg_key="R1", tenor_label="30y", tenor_years=30.0, notional_mm=130, rate=4.672,
                 package_legs=2, package_id="pkg-ccp", dv01=221_000.0),
        make_leg(leg_key="R2", tenor_label="30y", tenor_years=30.0, notional_mm=120, rate=4.690,
                 package_legs=2, package_id="pkg-ccp", dv01=204_000.0),
    ]
    m = build_manifest(_store_with_outrights(tmp_path, legs), D21, cutoff=1_000)
    assert m["counts"]["switches"] == 1
    assert all(r["switch"] is True for r in m["meaningful_structures"])


def test_split_fill_swap_spread_is_not_tagged_as_switch(tmp_path: Path) -> None:
    # Two 50mm 10y fills at the exact same rate with -39bp swap spread -> split-fill swap spread, NOT a switch
    legs = [
        make_leg(leg_key="F1", tenor_label="10y", tenor_years=10.0, notional_mm=50, rate=4.586,
                 package_legs=2, package_id="pkg-fill", package_spread=-0.0039, package_spread_notation=3, dv01=42_500.0),
        make_leg(leg_key="F2", tenor_label="10y", tenor_years=10.0, notional_mm=50, rate=4.586,
                 package_legs=2, package_id="pkg-fill", package_spread=-0.0039, package_spread_notation=3, dv01=42_500.0),
    ]
    m = build_manifest(_store_with_outrights(tmp_path, legs), D21, cutoff=1_000)
    assert m["counts"]["switches"] == 0
    assert all(r["switch"] is False for r in m["meaningful_structures"])


def test_swap_spread_and_capped_surfaced_in_manifest(tmp_path: Path) -> None:
    legs = [
        make_leg(
            leg_key="SS1", tenor_label="10y", tenor_years=10.0, notional_mm=470, notional_capped=True,
            rate=4.586, dv01=399_500.0, package_indicator=True, package_legs=1, package_id="pkg-ss1",
            package_spread=-0.0039, package_spread_notation=3,
        ),
        make_leg(
            leg_key="PLAIN", tenor_label="10y", tenor_years=10.0, notional_mm=250, notional_capped=False,
            rate=4.60, dv01=212_500.0,
        ),
    ]
    m = build_manifest(_store_with_outrights(tmp_path, legs), D21, cutoff=200_000)
    by_size = {r["size_mm"]: r for r in m["meaningful_structures"]}
    assert by_size[470.0]["swap_spread"] is True
    assert by_size[470.0]["capped"] is True
    assert by_size[250.0]["swap_spread"] is False
    assert by_size[250.0]["capped"] is False

    ten = _point(m, "10y")
    assert ten["swap_spread_dv01"][-1] == pytest.approx(399_500.0)
    assert ten["dv01"][-1] == pytest.approx(399_500.0 + 212_500.0)
    assert m["counts"]["swap_spreads"] == 1
    assert m["counts"]["capped"] == 1


def test_semiannual_imm_roll_tagged_in_manifest(tmp_path: Path) -> None:
    from flow_radar.dv01.static import StaticTenorDv01
    from flow_radar.matchers.build import build_hit
    from flow_radar.models import StructureType
    from flow_radar.pipeline import default_dv01_path

    dv01 = StaticTenorDv01.from_yaml(default_dv01_path())
    dec = make_leg(leg_key="D10", tenor_years=10.0, tenor_label="10y", forward_start_years=0.05,
                   effective_date=date(2026, 12, 16), expiration_date=date(2036, 12, 16),
                   notional_mm=470, dv01=399_000.0)
    jun = make_leg(leg_key="J10", tenor_years=10.0, tenor_label="10y", forward_start_years=0.55,
                   effective_date=date(2027, 6, 16), expiration_date=date(2037, 6, 16),
                   notional_mm=470, dv01=395_000.0)
    hit = build_hit(StructureType.SPREAD, [dec, jun], dv01)
    store = tmp_path / "data"
    lf = legs_frame([dec, jun], {dec.leg_key: hit.structure_key, jun.leg_key: hit.structure_key})
    write_partitions(store, "legs", lf, [D21], lf["execution_ts"].map(partition_date))
    sf = structures_frame([hit])
    write_partitions(store, "structures", sf, [D21], sf["execution_ts"].map(partition_date))

    m = build_manifest(store, D21, cutoff=200_000)
    assert m["counts"]["rolls"] == 1
    assert m["meaningful_structures"][0]["roll"] is True


