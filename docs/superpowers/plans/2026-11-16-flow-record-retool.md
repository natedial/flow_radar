# Flow Record Retool (Stage One: Daily) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn Flow Radar into an accurate, re-priceable daily record of USD SOFR swap flow: structures with a trustworthy level, DV01, stable identity and per-leg detail, stored as date-partitioned Parquet.

**Architecture:** The cached DTCC zips are the raw layer. Each run loads a window of files, resolves trade lifecycle on the raw rows, normalizes to legs, matches structures, sources each level, and atomically rewrites the `legs` and `structures` partitions for every New York trading day in the window. No direction, classification or rollups.

**Tech Stack:** Python 3.11+, pandas, pyarrow, httpx, pyyaml, typer, pytest. `zoneinfo` for US/Eastern.

**Spec:** `docs/superpowers/specs/2026-11-12-flow-record-retool-design.md` — read it before any task.

## Global Constraints

- Work on branch `retool/flow-record`, cut from `main` after Task 0. Never commit to `main`.
- Commit messages end with the co-author line given by the session's attribution reminder.
- No pay/receive anywhere: no field, no logic, no label implies side.
- `level` is always in one convention: spread = long-tenor rate − short-tenor rate; fly = 2 × belly − wing − wing; in bp. `LEVEL_CONVENTION = "spread=long-short; fly=2*belly-wings; bp"`.
- Never fall back silently to a coupon difference. If a leg carries an upfront, the structure's `level` is empty.
- Identifier columns are strings end to end.
- Monetary amounts are USD floats; DV01 is USD per bp. `notional` is USD, not millions (`notional_mm` is a derived property).
- Partition date = execution date in `America/New_York`.
- Store root default `data/` (add to `.gitignore`); raw zips are never modified.
- Default lookback 5 business days; default meaningful cutoff 50,000 USD/bp (owner's placeholder); DV01 tolerance stays 0.15; max package match legs stays 8.
- `pyarrow>=15.0` moves from dev to runtime dependencies.

## Calls made in this plan (deviations from, or sharpenings of, the spec)

1. **Clustering uses the first-seen event timestamp, not execution timestamp.** The spec's fallback clause applies: measured on 2026-07-22, execution-time clustering splits 45 of 808 package groups versus 4 of 883 for event time. Taking the timestamp from the chain's first report keeps amended legs with their siblings.
2. **A package field is used as the level only when it agrees with the leg-rate level** (absolute values within 0.5bp). Measured package-spread values often do not correspond to the structure level (e.g. a 3s5s at −0.44bp from leg rates carrying package spread −1.44bp). On disagreement the level comes from leg rates, confidence drops to `medium`, and the disagreement is counted.
3. **DV01 table is rescaled to USD.** The existing table is in hundreds of dollars (10y = 8.5 where the real figure is ~850 USD per mm). The key is renamed `dv01_usd_per_mm`.
4. **Tenor snapping is tightened** from "within 8% of a benchmark" (which labels a 9.3y swap as 10y) to "within 21 days of a whole year".

## Review Focus

1. A file inside the window is missing (holiday, 404): the run skips it, lists it in the report, and still writes; if the requested file date itself is missing, the run fails with a clear message. (Task 9)
2. Package price/spread strings with thousands separators, blank notation, or an unknown notation code: parsed without error; an unknown notation is treated as unusable, never as a rate. (Tasks 3, 5)
3. Capped notionals (`"250,000,000+"`): `notional_capped` is true and the number is the cap. (Task 3)
4. A day with zero kept legs: empty partitions with the full schema are written; no crash. (Task 7)
5. Re-running an older date after newer files are cached: partitions do not lose amendments that arrived in the newer files. (Task 9)

---

## File Structure

| File | Responsibility |
|---|---|
| `src/flow_radar/fetch/dtcc.py` (modify) | Download, read CSV with string IDs, window of file dates |
| `src/flow_radar/lifecycle.py` (create) | Resolve report chains on raw rows into one row per trade |
| `src/flow_radar/models.py` (modify) | `SwapLeg`, `StructureHit`, enums |
| `src/flow_radar/normalize.py` (modify) | Raw resolved row → `SwapLeg`; filters; tenor and forward start |
| `src/flow_radar/dv01/static.py`, `dv01/base.py`, `config/dv01_static.yaml` (modify) | Interpolated USD DV01, forward starts, cutoff |
| `src/flow_radar/level.py` (create) | Level and `level_source` for a matched structure |
| `src/flow_radar/cluster.py`, `matchers/*`, `labels.py` (modify) | Clustering, matching, labels |
| `src/flow_radar/store.py` (create) | Frames and atomic partition writes |
| `src/flow_radar/report.py` (modify) | Validation report |
| `src/flow_radar/pipeline.py`, `cli.py`, `emit.py` (modify) | Window run, CLI, CSV export |
| `tests/fixtures/sdr_sample.csv` (create) | Real-data fixture |

---

### Task 0: Baseline

**Files:** none changed; commits the existing working tree.

- [ ] **Step 1:** Confirm `pytest -q` shows 19 passed.
- [ ] **Step 2:** With the owner's go-ahead, commit the uncommitted package-partitioning work on `main`'s working tree to a new branch:

```bash
git switch -c retool/flow-record
git add README.md src/flow_radar tests/test_package_clustering.py docs/superpowers
git commit -m "feat: partition clusters by SDR package key; add retool design and plan"
```

Leave `review_2026-07-22_1600-1700_ET.csv` untracked.

---

### Task 1: Loader — string identifiers, fixture, file window

**Files:**
- Modify: `src/flow_radar/fetch/dtcc.py`
- Create: `tests/fixtures/sdr_sample.csv`, `tests/conftest.py`
- Test: `tests/test_fetch.py`

**Interfaces:**
- Produces:
  - `read_rates_csv(source: Path | IO[bytes]) -> pd.DataFrame` — every column read as `str` (`dtype=str, keep_default_na=False`, then empty strings → `pd.NA`).
  - `load_rates_csv(zip_path: Path) -> pd.DataFrame` — unchanged signature, now via `read_rates_csv`, adds column `source_file_date` (`datetime.date`, parsed from the zip filename).
  - `business_days_ending(day: date, n: int) -> list[date]` — the `n` weekdays ending at `day`, ascending.
  - `load_window(day: date, *, lookback: int = 5, cache_dir: Path | None = None, client: httpx.Client | None = None) -> tuple[pd.DataFrame, list[date], list[date]]` — returns (concatenated frame, file dates loaded, file dates skipped). Downloads `business_days_ending(day, lookback)`; a 404 on `day` raises `FileNotFoundError`, a 404 on an earlier date is skipped. Also loads any **already cached** file dated after `day` within the next `lookback` weekdays, without downloading. Rows are de-duplicated on `Dissemination Identifier`, keeping the earliest `source_file_date`.
  - pytest fixture `sdr_sample() -> pd.DataFrame` (in `conftest.py`) reading the fixture CSV through `read_rates_csv`, with `source_file_date = date(2026, 7, 22)`.

- [ ] **Step 1: Build the fixture.** Cut rows, all 110 columns, from `.cache/dtcc/CFTC_CUMULATIVE_RATES_2026_07_22.zip` into `tests/fixtures/sdr_sample.csv`. Required rows:
  - decimal-price fly: IDs `4344048546000000701`, `4344048545000000601`, `4344048547000000801`
  - upfront 3s5s: `4344105605000000301`, `4344105604000000201`
  - upfront 2s5s: `4344048540000000101`, `4344044959000000901`
  - one package pair with `Package transaction spread` in notation `3` and no upfront
  - one `MODI` row together with the row its `Original Dissemination Identifier` names
  - one `TERM` row together with its same-day original
  - one kept leg with a `+` notional; one ~6y leg; one forward-start leg (effective > 30 days after execution); one non-package on-market outright; one non-package outright with `UFRO`
  - one whole package group of 9+ legs
  - one non-USD row, one basis (`vs`) row, one `COMP` row

  If the day has no `EROR` chain, none is needed; Task 2 tests it synthetically.

- [ ] **Step 2: Write failing tests**

```python
def test_ids_are_strings(sdr_sample):
    ids = sdr_sample["Original Dissemination Identifier"].dropna()
    assert len(ids) > 0
    assert all(isinstance(v, str) and v.isdigit() for v in ids)
    assert set(ids) <= set(sdr_sample["Dissemination Identifier"])  # originals are present, digits intact

def test_business_days_ending_skips_weekend():
    assert business_days_ending(date(2026, 7, 21), 3) == [date(2026, 7, 17), date(2026, 7, 20), date(2026, 7, 21)]

def test_load_window_skips_missing_earlier_file_and_fails_on_target(tmp_path):  # Review Focus 1
    # httpx.MockTransport: 200 with a tiny zip for 07-22 and 07-21, 404 for the rest
    df, loaded, skipped = load_window(date(2026, 7, 22), lookback=3, cache_dir=tmp_path, client=client)
    assert loaded == [date(2026, 7, 21), date(2026, 7, 22)] and skipped == [date(2026, 7, 20)]
    with pytest.raises(FileNotFoundError):
        load_window(date(2026, 7, 20), lookback=1, cache_dir=tmp_path, client=client)

def test_load_window_picks_up_cached_later_files_without_downloading(tmp_path): ...
    # pre-place a 07-23 zip in tmp_path; transport raises if 07-23 is requested; assert date(2026,7,23) in loaded
```

- [ ] **Step 3:** Run `pytest tests/test_fetch.py -v`; expect failures on the new names.
- [ ] **Step 4:** Implement the interfaces above.
- [ ] **Step 5:** Run `pytest tests/test_fetch.py -v`; expect PASS. (Other test files may now fail on string-typed values; they are fixed in Task 3.)
- [ ] **Step 6:** Commit `feat: read SDR identifiers as strings; windowed file loading; real-data fixture`.

---

### Task 2: Lifecycle resolution

**Files:**
- Create: `src/flow_radar/lifecycle.py`
- Test: `tests/test_lifecycle.py`

**Interfaces:**
- Consumes: frame from `load_window` (string columns, `source_file_date`).
- Produces: `resolve_lifecycle(df: pd.DataFrame) -> LifecycleResult` where

```python
@dataclass
class LifecycleResult:
    trades: pd.DataFrame      # one row per trade: the latest terms row, plus the columns below
    dropped: dict[str, int]   # reason -> count
    amendments_applied: int
```

  Added columns on `trades`: `leg_key` (str), `status` (`"active"` | `"cancelled"`), `first_event_ts` (str, as reported), `first_execution_ts` (str), `first_notional` (str), `terminated_ts` (str | NA), `termination_event` (str | NA).

**Rules (the algorithm the tests do not fully determine):**

1. A row's parent is the row whose `Dissemination Identifier` equals its `Original Dissemination Identifier`. Follow parents to the root; `leg_key` is the root's `Dissemination Identifier`. Guard against cycles.
2. A row whose parent is not in the frame: if `Action type == "NEWT"` it is its own root; otherwise it is dropped as `lifecycle_orphan`.
3. Order a chain by (`Event timestamp`, `Dissemination Identifier`).
4. A chain whose root is not `Action type == "NEWT"` and `Event type == "TRAD"` is dropped as `not_new_trade`.
5. Terms come from the last row in the chain with `Action type` in `{NEWT, MODI, CORR}`. `first_notional` is the root's `Notional amount-Leg 1`.
6. Any `EROR` row → `status = "cancelled"`.
7. The first `TERM` row sets `terminated_ts` (its `Event timestamp`) and `termination_event` (its `Event type`). Status stays `active`. It does not supply terms.
8. `amendments_applied` = number of chains with more than one terms row.

- [ ] **Step 1: Measure before coding.** On the two cached July days, print: how many `Original Dissemination Identifier` values resolve to a row in the same file; maximum chain length; whether `MODI` rows ever arrive paired with an `EROR` of the original. Record the numbers in the commit message. If `MODI` is always preceded by an `EROR` of the same parent (cancel-and-replace), rule 6 must not cancel a chain that has a later terms row — adjust rule 6 to "cancelled only if the last row in the chain is `EROR`", and add a test for it.
- [ ] **Step 2: Write failing tests** on small synthetic frames (columns: `Dissemination Identifier`, `Original Dissemination Identifier`, `Action type`, `Event type`, `Event timestamp`, `Execution Timestamp`, `Notional amount-Leg 1`, `Fixed rate-Leg 1`):

```python
def test_correction_replaces_terms_keeps_first_times_and_notional():
    # A: NEWT/TRAD 20:00:00 notional 50,000,000 rate 0.0400 ; B: CORR/TRAD orig=A 20:05:00 notional 40,000,000 rate 0.0410
    r = resolve_lifecycle(df)
    row = r.trades.iloc[0]
    assert len(r.trades) == 1 and row["leg_key"] == "A"
    assert row["Fixed rate-Leg 1"] == "0.0410" and row["Notional amount-Leg 1"] == "40,000,000"
    assert row["first_notional"] == "50,000,000" and row["first_event_ts"] == "2026-07-22T20:00:00Z"
    assert r.amendments_applied == 1

def test_chain_of_two_amendments_resolves_to_root(): ...        # C.orig=B, B.orig=A -> leg_key "A", terms from C
def test_error_cancels(): ...                                   # A NEWT, B EROR orig=A -> status "cancelled"
def test_termination_annotates_but_keeps_trade(): ...           # A NEWT/TRAD, B TERM/ETRM orig=A -> active, termination_event "ETRM", terms from A
def test_orphan_lifecycle_row_dropped(): ...                    # MODI with unknown original -> dropped == {"lifecycle_orphan": 1}
def test_root_not_a_new_trade_dropped(): ...                    # NEWT/COMP -> dropped == {"not_new_trade": 1}
def test_fixture_modi_and_term(sdr_sample): ...                 # the fixture's MODI pair yields one trade; its TERM pair yields one active trade with termination_event set
```

- [ ] **Step 3:** Run `pytest tests/test_lifecycle.py -v`; expect FAIL (module missing).
- [ ] **Step 4:** Implement `resolve_lifecycle`.
- [ ] **Step 5:** Run; expect PASS.
- [ ] **Step 6:** Commit `feat: resolve trade lifecycle before matching`.

---

### Task 3: Leg model and normalization

**Files:**
- Modify: `src/flow_radar/models.py`, `src/flow_radar/normalize.py`, `src/flow_radar/matchers/fly.py`, `src/flow_radar/matchers/spread.py`, `src/flow_radar/matchers/outright.py`, `src/flow_radar/cluster.py`
- Test: `tests/test_normalize.py` (rewrite), existing matcher tests updated to the new constructor

**Interfaces:**
- Consumes: `LifecycleResult.trades`.
- Produces:

```python
@dataclass(frozen=True)
class SwapLeg:
    leg_key: str
    dissemination_id: str
    original_dissemination_id: str | None
    status: str                      # "active" | "cancelled"
    action_type: str | None
    event_type: str | None
    execution_ts: datetime           # tz-aware UTC, from first_execution_ts
    event_ts: datetime               # tz-aware UTC, from first_event_ts
    source_file_date: date
    terminated_ts: datetime | None
    termination_event: str | None
    effective_date: date
    expiration_date: date
    tenor_years: float
    tenor_label: str
    forward_start_years: float       # 0.0 when the start is within 7 days of execution
    notional: float                  # USD, as first traded
    current_notional: float          # USD, latest reported
    notional_capped: bool
    fixed_rate_pct: float | None
    upfront_amount: float | None
    upfront_type: str | None
    dv01: float                      # USD per bp; 0.0 until Task 4 fills it
    package_indicator: bool
    package_price: float | None
    package_price_notation: int | None
    package_spread: float | None
    package_spread_notation: int | None
    cleared: str | None
    block: bool
    platform: str | None
    underlier: str
    package_key: str | None

    @property
    def notional_mm(self) -> float: ...       # notional / 1e6
    @property
    def has_upfront(self) -> bool: ...        # upfront_type is not None or package_price_notation == 1
```

  `normalize_frame(trades: pd.DataFrame, *, dv01: Dv01Provider | None = None) -> NormalizeResult` (same `NormalizeResult` shape: `legs`, `rejects`, `rows_seen`).

**Decisions:**
- Remove `pay_fixed_sign`, `signed_notional_mm`, `raw`, `timestamp`, `leg_id`, `fixed_rate`. Delete the sign checks in `fly.py` and `spread.py`. `cluster_by_timestamp` keys on `event_ts`.
- `status == "cancelled"` rows are kept as legs (they go to the store) but Task 6 excludes them from matching.
- Filters unchanged in meaning: USD, vanilla SOFR underlier regex, rate band. Drop the `seasoned` filter (lifecycle and the window now handle old trades) and the `not_trad` filter (lifecycle rule 4 owns it). Keep `missing_fixed_rate`, `rate_out_of_range`, `missing_notional`, `missing_tenor`, `missing_timestamp`, `not_usd`, `not_vanilla_sofr`.
- `notional` from `first_notional`, `current_notional` from the terms row. A trailing `+` on either sets `notional_capped`.
- Upfront: `Other payment type` and `Other payment amount` are `;`-separated lists. `upfront_type = "UFRO"` if any part is `UFRO`; `upfront_amount` = sum of the amounts at `UFRO` positions (None if unparseable).
- Notations parse to `int` (`"1.0"` → 1); blank or non-numeric → None.
- Tenor: `days = expiration − effective`. Snap to whole year `n` (1–50) if `|days − 365.25·n| ≤ 21` → label `"{n}y"`. Else if under 2 years, round to whole months → `"{m}m"`. Else `"{years:.1f}y"`. `tenor_years = days / 365.25` unsnapped for odd tenors, `float(n)` when snapped.
- `forward_start_years = max(0, (effective_date − execution date in New York).days / 365.25)`, set to 0.0 when that gap is ≤ 7 days.
- `package_key` logic is unchanged apart from keying the no-price fallback on `event_ts`.

- [ ] **Step 1: Write failing tests** in `tests/test_normalize.py` (drive through `resolve_lifecycle(sdr_sample).trades` for fixture cases; synthetic one-row frames for the rest):

```python
def test_capped_notional_flagged():                 # Review Focus 3
    leg = one_leg(notional="250,000,000+")
    assert leg.notional == 250_000_000 and leg.notional_capped is True

def test_package_fields_parsed():                    # Review Focus 2
    leg = one_leg(pkg_price="277,050.15", pkg_price_notation="1.0")
    assert leg.package_price == 277050.15 and leg.package_price_notation == 1 and leg.has_upfront
    assert one_leg(pkg_price="-0.0004336", pkg_price_notation="").package_price_notation is None
    assert one_leg(pkg_price="12", pkg_price_notation="abc").package_price_notation is None

def test_upfront_parsed():
    leg = one_leg(other_type="UFRO", other_amount="1247320.00000")
    assert leg.upfront_type == "UFRO" and leg.upfront_amount == 1247320.0
    assert one_leg(other_type="UFRO;UFRO", other_amount="100;250.5").upfront_amount == 350.5

@pytest.mark.parametrize("eff,exp,label", [
    ("2026-07-24", "2036-07-24", "10y"), ("2026-07-24", "2035-11-10", "9.3y"),
    ("2026-07-24", "2032-07-24", "6y"), ("2026-07-24", "2027-01-24", "6m"), ("2026-07-24", "2028-01-24", "18m"),
])
def test_tenor_labels(eff, exp, label): ...

def test_forward_start():
    assert one_leg(execution="2026-07-22T20:07:36Z", eff="2026-09-16", exp="2029-09-16").forward_start_years == pytest.approx(56 / 365.25)
    assert one_leg(execution="2026-07-22T20:00:47Z", eff="2026-07-24", exp="2031-07-24").forward_start_years == 0.0

def test_amended_leg_keeps_first_times_and_both_notionals(): ...   # notional 50e6, current_notional 40e6, event_ts = first
def test_fixture_filters(sdr_sample): ...                          # rejects include not_usd and not_vanilla_sofr; no leg has a non-USD underlier
def test_leg_has_no_direction_field():
    assert not any("pay" in f.name or "sign" in f.name for f in dataclasses.fields(SwapLeg))
```

- [ ] **Step 2:** Run `pytest tests/test_normalize.py -v`; expect FAIL.
- [ ] **Step 3:** Implement the model and `normalize_frame`; update matchers, `cluster.py`, `labels.py` and the other test files' leg helpers to the new constructor (no behavior change in matching yet beyond removing sign checks).
- [ ] **Step 4:** Run `pytest -q`; expect all PASS.
- [ ] **Step 5:** Commit `feat: re-priceable leg model; drop direction; keep odd tenors and forward starts`.

---

### Task 4: DV01 — interpolation, forward starts, cutoff

**Files:**
- Modify: `config/dv01_static.yaml`, `src/flow_radar/dv01/static.py`, `src/flow_radar/dv01/base.py`, `src/flow_radar/normalize.py` (fill `leg.dv01`)
- Test: `tests/test_dv01.py`

**Interfaces:**
- Produces on `StaticTenorDv01` (and the `Dv01Provider` protocol):
  - `dv01_per_mm_at(years: float) -> float` — linear interpolation between table points, with an implicit `(0, 0)`; beyond the last point, extend the last segment's slope.
  - `leg_dv01(notional: float, tenor_years: float, forward_start_years: float = 0.0) -> float` — `notional / 1e6 × (dv01_per_mm_at(forward_start_years + tenor_years) − dv01_per_mm_at(forward_start_years))`.
  - `meaningful_cutoff: float`
  - `ratio_error`, `ratios_match`, `tolerance` unchanged.
  - Remove `dv01_per_mm(tenor_label)` and `signed_dv01`; matchers use `leg.dv01`.
- `normalize_frame(..., dv01=provider)` sets `leg.dv01 = provider.leg_dv01(leg.notional, leg.tenor_years, leg.forward_start_years)`.

**Config (exact):**

```yaml
# Approximate SOFR swap DV01, USD per bp per 1mm notional, by maturity in years.
tolerance: 0.15
meaningful_cutoff_usd: 50000
dv01_usd_per_mm:
  0.25: 25
  0.5: 49
  1: 95
  2: 190
  3: 280
  4: 365
  5: 450
  7: 610
  10: 850
  12: 980
  15: 1150
  20: 1400
  30: 1700
  40: 1950
  50: 2150
```

- [ ] **Step 1: Write failing tests**

```python
def test_table_points_and_interpolation(dv01):
    assert dv01.dv01_per_mm_at(10) == 850
    assert dv01.dv01_per_mm_at(6) == pytest.approx(530)        # midway 5y..7y
    assert dv01.dv01_per_mm_at(0.125) == pytest.approx(12.5)   # toward (0, 0)
    assert dv01.dv01_per_mm_at(60) == pytest.approx(2350)      # last slope extended

def test_leg_dv01_spot_and_forward(dv01):
    assert dv01.leg_dv01(50_000_000, 2.0) == pytest.approx(9_500)
    assert dv01.leg_dv01(100_000_000, 5.0, 1.0) == pytest.approx(100 * (530 - 95))   # 1y5y

def test_cutoff_loaded(dv01): assert dv01.meaningful_cutoff == 50_000
def test_normalize_fills_leg_dv01(): ...   # 56mm spot 5y leg -> 25_200
```

- [ ] **Step 2:** Run `pytest tests/test_dv01.py -v`; expect FAIL.
- [ ] **Step 3:** Implement; update matchers to read `leg.dv01`.
- [ ] **Step 4:** Run `pytest -q`; expect PASS.
- [ ] **Step 5:** Commit `feat: interpolated USD DV01 for any maturity and forward start`.

---

### Task 5: Level sourcing

**Files:**
- Create: `src/flow_radar/level.py`
- Modify: `src/flow_radar/models.py` (enum)
- Test: `tests/test_level.py`

**Interfaces:**
- Produces:

```python
class LevelSource(str, Enum):
    PACKAGE_PRICE = "package_price"
    PACKAGE_SPREAD = "package_spread"
    LEG_RATES = "leg_rates"
    FIXED_RATE = "fixed_rate"
    UNRECOVERED_UPFRONT = "unrecovered_upfront"
    UNRECOVERED_SIGN = "unrecovered_sign"
    UNRECOVERED = "unrecovered"

@dataclass(frozen=True)
class LevelResult:
    level: float | None              # bp for spread/fly, percent for outright
    source: LevelSource
    raw_package_value: float | None  # the package field as reported, sign untouched
    package_agrees: bool | None      # None when there was no usable package field to compare

LEVEL_CONVENTION = "spread=long-short; fly=2*belly-wings; bp"
PACKAGE_BAND_BP = 300.0
AGREEMENT_BAND_BP = 0.5

def source_level(structure_type: StructureType, legs: Sequence[SwapLeg]) -> LevelResult   # legs sorted by tenor_years ascending
```

**Rules, in order:**

1. Outright: upfront on the leg → `UNRECOVERED_UPFRONT`; else `FIXED_RATE` with `fixed_rate_pct`.
2. Spread/fly: any leg `has_upfront` → `UNRECOVERED_UPFRONT`, level None (`raw_package_value` still recorded).
3. Any leg without a fixed rate → `UNRECOVERED`.
4. `leg_level` = convention formula on `fixed_rate_pct × 100`.
5. Candidate package value in bp: package price if notation is 3 (`× 10_000`); else package spread if notation is 3 (`× 10_000`) or 4 (`× 1`). All legs must report the same value; otherwise no candidate. `|candidate| > PACKAGE_BAND_BP` → no candidate. Any other notation → no candidate.
6. No candidate → `LEG_RATES`, `leg_level`, `package_agrees = None`.
7. Candidate and `abs(abs(candidate) − abs(leg_level)) ≤ AGREEMENT_BAND_BP`: if `abs(leg_level) < AGREEMENT_BAND_BP` → `UNRECOVERED_SIGN`, level None, `package_agrees = True`; else level = `copysign(abs(candidate), leg_level)`, source `PACKAGE_PRICE` or `PACKAGE_SPREAD`, `package_agrees = True`.
8. Candidate that disagrees → `LEG_RATES`, `leg_level`, `package_agrees = False`.

- [ ] **Step 1: Confirm notation codes.** Check the CFTC Part 43 / DTCC public dissemination technical specification for the price and spread notation code list (assumed `1` monetary, `3` decimal, `4` basis points). Record what was found, and the source, in a comment at the top of `level.py`. If it cannot be confirmed, say so in that comment and in the README; do not change the rules.
- [ ] **Step 2: Write failing tests**

```python
def test_decimal_price_fly_uses_package_magnitude_and_leg_sign():
    legs = fly(rates=(4.12203, 4.23623, 4.39379), pkg_price=-0.0004336, pkg_price_notation=3)
    r = source_level(StructureType.FLY, legs)
    assert r.source is LevelSource.PACKAGE_PRICE and r.level == pytest.approx(-4.336)   # 2*4.23623 - 4.12203 - 4.39379 = -0.04336%
    assert r.raw_package_value == -0.0004336 and r.package_agrees is True

def test_upfront_spread_has_no_level():
    legs = spread(rates=(3.25, 3.25), pkg_price=12003.0, pkg_price_notation=1, upfront=("UFRO", "UFRO"))
    r = source_level(StructureType.SPREAD, legs)
    assert r.level is None and r.source is LevelSource.UNRECOVERED_UPFRONT and r.raw_package_value == 12003.0

def test_spread_convention_long_minus_short():
    r = source_level(StructureType.SPREAD, spread(rates=(4.2344, 4.3928)))
    assert r.source is LevelSource.LEG_RATES and r.level == pytest.approx(15.84)

def test_disagreeing_package_spread_falls_back_to_leg_rates():
    r = source_level(StructureType.SPREAD, spread(rates=(4.081875, 4.0775), pkg_spread=-0.00014375, pkg_spread_notation=3))
    assert r.source is LevelSource.LEG_RATES and r.level == pytest.approx(-0.4375) and r.package_agrees is False

def test_out_of_band_package_value_ignored(): ...          # pkg_spread=0.2958 notation 3 -> LEG_RATES, package_agrees None
def test_bp_notation_spread(): ...                         # pkg_spread=15.8 notation 4, leg level 15.84 -> PACKAGE_SPREAD, level 15.8
def test_unknown_notation_is_not_a_rate(): ...             # Review Focus 2: notation 7 -> LEG_RATES, package_agrees None
def test_near_zero_sign_unrecovered(): ...                 # leg level 0.2bp, package 0.0000250 notation 3 -> UNRECOVERED_SIGN, level None
def test_outright_fixed_rate_and_upfront(): ...            # FIXED_RATE 4.07 ; with UFRO -> UNRECOVERED_UPFRONT, None
def test_missing_rate_unrecovered(): ...
```

- [ ] **Step 3:** Run `pytest tests/test_level.py -v`; expect FAIL.
- [ ] **Step 4:** Implement `source_level`.
- [ ] **Step 5:** Run; expect PASS.
- [ ] **Step 6:** Commit `feat: source structure levels from package fields with leg-rate sign`.

---

### Task 6: Matching, structures, labels

**Files:**
- Modify: `src/flow_radar/models.py`, `src/flow_radar/matchers/registry.py`, `fly.py`, `spread.py`, `outright.py`, `src/flow_radar/labels.py`
- Test: `tests/test_matchers.py`, `tests/test_package_clustering.py`

**Interfaces:**
- Consumes: `SwapLeg.dv01`, `source_level`, `Dv01Provider.meaningful_cutoff`.
- Produces:

```python
@dataclass(frozen=True)
class StructureHit:
    structure_key: str               # sha1 of "|".join(sorted(leg_keys)), first 16 hex chars
    structure_type: StructureType
    label: str
    tenors: tuple[str, ...]
    size_mm: float                   # outright: notional; spread: short leg; fly: shorter wing
    dv01: float                      # DV01 of the leg that defines size_mm
    meaningful: bool                 # dv01 >= cutoff
    level: float | None
    level_source: LevelSource
    raw_package_value: float | None
    confidence: Confidence
    legs: tuple[SwapLeg, ...]        # ascending tenor_years
    execution_ts: datetime           # earliest leg execution_ts
    event_ts: datetime               # earliest leg event_ts
    status: str                      # "active"

    @property
    def leg_keys(self) -> tuple[str, ...]: ...
```

  `match_cluster(legs, dv01, *, max_package_match_legs=8) -> list[StructureHit]` — same signature.

**Decisions:**
- Cancelled legs never reach `match_cluster` (the pipeline filters them); assert that in a test.
- In an SDR-linked group (`package_key` not None) every tenor may take part in fly/spread matching. In the unlinked pool, only legs with a benchmark tenor label **and** equal `effective_date` may pair.
- Confidence: ratio error ≤ tolerance/3 → high, else medium (unchanged); then `package_agrees is False` caps it at medium, and `level_source` in the three `unrecovered*` values caps it at medium. Outrights stay high unless `UNRECOVERED_UPFRONT` → medium.
- Labels: no change to spread/fly shape (`2s5s 50mm 15.8`, `5y10y30y Fly 56mm -4.3`); level omitted when None. Outright with `forward_start_years > 0` gets a start prefix: months when under a year (`2m3y SFR 50mm`), else years (`1y5y SFR 100mm 4.10`). Spread/fly where all legs share one non-zero forward start append ` fwd {start}` after the tenors (`3s5s fwd 2m 50mm`). Non-year tenors in spread labels keep their unit (`18m`/`6y` → `18ms6s`).

- [ ] **Step 1: Write failing tests**

```python
def test_fixture_decimal_fly(legs_from_fixture, dv01):
    hit = one_hit(legs_from_fixture, type=StructureType.FLY, leg_key="4344048546000000701")
    assert hit.tenors == ("5y", "10y", "30y") and hit.size_mm == 56 and hit.dv01 == pytest.approx(25_200)
    assert hit.level == pytest.approx(-4.336) and hit.level_source is LevelSource.PACKAGE_PRICE
    assert hit.label == "5y10y30y Fly 56mm -4.3" and hit.meaningful is False

def test_fixture_upfront_spread_has_no_level_and_forward_label(legs_from_fixture, dv01):
    hit = one_hit(legs_from_fixture, leg_key="4344105605000000301")
    assert hit.structure_type is StructureType.SPREAD and hit.level is None
    assert hit.level_source is LevelSource.UNRECOVERED_UPFRONT and hit.label == "3s5s fwd 2m 50mm"
    assert hit.confidence is Confidence.MEDIUM

def test_odd_tenor_matches_inside_linked_package_only(dv01): ...   # 6y/10y DV01-neutral pair: spread when package_key shared, two outrights when None
def test_unlinked_pool_requires_equal_effective_date(dv01): ...
def test_structure_key_is_order_independent_and_stable(dv01): ...  # same legs shuffled -> same key
def test_meaningful_flag(dv01): ...                                # 600mm 10y outright -> dv01 510_000 -> True
def test_forward_outright_label(dv01): ...                         # "1y5y SFR 100mm 4.10"
def test_large_dump_still_outrights(legs_from_fixture, dv01): ...  # the fixture's 9+ leg group -> all outrights
```

- [ ] **Step 2:** Run `pytest tests/test_matchers.py tests/test_package_clustering.py -v`; expect FAIL.
- [ ] **Step 3:** Implement. Matchers build hits through one shared helper that calls `source_level`, so level logic lives only in `level.py`.
- [ ] **Step 4:** Run `pytest -q`; expect PASS.
- [ ] **Step 5:** Commit `feat: structures carry DV01, sourced level and stable keys`.

---

### Task 7: The store

**Files:**
- Create: `src/flow_radar/store.py`
- Modify: `pyproject.toml` (pyarrow to runtime deps), `.gitignore` (add `data/`), `src/flow_radar/emit.py`
- Test: `tests/test_store.py`

**Interfaces:**
- Produces:

```python
LEG_COLUMNS: tuple[str, ...]        # exactly the spec's `legs` list, in order
STRUCTURE_COLUMNS: tuple[str, ...]  # exactly the spec's `structures` list, in order

def legs_frame(legs: Sequence[SwapLeg], structure_of: Mapping[str, str]) -> pd.DataFrame      # structure_of: leg_key -> structure_key
def structures_frame(hits: Sequence[StructureHit]) -> pd.DataFrame
def partition_date(ts: datetime) -> date                                                       # America/New_York calendar date
def write_partitions(root: Path, table: str, df: pd.DataFrame, dates: Sequence[date], date_of: pd.Series) -> None
def read_partition(root: Path, table: str, day: date) -> pd.DataFrame
```

- `write_partitions` writes `root/{table}/date=YYYY-MM-DD/part.parquet` for **every** date in `dates`, including dates with no rows (empty frame, full schema). Write to a temp file in the same directory, then `os.replace`.
- Column notes: timestamps as tz-aware UTC; `tenors` and `leg_keys` as `|`-joined strings; `level_convention` is the constant; `dissemination_id` and keys are strings; `n_legs` int. Cancelled legs have a null `structure_key`.
- `emit.hits_to_frame` becomes `structures_frame`; `write_hits` keeps its signature.

- [ ] **Step 1: Write failing tests**

```python
def test_columns_match_spec():
    assert tuple(legs_frame([], {}).columns) == LEG_COLUMNS
    assert tuple(structures_frame([]).columns) == STRUCTURE_COLUMNS
    assert "level_source" in STRUCTURE_COLUMNS and "upfront_amount" in LEG_COLUMNS and "current_notional" in LEG_COLUMNS

def test_partition_date_is_new_york():
    assert partition_date(datetime(2026, 7, 23, 1, 30, tzinfo=timezone.utc)) == date(2026, 7, 22)

def test_roundtrip_and_ids_stay_strings(tmp_path): ...             # dissemination_id "4344048546000000701" survives exactly
def test_rewrite_replaces_partition(tmp_path): ...                 # write 3 rows, write 1 row for same date -> 1 row
def test_empty_day_writes_schema(tmp_path):                        # Review Focus 4
    write_partitions(tmp_path, "legs", legs_frame([], {}), [date(2026, 7, 22)], pd.Series([], dtype=object))
    assert tuple(read_partition(tmp_path, "legs", date(2026, 7, 22)).columns) == LEG_COLUMNS
def test_no_temp_files_left(tmp_path): ...
```

- [ ] **Step 2:** Run `pytest tests/test_store.py -v`; expect FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run `pytest -q`; expect PASS.
- [ ] **Step 5:** Commit `feat: date-partitioned Parquet store for legs and structures`.

---

### Task 8: Validation report

**Files:**
- Modify: `src/flow_radar/report.py`
- Test: `tests/test_report.py`

**Interfaces:**
- Produces:

```python
@dataclass
class RunReport:
    file_date: str
    files_loaded: list[str]
    files_skipped: list[str]
    partitions_written: list[str]
    rows_in_window: int
    lifecycle_dropped: dict[str, int]
    amendments_applied: int
    legs_kept: int
    legs_cancelled: int
    legs_capped: int
    legs_late_report: int
    rejects: dict[str, int]
    structure_counts: dict[str, int]
    level_source_counts: dict[str, int]
    package_checked: int             # structures with package_agrees not None
    package_agreed: int
    worst_disagreements: list[tuple[str, float, float]]   # (label, leg-rate level, package bp), top 10 by gap
    meaningful_count: int

def build_report(...) -> RunReport        # keyword-only, one argument per field's inputs
def format_report(report: RunReport) -> str
```

  To support `package_checked`, `StructureHit` gains `package_agrees: bool | None` (set from `LevelResult` in Task 6's helper; not stored in Parquet).

- [ ] **Step 1: Write failing tests**

```python
def test_report_counts(hits_and_legs_from_fixture):
    r = build_report(...)
    assert r.level_source_counts["unrecovered_upfront"] >= 2 and r.level_source_counts["package_price"] >= 1
    assert r.package_checked >= 1 and r.package_agreed <= r.package_checked
    assert r.legs_capped >= 1 and r.amendments_applied >= 1

def test_format_lists_skipped_files_and_agreement_share():
    text = format_report(report_with(files_skipped=["2026-07-20"], package_checked=4, package_agreed=3))
    assert "skipped: 2026-07-20" in text and "3 of 4" in text
```

- [ ] **Step 2:** Run `pytest tests/test_report.py -v`; expect FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run; expect PASS.
- [ ] **Step 5:** Commit `feat: validation report with level sources and package agreement`.

---

### Task 9: Pipeline, CLI, README

**Files:**
- Modify: `src/flow_radar/pipeline.py`, `src/flow_radar/cli.py`, `src/flow_radar/fetch/dtcc.py`, `README.md`
- Test: `tests/test_pipeline.py` (create)

**Interfaces:**
- Consumes: everything above.
- Produces:

```python
def build_window(day: date, *, store_root: Path = Path("data"), lookback: int = 5,
                 dv01_path: Path | None = None, cache_dir: Path | None = None,
                 client: httpx.Client | None = None) -> RunResult

@dataclass
class RunResult:
    hits: list[StructureHit]
    legs: list[SwapLeg]
    report: RunReport
    day: date
```

  `resolve_latest_file_date(today: date | None = None, *, cache_dir=None, client=None) -> date` — starting from the previous weekday, the most recent of the last 5 weekdays whose file exists (cached, or HTTP HEAD 200).

**Flow of `build_window`:**

1. `load_window(day, lookback=...)` → frame, loaded, skipped.
2. `resolve_lifecycle`; `normalize_frame(trades, dv01=provider)`.
3. `window_dates` = `business_days_ending(day, lookback)`. A leg whose `partition_date(execution_ts)` is before `window_dates[0]` is dropped and counted as `legs_late_report`; one after `day` (evening prints, or from later cached files) is dropped silently — it belongs to a later run.
4. Active legs → `cluster_by_timestamp` → `match_cluster`.
5. Write `legs` (all kept legs, cancelled included) and `structures` for every date in `window_dates` via `write_partitions`. A structure's partition date is `partition_date(hit.execution_ts)`.
6. Save `format_report` text to `store_root/reports/file_date=YYYY-MM-DD.txt`.

**CLI:** `flow-radar run --date YYYY-MM-DD | --latest [--store data] [--lookback 5] [--dv01 PATH] [--cache-dir PATH] [-o out.csv|out.parquet] [--report]`. `-o` is now optional and exports the `structures` rows whose partition date equals the file date. `--report` prints the report.

- [ ] **Step 1: Write failing tests** (zip the fixture CSV into `tmp_path` as the 2026-07-22 file; `httpx.MockTransport` returning 404 for everything else):

```python
def test_build_window_writes_partitions_and_report(tmp_path):
    res = build_window(date(2026, 7, 22), store_root=tmp_path / "data", cache_dir=cache, client=client)
    s = read_partition(tmp_path / "data", "structures", date(2026, 7, 22))
    assert "5y10y30y Fly 56mm -4.3" in set(s["label"])
    assert s["structure_key"].is_unique
    legs = read_partition(tmp_path / "data", "legs", date(2026, 7, 22))
    assert legs["leg_key"].is_unique                          # amendment did not double count
    assert (tmp_path / "data/reports/file_date=2026-07-22.txt").exists()
    assert res.report.files_skipped                            # earlier window files were 404

def test_rerun_is_identical(tmp_path): ...                     # run twice; frames equal via pd.testing.assert_frame_equal
def test_missing_target_file_fails_clearly(tmp_path): ...      # Review Focus 1: FileNotFoundError naming the date
def test_rerun_of_older_date_keeps_later_amendment(tmp_path):  # Review Focus 5
    # 07-21 file: trade A. 07-22 file: CORR of A with a new rate. Build 07-22, then build 07-21.
    # legs partition 07-21 still shows the corrected rate.
def test_cancelled_leg_stored_but_not_in_structures(tmp_path): ...
def test_late_report_dropped_and_counted(tmp_path): ...        # trade executed 10 days before the window
def test_cli_run_with_export(tmp_path): ...                    # typer CliRunner; exit code 0; out.csv has structure_key and level_source columns
def test_resolve_latest_file_date_steps_back_over_missing_day(): ...
```

- [ ] **Step 2:** Run `pytest tests/test_pipeline.py -v`; expect FAIL.
- [ ] **Step 3:** Implement `build_window`, `resolve_latest_file_date`, and the CLI; remove `identify_structures`/`run` and `resolve_latest_business_day`.
- [ ] **Step 4:** Run `pytest -q`; expect all PASS.
- [ ] **Step 5: Real-data check.** Run against the cached days:

```bash
flow-radar run --date 2026-07-22 --cache-dir .cache/dtcc --lookback 2 --report
```

Expected: exit 0; no `3s5s 50mm 0` or `2s5s 50mm -25` label carries a level; `level_source` counts are printed; package agreement share is printed. Paste the report into the commit message body. If the agreement share for `package_price` candidates is below 90%, stop and report it rather than tuning bands.

- [ ] **Step 6: Rewrite README sections** "Quick start", "Labels" (new sign convention, forward labels, level omitted when unrecovered), "Filtering", "How it works" (window, lifecycle, store layout, both table schemas), and add "What this tool does not do" (direction, classification, upfront conversion) and "Known approximations" (table DV01, capped notionals as floors, notation codes as confirmed or not in Task 5). Mark the v1 design doc as superseded in part.
- [ ] **Step 7:** Commit `feat: windowed daily build into the store; CLI and README`.

---

## Stage two guard (no work now)

Nothing in Tasks 1–9 may assume a file is a complete day: `resolve_lifecycle`, `normalize_frame` and `match_cluster` take whatever rows they are given, and partitions are always fully rewritten. Intraday slices will be a second loader feeding the same `build_window` body.
