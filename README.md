# Flow Radar

An accurate, re-priceable daily record of USD SOFR swap flow from DTCC SDR public dissemination prints.

It turns individual prints into structures (outrights, spreads, flies) with a traded level, a DV01, precise timestamps, a stable identity, and per-leg detail, and stores them as date-partitioned Parquet. Other services read the store to infer side against the then-mid, roll risk up by sector, and spot patterns.

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Rebuild the store for the window ending at one DTCC file date
flow-radar run --date 2026-07-22 --report

# Latest published file
flow-radar run --latest --report

# Options
flow-radar run --date 2026-07-22 \
  --store data \                    # store root (default data/)
  --lookback 5 \                    # weekdays of files to load and rewrite (default 5)
  --dv01 config/dv01_static.yaml \  # DV01 table and meaningful cutoff
  --cache-dir ~/.cache/flow_radar/dtcc \
  -o out.csv                        # also export this date's structures (.csv or .parquet)
```

## How it works

1. **Load a window.** Download (or read from cache) DTCC `CFTC_CUMULATIVE_RATES_YYYY_MM_DD.zip` for every calendar day from the first of the `--lookback` weekdays through the file date (DTCC also publishes weekend files, which can carry Friday trades and amendments). A missing earlier file is skipped and reported; a missing target file is an error. Any later file already in the cache is also read, so a re-run never loses a later amendment. Every column, including the 19-digit identifiers, is read as text.
2. **Resolve lifecycle.** Reports are chained by `Original Dissemination Identifier`. A correction or amendment replaces the trade's terms (a report that restates the whole trade clears any field it leaves blank; a partial one keeps the earlier value); a correction also replaces the traded `notional`, while an amendment's new notional goes to `current_notional` only; an error report cancels the trade; a termination, novation, exercise or clearing event is noted on the trade but never erases it or counts as flow. Lifecycle reports on trades outside the window are dropped and counted.
3. **Normalize.** Keep USD vanilla SOFR fixed/float swaps with a fixed rate in a sane band (on leg 1, or on leg 2 when leg 1 is floating). Record exact dates, forward start, upfronts, package fields, capped-notional flags, cleared/block/platform.
4. **Match.** Packages of more than 20 legs (counted across consecutive seconds) and book-consolidation packages (seasoned consolidations and multi-coupon `UFRO` IMM roll consolidations) are compressions or portfolio runs, not risk-taking flow: their legs are stored with `compression=true` and `package_legs` set, never matched into structures, and counted in the report. Legs sharing an SDR package (`package_id`) of up to 4 legs are matched fly → spread → outright by DV01 ratio (±15%). Inside a package any tenor may pair; outside one, only benchmark tenors sharing an exact `(execution_ts, platform, cleared)` and start date may pair. Structured 5–20 leg packages (allocated 2/3-maturity block spreads/flies and multi-tenor IMM roll bundles) are matched deterministically; unstructured 5–20 leg packages (such as maturity ladders) stay outrights.
5. **Source the level** (see below) and DV01.
6. **Write the store.** Every New York calendar date in the window is rewritten atomically, empty days and weekends included, along with that date's manifest. A validation report is printed with `--report` and always saved.

## The store

```
data/legs/date=YYYY-MM-DD/part.parquet
data/structures/date=YYYY-MM-DD/part.parquet
data/reports/file_date=YYYY-MM-DD.txt
data/manifest/date=YYYY-MM-DD.json
```

The partition date is the execution date in New York. Re-running gives the same result from the same cached files.

**`legs`**: one row per trade. `leg_key` (first report's dissemination id), `dissemination_id`, `original_dissemination_id`, `status` (`active`/`cancelled`), `action_type`, `event_type`, `execution_ts`, `event_ts` (first report), `source_file_date`, `terminated_ts`, `termination_event`, `effective_date`, `expiration_date`, `tenor_years`, `tenor_label`, `forward_start_years`, `notional` (USD, as first traded), `current_notional`, `notional_capped`, `fixed_rate_pct`, `upfront_amount`, `upfront_type`, `dv01` (USD/bp), `package_indicator`, `package_price`, `package_price_notation`, `package_spread`, `package_spread_notation`, `package_legs` (legs in its SDR package; packages over 20 and seasoned consolidations are not matched), `package_id` (identity of that package), `compression` (true for >20-leg dumps or seasoned book consolidations), `cleared`, `block`, `platform`, `underlier`, `embedded_option_type`, `prime_brokerage`, `post_priced`, `structure_key`.

**`structures`**: one row per structure. `structure_key` (hash of sorted leg keys), `execution_ts`, `event_ts`, `structure_type` (`outright`, `spread`, `curve`, `fly`), `label`, `tenors`, `size_mm`, `dv01`, `meaningful`, `level`, `level_source`, `level_convention`, `raw_package_value`, `confidence`, `n_legs`, `leg_keys`, `swap_spread`, `spread_kind`, `spread_ref`, `capped`, `status`.

Use `execution_ts` to cross-reference against a mid; `event_ts` is when the trade was first published.

The full contract for consumers, with every column's units, conventions and null cases, and when a partition can still change, is in [docs/store-contract.md](docs/store-contract.md).

## Labels and levels

| Type | Example | Size and DV01 |
|------|---------|---------------|
| Outright | `10y SFR 250mm 4.07`, `1y5y SFR 100mm 4.10` | trade notional |
| Spread | `10y HL 50mm -39.4`, `2y MMS (Nov28) 100mm -14.3`, `TYH7 Invoice 350mm` | trade notional |
| Curve | `2s10s 250mm 20`, `3s5s fwd 2m 50mm` | short leg |
| Fly | `5y10y30y Fly 56mm -4.3` | shorter wing |

**Swap vs. Treasury classification (`spread_kind` / `spread_ref`):** Backed by a daily-cached US TreasuryDirect reference calendar (`treasury.py`) for active OTR/WI maturities (`2y–30y`) and statutory CBOT deliverable baskets (`TU`, `FV`, `TY`, `UXY`, `US`, `WN`). Confirmed single-leg swap-spread packages (`package_spread` or single-leg packages matching CBOT/OTR dates) become `structure_type = "spread"` with `spread_kind` in `{hl, mms, invoice, other}` and spread level in bp; multi-leg swap-spread curve boxes keep `structure_type = "curve"` with `spread_kind = "box"`. Unflagged (`package_indicator = false`) prints on exact OTR/CTD dates stay `outright` with `spread_kind` in `{candidate_mms, candidate_invoice}` pending EOD TRACE/EFP reconciliation.

**Convention** (`level_convention`): curve = long-tenor rate − short-tenor rate; fly = 2 × belly − wings; both in bp. Outright level is the fixed rate in percent; swap spread level is in bp. Forward starts appear as a prefix (`1y5y`) or ` fwd 2m`.

**`level_source`**:

| Source | Meaning |
|---|---|
| `package_price` / `package_spread` | magnitude from the SDR package field, sign from the leg rates; used only when it agrees with the leg rates within 0.5bp |
| `package_spread_percent` | a decimal package spread filed in percent (−0.028 meaning 2.8bp), which agrees with the leg rates once divided by 100 (within 0.5bp and 10%); sign from the leg rates |
| `leg_rates` | computed from leg fixed rates (no usable package field, package field disagreed, or level within 0.5bp of zero) |
| `fixed_rate` | outright fixed rate |
| `unrecovered_upfront` | a leg carries an upfront payment or the package price is a cash amount; no level (the coupon and cash amount are in `legs`) |
| `unrecovered` | a leg has no fixed rate |

The package's own signed value is kept in `raw_package_value`. Package notation codes follow the CFTC Parts 43/45 Technical Specification v3.3: `1` monetary amount, `3` decimal, `4` basis points.

## The manifest

One small JSON file per New York date, for an agent to read without opening Parquet. Rebuild one with `flow-radar manifest --date YYYY-MM-DD`.

- `meaningful_structures`: active structures with DV01 at or above `meaningful_cutoff_usd`, largest first, each with label, type, tenors, size, DV01, level, level source, confidence, execution time, `structure_key`, how many legs carry an upfront, `roll`, `switch`, `swap_spread`, `spread_kind`, `spread_ref`, and `capped`.
- `patterns`: flagged client-behavior patterns for spotting growing pockets of dealer imbalance, with multi-day continuation totals across the history window:
  - `west_coast`: repeat-coupon institutional standalone outright clips (`>= 1y`) on the exact same `(effective_date, expiration_date, fixed_rate_pct)` across separated execution waves (`>= 5m` between waves, `>= $100k/bp` per wave, `>= $300k/bp` total; `>= 2` waves with distinct `UFRO` upfronts or `>= 3` waves for par-rate prints), excluding standard quarter-point IMM MAC swaps, package legs, confirmed/candidate swap spreads, and same-day `ETRM` rebooks.
  - `pod_shop`: staggered forward-vs-forward curves and flies where all legs start `>= 1y` forward with distinct forward starts (e.g. `3y2y/5y5y`, `10y10y/20y20y`, `11y5y/16y5y/21y5y Fly`).
- `risk_by_tenor`: gross DV01, leg count and the DV01 from meaningful structures, per tenor point (`<1y`, 1y–10y, 12y, 15y, 20y, 25y, 30y, 40y, 50y), for the date and the 4 business days before it (`null` where the store has no partition). Each leg counts at its end date, so a 1y5y counts at 6y. Compression packages and cancelled trades are left out. `roll_dv01`, `switch_dv01`, and `swap_spread_dv01` are the parts of each point's DV01 that come from rolls, switches, and swap spreads.
- `roll`: a two-leg curve whose legs end less than 0.6 years apart (up to two IMM quarters — e.g. Dec→Mar or Dec→Jun IMM rolls, or a seasoned 30y against a new 30y). The legs largely offset, so rolls are tagged, never dropped.
- `switch`: one of two outrights traded in one package (`package_id`) with the same dates and notional at different coupons (a coupon switch). The pair nets to about no rate risk, so it is tagged the same way.
- `counts`: structures by type, level sources, meaningful count, roll count, switch count (pairs), swap spread count (plus `swap_spreads_by_kind` and `spread_candidates`), capped structure count, and the compression and cancelled legs left out.

No side, sector or pressure judgement: the manifest only filters and totals the store. `schema_version` changes if the shape does.

## Flow briefs (`flow-radar brief`)

Render desk-ready Daily EOD or Intraday Markdown flow briefs directly from the store, in gross-only mode today or signed net DV01 mode when an optional side-enrichment file is supplied:

```bash
# Daily EOD brief (gross-only mode)
flow-radar brief --date 2026-12-11 --store data

# Intraday update as of 12:00 ET (session pace vs 5d avg + last 2h impulse)
flow-radar brief --date 2026-12-11 --as-of 12:00 --window 2h --store data

# Signed net-flow mode with external side-enrichment (.parquet, .csv, or .json)
flow-radar brief --date 2026-12-11 --sides sides.parquet --reconciled reconciled.parquet -o brief.md
```

- **Sectors** (mapped at each leg's end maturity): Front (`<=2y`), Belly (`3–7y`), 10y (`8–12y`), Long/Ultra (`15y+`). Headline tables exclude compressions, cancelled legs, rolls (`<0.6y`), and switches; rolls, switches, and swap spreads are summarized separately.
- **Client Flow Patterns:** flags `West Coast` (repeat-coupon clips) and `Pod Shop` (staggered forward-space curves/flies) with multi-day cumulative DV01, intraday recent-window clip counts, and net bias when `--sides` is supplied.
- **Optional `--sides` schema:** `structure_key`, `side` (`"pay"` / `"rec"` / `"unknown"`), and optional `mid_level`, `edge_bp`, `side_confidence`. Sign convention: `+` = paid fixed / steepener / paid belly; `-` = received fixed / flattener / received belly, decomposed onto constituent legs so total duration is conserved across sectors.

## Inferring side from mids (`flow-radar compare`)

Puts each structure's traded level next to the mid live when it executed, and infers a side from how close it traded to the bid or the offer:

```bash
flow-radar compare --date 2026-12-11 --mids ticks/ --spread-mids spreads.parquet -o sides.parquet
flow-radar brief --date 2026-12-11 --sides sides.parquet
```

- **`--mids`:** a `.parquet` or `.csv` file, or a directory of `.parquet` files. One row per tick: `ts` (time zone required), `tenor_years`, `mid_pct` (par SOFR swap mid in percent; carry at least 5 decimals, 0.001bp). Tenors may tick independently.
- **`--spread-mids`** (optional): the same with `mid_bp`, signed as in the store, for headline swap spreads. Matched-maturity, invoice and box spreads stay `needs_treasury_mid`.
- **Another mid source:** `compare.tick_mids(df)` takes the same columns as a DataFrame, and `compare_structures` takes any table shaped like the output of `leg_mids` (one mid per leg), so an API client can replace either without touching the comparison or the side rule.
- **Lookup & forward bootstrapping:** each spot leg takes its tenor's last tick at or before its `execution_ts`, never a later one, and no older than `--max-age` (60 seconds). Forward-starting legs (`--derive-forwards`, on by default) bootstrap an annual-pay SOFR OIS discount curve from the live spot ticks: swaps whose start and end dates both match quoted nodes get `mid_method = "forward_quoted"` and infer side; swaps with interpolated endpoints stay `interpolated_mid`.
- **`UFRO` par-rate recovery (`--recover-upfronts`, on by default):** for uncapped `UFRO` legs, divides `upfront_amount` by `notional × annuity` to produce `coupon ± Δr` and selects the unique market-plausible rate when unambiguous against mid; coupons too close to mid stay `ambiguous_upfront`, and capped notionals stay `capped_upfront`.
- **`edge_bp`** = traded level − mid level, in `level_convention`. Positive means above mid, steeper than mid, or belly above mid, and reads as `pay`; negative as `rec`.
- **`side_confidence`** = `edge_bp` as a share of the standard distance from mid to the bid or offer: 0 at mid, 1 at or beyond either. Below `min_confidence` the side is `unknown`. The distances (outright and spread 0.05bp, curve 0.1bp, fly 0.2bp) are in [`config/bid_offer.yaml`](config/bid_offer.yaml).
- **`side_reason`** says why a side is `unknown`:
  - no usable mid or level: `no_level`, `ambiguous_upfront`, `capped_upfront`, `needs_treasury_mid`, `post_priced`, `seasoned`, `forward_start`, `stale_mid`, `outside_curve`, `no_leg`;
  - an edge that is weak evidence: `near_mid`, `off_market`, `interpolated_mid`, `package_leg` (an outright reported as part of a package), `level_conflict` (package price and leg rates disagree).

The side is an inference about who crossed the spread. It goes to the output file only, never into the store.

## Reconciling EOD spread candidates (`flow-radar reconcile`)

Matches unflagged `candidate_invoice` outrights against CME Treasury futures EFP/block prints and `candidate_mms` outrights against FINRA TRACE Treasury prints one-to-one within time and size tolerances (respecting capped SDR notionals as floors), writing a sidecar file without mutating the store:

```bash
flow-radar reconcile --date 2026-12-15 --efp efp.parquet --trace trace.parquet -o reconciled.parquet
flow-radar brief --date 2026-12-15 --reconciled reconciled.parquet
```

- **`--efp`:** `ts` (tz-aware), `contract` (e.g. `TYH7`), and `dv01` (USD/bp) or `contracts` (optional `yield_pct` recovers implied spread in bp).
- **`--trace`:** `ts` (tz-aware), `maturity_date` (`YYYY-MM-DD`), and one of `dv01`, `notional`, or `par_mm` (optional `yield_pct`).
- Passing `--reconciled` to `flow-radar brief` promotes matched candidates into Swap Spreads (`Invoice` / `MMS`) and reports reconciled totals alongside remaining EOD candidates.

## DV01 and the meaningful flag

[`config/dv01_static.yaml`](config/dv01_static.yaml) holds DV01 in USD per bp per 1mm notional by maturity, interpolated linearly for any maturity. A forward start uses DV01(start + tenor) − DV01(start). `meaningful` is true when a structure's DV01 is at least `meaningful_cutoff_usd` ($200,000/bp).

## What this tool does not do

- Report paid or received as fact. The public file carries no side, and the store never does; `flow-radar compare` infers one from your mids, into a separate file.
- Classify sectors, principal components or pressure, or roll risk up.
- Convert upfront trades to a par-equivalent rate. The coupon and cash amount are stored for a downstream service to convert.
- Count unwinds as flow.

## Known approximations

- DV01 is a static table, not curve-built.
- Capped notionals (a trailing `+`) are stored at the cap with `notional_capped = true`; treat their size and DV01 as floors.
- Seasoned trades (effective before execution) are measured by remaining maturity from the execution date.
- Many package spreads are filed in percent rather than decimal; these are read as percent when that agrees with the leg rates (`package_spread_percent`). Others measure a different spread (likely swap-spread packages whose Treasury legs are not in this file); those are not used and show in the report.

## Tests

```bash
pytest -q
```

## Design

[Retool design](docs/superpowers/specs/2026-11-12-flow-record-retool-design.md) (current); [v1 design](docs/superpowers/specs/2026-07-22-sdr-structure-id-design.md) (superseded in part).
