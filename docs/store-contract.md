# Store contract

What a consumer of the Flow Radar store, such as a pricing service that adds
then-live mids and infers side, can rely on. The code is the authority: the
schemas are `LEG_SCHEMA` and `STRUCTURE_SCHEMA` in
[`src/flow_radar/store.py`](../src/flow_radar/store.py), and a test
(`tests/test_store.py`) pins the column order.

## Layout and freshness

```
<root>/legs/date=YYYY-MM-DD/part.parquet
<root>/structures/date=YYYY-MM-DD/part.parquet
<root>/manifest/date=YYYY-MM-DD.json
```

- **Partition date:** the New York calendar date of `execution_ts`, weekends included.
- **Rewriting:** each run loads the last `lookback` weekdays of DTCC files (5 by default) and rewrites every calendar date from the first of them through the file date.
  - Partitions are replaced atomically, so a reader never sees a half-written file.
  - A partition can change on the next few runs as corrections, cancellations and late reports arrive.
  - Treat a date as settled once it is older than the window, about 7 calendar days. Until then, re-read it rather than caching it.
- **Stable identities:**
  - `leg_key`, `structure_key` and `package_id` are deterministic, so a consumer can join and re-join on them across runs.
  - A `structure_key` changes only if its set of legs changes.
- **No side anywhere:** the public file carries no pay/receive side, and neither does the store. Inferring side is the consumer's job.

## legs

One row per USD SOFR fixed/float swap as it traded, including legs that never matched into a structure.

| Column | Type | Meaning |
|---|---|---|
| `leg_key` | string | Dissemination ID of the trade's first report. Primary key. |
| `dissemination_id` | string | Dissemination ID of the report its current terms came from (after any MODI/CORR). |
| `original_dissemination_id` | string? | As reported on that report. |
| `status` | string | `active` or `cancelled` (an EROR report cancelled it). Cancelled legs are kept, but they are never matched or counted. |
| `action_type` | string? | Action type of the report its terms came from (`NEWT`, `MODI`, `CORR`). |
| `event_type` | string? | As reported (e.g. `TRAD`). |
| `execution_ts` | timestamp[us, UTC] | When it traded, to the second. **Use this for the mid lookup.** It falls back to `event_ts` if the report has none. Block trades are disseminated late but keep their true execution time. |
| `event_ts` | timestamp[us, UTC] | Event time of the first report. |
| `source_file_date` | date | DTCC file date the first report came from. |
| `terminated_ts` | timestamp[us, UTC]? | Event time of a later TERM report, if any. A termination is noted here; it does not cancel the trade or remove its flow. |
| `termination_event` | string? | Event type of that TERM report. |
| `effective_date` | date | Start date as reported. |
| `expiration_date` | date | End date as reported. |
| `tenor_years` | float | Years from start to end (365.25-day years). The start is the trade date, or the effective date for a spot start (effective within 7 days). Values within 21 days of a whole year snap to that year. |
| `tenor_label` | string | `10y`, `9m`, `29.7y`, … for display. |
| `forward_start_years` | float | Years from trade date to effective date when that gap is over 7 days, else 0. A 1y5y has `forward_start_years=1`, `tenor_years=5`. |
| `notional` | float | USD notional as first traded (after any CORR). |
| `current_notional` | float | USD notional on the latest report. |
| `notional_capped` | bool | DTCC rounded and capped the notional (it was reported with a trailing `+`), so `notional` is a floor and DV01 is understated. |
| `fixed_rate_pct` | float? | Fixed rate in percent: `4.12203` means 4.12203%. It comes from leg 1, or from leg 2 when leg 1 is the float leg. |
| `upfront_amount` | float? | Sum of the `UFRO` (upfront) amounts reported for the leg, as disseminated. The public file does not say which counterparty paid it. |
| `upfront_type` | string? | `UFRO` when an upfront was reported, else null. A leg with an upfront is off-market: its fixed rate is not a market level. |
| `dv01` | float | **An estimate for sizing only:** USD per bp from a static tenor table ([`config/dv01_static.yaml`](../config/dv01_static.yaml)), forward legs as end minus start. Recompute with your own curve. |
| `package_indicator` | bool | The report says it was part of a package. |
| `package_price` | float? | As reported, untouched. See `package_price_notation`. |
| `package_price_notation` | int? | CFTC code: 1 monetary, 3 decimal, 4 bp. |
| `package_spread` | float? | As reported, untouched. Some filers put a decimal spread in percent; see the structure's `level_source`. |
| `package_spread_notation` | int? | CFTC code, as above. |
| `package_legs` | int? | Number of legs in this leg's SDR package; null if not a package. Packages over 20 legs and seasoned consolidation packages are stored, but never matched or counted. |
| `package_id` | string? | Identity of that package: `pkg-` plus the first 16 hex characters of the SHA-1 of its sorted leg keys. Legs sharing a `package_id` traded together. Null if not a package. |
| `compression` | bool | True when the leg belongs to a compression or book-consolidation package (`package_legs > 20`, same-sector N-into-M seasoned consolidation, multi-coupon `UFRO` IMM roll or same-end/multi-tenor coupon consolidation, ≥9-leg seasoned roll-up, or ≥5-leg strictly-majority seasoned portfolio unwind across ≥4 maturities). Stored in `legs` but excluded from `structures` and manifest risk totals. |
| `cleared` | string? | DTCC `Cleared` field, as reported (e.g. `Y`, `N`, `I`). |
| `block` | bool | Reported as a block trade. |
| `platform` | string? | DTCC `Platform identifier`, as reported, e.g. `TWSF`. |
| `underlier` | string | Floating-rate index as reported. |
| `embedded_option_type` | string? | DTCC `Embedded Option type` when present (e.g. `MDET`, `OPET`). `CANC` (cancellable swaps) are rejected during normalization. |
| `prime_brokerage` | bool | True when reported with `Prime brokerage transaction indicator = TRUE`. |
| `post_priced` | bool | True when reported with `Post-priced swap indicator = true`. |
| `structure_key` | string? | The structure this leg belongs to; null if it is unmatched, cancelled or in a compression. |

## structures

One row per outright, swap-vs-Treasury spread, curve, or fly identified from active legs.

| Column | Type | Meaning |
|---|---|---|
| `structure_key` | string | First 16 hex characters of the SHA-1 of the sorted leg keys. Primary key. |
| `execution_ts` | timestamp[us, UTC] | Earliest execution time among its legs. |
| `event_ts` | timestamp[us, UTC] | Earliest event time among its legs. |
| `structure_type` | string | `outright`, `spread` (swap vs. Treasury), `curve`, or `fly`. |
| `label` | string | Human-readable, e.g. `10y HL 50mm -39.4`, `TYH7 Invoice 350mm`, `5y10y30y Fly 56mm -4.3`. For display, never for parsing. |
| `tenors` | string | Leg tenor labels joined by `\|`, in ascending tenor order. |
| `size_mm` | float | Notional in millions of the sizing leg: the outright/spread leg, the short leg of a curve, or the shorter wing of a fly. |
| `dv01` | float | DV01 of the sizing leg, from the same static estimate as `legs.dv01`. |
| `meaningful` | bool | `dv01` at or above the cutoff in force when it was written. |
| `level` | float? | Traded level. Outright: fixed rate in percent. Spread, curve, and fly: bp. Null when it can't be recovered. |
| `level_source` | string | Where `level` came from; see below. |
| `level_convention` | string | `curve=long-short; fly=2*belly-wings; bp`. **The sign always comes from the leg rates, never from the package field**, which may encode side. |
| `raw_package_value` | float? | The package price or spread as reported, untouched. |
| `confidence` | string | `high`, `medium` or `low`: how well the leg sizes fit the structure's DV01 ratio. Capped at `medium` when the level is unrecovered or the package disagrees with the leg rates. |
| `n_legs` | int | 1, 2 or 3. |
| `leg_keys` | string | `leg_key`s joined by `\|`, in ascending end-maturity order. Join to `legs` on these, or on `legs.structure_key`. |
| `swap_spread` | bool | True for confirmed SOFR swap-vs-Treasury spreads (single-leg `spread` structures and multi-leg curve/fly spread boxes). |
| `spread_kind` | string? | Confirmed: `hl` (headline), `mms` (matched-maturity), `invoice` (CBOT futures CTD), `box` (multi-leg curve box), `other`. Unflagged `outright` candidates awaiting EOD TRACE/EFP reconciliation: `candidate_mms`, `candidate_invoice`. |
| `spread_ref` | string? | Benchmark or contract reference, e.g. `10y HL`, `10y MMS (Nov36)`, `TYH7 Invoice`, `2y/10y Box`. |
| `capped` | bool | True if any constituent leg had a CFTC-capped notional (trailing `+`), meaning reported size/DV01 may be a floor. |
| `status` | string | `active`. Cancelled legs are never matched, so cancelled structures do not occur today. |

### level_source

| Value | Meaning |
|---|---|
| `fixed_rate` | Outright at market: the leg's fixed rate. |
| `leg_rates` | Curve or fly computed from its legs' fixed rates. |
| `package_price` / `package_spread` | Magnitude from the package field, confirmed by the leg rates within 0.5bp; sign from the leg rates. |
| `package_spread_percent` | As `package_spread`, but the filer put a decimal spread in percent, so it was read ×100 and confirmed the same way. |
| `unrecovered_upfront` | A leg carries an upfront, so the fixed rate is off-market and no level is given. **With a curve this is recoverable:** price the leg at its fixed rate, and compare that value with `upfront_amount`. |
| `unrecovered_sign` | The package field gives a magnitude, but the leg rates can't settle its sign. |
| `unrecovered` | No usable source. |

## For a pricing consumer

- **Price legs, not structures.** Each leg row has dates, fixed rate, notional, upfront and execution time. That is everything needed to value it at a then-live curve, and to compare its traded rate (or upfront) with mid. The structure `level` is a convenience summary.
- **Infer side per leg, then combine** using `leg_keys`. For a curve or fly, the leg order and `level_convention` say which leg is long and which is short.
- **Use only `status == "active"` legs.** Exclude `compression == True` (packages over 20 legs and seasoned book consolidations) from flow, the same way Flow Radar does.
- **Rolls and switches come tagged in the manifest:**
  - a roll is a two-leg curve whose legs end less than 0.6 years apart (up to two IMM quarters, e.g. Dec→Mar or Dec→Jun IMM rolls);
  - a switch is two same-dates, same-notional outrights in one `package_id`.
  - Both have legs that largely offset. Decide how to treat them, but don't count them twice as new risk.
