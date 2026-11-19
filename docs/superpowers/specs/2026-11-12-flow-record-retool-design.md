# Flow Radar Retool — Accurate Flow Record (Stage One: Daily)

**Date:** 2026-11-12
**Status:** Ready for owner approval (all owner questions answered)
**Supersedes in part:** `2026-07-22-sdr-structure-id-design.md` (v1). The fetch → normalize → cluster → match → emit shape stays; what the output is for, and what it must contain, changes.

## Intent

Flow Radar becomes the **record-keeper** for USD SOFR swap flow printed to the DTCC public SDR. It turns raw prints into structures (outrights, spreads, flies) with a trustworthy traded level, a risk size, and precise timestamps, and stores them durably.

Other services, not this tool, will consume that record to:

- infer whether each flow was paid or received, by comparing its level with the then-mid at its timestamp;
- roll risk up through layers (broad sector, key point, exact point) and judge where pressure is building;
- spot patterns, with an agent reading the record.

So the value of this tool is entirely in being **accurate, complete, and re-priceable**. A wrong level here poisons the side inference downstream. Classification and judgement are deliberately kept out.

## Goals (stage one)

1. **Levels are what actually traded.** Today spread and fly levels are computed by differencing leg fixed rates. On real data most package legs carry standardized coupons with an upfront payment, so those levels are artifacts (`3s5s 50mm 0`, `2s5s 50mm -25`). Levels must come from the SDR package price / package spread fields, read with their notation codes.
2. **Every point is kept.** Odd tenors (6y, 8.5y, sub-1y) and forward starts are recorded as they are. About 15% of legs are off the benchmark grid today and are sidelined; a large 6y print is a signal for the consumers.
3. **Per-leg detail sits under every structure,** enough for another service to re-price each leg later.
4. **Stable identity.** Amendments and cancellations update the original record rather than appearing as new flow.
5. **A durable store, written by upsert, one day at a time.** Re-running a day is safe and gives the same result.
6. **DV01 on every leg and structure,** plus a simple `meaningful` flag from one configurable cutoff. The full record is always kept; the flag highlights, it does not filter.
7. **A validation check on every run** comparing computed levels to package prices where both exist.

## Non-goals

- Paid/received (direction) inference. The public file has no side. The dead direction logic in the matchers is removed and the record says nothing about side.
- Sector, principal-component, or pressure classification; rollups; pattern spotting.
- Dashboards, alerts, Slack.
- A curve-built DV01. DV01 stays table-based (see below).
- Intraday ingestion — that is stage two (below), not built now.
- Rolls, switches, packs, and other new structure types.

## Anti-goals

- **A confident wrong level.** Where the traded level cannot be recovered, the record says so (`level` empty, `level_source` explains why). Never fall back silently to a coupon difference.
- **Invented structure.** Do not force packages outside tolerance; large dumps stay as outrights.
- **Double-counted flow** from amendments, corrections, or re-runs.
- **Judgement creeping in.** If a field requires a market view to compute, it belongs downstream.

## What the real data looks like (measured on 2026-07-21 and 07-22)

These facts drive the design; the builder should re-measure rather than trust them blindly.

- ~3,300–3,500 USD SOFR vanilla legs kept per day from 21k–32k rows; ~58% are package legs.
- No pay/receive column exists in the public file.
- Package legs on 07-22 (2,060): ~1,250 have `Package transaction price` in notation `1` (a USD amount — an upfront), most also carrying an `Other payment amount` of type `UFRO` per leg; ~150 have price in notation `3` (decimal rate); ~650 have `Package transaction spread` in notation `3`; a few in notation `4` or `1`.
- Decimal-notation price validates cleanly: a 5y10y30y fly computed at 4.336bp from leg rates has package price `-0.0004336` — same magnitude, opposite sign.
- `Package transaction spread` values in notation `3` are inconsistent in scale (e.g. `-0.00014375` and `0.2958` both appear), so they cannot be trusted without a sanity band.
- ~260 non-package legs per day also carry an upfront (off-market coupon outrights), so their `Fixed rate` is a coupon, not the traded rate.
- 72 kept legs on 07-22 are `Action type = MODI` with an `Original Dissemination Identifier`; today they are counted in addition to the originals.
- 90 kept legs have a capped notional (trailing `+`), currently treated as exact.
- Execution timestamp differs from event (dissemination) timestamp on 100–200 kept legs per day.
- 28 package groups exceed 8 legs (compression / book dumps).

## Decisions made with the owner

- This tool does not infer direction; it stores timestamped price data another service cross-references against the then-mid.
- Classification, rollups and judgement live in other services. No layer or sector config here.
- Full record kept; DV01 cutoff is a highlight flag on top.
- Staged: daily first; continuous updates within defined observation windows is the target state.

## Builder-level calls (made by the designer, open to challenge)

### Level and its source

Every structure gets `level` (nullable) and `level_source`, one of:

| `level_source` | When | Level |
|---|---|---|
| `package_price` | package price in decimal notation, within a sanity band | from the package price, converted to bp |
| `package_spread` | package spread in decimal or bp notation, within a sanity band | from the package spread, in bp |
| `leg_rates` | no usable package field **and** no leg carries an upfront | computed from leg fixed rates (existing formulas) |
| `fixed_rate` | outright with no upfront | the leg's fixed rate (%) |
| `unrecovered_upfront` | any leg carries an upfront / price is a USD amount | empty |
| `unrecovered` | nothing usable | empty |

- **Upfront trades are not converted to a par-equivalent level in stage one.** Converting an upfront needs an annuity and the sign of the payment (who paid it is not public), which takes a market view. The raw ingredients (coupon, upfront amount, package price, notation) are stored per leg so a downstream service can do it. The owner confirmed this: it leaves roughly 60% of package legs without a level from this tool, by design.
- **Sign convention:** spread = long-tenor rate minus short-tenor rate; fly = 2 × belly − wings; both in bp. `level` is **always** in this convention, whatever its source, so a consumer can compare it with a mid without checking the source. It is stated in the README and in a `level_convention` field that is constant across rows.
- When the level comes from a package field, the package supplies the **magnitude** and the leg rates supply the **sign** (the sign of the same expression computed from leg fixed rates). The package's own signed value is stored untouched in `raw_package_value`; it may encode side and is the downstream service's to interpret. If the leg rates cannot give a sign (legs carry upfronts, or the leg-rate level is within the agreement band of zero), `level` is left empty with `level_source = unrecovered_sign` rather than guessed.
- The agreement check compares absolute values.
- Notation code meanings (`1` monetary, `3` decimal, `4` basis points) must be confirmed against the CFTC/DTCC public dissemination spec before relying on them.

### DV01

- Keep the YAML table of DV01 per mm by tenor. Interpolate linearly in maturity for any tenor; extend the table down to short tenors (3m, 6m) so sub-1y legs are covered.
- Forward starts: DV01 = DV01(end) − DV01(start), where start and end are measured from the trade date. Approximate, and labelled as such.
- Capped notionals: DV01 is computed on the capped figure and the leg carries `notional_capped = true`; consumers treat it as a floor.
- `meaningful` = structure DV01 ≥ a cutoff in the same YAML (structure DV01 for a spread or fly is the DV01 of one wing / the front leg, matching the existing size convention). The default cutoff is a placeholder the owner will tune.

### Identity and lifecycle

- **Loader fix first:** identifier columns must be read as strings. `Original Dissemination Identifier` is currently read as a float and loses precision, so no amendment can be linked to its original. Lifecycle counts quoted above (e.g. "72 MODI legs") were measured before this fix and must be re-measured.
- A leg's stable key is the dissemination identifier of its first report (follow `Original Dissemination Identifier` back when present).
- **The record holds what traded** (confirmed by the owner: original only, unwinds are not flow):
  - `EROR` (reported in error) → leg `status = cancelled`, excluded from structures.
  - A correction or amendment that fixes the report replaces the leg's terms; the leg keeps its original execution time and its first-seen event time, so it still clusters with its package siblings.
  - `TERM` (early termination, novation, exercise, clearing) does **not** erase the trade. The original stays as traded; the leg gains `terminated_ts` and `termination_event`. The unwind is not recorded as new flow.
  - A `MODI` that changes notional does not overwrite the traded size: `notional` stays as first traded and `current_notional` holds the latest.
  - Lifecycle rows for trades not in the store (executed before the lookback window) are dropped and counted in the report. They never count as new flow.
- A structure's key is derived deterministically from its sorted leg keys, so re-runs upsert rather than duplicate.

### What "a day" is

- The cached DTCC zips are the raw layer and are never modified. The `legs` and `structures` tables are **derived** and can always be rebuilt from them.
- A DTCC file is a UTC day; the store is partitioned by **execution date in US/Eastern**. One execution day therefore spans two files, and late reports and amendments arrive in later files still.
- A run for file date D loads every cached file in a lookback window ending at D (default 5 business days, configurable), resolves lifecycle across the whole window, and rewrites every execution-date partition inside the window. Trades executed before the window are dropped as late reports and counted. Idempotent means: the same set of cached files gives the same partitions.
- Matching clusters on **execution timestamp** plus package key, not event timestamp, so amended legs stay with their siblings. `event_ts` is the first-seen event timestamp (the file has no true dissemination time). The builder should measure how many package groups this splits versus event-time clustering and fall back to grouping by package key within a short execution-time tolerance if the split rate is material.

### Structure matching

- Keep the existing approach: partition by SDR package key within an exact timestamp, match fly → spread → outright by DV01 ratio within tolerance, large groups (> 8 legs) emit as outrights.
- Remove the pay/receive checks (they never discriminate).
- Odd tenors may now take part in spread/fly matching **only inside an SDR-linked package** (the package link is the evidence). In the unlinked same-timestamp pool, matching stays benchmark-only, because coincidence is too likely.
- Tenor labels gain forward-start notation where the start is beyond spot (e.g. `1y5y`); the exact dates are always in the leg record.
- Where a decimal package price exists, agreement between it and the leg-rate level raises confidence; disagreement beyond a small band lowers it and is counted in the validation report.

### The store

Date-partitioned Parquet under a configurable root (default `data/`, git-ignored):

```
data/legs/date=YYYY-MM-DD/part.parquet
data/structures/date=YYYY-MM-DD/part.parquet
```

Each run rewrites the partitions in its window atomically — that is the upsert (see "What a day is").

**`legs`** — one row per leg:
`leg_key, dissemination_id, original_dissemination_id, status, action_type, event_type, execution_ts, event_ts, source_file_date, terminated_ts, termination_event, effective_date, expiration_date, tenor_years, tenor_label, forward_start_years, notional, current_notional, notional_capped, fixed_rate_pct, upfront_amount, upfront_type, dv01, package_indicator, package_price, package_price_notation, package_spread, package_spread_notation, package_legs, package_id, cleared, block, platform, underlier, structure_key`

**`structures`** — one row per structure:
`structure_key, execution_ts, event_ts, structure_type, label, tenors, size_mm, dv01, meaningful, level, level_source, level_convention, raw_package_value, confidence, n_legs, leg_keys, status`

`execution_ts` is the time to use for cross-referencing against a mid; `event_ts` is when it was published.

The existing CSV/Parquet `-o` export stays as a convenience view of `structures`.

### Validation report

Each run prints and saves (alongside the partition) counts of: rows, legs kept and rejects by reason; structures by type; structures by `level_source`; package-price vs leg-rate level agreement (count, share within band, worst disagreements); amendments applied; capped legs; structures flagged meaningful.

### Tests

Add a small real-data fixture (a few dozen rows cut from a cached day, covering: decimal-price fly, upfront spread, package-spread pair, MODI amendment, capped notional, odd tenor, forward start, large dump) and test the pipeline end to end against it, plus unit tests for level sourcing, DV01 interpolation, lifecycle resolution and idempotent re-runs.

## Left to the builder

- Sanity bands for package price/spread values and the agreement band.
- Exact interpolation and short-end table values.
- Module layout, naming, how the uncommitted package-partitioning work is folded in (it should be committed as the baseline first).
- CLI shape for the store root and for re-running a day.
- Holiday handling for `--latest` (try back a few days on a missing file).

## Stage two (later, not in this build)

Ingest DTCC intraday slice files during defined observation windows, appending to the same store with the same keys and lifecycle rules. Stage one must not make this hard: lifecycle resolution and matching must work on "the day so far", and a partition must be rewritable as more of the day arrives. The slice file format and cadence are unverified.

## Questions for the owner

1. ~~Upfront trades.~~ **Decided by the owner (2026-11-12):** store the coupon and cash amount; the downstream service converts. This tool leaves `level` empty for them.
2. ~~Unwinds and resizes.~~ **Decided by the owner:** original only. A trade stays as originally traded when later terminated, novated or resized; the unwind is not recorded as flow.
3. ~~Meaningful cutoff.~~ **Decided by the owner:** placeholder for now. Default is $50k per bp (the designer's number), in the config file, to be tuned by the owner after seeing output.
