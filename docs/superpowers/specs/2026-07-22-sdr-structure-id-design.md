# SDR Flow Structure Identification — Design

**Date:** 2026-07-22  
**Status:** Approved — superseded in part by `2026-11-12-flow-record-retool-design.md`

## Problem

USD IRS flow posted to DTCC SDR arrives as individual legs. Traders think in structures (outrights, spreads, flies). We need a CLI that scrapes DTCC IR prints and labels each structure as best it can.

## Goals (v1)

- Fetch DTCC public IR dissemination (daily cumulative; `--date` and `--latest`)
- Filter to USD SOFR fixed/float vanilla IRS
- Cluster legs by exact dissemination timestamp
- Identify outrights, spreads, and butterflies using static tenor DV01 ratios
- Emit human labels + structured CSV/Parquet

### Label examples

| Type | Label |
|------|--------|
| Outright | `10y SFR 250mm 4.07` |
| Spread | `2s10s 250mm -12` (size = front/short leg) |
| Fly | `5y10y30y Fly 300mm -14` (size = shorter-tenor wing) |

Levels: outright = fixed rate (%); spread/fly = package level (bp). Omit trailing number if unrecovered from SDR fields.

## Non-goals (v1)

- Live dashboard, DB, Slack alerts
- Curve-based DV01 (interface only; v1 uses static table)
- Rolls / switches / packs (matcher registry ready for later)
- Intra-day slice streaming

## Architecture

```
CLI (--date / --latest)
  → Fetch DTCC IR CSV (local cache)
  → Normalize + filter USD SOFR IRS
  → Cluster by exact dissemination timestamp
  → Matcher registry (fly → spread → outright)
  → Emit labels + CSV/Parquet
```

### Components

1. **Fetch** — download `CFTC_CUMULATIVE_RATES_YYYY_MM_DD.zip` from DTCC S3 EOD path; cache locally
2. **Normalize** — map SDR columns → `SwapLeg`; keep USD SOFR vanillas / TRAD events
3. **Cluster** — group by exact dissemination timestamp
4. **DV01** — `Dv01Provider` protocol; `StaticTenorDv01` from YAML (bp DV01 per mm)
5. **Matchers** — pluggable; richest first; leftovers become outrights
6. **Emit** — label string + structured rows

## Matching rules

**Cluster:** exact timestamp only (no window).

**Fly (3 legs):** distinct tenors T1 < T2 < T3; DV01 ratios ≈ 1 : −2 : 1 within ±15%; size = shorter-tenor wing notional (mm); level = DV01-weighted fly (bp). When pay/receive is missing on SDR rows (common), match on absolute DV01 magnitudes alone.

**Spread (2 legs):** distinct tenors; opposite DV01 ≈ 1 : −1 within ±15% (or same-sign rows with matching magnitudes when direction is absent); size = short-leg mm; level in bp; label `2s10s`-style.

**Outright:** single leg or unmatched leftover; `{tenor} SFR {size}mm {rate}`.

**Confidence:** high inside tight band; medium in loose band; do not force packages outside tolerance.

## Emit schema

`timestamp, structure_type, label, tenors, size_mm, level, confidence, leg_ids, raw_notionals`

## Stack

Python 3.11+, typer, pandas, httpx, pyyaml, pytest.

## Extension points

- New matchers in `matchers/` registered in registry (rolls, switches, packs)
- `Dv01Provider` swap-in for curve-based DV01
- Emit targets beyond CSV/Parquet (DB, webhooks) without changing matchers
