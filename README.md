# Flow Radar

Identify USD SOFR IRS trade structures from DTCC SDR public dissemination prints.

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# One day (DTCC EOD cumulative rates file)
flow-radar run --date 2026-07-21 -o out.csv --report

# Latest weekday EOD
flow-radar run --latest -o out.parquet --report

# Custom DV01 table / cache / report file
flow-radar run --date 2026-07-21 -o out.csv \
  --dv01 config/dv01_static.yaml \
  --cache-dir ~/.cache/flow_radar/dtcc \
  --report --report-file report.txt
```

## Labels

| Type | Example | Size convention |
|------|---------|-----------------|
| Outright | `10y SFR 250mm 4.07` | trade notional |
| Spread | `2s10s 250mm -12` | front / short leg |
| Fly | `5y10y30y Fly 300mm -14` | shorter-tenor wing (true risk) |

Outright trailing number = fixed rate (%). Spread/fly = package level (bp). Level is omitted when SDR fields cannot recover it.

## Filtering (v1)

Kept:
- Event type TRAD (new trade)
- USD notional
- Vanilla SOFR underliers only: `USD-SOFR`, `USD-SOFR-COMPOUND`, `USD-SOFR-OIS Compound`
- Fixed rate present and in a sane percent band after DTCC decimal→percent conversion

Dropped (counted in `--report`):
- Basis (`… vs USD-SOFR…`), CME Term, ICE Swap Rate, averages
- Missing / out-of-range fixed rates, non-USD, non-TRAD
- **Seasoned / backdated** prints whose effective date is more than 14 calendar days before the event (spot T+2 and forward starts are kept)

Package matching uses **benchmark tenors only** (1y–30y grid); odd tenors still emit as outrights.

Legs sharing an SDR `Package indicator` + `Package transaction price` are matched together. Groups larger than 8 legs (compression / book dumps) emit as outrights only so combinatorial matching cannot invent fake flies.

## How it works

1. Download DTCC `CFTC_CUMULATIVE_RATES_YYYY_MM_DD.zip` (cached locally)
2. Normalize + filter USD SOFR vanillas
3. Cluster legs with the **exact** event timestamp
4. Match **fly → spread → outright** using static tenor DV01 ratios (±15% by default)
5. Emit CSV/Parquet; optional QA report

Public SDR rows often lack pay/receive. Package detection therefore keys off DV01 **magnitudes** (and tenor geometry); when direction is present, opposite-sign patterns are preferred.

## Tuning DV01

Edit [`config/dv01_static.yaml`](config/dv01_static.yaml):

```yaml
tolerance: 0.15
dv01_per_mm:
  "2y": 1.90
  "5y": 4.50
  "10y": 8.50
  "30y": 17.00
```

Values are approximate DV01 per 1mm notional. Tune to your desk; a curve-based `Dv01Provider` can replace the static table later without changing matchers.

## Tests

```bash
pytest -v
```

## Design

See [docs/superpowers/specs/2026-07-22-sdr-structure-id-design.md](docs/superpowers/specs/2026-07-22-sdr-structure-id-design.md).
