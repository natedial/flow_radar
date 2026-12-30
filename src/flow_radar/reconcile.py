"""Phase 2 EOD reconciliation for unflagged swap-vs-Treasury spread candidates.

Matches `candidate_invoice` outrights against CME Treasury futures EFP/block
prints and `candidate_mms` outrights against FINRA TRACE Treasury bond prints,
producing a sidecar reconciliation table without mutating the raw SDR store.

Inputs (`.parquet` or `.csv`, or a directory of `.parquet` files):
- EFP feed (`load_efp`): `ts` (tz-aware), `contract` (e.g. `TYH7`), and either
  `dv01` (USD/bp) or `contracts` (converted via `CBOT_DV01_PER_CONTRACT`);
  optional `yield_pct` (CTD yield in percent).
- TRACE feed (`load_trace`): `ts` (tz-aware), `maturity_date` (`YYYY-MM-DD`),
  and one of `dv01` (USD/bp), `notional` (USD), or `par_mm` (USD millions);
  optional `yield_pct` (Treasury yield in percent).
"""

from __future__ import annotations

import json
import math
import re
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

DEFAULT_MAX_TIME_DIFF = timedelta(seconds=120)
DEFAULT_SIZE_TOL = 0.25

MATCHED = "matched"
NO_MATCH = "no_match"
NO_FEED = "no_feed"

# Approximate CBOT Treasury futures DV01 (USD/bp per contract) used only when an
# EFP feed supplies `contracts` without an explicit `dv01` column.
CBOT_DV01_PER_CONTRACT: dict[str, float] = {
    "TU": 36.0,
    "FV": 44.0,
    "TY": 62.0,
    "UXY": 88.0,
    "TN": 88.0,
    "US": 150.0,
    "WN": 225.0,
    "UB": 225.0,
}

_CONTRACT_ROOT_RE = re.compile(r"^([A-Z]{2,3})[HMUZ]\d$")
_HAS_ZONE = r"(?:Z|[+-]\d{2}:?\d{2})$"

RECONCILE_COLUMNS = (
    "structure_key",
    "execution_ts",
    "original_spread_kind",
    "original_spread_ref",
    "dv01",
    "capped",
    "reconciled",
    "reconciled_kind",
    "reconciled_ref",
    "reconcile_source",
    "reconcile_status",
    "match_ts",
    "match_time_diff_s",
    "match_size_ratio",
    "reconciled_spread_bp",
)


def _read_table_files(path: Path) -> pd.DataFrame:
    path = Path(path)
    if path.is_dir():
        files = sorted(path.glob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"No .parquet files in {path}")
    else:
        files = [path]
    frames = []
    for f in files:
        suffix = f.suffix.lower()
        if suffix not in {".parquet", ".csv"}:
            raise ValueError(f"Unsupported file format {f.suffix!r}; use .parquet or .csv")
        frames.append(pd.read_parquet(f) if suffix == ".parquet" else pd.read_csv(f))
    return pd.concat(frames, ignore_index=True)


def _parse_zoned_ts(series: pd.Series, label: str) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(series):
        zoned = series.dt.tz is not None
    else:
        s = series.astype(str).str.strip()
        zoned = bool(s.str.contains(_HAS_ZONE).all())
        series = s
    if not zoned:
        raise ValueError(f"{label} `ts` needs a time zone on every row, e.g. 2026-12-15T15:00:00Z")
    out = pd.to_datetime(series, utc=True, errors="coerce", format="ISO8601")
    if out.isna().any():
        raise ValueError(f"{label} `ts` contains unreadable timestamps")
    return out


def _contract_root(contract: str) -> Optional[str]:
    m = _CONTRACT_ROOT_RE.match(contract)
    return m.group(1) if m else None


def clean_efp(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize a CME Treasury futures EFP/block print table."""
    if df.empty:
        return pd.DataFrame(columns=["ts", "contract", "dv01", "yield_pct"])
    missing = {"ts", "contract"} - set(df.columns)
    if missing:
        raise ValueError(f"EFP table missing required columns: {sorted(missing)}")
    if "dv01" not in df.columns and "contracts" not in df.columns:
        raise ValueError("EFP table needs either `dv01` (USD/bp) or `contracts`")

    ts = _parse_zoned_ts(df["ts"], "EFP")
    contracts_code = df["contract"].astype(str).str.strip().str.upper()

    if "dv01" in df.columns:
        dv01 = pd.to_numeric(df["dv01"], errors="coerce").astype(float)
    else:
        qty = pd.to_numeric(df["contracts"], errors="coerce").astype(float)
        dv01_per = contracts_code.map(lambda c: CBOT_DV01_PER_CONTRACT.get(_contract_root(c) or "", math.nan))
        if dv01_per.isna().any():
            bad = sorted(contracts_code[dv01_per.isna()].unique().tolist())
            raise ValueError(f"EFP table has unrecognized CBOT contract(s) without `dv01`: {bad}")
        dv01 = qty * dv01_per

    if not np.isfinite(dv01.to_numpy()).all() or (dv01 <= 0).any():
        raise ValueError("EFP `dv01`/`contracts` values must be finite and positive")

    yield_pct = (
        pd.to_numeric(df["yield_pct"], errors="coerce").astype(float)
        if "yield_pct" in df.columns
        else pd.Series(math.nan, index=df.index, dtype=float)
    )
    out = pd.DataFrame({"ts": ts, "contract": contracts_code, "dv01": dv01, "yield_pct": yield_pct})
    return out.sort_values("ts", kind="stable").reset_index(drop=True)


def load_efp(path: Path) -> pd.DataFrame:
    """Load and validate CME Treasury futures EFP/block prints from .parquet or .csv."""
    return clean_efp(_read_table_files(path))


def clean_trace(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize a FINRA TRACE Treasury print table."""
    if df.empty:
        return pd.DataFrame(columns=["ts", "maturity_date", "dv01", "notional", "yield_pct"])
    missing = {"ts", "maturity_date"} - set(df.columns)
    if missing:
        raise ValueError(f"TRACE table missing required columns: {sorted(missing)}")
    if not ({"dv01", "notional", "par_mm"} & set(df.columns)):
        raise ValueError("TRACE table needs one of `dv01`, `notional`, or `par_mm`")

    ts = _parse_zoned_ts(df["ts"], "TRACE")
    mat_raw = df["maturity_date"]
    mat_dates: list[date] = []
    for v in mat_raw:
        if isinstance(v, pd.Timestamp):
            mat_dates.append(v.date())
        elif isinstance(v, date):
            mat_dates.append(v)
        else:
            try:
                mat_dates.append(date.fromisoformat(str(v).strip()[:10]))
            except ValueError:
                raise ValueError(f"TRACE `maturity_date` has invalid date {v!r}") from None

    dv01 = (
        pd.to_numeric(df["dv01"], errors="coerce").astype(float)
        if "dv01" in df.columns
        else pd.Series(math.nan, index=df.index, dtype=float)
    )
    if "notional" in df.columns:
        notional = pd.to_numeric(df["notional"], errors="coerce").astype(float)
    elif "par_mm" in df.columns:
        notional = pd.to_numeric(df["par_mm"], errors="coerce").astype(float) * 1_000_000.0
    else:
        notional = pd.Series(math.nan, index=df.index, dtype=float)

    has_size = (dv01.notna() & (dv01 > 0)) | (notional.notna() & (notional > 0))
    if not has_size.all():
        raise ValueError("TRACE rows must have a finite positive `dv01`, `notional`, or `par_mm`")

    yield_pct = (
        pd.to_numeric(df["yield_pct"], errors="coerce").astype(float)
        if "yield_pct" in df.columns
        else pd.Series(math.nan, index=df.index, dtype=float)
    )
    out = pd.DataFrame(
        {"ts": ts, "maturity_date": mat_dates, "dv01": dv01, "notional": notional, "yield_pct": yield_pct}
    )
    return out.sort_values("ts", kind="stable").reset_index(drop=True)


def load_trace(path: Path) -> pd.DataFrame:
    """Load and validate FINRA TRACE Treasury prints from .parquet or .csv."""
    return clean_trace(_read_table_files(path))


def load_reconciled(path: Path) -> pd.DataFrame:
    """Load a reconciliation sidecar file (.parquet, .csv, or .json) for `flow-radar brief`."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        df = pd.read_parquet(path)
    elif suffix == ".csv":
        df = pd.read_csv(path)
    elif suffix == ".json":
        payload = json.loads(path.read_text())
        df = pd.DataFrame(payload if isinstance(payload, list) else payload.get("reconciled", []))
    else:
        raise ValueError(f"Unsupported reconciled file format {path.suffix!r}; use .parquet, .csv, or .json")
    required = {"structure_key", "reconciled", "reconciled_kind", "reconciled_ref"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Reconciled file missing required columns: {sorted(missing)}")
    out = df.copy()
    out["structure_key"] = out["structure_key"].astype(str)
    out["reconciled"] = out["reconciled"].fillna(False).astype(bool)
    return out


def _size_matches(ext_size: float, leg_size: float, *, capped: bool, size_tol: float) -> tuple[bool, float]:
    if leg_size <= 0 or ext_size <= 0:
        return False, math.nan
    ratio = ext_size / leg_size
    if capped:
        return ratio >= (1.0 - size_tol), ratio
    return abs(ratio - 1.0) <= size_tol, ratio


def _spread_bp_from_yield(leg, yield_pct: float) -> Optional[float]:
    if (
        pd.isna(yield_pct)
        or not math.isfinite(yield_pct)
        or leg is None
        or not pd.isna(leg.upfront_type)
        or pd.isna(leg.fixed_rate_pct)
    ):
        return None
    return round((float(leg.fixed_rate_pct) - float(yield_pct)) * 100.0, 3)


def reconcile_candidates(
    structures: pd.DataFrame,
    legs: pd.DataFrame,
    *,
    efp: Optional[pd.DataFrame] = None,
    trace: Optional[pd.DataFrame] = None,
    max_time_diff: timedelta = DEFAULT_MAX_TIME_DIFF,
    size_tol: float = DEFAULT_SIZE_TOL,
) -> pd.DataFrame:
    """Reconcile `candidate_invoice` (vs EFP) and `candidate_mms` (vs TRACE) one-to-one.

    Returns one row per active candidate structure with match evidence and, when
    the external print carries `yield_pct` and the swap has no upfront, the
    implied swap spread in basis points. Never mutates the store.
    """
    if structures.empty or "spread_kind" not in structures.columns:
        return pd.DataFrame(columns=list(RECONCILE_COLUMNS))

    active = structures[structures["status"] == "active"]
    cands = active[active["spread_kind"].isin(["candidate_invoice", "candidate_mms"])].copy()
    if cands.empty:
        return pd.DataFrame(columns=list(RECONCILE_COLUMNS))

    efp_df = clean_efp(efp) if efp is not None else None
    trace_df = clean_trace(trace) if trace is not None else None
    leg_of = {l.leg_key: l for l in legs.itertuples(index=False)} if not legs.empty else {}
    max_secs = max_time_diff.total_seconds()

    # Build all valid (score, cand_idx, ext_idx, match_info) edges for one-to-one greedy matching
    # Separate pools for EFP and TRACE so indices never collide.
    efp_edges: list[tuple[float, float, int, int, dict]] = []
    trace_edges: list[tuple[float, float, int, int, dict]] = []

    cands = cands.reset_index(drop=True)
    for ci, s in enumerate(cands.itertuples(index=False)):
        leg_key = str(s.leg_keys).split("|")[0]
        leg = leg_of.get(leg_key)
        capped = bool(getattr(s, "capped", False)) or (bool(leg.notional_capped) if leg is not None else False)
        exec_ts = pd.Timestamp(s.execution_ts)
        if exec_ts.tzinfo is None:
            exec_ts = exec_ts.tz_localize("UTC")

        if s.spread_kind == "candidate_invoice" and efp_df is not None and not efp_df.empty:
            contract = str(s.spread_ref or "").strip().upper()
            pool = efp_df[efp_df["contract"] == contract]
            for ei, ext in pool.iterrows():
                dt_s = (ext["ts"] - exec_ts).total_seconds()
                if abs(dt_s) > max_secs:
                    continue
                ok, ratio = _size_matches(float(ext["dv01"]), float(s.dv01), capped=capped, size_tol=size_tol)
                if not ok:
                    continue
                efp_edges.append(
                    (
                        abs(dt_s),
                        abs(ratio - 1.0),
                        ci,
                        int(ei),
                        {
                            "reconciled_kind": "invoice",
                            "reconciled_ref": f"{contract} Invoice",
                            "reconcile_source": "efp",
                            "match_ts": ext["ts"],
                            "match_time_diff_s": round(dt_s, 3),
                            "match_size_ratio": round(ratio, 4),
                            "reconciled_spread_bp": _spread_bp_from_yield(leg, float(ext["yield_pct"])),
                        },
                    )
                )

        elif s.spread_kind == "candidate_mms" and trace_df is not None and not trace_df.empty and leg is not None:
            mat = leg.expiration_date
            if isinstance(mat, pd.Timestamp):
                mat = mat.date()
            pool = trace_df[trace_df["maturity_date"] == mat]
            for ei, ext in pool.iterrows():
                dt_s = (ext["ts"] - exec_ts).total_seconds()
                if abs(dt_s) > max_secs:
                    continue
                if not pd.isna(ext["notional"]) and float(ext["notional"]) > 0:
                    ok, ratio = _size_matches(
                        float(ext["notional"]), float(leg.notional), capped=capped, size_tol=size_tol
                    )
                else:
                    ok, ratio = _size_matches(
                        float(ext["dv01"]), float(s.dv01), capped=capped, size_tol=size_tol
                    )
                if not ok:
                    continue
                trace_edges.append(
                    (
                        abs(dt_s),
                        abs(ratio - 1.0),
                        ci,
                        int(ei),
                        {
                            "reconciled_kind": "mms",
                            "reconciled_ref": str(s.spread_ref or ""),
                            "reconcile_source": "trace",
                            "match_ts": ext["ts"],
                            "match_time_diff_s": round(dt_s, 3),
                            "match_size_ratio": round(ratio, 4),
                            "reconciled_spread_bp": _spread_bp_from_yield(leg, float(ext["yield_pct"])),
                        },
                    )
                )

    matched: dict[int, dict] = {}
    for edges in (efp_edges, trace_edges):
        edges.sort(key=lambda e: (e[0], e[1], e[2], e[3]))
        used_cands: set[int] = set()
        used_ext: set[int] = set()
        for _, _, ci, ei, info in edges:
            if ci in used_cands or ei in used_ext:
                continue
            used_cands.add(ci)
            used_ext.add(ei)
            matched[ci] = info

    rows = []
    for ci, s in enumerate(cands.itertuples(index=False)):
        info = matched.get(ci)
        if info is not None:
            rows.append(
                (
                    s.structure_key,
                    s.execution_ts,
                    s.spread_kind,
                    s.spread_ref,
                    float(s.dv01),
                    bool(getattr(s, "capped", False)),
                    True,
                    info["reconciled_kind"],
                    info["reconciled_ref"],
                    info["reconcile_source"],
                    MATCHED,
                    info["match_ts"],
                    info["match_time_diff_s"],
                    info["match_size_ratio"],
                    info["reconciled_spread_bp"],
                )
            )
        else:
            has_feed = (
                (s.spread_kind == "candidate_invoice" and efp_df is not None)
                or (s.spread_kind == "candidate_mms" and trace_df is not None)
            )
            rows.append(
                (
                    s.structure_key,
                    s.execution_ts,
                    s.spread_kind,
                    s.spread_ref,
                    float(s.dv01),
                    bool(getattr(s, "capped", False)),
                    False,
                    None,
                    None,
                    None,
                    NO_MATCH if has_feed else NO_FEED,
                    pd.NaT,
                    math.nan,
                    math.nan,
                    math.nan,
                )
            )

    out = pd.DataFrame(rows, columns=list(RECONCILE_COLUMNS))
    for col in ("dv01", "match_time_diff_s", "match_size_ratio", "reconciled_spread_bp"):
        out[col] = out[col].astype(float)
    for col in ("execution_ts", "match_ts"):
        out[col] = pd.to_datetime(out[col], utc=True)
    return out
