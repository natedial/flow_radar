"""Daily EOD and Intraday USD SOFR flow briefing templates rendered from the store.

Works in gross-only mode directly from `legs` and `structures` partitions, and
automatically upgrades to signed net DV01 when an optional side-enrichment table
(`structure_key`, `side`, and optional `mid_level`, `edge_bp`, `side_confidence`)
is provided.

Sign convention (when side is attached):
- Outright: `+` = paid fixed, `-` = received fixed.
- Curve (`short/long`, `long - short`): `+` = steepener (rec short, pay long),
  `-` = flattener (pay short, rec long).
- Fly (`w1/belly/w3`, `2*belly - wings`): `+` = paid belly (rec wings, pay belly),
  `-` = received belly (pay wings, rec belly).
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from datetime import date, time, timedelta
from pathlib import Path
from typing import Optional
from zoneinfo import ZoneInfo

import pandas as pd

from flow_radar.fetch.dtcc import business_days_ending
from flow_radar.manifest import _counted_legs, _end_years, _is_compressed, roll_keys, switch_keys
from flow_radar.patterns import PatternHit, detect_patterns
from flow_radar.store import read_partition

NEW_YORK = ZoneInfo("America/New_York")

SECTORS: tuple[str, ...] = (
    "Front (<=2y)",
    "Belly (3-7y)",
    "10y (8-12y)",
    "Long/Ultra (15y+)",
)

SESSIONS: tuple[str, ...] = (
    "Pre-8:30 (Asia/LDN)",
    "08:30-10:00 (Data/Open)",
    "10:00-12:00 (Late AM)",
    "12:00-14:00 (Midday/Auct)",
    "14:00-Close",
)

# Short forward starts (spot through 1-quarter IMM) roll up under the spot curve/fly theme;
# longer forwards (> 0.35y start) get a "(fwd)" suffix so their levels don't mix with spot.
_SPOT_OR_IMM_MAX_FWD_YEARS = 0.35
_BALANCED_NET_SHARE = 0.10
_WINDOW_RE = re.compile(r"^\s*(\d+)\s*([mh])\s*$", re.I)


def sector_for_end_years(end_years: float) -> str:
    if end_years <= 2.5:
        return SECTORS[0]
    if end_years <= 7.5:
        return SECTORS[1]
    if end_years <= 12.5:
        return SECTORS[2]
    return SECTORS[3]


def session_for_ny_hour(hour: float) -> str:
    if hour < 8.5:
        return SESSIONS[0]
    if hour < 10.0:
        return SESSIONS[1]
    if hour < 12.0:
        return SESSIONS[2]
    if hour < 14.0:
        return SESSIONS[3]
    return SESSIONS[4]


def parse_window_minutes(spec: str) -> int:
    """Parse a window string like '30m', '2h', '90m' into positive minutes."""
    m = _WINDOW_RE.match(spec)
    if not m:
        raise ValueError(f"Invalid window {spec!r}; expected e.g. '30m', '1h', '2h'")
    qty = int(m.group(1))
    unit = m.group(2).lower()
    mins = qty * 60 if unit == "h" else qty
    if mins <= 0:
        raise ValueError(f"Window must be positive, got {spec!r}")
    return mins


def parse_as_of_time(spec: str) -> time:
    """Parse an ET clock time like '12:00' or '14:30'."""
    parts = spec.strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"Invalid --as-of time {spec!r}; expected HH:MM (ET)")
    h, m = int(parts[0]), int(parts[1])
    return time(hour=h, minute=m)


def load_sides(path: Path) -> pd.DataFrame:
    """Load an optional side-enrichment file (.parquet, .csv, or .json)."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        df = pd.read_parquet(path)
    elif suffix == ".csv":
        df = pd.read_csv(path, dtype={"structure_key": str})
    elif suffix == ".json":
        raw = json.loads(path.read_text())
        df = pd.DataFrame(raw if isinstance(raw, list) else raw.get("sides", []))
    else:
        raise ValueError(f"Unsupported sides file format {path.suffix!r}; use .parquet, .csv, or .json")
    missing = {"structure_key", "side"} - set(df.columns)
    if missing:
        raise ValueError(f"Sides file missing required columns: {sorted(missing)}")
    out = df.copy()
    out["structure_key"] = out["structure_key"].astype(str)
    out["side"] = out["side"].fillna("unknown").astype(str).str.strip().str.lower()
    return out.drop_duplicates(subset=["structure_key"], keep="last")


def _read_optional(store_root: Path, table: str, day: date) -> Optional[pd.DataFrame]:
    try:
        return read_partition(store_root, table, day)
    except FileNotFoundError:
        return None


def _fmt_dv01_m(val: float, *, signed: bool = False) -> str:
    if signed:
        if abs(val) < 5_000:
            return "$0.0M"
        sign = "+" if val > 0 else "-"
        return f"{sign}${abs(val) / 1e6:.1f}M"
    return f"${val / 1e6:.1f}M"


def _fmt_dv01_k(val: float, *, signed: bool = False) -> str:
    if signed:
        if abs(val) < 500:
            return "$0k"
        sign = "+" if val > 0 else "-"
        return f"{sign}${abs(val) / 1e3:,.0f}k"
    return f"${val / 1e3:,.0f}k"


def _fmt_pct(num: float, den: float, *, signed: bool = False) -> str:
    if den <= 0:
        return "—"
    pct = (num / den) * 100.0
    return f"{pct:+.0f}%" if signed else f"{pct:.0f}%"


def _fmt_vs(cur: float, avg: float) -> str:
    if avg <= 0:
        return "—"
    return f"{(cur / avg - 1.0) * 100.0:+.0f}%"


def _fmt_history(found: int, asked: int) -> str:
    """How many days an average covers: '5d', or '3 of 5d' when the store is missing some."""
    return f"{asked}d" if found == asked else f"{found} of {asked}d"


def _fmt_window_label(window_minutes: int) -> str:
    if window_minutes % 60 == 0:
        return f"{window_minutes // 60}h"
    return f"{window_minutes}m"


def _theme_name(structure_type: str, tenors: str, is_fwd: bool) -> str:
    parts = tenors.split("|")
    if structure_type == "curve" and len(parts) == 2:
        if all(p.endswith("y") for p in parts):
            base = f"{parts[0][:-1]}s{parts[1][:-1]}s"
        else:
            base = f"{parts[0]}/{parts[1]}"
    elif structure_type == "fly" and len(parts) == 3:
        base = f"{''.join(parts)} Fly"
    else:
        base = tenors.replace("|", "/")
    return f"{base} (fwd)" if is_fwd else base


def _bias_label(structure_type: str, net_dv01: float, tagged_gross: float) -> str:
    if tagged_gross <= 0:
        return "—"
    if abs(net_dv01) < _BALANCED_NET_SHARE * tagged_gross:
        return "Balanced"
    if structure_type == "curve":
        return "Steepener" if net_dv01 > 0 else "Flattener"
    if structure_type == "fly":
        return "Paid belly" if net_dv01 > 0 else "Rec belly"
    return "Paid" if net_dv01 > 0 else "Rec"


def _side_display(structure_type: str, side: str) -> str:
    if side == "pay":
        if structure_type == "curve":
            return "Steep"
        if structure_type == "fly":
            return "Pay belly"
        return "Paid"
    if side == "rec":
        if structure_type == "curve":
            return "Flat"
        if structure_type == "fly":
            return "Rec belly"
        return "Rec"
    return "—"


@dataclass
class _DayPrepared:
    legs: pd.DataFrame
    structures: pd.DataFrame
    roll_keys: set[str]
    switch_keys: set[str]
    ss_keys: set[str]
    compression_legs: int
    cancelled_legs: int
    reconciled_count: int = 0
    reconciled_dv01: float = 0.0


def _prepare_day(
    legs_raw: pd.DataFrame,
    structures_raw: pd.DataFrame,
    sides: Optional[pd.DataFrame] = None,
    reconciled: Optional[pd.DataFrame] = None,
) -> _DayPrepared:
    active_legs = _counted_legs(legs_raw).copy()
    r_keys = roll_keys(active_legs)
    sw_keys = switch_keys(active_legs)

    active_structs = structures_raw[structures_raw["status"] == "active"].copy()
    if "swap_spread" not in active_structs.columns:
        active_structs["swap_spread"] = False
    if "capped" not in active_structs.columns:
        active_structs["capped"] = False

    rec_count = 0
    rec_dv01 = 0.0
    if reconciled is not None and not reconciled.empty and not active_structs.empty:
        rec_ok = reconciled[reconciled["reconciled"].fillna(False).astype(bool)]
        if not rec_ok.empty:
            kind_map = dict(zip(rec_ok["structure_key"].astype(str), rec_ok["reconciled_kind"]))
            ref_map = dict(zip(rec_ok["structure_key"].astype(str), rec_ok["reconciled_ref"]))
            hit_mask = active_structs["structure_key"].astype(str).isin(kind_map)
            if hit_mask.any():
                if "spread_kind" not in active_structs.columns:
                    active_structs["spread_kind"] = None
                if "spread_ref" not in active_structs.columns:
                    active_structs["spread_ref"] = None
                keys_hit = active_structs.loc[hit_mask, "structure_key"].astype(str)
                active_structs.loc[hit_mask, "swap_spread"] = True
                active_structs.loc[hit_mask, "structure_type"] = "spread"
                active_structs.loc[hit_mask, "spread_kind"] = keys_hit.map(kind_map)
                active_structs.loc[hit_mask, "spread_ref"] = keys_hit.map(ref_map)
                rec_count = int(hit_mask.sum())
                rec_dv01 = float(active_structs.loc[hit_mask, "dv01"].sum())

    ss_keys = set(active_structs.loc[active_structs["swap_spread"].fillna(False).astype(bool), "structure_key"])

    if not active_legs.empty:
        active_legs["end_y"] = _end_years(active_legs)
        active_legs["sector"] = active_legs["end_y"].map(sector_for_end_years)
        et = pd.to_datetime(active_legs["execution_ts"], utc=True).dt.tz_convert(NEW_YORK)
        active_legs["ny_hour"] = et.dt.hour + et.dt.minute / 60.0 + et.dt.second / 3600.0
        active_legs["session"] = active_legs["ny_hour"].map(session_for_ny_hour)
        active_legs["is_roll"] = active_legs["structure_key"].isin(r_keys)
        active_legs["is_switch"] = active_legs["structure_key"].isin(sw_keys)
        active_legs["is_ss"] = active_legs["structure_key"].isin(ss_keys)
        active_legs["is_clean"] = ~active_legs["is_roll"] & ~active_legs["is_switch"]
        active_legs["signed_dv01"] = math.nan
    else:
        for col in ("end_y", "sector", "ny_hour", "session", "is_roll", "is_switch", "is_ss", "is_clean", "signed_dv01"):
            active_legs[col] = pd.Series(dtype=object)

    if not active_structs.empty:
        et_s = pd.to_datetime(active_structs["execution_ts"], utc=True).dt.tz_convert(NEW_YORK)
        active_structs["ny_ts"] = et_s
        active_structs["ny_hour"] = et_s.dt.hour + et_s.dt.minute / 60.0 + et_s.dt.second / 3600.0
        active_structs["is_roll"] = active_structs["structure_key"].isin(r_keys)
        active_structs["is_switch"] = active_structs["structure_key"].isin(sw_keys)
        active_structs["is_clean"] = ~active_structs["is_roll"] & ~active_structs["is_switch"]

        # Map max forward_start_years and upfront leg count per structure
        if not active_legs.empty:
            fwd_max = active_legs.groupby("structure_key")["forward_start_years"].max()
            upfront_mask = active_legs["upfront_type"].notna() | (active_legs["package_price_notation"] == 1)
            uf_counts = active_legs[upfront_mask].groupby("structure_key").size()
            active_structs["is_fwd"] = active_structs["structure_key"].map(fwd_max).fillna(0.0) > _SPOT_OR_IMM_MAX_FWD_YEARS
            active_structs["upfront_legs"] = active_structs["structure_key"].map(uf_counts).fillna(0).astype(int)
        else:
            active_structs["is_fwd"] = False
            active_structs["upfront_legs"] = 0

        active_structs["theme"] = [
            _theme_name(st, tn, bool(fw))
            for st, tn, fw in zip(active_structs["structure_type"], active_structs["tenors"], active_structs["is_fwd"])
        ]
        active_structs["side"] = "unknown"
        active_structs["edge_bp"] = math.nan
        active_structs["signed_dv01"] = math.nan
    else:
        for col in ("ny_ts", "ny_hour", "is_roll", "is_switch", "is_clean", "is_fwd", "upfront_legs", "theme", "side", "edge_bp", "signed_dv01"):
            active_structs[col] = pd.Series(dtype=object)

    if sides is not None and not sides.empty and not active_structs.empty:
        side_map = dict(zip(sides["structure_key"], sides["side"]))
        edge_map = dict(zip(sides["structure_key"], sides["edge_bp"])) if "edge_bp" in sides.columns else {}
        active_structs["side"] = active_structs["structure_key"].map(side_map).fillna("unknown")
        if edge_map:
            active_structs["edge_bp"] = active_structs["structure_key"].map(edge_map)

        # Signed structure DV01
        dir_map = {"pay": 1.0, "rec": -1.0}
        struct_dirs = active_structs["side"].map(dir_map)
        active_structs["signed_dv01"] = struct_dirs * active_structs["dv01"]

        # Decompose signed structure side into constituent leg signs (conserving duration)
        leg_sign: dict[str, float] = {}
        for sk, stype, side_val, lkeys in zip(
            active_structs["structure_key"],
            active_structs["structure_type"],
            active_structs["side"],
            active_structs["leg_keys"],
        ):
            d = dir_map.get(side_val)
            if d is None or not isinstance(lkeys, str) or not lkeys:
                continue
            parts = lkeys.split("|")
            if stype in ("outright", "spread") and len(parts) == 1:
                leg_sign[parts[0]] = d
            elif stype == "curve" and len(parts) == 2:
                leg_sign[parts[0]] = -d
                leg_sign[parts[1]] = d
            elif stype == "fly" and len(parts) == 3:
                leg_sign[parts[0]] = -d
                leg_sign[parts[1]] = d
                leg_sign[parts[2]] = -d
        if leg_sign and not active_legs.empty:
            signs = active_legs["leg_key"].map(leg_sign)
            active_legs["signed_dv01"] = signs * active_legs["dv01"]

    comp_legs = int(((legs_raw["status"] == "active") & _is_compressed(legs_raw)).sum())
    cancel_legs = int((legs_raw["status"] == "cancelled").sum())
    return _DayPrepared(
        legs=active_legs,
        structures=active_structs,
        roll_keys=r_keys,
        switch_keys=sw_keys,
        ss_keys=ss_keys,
        compression_legs=comp_legs,
        cancelled_legs=cancel_legs,
        reconciled_count=rec_count,
        reconciled_dv01=rec_dv01,
    )


def _sector_stats(legs: pd.DataFrame) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for sec in SECTORS:
        sub = legs[legs["sector"] == sec] if not legs.empty else legs
        clean = sub[sub["is_clean"]] if not sub.empty else sub
        signed = clean["signed_dv01"].dropna() if not clean.empty else pd.Series(dtype=float)
        paid = float(signed[signed > 0].sum())
        rec = float(signed[signed < 0].sum())
        net = paid + rec
        tagged = paid + abs(rec)
        out[sec] = {
            "clean": float(clean["dv01"].sum()) if not clean.empty else 0.0,
            "gross": float(sub["dv01"].sum()) if not sub.empty else 0.0,
            "ss": float(sub[sub["is_ss"]]["dv01"].sum()) if not sub.empty else 0.0,
            "roll": float(sub[sub["is_roll"]]["dv01"].sum()) if not sub.empty else 0.0,
            "legs": float(len(sub)),
            "paid": paid,
            "rec": rec,
            "net": net,
            "tagged": tagged,
        }
    return out


def _history_sector_averages(
    store_root: Path,
    day: date,
    history_days: int,
    *,
    as_of_hour: Optional[float] = None,
) -> tuple[dict[str, float], float, float, list[tuple[pd.DataFrame, pd.DataFrame]]]:
    """Return (avg_clean_by_sector, avg_total_clean, avg_full_day_total_clean, prior_days) over available history.

    History is the `history_days` business days before `day`; `day` itself is
    never included, so the brief does not compare a day against itself.
    """
    days = business_days_ending(day - timedelta(days=1), max(1, history_days))
    sec_totals = {s: 0.0 for s in SECTORS}
    full_day_total = 0.0
    prior_days: list[tuple[pd.DataFrame, pd.DataFrame]] = []
    n_days = 0
    for d in days:
        l_raw = _read_optional(store_root, "legs", d)
        s_raw = _read_optional(store_root, "structures", d)
        if l_raw is None or s_raw is None:
            continue
        if d != day:
            prior_days.append((l_raw, s_raw))
        prep = _prepare_day(l_raw, s_raw)
        clean_all = prep.legs[prep.legs["is_clean"]] if not prep.legs.empty else prep.legs
        full_day_total += float(clean_all["dv01"].sum()) if not clean_all.empty else 0.0
        scoped = clean_all[clean_all["ny_hour"] < as_of_hour] if (as_of_hour is not None and not clean_all.empty) else clean_all
        for sec in SECTORS:
            sec_totals[sec] += float(scoped[scoped["sector"] == sec]["dv01"].sum()) if not scoped.empty else 0.0
        n_days += 1
    if n_days == 0:
        return {s: 0.0 for s in SECTORS}, 0.0, 0.0, prior_days
    avg_sec = {s: sec_totals[s] / n_days for s in SECTORS}
    return avg_sec, sum(avg_sec.values()), full_day_total / n_days, prior_days


def _signed_map(structs: pd.DataFrame) -> dict[str, float]:
    if structs.empty or "signed_dv01" not in structs.columns:
        return {}
    valid = structs[structs["signed_dv01"].notna()]
    return dict(zip(valid["structure_key"].astype(str), valid["signed_dv01"].astype(float)))


def _format_patterns_section(
    hits: list[PatternHit],
    *,
    heading: str,
    net_mode: bool,
    window_label: Optional[str] = None,
    max_per_pattern: int = 10,
) -> list[str]:
    lines = ["", heading]
    if not hits:
        lines.append("_No West Coast repeat-coupon or Pod Shop forward-space patterns flagged._")
        return lines

    titles = {
        "west_coast": "West Coast (Repeat-Coupon Clips)",
        "pod_shop": "Pod Shop (Forward-Space Structures)",
    }
    for key in ("west_coast", "pod_shop"):
        all_group = [h for h in hits if h.pattern == key]
        if not all_group:
            continue
        group = all_group[:max_per_pattern]
        lines.append(f"- **{titles[key]}**")
        for h in group:
            cap_mark = "+" if h.capped else ""
            dv_str = _fmt_dv01_k(h.dv01) + cap_mark
            span = h.first_ts if h.first_ts == h.last_ts else f"{h.first_ts}-{h.last_ts}"
            extras = [f"{span} ET", h.detail]
            if window_label is not None and h.recent_clips > 0:
                extras.append(f"{h.recent_clips} in last {window_label}: {_fmt_dv01_k(h.recent_dv01)}")
            if net_mode and h.net_dv01 is not None:
                bias = f" {h.bias}" if h.bias else ""
                extras.append(f"net {_fmt_dv01_k(h.net_dv01, signed=True)}{bias}")
            if h.multi_day_dv01 is not None and h.multi_day_days > 1:
                extras.append(f"cum {_fmt_dv01_m(h.multi_day_dv01)}/{h.multi_day_days}d")
            clip_word = "clip" if h.clips == 1 else "clips"
            lines.append(f"  - `{h.label}` — {h.clips} {clip_word}, **{dv_str}/bp** ({'; '.join(extras)})")
        if len(all_group) > max_per_pattern:
            lines.append(f"  - _(+{len(all_group) - max_per_pattern} more in manifest)_")
    return lines


def _theme_rows(structs: pd.DataFrame, *, top_n: int, net_mode: bool) -> list[dict]:
    if structs.empty:
        return []
    sub = structs[structs["is_clean"] & structs["structure_type"].isin(["curve", "fly"])]
    if sub.empty:
        return []
    rows = []
    for (stype, theme), grp in sub.groupby(["structure_type", "theme"]):
        lvls = grp["level"].dropna()
        if lvls.empty:
            lvl_range = "—"
        elif len(lvls) == 1 or abs(float(lvls.max()) - float(lvls.min())) < 0.005:
            lvl_range = f"`{float(lvls.iloc[0]):.2f}`"
        else:
            lvl_range = f"`{float(lvls.min()):.2f}` to `{float(lvls.max()):.2f}`"

        idx_max = grp["dv01"].idxmax()
        max_row = grp.loc[idx_max]
        max_str = _fmt_dv01_k(float(max_row["dv01"])) + ("+" if bool(max_row["capped"]) else "")

        signed = grp["signed_dv01"].dropna()
        net_val = float(signed.sum()) if not signed.empty else 0.0
        tagged = float(signed.abs().sum()) if not signed.empty else 0.0
        rows.append(
            {
                "structure_type": stype,
                "theme": theme,
                "prints": len(grp),
                "dv01": float(grp["dv01"].sum()),
                "net_dv01": net_val,
                "tagged": tagged,
                "bias": _bias_label(stype, net_val, tagged) if net_mode else "",
                "lvl_range": lvl_range,
                "largest": max_str,
            }
        )
    rows.sort(key=lambda r: (-r["dv01"], r["theme"]))
    return rows[:top_n]


def _print_flags(row: pd.Series) -> str:
    flags = []
    if bool(row["capped"]):
        flags.append("+")
    if bool(row["swap_spread"]):
        flags.append("SS")
    if int(row["upfront_legs"]) > 0:
        flags.append("UFRO")
    return ", ".join(flags)


def build_daily_brief(
    store_root: Path,
    day: date,
    *,
    cutoff: float,
    history_days: int = 5,
    sides: Optional[pd.DataFrame] = None,
    reconciled: Optional[pd.DataFrame] = None,
    top_themes: int = 8,
    top_prints: int = 10,
) -> str:
    """Render the Daily EOD Flow Brief in Markdown."""
    store_root = Path(store_root)
    legs_raw = _read_optional(store_root, "legs", day)
    structs_raw = _read_optional(store_root, "structures", day)
    if legs_raw is None or structs_raw is None:
        raise FileNotFoundError(f"No store partition for {day.isoformat()} under {store_root}")

    net_mode = sides is not None and not sides.empty
    prep = _prepare_day(legs_raw, structs_raw, sides, reconciled=reconciled)
    sec = _sector_stats(prep.legs)
    avg_sec, avg_tot_clean, _, prior_days = _history_sector_averages(store_root, day, history_days)
    hist_label = _fmt_history(len(prior_days), max(1, history_days))

    tot_clean = sum(sec[s]["clean"] for s in SECTORS)
    tot_gross = sum(sec[s]["gross"] for s in SECTORS)
    tot_ss = sum(sec[s]["ss"] for s in SECTORS)
    tot_roll = sum(sec[s]["roll"] for s in SECTORS)
    tot_legs = int(sum(sec[s]["legs"] for s in SECTORS))
    tot_paid = sum(sec[s]["paid"] for s in SECTORS)
    tot_rec = sum(sec[s]["rec"] for s in SECTORS)
    tot_net = tot_paid + tot_rec
    tot_tagged = tot_paid + abs(tot_rec)

    weekday = day.strftime("%a")
    lines = [f"# USD SOFR Flow — Daily EOD | {day.isoformat()} ({weekday})"]
    if net_mode:
        cov_str = _fmt_pct(tot_tagged, tot_clean)
        net_dir = "Balanced" if abs(tot_net) < _BALANCED_NET_SHARE * max(tot_tagged, 1.0) else ("Net Paid" if tot_net > 0 else "Net Received")
        lines.append(
            f"> **Clean Risk:** {_fmt_dv01_m(tot_clean)}/bp ({_fmt_vs(tot_clean, avg_tot_clean)} vs {hist_label} avg {_fmt_dv01_m(avg_tot_clean)}) "
            f"| **Gross:** {_fmt_dv01_m(tot_gross)}/bp | **Mode:** Net (Cov {cov_str})"
        )
        lines.append(
            f"> **Net Duration:** {_fmt_dv01_m(tot_net, signed=True)}/bp ({net_dir} | Imbalance {_fmt_pct(tot_net, tot_clean, signed=True)})"
        )
    else:
        lines.append(
            f"> **Clean Risk:** {_fmt_dv01_m(tot_clean)}/bp ({_fmt_vs(tot_clean, avg_tot_clean)} vs {hist_label} avg {_fmt_dv01_m(avg_tot_clean)}) "
            f"| **Gross:** {_fmt_dv01_m(tot_gross)}/bp | **Mode:** Gross-only (no side feed)"
        )

    # 1. Sector table
    lines.extend(["", "### 1. Risk by Sector (Clean Flow, ex-Rolls/Switches)"])
    if net_mode:
        lines.append(f"| Sector | Net DV01 | Paid | Rec | Clean Gross | vs {hist_label} | Net % | Cov % |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for s in SECTORS:
            st = sec[s]
            lines.append(
                f"| {s} | {_fmt_dv01_m(st['net'], signed=True)} | {_fmt_dv01_m(st['paid'])} "
                f"| {_fmt_dv01_m(st['rec'], signed=True)} | {_fmt_dv01_m(st['clean'])} "
                f"| {_fmt_vs(st['clean'], avg_sec[s])} | {_fmt_pct(st['net'], st['clean'], signed=True)} "
                f"| {_fmt_pct(st['tagged'], st['clean'])} |"
            )
        lines.append(
            f"| **Total** | **{_fmt_dv01_m(tot_net, signed=True)}** | **{_fmt_dv01_m(tot_paid)}** "
            f"| **{_fmt_dv01_m(tot_rec, signed=True)}** | **{_fmt_dv01_m(tot_clean)}** "
            f"| **{_fmt_vs(tot_clean, avg_tot_clean)}** | **{_fmt_pct(tot_net, tot_clean, signed=True)}** "
            f"| **{_fmt_pct(tot_tagged, tot_clean)}** |"
        )
    else:
        lines.append(f"| Sector | Clean DV01 | vs {hist_label} Avg | Share | Swap Spreads | Rolls | Legs |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for s in SECTORS:
            st = sec[s]
            lines.append(
                f"| {s} | {_fmt_dv01_m(st['clean'])} | {_fmt_vs(st['clean'], avg_sec[s])} "
                f"| {_fmt_pct(st['clean'], tot_clean)} | {_fmt_dv01_m(st['ss'])} "
                f"| {_fmt_dv01_m(st['roll'])} | {int(st['legs']):,} |"
            )
        lines.append(
            f"| **Total** | **{_fmt_dv01_m(tot_clean)}** | **{_fmt_vs(tot_clean, avg_tot_clean)}** "
            f"| **100%** | **{_fmt_dv01_m(tot_ss)}** | **{_fmt_dv01_m(tot_roll)}** | **{tot_legs:,}** |"
        )

    # 2. Curve & fly themes
    themes = _theme_rows(prep.structures, top_n=top_themes, net_mode=net_mode)
    lines.extend(["", "### 2. Key Curve & Fly Themes"])
    if not themes:
        lines.append("_No active curves or flies recorded._")
    elif net_mode:
        lines.append("| Structure | Prints | Clean DV01 | Net DV01 | Bias | Level Range (bp) | Largest |")
        lines.append("|---|---:|---:|---:|---|---|---:|")
        for t in themes:
            net_cell = _fmt_dv01_k(t["net_dv01"], signed=True) if t["tagged"] > 0 else "—"
            lines.append(
                f"| `{t['theme']}` | {t['prints']} | {_fmt_dv01_k(t['dv01'])} | {net_cell} "
                f"| {t['bias']} | {t['lvl_range']} | {t['largest']} |"
            )
    else:
        lines.append("| Structure | Prints | Clean DV01 | Level Range (bp) | Largest |")
        lines.append("|---|---:|---:|---|---:|")
        for t in themes:
            lines.append(
                f"| `{t['theme']}` | {t['prints']} | {_fmt_dv01_k(t['dv01'])} | {t['lvl_range']} | {t['largest']} |"
            )

    # 3. Client flow patterns
    pattern_hits = detect_patterns(
        legs_raw,
        structs_raw,
        signed_by_sk=_signed_map(prep.structures) if net_mode else None,
        prior_days=prior_days,
    )
    lines.extend(_format_patterns_section(pattern_hits, heading="### 3. Client Flow Patterns", net_mode=net_mode))

    # 4. Session profile
    lines.extend(["", "### 4. Session Profile (NY Time)"])
    if net_mode:
        lines.append("| Session (ET) | Clean DV01 | Net DV01 | Front | Belly | 10y | Long/Ultra |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
    else:
        lines.append("| Session (ET) | Clean DV01 | Front | Belly | 10y | Long/Ultra |")
        lines.append("|---|---:|---:|---:|---:|---:|")
    clean_legs = prep.legs[prep.legs["is_clean"]] if not prep.legs.empty else prep.legs
    for sess in SESSIONS:
        sub = clean_legs[clean_legs["session"] == sess] if not clean_legs.empty else clean_legs
        s_clean = float(sub["dv01"].sum()) if not sub.empty else 0.0
        sec_vals = [float(sub[sub["sector"] == s]["dv01"].sum()) if not sub.empty else 0.0 for s in SECTORS]
        if net_mode:
            s_net = float(sub["signed_dv01"].dropna().sum()) if not sub.empty else 0.0
            lines.append(
                f"| {sess} | {_fmt_dv01_m(s_clean)} | {_fmt_dv01_m(s_net, signed=True)} "
                + " ".join(f"| {_fmt_dv01_m(v)}" for v in sec_vals)
                + " |"
            )
        else:
            lines.append(
                f"| {sess} | {_fmt_dv01_m(s_clean)} "
                + " ".join(f"| {_fmt_dv01_m(v)}" for v in sec_vals)
                + " |"
            )

    # 5. Top meaningful prints
    lines.extend(["", f"### 5. Top Meaningful Prints (>= ${cutoff:,.0f}/bp, ex-Rolls/Switches)"])
    meaningful = (
        prep.structures[prep.structures["is_clean"] & (prep.structures["dv01"] >= cutoff)]
        .sort_values(["dv01", "structure_key"], ascending=[False, True])
        .head(top_prints)
        if not prep.structures.empty
        else prep.structures
    )
    if meaningful.empty:
        lines.append("_No clean meaningful prints recorded._")
    else:
        if net_mode:
            lines.append("| Time (ET) | Type | Label | DV01 | Side | Edge | Flags |")
            lines.append("|---|---|---|---:|---|---:|---|")
        else:
            lines.append("| Time (ET) | Type | Label | DV01 | Flags |")
            lines.append("|---|---|---|---:|---|")
        for _, r in meaningful.iterrows():
            t_str = r["ny_ts"].strftime("%H:%M")
            stype = str(r["structure_type"]).capitalize()
            flags = _print_flags(r)
            if net_mode:
                side_str = _side_display(str(r["structure_type"]), str(r["side"]))
                edge = r["edge_bp"]
                edge_str = "—" if pd.isna(edge) else f"{float(edge):+.3f}bp"
                lines.append(
                    f"| {t_str} | {stype} | `{r['label']}` | {_fmt_dv01_k(float(r['dv01']))} | {side_str} | {edge_str} | {flags} |"
                )
            else:
                lines.append(f"| {t_str} | {stype} | `{r['label']}` | {_fmt_dv01_k(float(r['dv01']))} | {flags} |")

    # 6. Non-directional & reference footer
    active_sk = set(prep.structures["structure_key"]) if not prep.structures.empty else set()
    ss_all = prep.structures[prep.structures["swap_spread"]] if not prep.structures.empty else prep.structures
    ss_detail = ""
    if not ss_all.empty and "spread_kind" in ss_all.columns and ss_all["spread_kind"].notna().any():
        kind_labels = (("hl", "HL"), ("mms", "MMS"), ("invoice", "Invoice"), ("box", "Box"), ("other", "Other"))
        parts = []
        for k, title in kind_labels:
            sub = ss_all[ss_all["spread_kind"] == k]
            if not sub.empty:
                parts.append(f"{title}: {_fmt_dv01_m(float(sub['dv01'].sum()))}/{len(sub)}")
        if parts:
            ss_detail = f" ({', '.join(parts)})"
    elif not ss_all.empty:
        ss_single = int(ss_all["structure_type"].isin(["spread", "outright"]).sum())
        ss_box = len(ss_all) - ss_single
        ss_detail = f" ({ss_single} single-leg, {ss_box} curve boxes)"
    cand_note = ""
    if not prep.structures.empty and "spread_kind" in prep.structures.columns:
        inv_sub = prep.structures[prep.structures["spread_kind"] == "candidate_invoice"]
        mms_sub = prep.structures[prep.structures["spread_kind"] == "candidate_mms"]
        c_parts = []
        if not inv_sub.empty:
            c_parts.append(f"{len(inv_sub)} invoice")
        if not mms_sub.empty:
            c_parts.append(f"{len(mms_sub)} MMS")
        if c_parts:
            cand_dv01 = float(inv_sub["dv01"].sum()) + float(mms_sub["dv01"].sum())
            cand_note = f" | **EOD candidates:** {', '.join(c_parts)} ({_fmt_dv01_m(cand_dv01)}/bp)"
    rec_note = (
        f" | **Reconciled:** {_fmt_dv01_m(prep.reconciled_dv01)}/{prep.reconciled_count}"
        if prep.reconciled_count > 0
        else ""
    )
    roll_cnt = len(prep.roll_keys & active_sk)
    switch_pairs = len(prep.switch_keys & active_sk) // 2
    capped_cnt = int(prep.structures["capped"].sum()) if not prep.structures.empty else 0
    lines.extend(
        [
            "",
            "### 6. Non-Directional & Reference Activity",
            f"- **Swap Spreads:** {_fmt_dv01_m(tot_ss)}/bp across {len(ss_all)} structures{ss_detail}{rec_note}{cand_note}",
            f"- **Rolls (`<0.6y`):** {_fmt_dv01_m(tot_roll)}/bp across {roll_cnt} curves | **Switches:** {switch_pairs} pairs",
            f"- **Excluded:** {prep.compression_legs:,} compression/consolidation legs, {prep.cancelled_legs:,} cancelled | **Capped prints:** {capped_cnt}",
        ]
    )
    return "\n".join(lines) + "\n"


def build_intraday_brief(
    store_root: Path,
    day: date,
    *,
    as_of: time,
    window_minutes: int = 120,
    cutoff: float,
    history_days: int = 5,
    sides: Optional[pd.DataFrame] = None,
    reconciled: Optional[pd.DataFrame] = None,
    top_themes: int = 6,
    top_prints: int = 10,
) -> str:
    """Render an Intraday Flow Update as of `as_of` (New York ET) with a recent lookback window."""
    store_root = Path(store_root)
    legs_raw = _read_optional(store_root, "legs", day)
    structs_raw = _read_optional(store_root, "structures", day)
    if legs_raw is None or structs_raw is None:
        raise FileNotFoundError(f"No store partition for {day.isoformat()} under {store_root}")

    net_mode = sides is not None and not sides.empty
    prep = _prepare_day(legs_raw, structs_raw, sides, reconciled=reconciled)

    as_of_hour = as_of.hour + as_of.minute / 60.0 + as_of.second / 3600.0
    win_start_hour = max(0.0, as_of_hour - window_minutes / 60.0)
    win_label = _fmt_window_label(window_minutes)
    as_of_str = as_of.strftime("%H:%M")
    win_start_t = time(hour=int(win_start_hour), minute=int(round((win_start_hour % 1) * 60)) % 60)
    win_range_str = f"{win_start_t.strftime('%H:%M')}-{as_of_str}"

    sess_legs = prep.legs[prep.legs["ny_hour"] < as_of_hour] if not prep.legs.empty else prep.legs
    win_legs = (
        prep.legs[(prep.legs["ny_hour"] >= win_start_hour) & (prep.legs["ny_hour"] < as_of_hour)]
        if not prep.legs.empty
        else prep.legs
    )
    win_structs = (
        prep.structures[(prep.structures["ny_hour"] >= win_start_hour) & (prep.structures["ny_hour"] < as_of_hour)]
        if not prep.structures.empty
        else prep.structures
    )

    sess_sec = _sector_stats(sess_legs)
    win_sec = _sector_stats(win_legs)
    _, avg_pace_clean, avg_full_day, prior_days = _history_sector_averages(
        store_root, day, history_days, as_of_hour=as_of_hour
    )
    hist_label = _fmt_history(len(prior_days), max(1, history_days))

    sess_clean = sum(sess_sec[s]["clean"] for s in SECTORS)
    win_clean = sum(win_sec[s]["clean"] for s in SECTORS)
    sess_net = sum(sess_sec[s]["net"] for s in SECTORS)
    win_net = sum(win_sec[s]["net"] for s in SECTORS)
    sess_tagged = sum(sess_sec[s]["tagged"] for s in SECTORS)

    lines = [f"# USD SOFR Intraday Flow | {day.isoformat()} — As of {as_of_str} ET (Last {win_label}: {win_range_str})"]
    lines.append(
        f"> **Session Clean:** {_fmt_dv01_m(sess_clean)}/bp ({_fmt_vs(sess_clean, avg_pace_clean)} vs {hist_label} {as_of_str} pace {_fmt_dv01_m(avg_pace_clean)} "
        f"| {_fmt_pct(sess_clean, avg_full_day)} of full-day avg) | **Last {win_label}:** {_fmt_dv01_m(win_clean)}/bp"
    )
    if net_mode:
        lines.append(
            f"> **Session Net:** {_fmt_dv01_m(sess_net, signed=True)}/bp | **Last {win_label} Net:** {_fmt_dv01_m(win_net, signed=True)}/bp "
            f"| **Cov:** {_fmt_pct(sess_tagged, sess_clean)}"
        )

    # Sector pulse
    lines.extend(["", f"### Sector Pulse (Session vs. Last {win_label})"])
    if net_mode:
        lines.append(f"| Sector | Session Net | Last {win_label} Net | Session Clean | Last {win_label} Clean |")
        lines.append("|---|---:|---:|---:|---:|")
        for s in SECTORS:
            ss, ws = sess_sec[s], win_sec[s]
            lines.append(
                f"| {s} | {_fmt_dv01_m(ss['net'], signed=True)} | {_fmt_dv01_m(ws['net'], signed=True)} "
                f"| {_fmt_dv01_m(ss['clean'])} | {_fmt_dv01_m(ws['clean'])} |"
            )
        lines.append(
            f"| **Total** | **{_fmt_dv01_m(sess_net, signed=True)}** | **{_fmt_dv01_m(win_net, signed=True)}** "
            f"| **{_fmt_dv01_m(sess_clean)}** | **{_fmt_dv01_m(win_clean)}** |"
        )
    else:
        lines.append(f"| Sector | Session Clean | Share | Last {win_label} ({win_range_str}) | Last {win_label} Share |")
        lines.append("|---|---:|---:|---:|---:|")
        for s in SECTORS:
            ss, ws = sess_sec[s], win_sec[s]
            lines.append(
                f"| {s} | {_fmt_dv01_m(ss['clean'])} | {_fmt_pct(ss['clean'], sess_clean)} "
                f"| {_fmt_dv01_m(ws['clean'])} | {_fmt_pct(ws['clean'], win_clean)} |"
            )
        lines.append(
            f"| **Total** | **{_fmt_dv01_m(sess_clean)}** | **100%** | **{_fmt_dv01_m(win_clean)}** | **100%** |"
        )

    # Active curve & fly themes in window
    themes = _theme_rows(win_structs, top_n=top_themes, net_mode=net_mode)
    lines.extend(["", f"### Active Curve & Fly Themes (Last {win_label}: {win_range_str} ET)"])
    if not themes:
        lines.append(f"_No curves or flies in the last {win_label}._")
    else:
        for t in themes:
            if net_mode and t["tagged"] > 0:
                net_part = f" (net {_fmt_dv01_k(t['net_dv01'], signed=True)} {t['bias']})"
            else:
                net_part = ""
            lvl_part = f" @ {t['lvl_range']}" if t["lvl_range"] != "—" else ""
            lines.append(f"- **`{t['theme']}`**: {t['prints']} prints, **{_fmt_dv01_k(t['dv01'])}/bp**{net_part}{lvl_part}")

    # Client flow patterns (cumulative session up to as_of, with recent-window callout)
    pattern_hits = detect_patterns(
        legs_raw,
        structs_raw,
        as_of_hour=as_of_hour,
        window_start_hour=win_start_hour,
        signed_by_sk=_signed_map(prep.structures) if net_mode else None,
        prior_days=prior_days,
    )
    lines.extend(
        _format_patterns_section(
            pattern_hits,
            heading=f"### Client Flow Patterns (Session to {as_of_str} ET)",
            net_mode=net_mode,
            window_label=win_label,
        )
    )

    # Notable prints in window
    lines.extend(["", f"### Notable Prints in Last {win_label} (>= ${cutoff:,.0f}/bp, ex-Rolls/Switches)"])
    notable = (
        win_structs[win_structs["is_clean"] & (win_structs["dv01"] >= cutoff)]
        .sort_values(["dv01", "structure_key"], ascending=[False, True])
        .head(top_prints)
        if not win_structs.empty
        else win_structs
    )
    if notable.empty:
        lines.append(f"_No clean meaningful prints in the last {win_label}._")
    else:
        for _, r in notable.iterrows():
            t_str = r["ny_ts"].strftime("%H:%M")
            flags = _print_flags(r)
            flag_part = f" `[{flags}]`" if flags else ""
            if net_mode:
                side_str = _side_display(str(r["structure_type"]), str(r["side"]))
                edge = r["edge_bp"]
                edge_str = "" if pd.isna(edge) else f" {float(edge):+.3f}bp"
                side_part = f", {side_str}{edge_str}" if side_str != "—" else ""
            else:
                side_part = ""
            lines.append(f"- `{t_str}` — **`{r['label']}`** ({_fmt_dv01_k(float(r['dv01']))}/bp{side_part}){flag_part}")

    return "\n".join(lines) + "\n"
