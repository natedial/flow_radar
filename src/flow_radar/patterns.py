"""Client-behavior pattern recognition for spotting growing pockets of dealer imbalance.

Two initial detectors (extensible to additional behaviors):
1. ``west_coast`` — Repeat-coupon institutional standalone outright clips (>=1y)
   on the exact same (effective_date, expiration_date, fixed_rate_pct) across
   separated execution waves, excluding standard quarter-point IMM MAC swaps,
   package legs, confirmed/candidate swap spreads, and same-day ETRM rebooks.
   Uses a hybrid wave bar: >= 2 separated waves when off-market UFRO upfronts
   repeat with distinct amounts, or >= 3 separated waves for par-rate (no-UFRO)
   prints. Typically linked to swaption delta/re-strikes building dealer
   inventory in one specific maturity/coupon.
2. ``pod_shop`` — Staggered forward-vs-forward curve spreads and flies where all
   legs start >= 1y forward and carry distinct forward starts (e.g. 3y2y/5y5y,
   2y1y/5y5y, 5y5y/10y10y, 10y10y/20y20y, 6y2y/8y2y/10y2y Fly).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any, Optional
from zoneinfo import ZoneInfo

import pandas as pd

from flow_radar.manifest import _counted_legs, roll_keys, switch_keys

NEW_YORK = ZoneInfo("America/New_York")

# West Coast (repeat-coupon swaption clips)
WC_MIN_TENOR_YEARS = 1.0
WC_MIN_CLIP_DV01 = 100_000.0
WC_MIN_TOTAL_DV01 = 300_000.0
WC_WAVE_GAP_SECONDS = 300  # prints within 5m belong to one execution/allocation burst
WC_MIN_UFRO_WAVES = 2      # off-market UFRO coupon with distinct upfronts
WC_MIN_PAR_WAVES = 3       # par-rate (no-UFRO) prints require stronger repeat evidence

# Pod Shop (staggered forward-vs-forward structures)
POD_MIN_FWD_YEARS = 0.9
POD_MIN_FWD_STAGGER_YEARS = 0.75
POD_MIN_TOTAL_DV01 = 50_000.0
POD_MIN_REPEAT_DV01 = 25_000.0

_BALANCED_NET_SHARE = 0.10


@dataclass(frozen=True)
class PatternHit:
    pattern: str  # "west_coast" | "pod_shop"
    label: str
    clips: int
    dv01: float
    first_ts: str  # HH:MM ET
    last_ts: str  # HH:MM ET
    detail: str
    structure_keys: tuple[str, ...] = field(default_factory=tuple)
    capped: bool = False
    recent_clips: int = 0
    recent_dv01: float = 0.0
    net_dv01: Optional[float] = None
    bias: Optional[str] = None
    multi_day_dv01: Optional[float] = None
    multi_day_days: int = 1

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "pattern": self.pattern,
            "label": self.label,
            "clips": self.clips,
            "dv01": round(self.dv01, 2),
            "first_ts": self.first_ts,
            "last_ts": self.last_ts,
            "detail": self.detail,
            "capped": self.capped,
            "structure_keys": list(self.structure_keys),
        }
        if self.net_dv01 is not None:
            out["net_dv01"] = round(self.net_dv01, 2)
            out["bias"] = self.bias
        if self.multi_day_dv01 is not None and self.multi_day_days > 1:
            out["multi_day_dv01"] = round(self.multi_day_dv01, 2)
            out["multi_day_days"] = self.multi_day_days
        return out


def is_imm_wednesday(d: date) -> bool:
    """True for standard quarterly IMM 3rd Wednesday (Mar/Jun/Sep/Dec, day 15-21, Wed)."""
    return d.month in (3, 6, 9, 12) and 15 <= d.day <= 21 and d.weekday() == 2


def is_standard_mac_imm(effective_date: date, expiration_date: date, fixed_rate_pct: float) -> bool:
    """True for standard quarter-point MAC IMM swaps traded broadly across the market."""
    if not is_imm_wednesday(effective_date):
        return False
    if not (expiration_date.month in (3, 6, 9, 12) and 14 <= expiration_date.day <= 23):
        return False
    return abs(fixed_rate_pct * 4.0 - round(fixed_rate_pct * 4.0)) < 1e-4


def forward_descriptor(legs: pd.DataFrame, structure_type: str) -> str:
    """Canonical forward-space descriptor like '3y2y/5y5y' or '11y5y/16y5y/21y5y Fly'."""
    ordered = legs.sort_values(["forward_start_years", "tenor_years", "leg_key"])
    parts = [f"{int(round(float(r.forward_start_years)))}y{r.tenor_label}" for r in ordered.itertuples(index=False)]
    base = "/".join(parts)
    return f"{base} Fly" if structure_type == "fly" else base


def _bias_for(structure_type: str, net_dv01: float, tagged_gross: float) -> Optional[str]:
    if tagged_gross <= 0:
        return None
    if abs(net_dv01) < _BALANCED_NET_SHARE * tagged_gross:
        return "Balanced"
    if structure_type == "curve":
        return "Steepener" if net_dv01 > 0 else "Flattener"
    if structure_type == "fly":
        return "Paid belly" if net_dv01 > 0 else "Rec belly"
    return "Paid" if net_dv01 > 0 else "Rec"


def _as_date(val: Any) -> date:
    if isinstance(val, pd.Timestamp):
        return val.date()
    return val


def _eligible_west_coast_legs(
    legs_raw: pd.DataFrame,
    structures_raw: pd.DataFrame,
) -> pd.DataFrame:
    """Return active, standalone, non-spread, non-candidate, non-same-day-ETRM outright legs (>=1y)."""
    if legs_raw is None or structures_raw is None or legs_raw.empty or structures_raw.empty:
        return pd.DataFrame()
    al = _counted_legs(legs_raw)
    if al.empty:
        return pd.DataFrame()
    rk, swk = roll_keys(al), switch_keys(al)
    st = structures_raw[structures_raw["status"] == "active"]
    ss_mask = st["swap_spread"].fillna(False).astype(bool) if "swap_spread" in st.columns else False
    cand_mask = (
        st["spread_kind"].fillna("").astype(str).str.startswith("candidate_")
        if "spread_kind" in st.columns
        else False
    )
    out_sk = set(
        st.loc[
            (st["structure_type"] == "outright")
            & (~st["structure_key"].isin(rk | swk))
            & (~ss_mask)
            & (~cand_mask),
            "structure_key",
        ]
    )
    if not out_sk:
        return pd.DataFrame()

    mask = al["structure_key"].isin(out_sk) & (al["tenor_years"] >= WC_MIN_TENOR_YEARS)
    if "package_indicator" in al.columns:
        mask = mask & (~al["package_indicator"].fillna(False).astype(bool))
    ol = al[mask].copy()
    if ol.empty:
        return ol

    et = pd.to_datetime(ol["execution_ts"], utc=True).dt.tz_convert(NEW_YORK)
    ol["et"] = et
    if "terminated_ts" in ol.columns and "termination_event" in ol.columns:
        term_ts = pd.to_datetime(ol["terminated_ts"], utc=True, errors="coerce")
        same_day_etrm = (
            (ol["termination_event"].fillna("") == "ETRM")
            & term_ts.notna()
            & (term_ts.dt.tz_convert(NEW_YORK).dt.normalize() == et.dt.normalize())
        )
        ol = ol[~same_day_etrm]
    if ol.empty:
        return ol

    ol["ny_hour"] = ol["et"].dt.hour + ol["et"].dt.minute / 60.0 + ol["et"].dt.second / 3600.0
    ol["rate_r"] = ol["fixed_rate_pct"].round(5)
    return ol


def _extract_west_coast_history(
    prior_days: list[tuple[pd.DataFrame, pd.DataFrame]],
) -> dict[tuple[date, date, float], tuple[float, int]]:
    """Map (eff, exp, rate_r) -> (prior_dv01, prior_days_count) for eligible non-MAC outrights."""
    totals: dict[tuple[date, date, float], float] = {}
    day_counts: dict[tuple[date, date, float], int] = {}
    for l_raw, s_raw in prior_days:
        ol = _eligible_west_coast_legs(l_raw, s_raw)
        if ol.empty:
            continue
        for (eff, exp, rate_r), grp in ol.groupby(["effective_date", "expiration_date", "rate_r"]):
            eff_d, exp_d, r_f = _as_date(eff), _as_date(exp), float(rate_r)
            if is_standard_mac_imm(eff_d, exp_d, r_f):
                continue
            key = (eff_d, exp_d, r_f)
            totals[key] = totals.get(key, 0.0) + float(grp["dv01"].sum())
            day_counts[key] = day_counts.get(key, 0) + 1
    return {k: (totals[k], day_counts[k]) for k in totals}


def _extract_pod_history(
    prior_days: list[tuple[pd.DataFrame, pd.DataFrame]],
) -> dict[str, tuple[float, int]]:
    """Map forward_descriptor -> (prior_dv01, prior_days_count) for staggered forward structures."""
    totals: dict[str, float] = {}
    day_counts: dict[str, int] = {}
    for l_raw, s_raw in prior_days:
        if l_raw is None or s_raw is None or l_raw.empty or s_raw.empty:
            continue
        al = _counted_legs(l_raw)
        if al.empty:
            continue
        rk, swk = roll_keys(al), switch_keys(al)
        st = s_raw[
            (s_raw["status"] == "active")
            & s_raw["structure_type"].isin(["curve", "fly"])
            & (~s_raw["structure_key"].isin(rk | swk))
        ]
        if st.empty:
            continue
        fmin = al.groupby("structure_key")["forward_start_years"].min()
        fmax = al.groupby("structure_key")["forward_start_years"].max()
        cand = st[
            (st["structure_key"].map(fmin).fillna(0.0) >= POD_MIN_FWD_YEARS)
            & ((st["structure_key"].map(fmax).fillna(0.0) - st["structure_key"].map(fmin).fillna(0.0)) >= POD_MIN_FWD_STAGGER_YEARS)
        ]
        if cand.empty:
            continue
        seen_today: dict[str, float] = {}
        for sk, stype, dv in zip(cand["structure_key"], cand["structure_type"], cand["dv01"]):
            fdesc = forward_descriptor(al[al["structure_key"] == sk], stype)
            seen_today[fdesc] = seen_today.get(fdesc, 0.0) + float(dv)
        for fdesc, dv in seen_today.items():
            totals[fdesc] = totals.get(fdesc, 0.0) + dv
            day_counts[fdesc] = day_counts.get(fdesc, 0) + 1
    return {k: (totals[k], day_counts[k]) for k in totals}


def detect_west_coast(
    legs_raw: pd.DataFrame,
    structures_raw: pd.DataFrame,
    *,
    as_of_hour: Optional[float] = None,
    window_start_hour: Optional[float] = None,
    signed_by_sk: Optional[dict[str, float]] = None,
    prior_days: Optional[list[tuple[pd.DataFrame, pd.DataFrame]]] = None,
) -> list[PatternHit]:
    """Detect repeat-coupon institutional standalone outright clips across separated waves."""
    ol = _eligible_west_coast_legs(legs_raw, structures_raw)
    if ol.empty:
        return []
    if as_of_hour is not None:
        ol = ol[ol["ny_hour"] < as_of_hour]
    if ol.empty:
        return []

    prior_map = _extract_west_coast_history(prior_days) if prior_days else {}

    hits: list[PatternHit] = []
    for (eff, exp, rate_r), grp in ol.groupby(["effective_date", "expiration_date", "rate_r"]):
        eff_d, exp_d, rate_f = _as_date(eff), _as_date(exp), float(rate_r)
        if is_standard_mac_imm(eff_d, exp_d, rate_f):
            continue
        grp = grp.sort_values("execution_ts")
        tot_dv01 = float(grp["dv01"].sum())
        if tot_dv01 < WC_MIN_TOTAL_DV01:
            continue

        # Collapse tight bursts (< WC_WAVE_GAP_SECONDS) into distinct execution waves so
        # one allocated block dripping across accounts is not mistaken for repeat flow.
        ts = pd.to_datetime(grp["execution_ts"], utc=True)
        wave_id = (ts.diff().dt.total_seconds().fillna(WC_WAVE_GAP_SECONDS + 1) >= WC_WAVE_GAP_SECONDS).cumsum()
        wave_dv = grp.groupby(wave_id)["dv01"].sum()
        large_wave_ids = set(wave_dv[wave_dv >= WC_MIN_CLIP_DV01].index)
        large_waves = len(large_wave_ids)

        # Hybrid UFRO bar: off-market repeat-coupon flow with distinct upfronts across
        # >= 2 large waves fires at 2 waves; par-rate (no-UFRO) repeats require >= 3 waves.
        ufro_mask = grp["upfront_type"].notna()
        ufro_large_waves = len(set(wave_id[ufro_mask]) & large_wave_ids)
        ufro_amts = (
            grp.loc[ufro_mask, "upfront_amount"].dropna()
            if "upfront_amount" in grp.columns
            else pd.Series(dtype=float)
        )
        distinct_upfronts = len(ufro_amts) < 2 or ufro_amts.round(2).nunique() >= 2
        has_ufro_signal = ufro_large_waves >= WC_MIN_UFRO_WAVES and distinct_upfronts

        min_waves = WC_MIN_UFRO_WAVES if has_ufro_signal else WC_MIN_PAR_WAVES
        if large_waves < min_waves:
            continue

        big = grp[grp["dv01"] >= WC_MIN_CLIP_DV01]
        tenor = str(grp["tenor_label"].iloc[0])
        label = f"{tenor} {rate_f:.4f}% ({eff_d.isoformat()}->{exp_d.isoformat()})"
        venues = "/".join(sorted(v for v in grp["platform"].dropna().unique() if str(v).strip()))
        n_ufro = int(ufro_mask.sum())
        parts = [f"{len(big)}/{len(grp)} >=100k", f"{large_waves} waves"]
        if n_ufro == len(grp):
            parts.append("UFRO")
        elif n_ufro > 0:
            parts.append(f"UFRO {n_ufro}/{len(grp)}")
        if venues:
            parts.append(venues)

        rec_clips, rec_dv01 = 0, 0.0
        if window_start_hour is not None:
            rec = grp[grp["ny_hour"] >= window_start_hour]
            rec_clips = len(rec)
            rec_dv01 = float(rec["dv01"].sum())

        sks = tuple(sorted(grp["structure_key"].dropna().astype(str).unique()))
        net_val: Optional[float] = None
        bias_val: Optional[str] = None
        if signed_by_sk:
            vals = [signed_by_sk[sk] for sk in sks if sk in signed_by_sk]
            if vals:
                net_val = sum(vals)
                bias_val = _bias_for("outright", net_val, sum(abs(v) for v in vals))

        prior_dv, prior_n = prior_map.get((eff_d, exp_d, rate_f), (0.0, 0))
        md_dv = (tot_dv01 + prior_dv) if prior_n > 0 else None
        md_days = (1 + prior_n) if prior_n > 0 else 1

        hits.append(
            PatternHit(
                pattern="west_coast",
                label=label,
                clips=len(grp),
                dv01=tot_dv01,
                first_ts=grp["et"].min().strftime("%H:%M"),
                last_ts=grp["et"].max().strftime("%H:%M"),
                detail=", ".join(parts),
                structure_keys=sks,
                capped=bool(grp["notional_capped"].fillna(False).any()),
                recent_clips=rec_clips,
                recent_dv01=rec_dv01,
                net_dv01=net_val,
                bias=bias_val,
                multi_day_dv01=md_dv,
                multi_day_days=md_days,
            )
        )
    hits.sort(key=lambda h: (-h.dv01, h.label))
    return hits


def detect_pod_shop(
    legs_raw: pd.DataFrame,
    structures_raw: pd.DataFrame,
    *,
    as_of_hour: Optional[float] = None,
    window_start_hour: Optional[float] = None,
    signed_by_sk: Optional[dict[str, float]] = None,
    prior_days: Optional[list[tuple[pd.DataFrame, pd.DataFrame]]] = None,
) -> list[PatternHit]:
    """Detect staggered forward-vs-forward curves & flies (e.g. 3y2y/5y5y, 10y10y/20y20y)."""
    if legs_raw.empty or structures_raw.empty:
        return []
    al = _counted_legs(legs_raw)
    if al.empty:
        return []
    rk, swk = roll_keys(al), switch_keys(al)
    st = structures_raw[
        (structures_raw["status"] == "active")
        & structures_raw["structure_type"].isin(["curve", "fly"])
        & (~structures_raw["structure_key"].isin(rk | swk))
    ].copy()
    if st.empty:
        return []

    et = pd.to_datetime(st["execution_ts"], utc=True).dt.tz_convert(NEW_YORK)
    st["et"] = et
    st["ny_hour"] = et.dt.hour + et.dt.minute / 60.0 + et.dt.second / 3600.0
    if as_of_hour is not None:
        st = st[st["ny_hour"] < as_of_hour]
    if st.empty:
        return []

    fmin = al.groupby("structure_key")["forward_start_years"].min()
    fmax = al.groupby("structure_key")["forward_start_years"].max()
    st["fmin"] = st["structure_key"].map(fmin).fillna(0.0)
    st["fmax"] = st["structure_key"].map(fmax).fillna(0.0)
    cand = st[(st["fmin"] >= POD_MIN_FWD_YEARS) & ((st["fmax"] - st["fmin"]) >= POD_MIN_FWD_STAGGER_YEARS)].copy()
    if cand.empty:
        return []

    cand["fdesc"] = [
        forward_descriptor(al[al["structure_key"] == sk], stype)
        for sk, stype in zip(cand["structure_key"], cand["structure_type"])
    ]
    prior_map = _extract_pod_history(prior_days) if prior_days else {}

    hits: list[PatternHit] = []
    for (stype, fdesc), grp in cand.groupby(["structure_type", "fdesc"]):
        tot_dv01 = float(grp["dv01"].sum())
        if tot_dv01 < POD_MIN_TOTAL_DV01 and not (len(grp) >= 2 and tot_dv01 >= POD_MIN_REPEAT_DV01):
            continue

        lvls = grp["level"].dropna()
        if lvls.empty:
            lvl_part = "UFRO"
        elif len(lvls) == 1 or abs(float(lvls.max()) - float(lvls.min())) < 0.05:
            lvl_part = f"{float(lvls.iloc[0]):.1f}bp"
        else:
            lvl_part = f"{float(lvls.min()):.1f}..{float(lvls.max()):.1f}bp"

        sks = tuple(sorted(grp["structure_key"].astype(str).unique()))
        venues = "/".join(
            sorted(v for v in al[al["structure_key"].isin(sks)]["platform"].dropna().unique() if str(v).strip())
        )
        detail = f"{lvl_part}, {venues}" if venues else lvl_part

        rec_clips, rec_dv01 = 0, 0.0
        if window_start_hour is not None:
            rec = grp[grp["ny_hour"] >= window_start_hour]
            rec_clips = len(rec)
            rec_dv01 = float(rec["dv01"].sum())

        net_val: Optional[float] = None
        bias_val: Optional[str] = None
        if signed_by_sk:
            vals = [signed_by_sk[sk] for sk in sks if sk in signed_by_sk]
            if vals:
                net_val = sum(vals)
                bias_val = _bias_for(str(stype), net_val, sum(abs(v) for v in vals))

        prior_dv, prior_n = prior_map.get(str(fdesc), (0.0, 0))
        md_dv = (tot_dv01 + prior_dv) if prior_n > 0 else None
        md_days = (1 + prior_n) if prior_n > 0 else 1

        capped = bool(grp["capped"].fillna(False).any()) if "capped" in grp.columns else False
        hits.append(
            PatternHit(
                pattern="pod_shop",
                label=str(fdesc),
                clips=len(grp),
                dv01=tot_dv01,
                first_ts=grp["et"].min().strftime("%H:%M"),
                last_ts=grp["et"].max().strftime("%H:%M"),
                detail=detail,
                structure_keys=sks,
                capped=capped,
                recent_clips=rec_clips,
                recent_dv01=rec_dv01,
                net_dv01=net_val,
                bias=bias_val,
                multi_day_dv01=md_dv,
                multi_day_days=md_days,
            )
        )
    hits.sort(key=lambda h: (-h.dv01, h.label))
    return hits


def detect_patterns(
    legs_raw: pd.DataFrame,
    structures_raw: pd.DataFrame,
    *,
    as_of_hour: Optional[float] = None,
    window_start_hour: Optional[float] = None,
    signed_by_sk: Optional[dict[str, float]] = None,
    prior_days: Optional[list[tuple[pd.DataFrame, pd.DataFrame]]] = None,
) -> list[PatternHit]:
    """Run all registered client-behavior detectors, returning West Coast then Pod Shop hits."""
    return [
        *detect_west_coast(
            legs_raw,
            structures_raw,
            as_of_hour=as_of_hour,
            window_start_hour=window_start_hour,
            signed_by_sk=signed_by_sk,
            prior_days=prior_days,
        ),
        *detect_pod_shop(
            legs_raw,
            structures_raw,
            as_of_hour=as_of_hour,
            window_start_hour=window_start_hour,
            signed_by_sk=signed_by_sk,
            prior_days=prior_days,
        ),
    ]
