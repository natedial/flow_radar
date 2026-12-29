"""Resolve SDR report chains into one row per trade.

A DTCC public report can be a new trade (NEWT) or a later report on an earlier
one (MODI, CORR, EROR, TERM) that names it in `Original Dissemination Identifier`.
The record keeps each trade as it traded: corrections and amendments replace
its terms, an error report cancels it, and a termination is noted on it but
never erases it or counts as flow.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import pandas as pd

ID = "Dissemination Identifier"
ORIG = "Original Dissemination Identifier"
ACTION = "Action type"
EVENT = "Event type"
EVENT_TS = "Event timestamp"
EXEC_TS = "Execution Timestamp"
NOTIONAL = "Notional amount-Leg 1"

TERMS_ACTIONS = {"NEWT", "MODI", "CORR"}

# A report carrying all of these restates the whole trade, so a field it leaves
# blank was cleared (an upfront removed, a package price refiled as a spread).
# Every SOFR MODI/CORR in the DTCC files of 14-17 Dec 2026 does (3,131 of 3,131).
FULL_REPORT_FIELDS = (
    NOTIONAL, "Notional currency-Leg 1", "Effective Date", "Expiration Date",
    "UPI Underlier Name", EXEC_TS, "Cleared",
)

# Older file vintages spell the leg-1 notional differently; normalize.py accepts
# the same aliases, so lifecycle must too.
_NOTIONAL_ALIASES = ("Notional Amount 1", "Notional amount 1")


def _canonical_columns(df: pd.DataFrame) -> pd.DataFrame:
    if NOTIONAL in df.columns:
        return df
    for alias in _NOTIONAL_ALIASES:
        if alias in df.columns:
            return df.assign(**{NOTIONAL: df[alias]})
    return df.assign(**{NOTIONAL: pd.Series(pd.NA, index=df.index, dtype=object)})


@dataclass
class LifecycleResult:
    trades: pd.DataFrame
    dropped: dict[str, int] = field(default_factory=dict)
    amendments_applied: int = 0


def _roots(ids: list[str], parent: dict[str, str | None]) -> dict[str, tuple[str | None, str]]:
    """Map each id to (root id, status) where status is ok | orphan | cycle."""
    resolved: dict[str, tuple[str | None, str]] = {}
    for start in ids:
        if start in resolved:
            continue
        path: list[str] = []
        on_path: set[str] = set()
        node = start
        outcome: tuple[str | None, str]
        while True:
            if node in resolved:
                outcome = resolved[node]
                break
            if node in on_path:
                outcome = (None, "cycle")
                break
            path.append(node)
            on_path.add(node)
            par = parent.get(node)
            if par is None:
                outcome = (node, "ok")
                break
            if par not in parent:
                outcome = (node, "orphan")
                break
            node = par
        for p in path:
            resolved[p] = outcome
    return resolved


def resolve_lifecycle(df: pd.DataFrame) -> LifecycleResult:
    if df.empty:
        out = df.copy()
        for col in ("leg_key", "status", "first_event_ts", "first_execution_ts",
                    "first_notional", "terminated_ts", "termination_event"):
            out[col] = pd.Series(dtype=object)
        return LifecycleResult(trades=out)

    df = _canonical_columns(df.reset_index(drop=True))
    ids = df[ID].astype(str).tolist()
    origs = df[ORIG].tolist()
    parent: dict[str, str | None] = {}
    for i, o in zip(ids, origs):
        parent[i] = None if pd.isna(o) or str(o) == i else str(o)

    roots = _roots(ids, parent)
    dropped: Counter[str] = Counter()

    work = df.copy()
    work["_root"] = [roots[i][0] for i in ids]
    work["_state"] = [roots[i][1] for i in ids]

    # A row whose earliest ancestor points at a report we do not have.
    # A NEWT can stand alone; anything else is a lifecycle report on an
    # unknown (usually older) trade and never counts as new flow.
    orphan = work["_state"] == "orphan"
    root_is_newt = work["_root"].map(dict(zip(ids, df[ACTION]))) == "NEWT"
    rescue = orphan & root_is_newt
    work.loc[rescue, "_state"] = "ok"
    bad = work[work["_state"] != "ok"]
    for state, n in bad.groupby("_state")["_root"].nunique(dropna=False).items():
        if state == "orphan":
            dropped["lifecycle_orphan"] += int(n)
        else:
            dropped["lifecycle_cycle"] += int(bad[bad["_state"] == state].shape[0])
    work = work[work["_state"] == "ok"]

    root_rows = work[work[ID] == work["_root"]]
    is_new = (root_rows[ACTION] == "NEWT") & (root_rows[EVENT] == "TRAD")
    not_new = set(root_rows.loc[~is_new, ID])
    if not_new:
        dropped["not_new_trade"] += len(not_new)
    work = work[~work["_root"].isin(not_new)]
    root_rows = root_rows[is_new]

    work["_event_ts_sort"] = pd.to_datetime(work[EVENT_TS], utc=True, errors="coerce")
    work = work.sort_values(["_root", "_event_ts_sort", ID], kind="stable")

    terms = work[work[ACTION].isin(TERMS_ACTIONS)]
    if set(FULL_REPORT_FIELDS) <= set(terms.columns):
        full = terms[list(FULL_REPORT_FIELDS)].notna().all(axis=1)
    else:
        full = pd.Series(False, index=terms.index)
    # a partial report takes what it omits from earlier ones, back to the last full report
    restated = full.groupby(terms["_root"]).cumsum()
    filled = terms.groupby([terms["_root"], restated], sort=False).ffill()
    filled["_root"] = terms["_root"]
    # DTCC leaves the event type off corrections; that is never a cleared term
    filled[EVENT] = terms.groupby("_root", sort=False)[EVENT].ffill()
    latest = filled.drop_duplicates("_root", keep="last").set_index("_root")
    n_terms = terms.groupby("_root").size()

    cancelled = set(work.loc[work[ACTION] == "EROR", "_root"])
    term_rows = work[work[ACTION] == "TERM"].drop_duplicates("_root", keep="first").set_index("_root")

    first = root_rows.set_index(ID)
    trades = latest.loc[latest.index.intersection(first.index)].copy()
    keys = trades.index
    trades["leg_key"] = keys
    trades["status"] = ["cancelled" if k in cancelled else "active" for k in keys]
    trades["first_event_ts"] = first.loc[keys, EVENT_TS].values
    trades["first_execution_ts"] = first.loc[keys, EXEC_TS].values
    # traded size: as first reported, unless a correction fixed it; a MODI never does
    corrected = work[(work[ACTION] == "CORR") & work[NOTIONAL].notna()]
    corrected = corrected.drop_duplicates("_root", keep="last").set_index("_root")[NOTIONAL]
    original = pd.Series(first.loc[keys, NOTIONAL].values, index=keys)
    trades["first_notional"] = corrected.reindex(keys).fillna(original).values
    trades["terminated_ts"] = term_rows[EVENT_TS].reindex(keys).values
    trades["termination_event"] = term_rows[EVENT].reindex(keys).values
    trades = trades.drop(columns=["_state", "_event_ts_sort"], errors="ignore").reset_index(drop=True)

    return LifecycleResult(
        trades=trades,
        dropped=dict(dropped),
        amendments_applied=int((n_terms > 1).sum()),
    )
