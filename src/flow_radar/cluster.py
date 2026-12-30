from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import replace
from datetime import datetime, timedelta
from typing import Iterable
from zoneinfo import ZoneInfo

from flow_radar.models import SwapLeg

NEW_YORK = ZoneInfo("America/New_York")

# Packages larger than this are compressions or portfolio runs, not risk-taking
# flow; their legs are stored but never matched into structures.
MAX_PACKAGE_LEGS = 20

# Same-sector N-into-M book consolidations (e.g. 3 seasoned IMM swaps rolled into
# 1 fresh IMM swap), multi-coupon UFRO IMM roll consolidations, and large seasoned
# portfolio roll-ups carry near-zero net directional risk and are treated as
# compressions rather than market-impact flow.
CONSOLIDATION_MAX_END_SPAN_YEARS = 1.5
CONSOLIDATION_LARGE_MIN_LEGS = 9
UFRO_CONSOLIDATION_MAX_GAP_YEARS = 0.35

# A large package is often published over consecutive seconds; legs with the
# same package key this close together belong to one package.
PACKAGE_GAP = timedelta(seconds=2)


def cluster_by_timestamp(legs: Iterable[SwapLeg]) -> list[list[SwapLeg]]:
    """Group legs that share an exact (first-seen) event timestamp."""
    buckets: dict[datetime, list[SwapLeg]] = defaultdict(list)
    for leg in legs:
        buckets[leg.event_ts].append(leg)
    return [buckets[key] for key in sorted(buckets)]


def package_id(legs: Iterable[SwapLeg]) -> str:
    """Stable identity of a package: sha1 of its sorted leg keys, first 16 hex chars."""
    joined = "|".join(sorted(leg.leg_key for leg in legs))
    return "pkg-" + hashlib.sha1(joined.encode()).hexdigest()[:16]


def _is_seasoned(leg: SwapLeg) -> bool:
    return leg.effective_date < leg.execution_ts.astimezone(NEW_YORK).date()


def _is_ufro_consolidation(run: list[SwapLeg]) -> bool:
    """True when every tenor bucket is a multi-coupon UFRO roll consolidation (e.g. N Dec IMM -> M Mar IMM)."""
    if len(run) < 3:
        return False
    if any(leg.upfront_type != "UFRO" or leg.tenor_years < 1.0 for leg in run):
        return False

    by_tenor: dict[str, list[SwapLeg]] = defaultdict(list)
    for leg in run:
        by_tenor[leg.tenor_label].append(leg)

    buckets: list[list[SwapLeg]] = []
    for members in by_tenor.values():
        ordered = sorted(members, key=lambda l: l.forward_start_years + l.tenor_years)
        cur: list[SwapLeg] = []
        for leg in ordered:
            end_y = leg.forward_start_years + leg.tenor_years
            if cur and (end_y - (cur[-1].forward_start_years + cur[-1].tenor_years)) > UFRO_CONSOLIDATION_MAX_GAP_YEARS:
                buckets.append(cur)
                cur = [leg]
            else:
                cur.append(leg)
        if cur:
            buckets.append(cur)

    for bucket in buckets:
        if len(bucket) < 3:
            return False
        end_span = (bucket[-1].forward_start_years + bucket[-1].tenor_years) - (
            bucket[0].forward_start_years + bucket[0].tenor_years
        )
        if end_span > UFRO_CONSOLIDATION_MAX_GAP_YEARS:
            return False
        by_dates: dict[tuple, list[SwapLeg]] = defaultdict(list)
        for leg in bucket:
            by_dates[(leg.effective_date, leg.expiration_date)].append(leg)
        if len(by_dates) < 2:
            return False
        # Require at least one date-group with >=2 distinct legacy coupons;
        # a clean allocated 1-rate roll (all legs at one rate per date) is NOT a consolidation.
        has_multi_coupon = any(
            len({round(l.fixed_rate_pct, 6) for l in legs_on_date if l.fixed_rate_pct is not None}) >= 2
            for legs_on_date in by_dates.values()
            if len(legs_on_date) >= 2
        )
        if not has_multi_coupon:
            return False
    return True


# Minimum legs/maturities for multi-tenor UFRO coupon compressions and seasoned
# portfolio unwinds; requiring >= 4 distinct maturities ensures 2-maturity curves
# and 3-maturity flies (including multi-allocation blocks) are never compressed.
_PORTFOLIO_MIN_MATURITIES = 4
_SEASONED_PORTFOLIO_MIN_LEGS = 5
_UFRO_MULTI_TENOR_MIN_LEGS = 6


def _is_ufro_multi_coupon_compression(run: list[SwapLeg]) -> bool:
    """True for all-UFRO packages compressing multiple legacy coupons on identical dates.

    Covers two cases missed by `_is_ufro_consolidation` (which requires >=2 dates per bucket):
    1. Same-end-maturity (end_span <= 0.35y) multi-coupon UFRO consolidation (e.g. 6 legs on
       one 30y maturity at 3 legacy coupons).
    2. Multi-tenor (>=6 legs, >=4 maturities) multi-coupon UFRO switches/compressions where
       >=2 maturities carry multiple coupons covering at least half the package legs.
    """
    n = len(run)
    if n < 3:
        return False
    if any(leg.upfront_type != "UFRO" or leg.tenor_years < 1.0 for leg in run):
        return False

    by_mat: dict[tuple, list[SwapLeg]] = defaultdict(list)
    for leg in run:
        by_mat[(leg.effective_date, leg.expiration_date)].append(leg)

    mc_legs = 0
    mc_mats = 0
    for legs_on_mat in by_mat.values():
        if len(legs_on_mat) >= 2 and len(
            {round(l.fixed_rate_pct, 6) for l in legs_on_mat if l.fixed_rate_pct is not None}
        ) >= 2:
            mc_legs += len(legs_on_mat)
            mc_mats += 1
    if mc_mats == 0:
        return False

    ends = [leg.forward_start_years + leg.tenor_years for leg in run]
    if (max(ends) - min(ends)) <= UFRO_CONSOLIDATION_MAX_GAP_YEARS:
        return True
    return n >= _UFRO_MULTI_TENOR_MIN_LEGS and len(by_mat) >= _PORTFOLIO_MIN_MATURITIES and mc_mats >= 2 and mc_legs * 2 >= n


def is_compression_package(run: list[SwapLeg], max_legs: int = MAX_PACKAGE_LEGS) -> bool:
    """Whether a package is a book compression or seasoned/UFRO consolidation roll."""
    n = len(run)
    if n > max_legs:
        return True
    if n < 3:
        return False
    if _is_ufro_consolidation(run) or _is_ufro_multi_coupon_compression(run):
        return True
    n_seasoned = sum(1 for leg in run if _is_seasoned(leg))
    ends = [leg.forward_start_years + leg.tenor_years for leg in run]
    end_span = max(ends) - min(ends)
    # Same-sector N-into-M consolidation (e.g. 3 seasoned 10y IMMs -> 1 new 10y IMM,
    # or >=9 legs compressed into one maturity band)
    if end_span <= CONSOLIDATION_MAX_END_SPAN_YEARS and (
        n_seasoned >= 2 or n >= CONSOLIDATION_LARGE_MIN_LEGS
    ):
        return True
    # Multi-sector seasoned portfolio roll-up / compression (e.g. 9-20 legs with seasoned swaps,
    # or 5-8 legs across >=4 maturities with a strict majority of seasoned legs)
    if n >= CONSOLIDATION_LARGE_MIN_LEGS and n_seasoned >= 2:
        return True
    n_mats = len({(leg.effective_date, leg.expiration_date) for leg in run})
    if n >= _SEASONED_PORTFOLIO_MIN_LEGS and n_mats >= _PORTFOLIO_MIN_MATURITIES and n_seasoned >= 3 and n_seasoned * 2 > n:
        return True
    return False


def _connected_runs(members: list[SwapLeg]) -> list[list[SwapLeg]]:
    """Partition legs sharing a package_key into packages via event_ts chaining or shared execution_ts."""
    ordered = sorted(members, key=lambda leg: (leg.event_ts, leg.leg_key))
    n = len(ordered)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n - 1):
        if ordered[i + 1].event_ts - ordered[i].event_ts <= PACKAGE_GAP:
            union(i, i + 1)

    by_exec: dict[datetime, int] = {}
    for i, leg in enumerate(ordered):
        prev = by_exec.get(leg.execution_ts)
        if prev is not None:
            union(prev, i)
        else:
            by_exec[leg.execution_ts] = i

    groups: dict[int, list[SwapLeg]] = defaultdict(list)
    for i, leg in enumerate(ordered):
        groups[find(i)].append(leg)
    return list(groups.values())


def size_packages(legs: Iterable[SwapLeg], max_legs: int = MAX_PACKAGE_LEGS) -> list[SwapLeg]:
    """Return the legs with `package_legs`, `package_id`, and `compression` set for their SDR package.

    A package is the legs sharing a package key whose event times chain with
    gaps of at most PACKAGE_GAP or that share an exact execution timestamp
    (recovering packages with asymmetric block dissemination delays). Legs
    outside a package keep None for package_legs/package_id and compression=False.
    """
    by_key: dict[str, list[SwapLeg]] = defaultdict(list)
    out: list[SwapLeg] = []
    for leg in legs:
        if leg.package_key is None:
            out.append(replace(leg, package_legs=None, package_id=None, compression=False))
        else:
            by_key[leg.package_key].append(leg)
    for members in by_key.values():
        for run in _connected_runs(members):
            pid = package_id(run)
            comp = is_compression_package(run, max_legs=max_legs)
            out.extend(replace(m, package_legs=len(run), package_id=pid, compression=comp) for m in run)
    return out


def cluster_for_matching(legs: Iterable[SwapLeg]) -> list[list[SwapLeg]]:
    """Group active legs for structure matching without splitting multi-second packages.

    Linked legs are grouped by their `package_id` (falling back to `package_key`);
    unlinked legs are grouped by exact `execution_ts`.
    """
    packages: dict[str, list[SwapLeg]] = defaultdict(list)
    unlinked: dict[datetime, list[SwapLeg]] = defaultdict(list)
    for leg in legs:
        key = leg.package_id or leg.package_key
        if key is not None:
            packages[key].append(leg)
        else:
            unlinked[leg.execution_ts].append(leg)
    clusters = list(packages.values()) + list(unlinked.values())
    clusters.sort(key=lambda grp: (min(l.event_ts for l in grp), min(l.leg_key for l in grp)))
    return clusters


def split_compressions(
    legs: Iterable[SwapLeg], max_legs: int = MAX_PACKAGE_LEGS
) -> tuple[list[SwapLeg], list[SwapLeg]]:
    """Split sized legs into (kept, excluded): excluded are compression/consolidation packages."""
    kept: list[SwapLeg] = []
    excluded: list[SwapLeg] = []
    for leg in legs:
        (excluded if (leg.compression or (leg.package_legs or 0) > max_legs) else kept).append(leg)
    return kept, excluded
