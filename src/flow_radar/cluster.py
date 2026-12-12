from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import replace
from datetime import datetime, timedelta
from typing import Iterable

from flow_radar.models import SwapLeg

# Packages larger than this are compressions or portfolio runs, not risk-taking
# flow; their legs are stored but never matched into structures.
MAX_PACKAGE_LEGS = 20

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


def size_packages(legs: Iterable[SwapLeg]) -> list[SwapLeg]:
    """Return the legs with `package_legs` and `package_id` set for their SDR package.

    A package is the legs sharing a package key whose event times chain with
    gaps of at most PACKAGE_GAP or that share an exact execution timestamp
    (recovering packages with asymmetric block dissemination delays). Legs
    outside a package keep None for both.
    """
    by_key: dict[str, list[SwapLeg]] = defaultdict(list)
    out: list[SwapLeg] = []
    for leg in legs:
        if leg.package_key is None:
            out.append(replace(leg, package_legs=None, package_id=None))
        else:
            by_key[leg.package_key].append(leg)
    for members in by_key.values():
        for run in _connected_runs(members):
            pid = package_id(run)
            out.extend(replace(m, package_legs=len(run), package_id=pid) for m in run)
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
    """Split sized legs into (kept, excluded): excluded are in packages over `max_legs`."""
    kept: list[SwapLeg] = []
    excluded: list[SwapLeg] = []
    for leg in legs:
        (excluded if (leg.package_legs or 0) > max_legs else kept).append(leg)
    return kept, excluded
