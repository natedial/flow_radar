from __future__ import annotations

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


def size_packages(legs: Iterable[SwapLeg]) -> list[SwapLeg]:
    """Return the legs with `package_legs` set to the size of their SDR package.

    A package is the legs sharing a package key whose event times chain with
    gaps of at most PACKAGE_GAP. Legs outside a package keep None.
    """
    by_key: dict[str, list[SwapLeg]] = defaultdict(list)
    out: list[SwapLeg] = []
    for leg in legs:
        if leg.package_key is None:
            out.append(replace(leg, package_legs=None))
        else:
            by_key[leg.package_key].append(leg)
    for members in by_key.values():
        members.sort(key=lambda leg: leg.event_ts)
        run: list[SwapLeg] = []
        for leg in members:
            if run and leg.event_ts - run[-1].event_ts > PACKAGE_GAP:
                out.extend(replace(m, package_legs=len(run)) for m in run)
                run = []
            run.append(leg)
        out.extend(replace(m, package_legs=len(run)) for m in run)
    return out


def split_compressions(
    legs: Iterable[SwapLeg], max_legs: int = MAX_PACKAGE_LEGS
) -> tuple[list[SwapLeg], list[SwapLeg]]:
    """Split sized legs into (kept, excluded): excluded are in packages over `max_legs`."""
    kept: list[SwapLeg] = []
    excluded: list[SwapLeg] = []
    for leg in legs:
        (excluded if (leg.package_legs or 0) > max_legs else kept).append(leg)
    return kept, excluded
