from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from typing import Iterable

from flow_radar.models import SwapLeg


def cluster_by_timestamp(legs: Iterable[SwapLeg]) -> list[list[SwapLeg]]:
    """Group legs that share an exact (first-seen) event timestamp."""
    buckets: dict[datetime, list[SwapLeg]] = defaultdict(list)
    for leg in legs:
        buckets[leg.event_ts].append(leg)
    return [buckets[key] for key in sorted(buckets)]
