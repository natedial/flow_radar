from __future__ import annotations

from pathlib import Path

import pandas as pd

from flow_radar.models import StructureHit


def hits_to_frame(hits: list[StructureHit]) -> pd.DataFrame:
    rows = []
    for hit in hits:
        rows.append(
            {
                "timestamp": hit.execution_ts.isoformat(),
                "structure_type": hit.structure_type.value,
                "label": hit.label,
                "tenors": "|".join(hit.tenors),
                "size_mm": hit.size_mm,
                "level": hit.level,
                "confidence": hit.confidence.value,
                "leg_ids": "|".join(hit.leg_ids),
                "raw_notionals": "|".join(
                    f"{leg.tenor_label}:{leg.notional_mm:g}" for leg in hit.legs
                ),
            }
        )
    return pd.DataFrame(rows)


def write_hits(hits: list[StructureHit], path: Path) -> None:
    path = Path(path)
    df = hits_to_frame(hits)
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        df.to_parquet(path, index=False)
    elif suffix in {".csv", ""}:
        if suffix == "":
            path = path.with_suffix(".csv")
        df.to_csv(path, index=False)
    else:
        raise ValueError(f"Unsupported output format: {suffix} (use .csv or .parquet)")
