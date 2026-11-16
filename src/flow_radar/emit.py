from __future__ import annotations

from pathlib import Path

import pandas as pd

from flow_radar.models import StructureHit
from flow_radar.store import structures_frame


def hits_to_frame(hits: list[StructureHit]) -> pd.DataFrame:
    return structures_frame(hits)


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
