"""Feature engineering for DDI prediction without external dependencies."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple


@dataclass
class Dataset:
    """Container for vectorized features and labels."""

    rows: List[Dict[str, float]]
    y: List[int]


REQUIRED_COLUMNS = [
    "drug_a",
    "drug_b",
    "dose_ratio",
    "same_target",
    "known_side_effect_overlap",
    "interaction",
]


def load_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError("CSV file is empty")
        missing = set(REQUIRED_COLUMNS) - set(reader.fieldnames)
        if missing:
            raise ValueError(f"Missing required columns: {sorted(missing)}")
        return list(reader)


def _vectorize_row(row: Dict[str, str]) -> Dict[str, float]:
    return {
        f"drug_a={row['drug_a']}": 1.0,
        f"drug_b={row['drug_b']}": 1.0,
        "dose_ratio": float(row["dose_ratio"]),
        "same_target": float(row["same_target"]),
        "known_side_effect_overlap": float(row["known_side_effect_overlap"]),
    }


def load_dataset(path: Path) -> Dataset:
    raw_rows = load_rows(path)
    rows = [_vectorize_row(r) for r in raw_rows]
    y = [int(r["interaction"]) for r in raw_rows]
    return Dataset(rows=rows, y=y)


def load_feature_rows(path: Path) -> List[Dict[str, float]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError("CSV file is empty")
        for col in [c for c in REQUIRED_COLUMNS if c != "interaction"]:
            if col not in reader.fieldnames:
                raise ValueError(f"Missing required column: {col}")
        return [_vectorize_row(r) for r in reader]
