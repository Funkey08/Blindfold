"""Your own data: any CSV with an id column, entity columns and, optionally, a split column."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from blindfold.spec import DatasetSpec, prepare
from blindfold.splits import TEST, TRAIN


def load_csv(
    path: Path | str,
    id_column: str,
    entity_columns: Sequence[str],
    label_column: str | None = None,
    drop_columns: Sequence[str] = (),
    split_column: str | None = None,
) -> tuple[pd.DataFrame, DatasetSpec, dict[str, str] | None]:
    """Read a CSV into a prepared frame, its spec and (when a split column is named) its split.

    Split values must be `train` or `test` (any case); anything else raises ValueError.
    """
    df = pd.read_csv(path, low_memory=False)
    spec = DatasetSpec(
        name=Path(path).stem,
        id_column=id_column,
        entity_columns=tuple(entity_columns),
        label_column=label_column,
        drop_columns=tuple(drop_columns),
    )
    if not split_column:
        return prepare(df, spec), spec, None
    sides = df.pop(split_column).astype(str).str.lower()
    bad = sorted(set(sides) - {TRAIN, TEST})
    if bad:
        raise ValueError(f"split column has values other than train/test: {bad[:5]}")
    df = prepare(df, spec)
    return df, spec, dict(zip(df[spec.id_column], sides, strict=True))
