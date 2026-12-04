"""Dataset specification: which column identifies a row, which columns name entities."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class DatasetSpec:
    """Describes a tabular dataset well enough to audit its train/test split.

    Attributes:
        name: Short dataset name, used for store and result paths.
        id_column: Column with one unique identifier per row.
        entity_columns: Columns that name a real-world entity a row belongs to
            (a patient, a household, a device). Two rows that share a value in
            one of these columns are linked in the graph.
        label_column: Target column, if any. Never used as a feature.
        drop_columns: Columns removed before anything else happens, for example
            sensitive demographics.
    """

    name: str
    id_column: str
    entity_columns: tuple[str, ...]
    label_column: str | None = None
    drop_columns: tuple[str, ...] = ()

    def features(self, df: pd.DataFrame) -> list[str]:
        """Columns that describe a row's content: everything but ids, entities and label."""
        excluded = {self.id_column, *self.entity_columns}
        if self.label_column:
            excluded.add(self.label_column)
        return [column for column in df.columns if column not in excluded]


def _as_key(series: pd.Series) -> pd.Series:
    """Render identifiers as strings without turning missing values into 'nan'."""
    keys = series.astype("object").where(series.notna(), None)
    return keys.map(lambda value: None if value is None else _format_key(value))


def _format_key(value: object) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def prepare(df: pd.DataFrame, spec: DatasetSpec) -> pd.DataFrame:
    """Drop the spec's excluded columns and normalize ids and entity keys to strings."""
    for column in (spec.id_column, *spec.entity_columns):
        if column not in df.columns:
            raise KeyError(f"column {column!r} named in spec {spec.name!r} is missing")
    out = df.drop(columns=[c for c in spec.drop_columns if c in df.columns]).copy()
    out[spec.id_column] = _as_key(out[spec.id_column])
    if out[spec.id_column].isna().any():
        raise ValueError(f"{spec.id_column!r} has missing row ids")
    duplicated = out[spec.id_column].duplicated()
    if duplicated.any():
        examples = out.loc[duplicated, spec.id_column].head(3).tolist()
        raise ValueError(f"{spec.id_column!r} has duplicate row ids, for example {examples}")
    for column in spec.entity_columns:
        out[column] = _as_key(out[column])
    return out.reset_index(drop=True)
