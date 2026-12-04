"""Build and open the Relate store that Blindfold audits.

Graph model:
    (:Row {id, split, label})          one node per dataset row; the split is a property,
                                       never a node, so no node becomes a hub
    (:Entity {uid, kind, key})         a real-world thing rows belong to, such as a patient
                                       (kind = the column name), or a "fingerprint" shared
                                       by rows whose feature values are identical
    (:Row)-[:BELONGS_TO]->(:Entity)
    (:Row)-[:NEAR {similarity}]->(:Row)  near-duplicate rows (added by blindfold.near)
    (:Dataset {...})                   build metadata
"""

from __future__ import annotations

import contextlib
import datetime as dt
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import relate

import blindfold
from blindfold.spec import DatasetSpec

BATCH = 5000
FINGERPRINT = "fingerprint"


@contextlib.contextmanager
def connect(path: Path | str, read_only: bool = False) -> Iterator[relate.Connection]:
    """Open a Relate store and always close it."""
    db = relate.connect(str(path), read_only=read_only)
    try:
        yield db
    finally:
        db.close()


@dataclass
class BuildStats:
    rows: int
    test_rows: int
    entities: dict[str, int] = field(default_factory=dict)
    memberships: int = 0
    near_links: int = 0


def _batched(db: relate.Connection, statement: str, rows: Sequence[dict]) -> None:
    for start in range(0, len(rows), BATCH):
        db.execute(statement, {"rows": list(rows[start : start + BATCH])})


def set_split(db: relate.Connection, split: Mapping[str, str]) -> None:
    """Rewrite the `split` property of the given rows (row id -> 'train' or 'test')."""
    _batched(
        db,
        "UNWIND $rows AS x MATCH (r:Row {id: x.id}) SET r.split = x.split",
        [{"id": row, "split": side} for row, side in split.items()],
    )


def fingerprints(df: pd.DataFrame, features: Sequence[str]) -> pd.Series:
    """A hex digest of each row's feature values; equal digests mean identical features."""
    hashed = pd.util.hash_pandas_object(df[list(features)], index=False)
    return hashed.map(lambda value: f"{int(value):016x}")


def build_store(
    path: Path | str,
    df: pd.DataFrame,
    spec: DatasetSpec,
    split: Mapping[str, str],
    near: Sequence[tuple[str, str, float]] = (),
) -> BuildStats:
    """Write a fresh store at `path` from a prepared dataframe and a split assignment."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)

    ids = df[spec.id_column].tolist()
    missing = [row for row in ids if row not in split]
    if missing:
        raise ValueError(f"{len(missing)} rows have no split, for example {missing[:3]}")

    labels = df[spec.label_column].tolist() if spec.label_column else [None] * len(ids)
    row_props = [
        {"id": row, "split": split[row], "label": None if pd.isna(lab) else int(lab)}
        for row, lab in zip(ids, labels, strict=True)
    ]

    members: list[dict] = []
    entities: dict[str, dict] = {}
    stats = BuildStats(rows=len(ids), test_rows=sum(1 for r in ids if split[r] == "test"))

    for column in spec.entity_columns:
        for row, key in zip(ids, df[column].tolist(), strict=True):
            if key is None:
                continue
            uid = f"{column}:{key}"
            entities.setdefault(uid, {"uid": uid, "kind": column, "key": key})
            members.append({"row": row, "uid": uid})

    features = spec.features(df)
    if features:
        digests = fingerprints(df, features)
        counts = digests.value_counts()
        for row, digest in zip(ids, digests.tolist(), strict=True):
            if counts[digest] < 2:
                continue
            uid = f"{FINGERPRINT}:{digest}"
            entities.setdefault(uid, {"uid": uid, "kind": FINGERPRINT, "key": digest})
            members.append({"row": row, "uid": uid})

    for entity in entities.values():
        stats.entities[entity["kind"]] = stats.entities.get(entity["kind"], 0) + 1
    stats.memberships = len(members)
    stats.near_links = len(near)

    with connect(path) as db:
        db.execute("CREATE INDEX row_id FOR (r:Row) ON (r.id)")
        db.execute("CREATE INDEX entity_uid FOR (e:Entity) ON (e.uid)")
        _batched(
            db,
            "UNWIND $rows AS x CREATE (:Row {id: x.id, split: x.split, label: x.label})",
            row_props,
        )
        _batched(
            db,
            "UNWIND $rows AS x CREATE (:Entity {uid: x.uid, kind: x.kind, key: x.key})",
            list(entities.values()),
        )
        _batched(
            db,
            "UNWIND $rows AS x MATCH (r:Row {id: x.row}) MATCH (e:Entity {uid: x.uid}) "
            "CREATE (r)-[:BELONGS_TO]->(e)",
            members,
        )
        _batched(
            db,
            "UNWIND $rows AS x MATCH (a:Row {id: x.a}) MATCH (b:Row {id: x.b}) "
            "CREATE (a)-[:NEAR {similarity: x.s}]->(b)",
            [{"a": a, "b": b, "s": float(s)} for a, b, s in near],
        )
        db.execute(
            "CREATE (:Dataset {name: $name, rows: $rows, test_rows: $test_rows, "
            "entity_kinds: $kinds, features: $features, built_at: $built_at, "
            "blindfold_version: $bf, relate_version: $rv})",
            {
                "name": spec.name,
                "rows": stats.rows,
                "test_rows": stats.test_rows,
                "kinds": list(spec.entity_columns),
                "features": list(features),
                "built_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                "bf": blindfold.__version__,
                "rv": getattr(relate, "__version__", "unknown"),
            },
        )
    return stats
