"""Leak audit: which test rows can reach the training set, and by which path.

A test row "leaks" when a chain of links connects it to a training row. A link is
a shared entity (the same patient, or identical features) or a near-duplicate
edge. One link is a direct leak; two or more links through other test rows is a
transitive leak, which a pairwise ID check never sees.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import relate

from blindfold.graph import BATCH
from blindfold.splits import TEST, TRAIN, components, grouped_split

MAX_LINKS = 6

_DIRECT = """
MATCH (t:Row {split: 'test'})-[:BELONGS_TO]->(e:Entity)<-[:BELONGS_TO]-(:Row {split: 'train'})
RETURN DISTINCT e.kind AS kind, t.id AS id
"""

_DIRECT_NEAR = """
MATCH (t:Row {split: 'test'})-[:NEAR]-(:Row {split: 'train'})
RETURN DISTINCT t.id AS id
"""

_NEIGHBORS = """
UNWIND $ids AS id
MATCH (:Row {id: id})-[:BELONGS_TO]->(:Entity)<-[:BELONGS_TO]-(b:Row)
RETURN DISTINCT b.id AS id
UNION
UNWIND $ids AS id
MATCH (:Row {id: id})-[:NEAR]-(b:Row)
RETURN DISTINCT b.id AS id
"""

_EXPLAIN = f"""
MATCH p = ANY SHORTEST
  (t:Row {{id: $id}})-[:BELONGS_TO|NEAR]-{{1,{2 * MAX_LINKS}}}(:Row {{split: 'train'}})
RETURN [n IN nodes(p) | labels(n)[0]] AS labels,
       [n IN nodes(p) | coalesce(n.id, n.uid)] AS ids,
       [n IN nodes(p) | n.split] AS splits,
       [n IN nodes(p) | n.kind] AS kinds,
       [n IN nodes(p) | n.key] AS keys,
       [r IN relationships(p) | type(r)] AS rels
"""


@dataclass
class Path:
    """One explained leak: alternating nodes and the relationship types between them."""

    nodes: list[dict]
    rels: list[str]

    @property
    def hops(self) -> int:
        """Row-to-row links on the path (a shared entity or a near-duplicate edge)."""
        return sum(1 for node in self.nodes if node["label"] == "Row") - 1

    def describe(self) -> str:
        """A one-line, human-readable rendering of the path."""
        parts = []
        for node in self.nodes:
            if node["label"] == "Row":
                parts.append(f"row {node['id']} ({node['split']})")
            else:
                parts.append(f"{node['kind']} {node['key']}")
        return " -> ".join(parts)


@dataclass
class AuditReport:
    dataset: str
    rows: int
    test_rows: int
    leaking: int
    transitive: int
    clean: int
    by_kind: dict[str, int] = field(default_factory=dict)
    max_hops: int = 0

    @property
    def leaking_share(self) -> float:
        return self.leaking / self.test_rows if self.test_rows else 0.0


def _ids(db: relate.Connection, query: str, **params) -> list[str]:
    return [row["id"] for row in db.execute(query, params).fetchall()]


def direct_leaks(db: relate.Connection) -> dict[str, set[str]]:
    """Test rows linked to a training row in one step, grouped by the kind of link."""
    leaks: dict[str, set[str]] = {}
    for row in db.execute(_DIRECT).fetchall():
        leaks.setdefault(row["kind"], set()).add(row["id"])
    near = set(_ids(db, _DIRECT_NEAR))
    if near:
        leaks["near"] = near
    return leaks


def _neighbors(db: relate.Connection, ids: Iterable[str]) -> set[str]:
    ids = sorted(ids)
    found: set[str] = set()
    for start in range(0, len(ids), BATCH):
        found.update(_ids(db, _NEIGHBORS, ids=ids[start : start + BATCH]))
    return found


def hops_to_train(db: relate.Connection) -> dict[str, int]:
    """Breadth-first search outward from the training set over the graph's links.

    Returns, for every test row that can reach a training row, the smallest
    number of row-to-row links on such a path. Clean test rows are absent.
    """
    train = set(_ids(db, "MATCH (r:Row {split: 'train'}) RETURN r.id AS id"))
    seen, frontier, hops, level = set(train), train, {}, 0
    while frontier:
        level += 1
        reached = _neighbors(db, frontier) - seen
        seen |= reached
        hops.update(dict.fromkeys(reached, level))
        frontier = reached
    return hops


def audit(db: relate.Connection) -> AuditReport:
    """Count direct, transitive and clean test rows in the store's current split."""
    meta = db.execute("MATCH (d:Dataset) RETURN d.name AS name, d.rows AS rows").fetchall()
    test_rows = len(_ids(db, "MATCH (r:Row {split: 'test'}) RETURN r.id AS id"))
    hops = hops_to_train(db)
    direct = direct_leaks(db)
    return AuditReport(
        dataset=meta[0]["name"] if meta else "unknown",
        rows=meta[0]["rows"] if meta else 0,
        test_rows=test_rows,
        leaking=len(hops),
        transitive=sum(1 for h in hops.values() if h >= 2),
        clean=test_rows - len(hops),
        by_kind={kind: len(rows) for kind, rows in direct.items()},
        max_hops=max(hops.values(), default=0),
    )


def explain(db: relate.Connection, row_id: str) -> Path | None:
    """The shortest path from a test row to any training row, or None if it is clean."""
    found = db.execute("MATCH (r:Row {id: $id}) RETURN r.split AS split", {"id": row_id})
    found = found.fetchall()
    if not found:
        raise KeyError(f"no row with id {row_id!r}")
    if found[0]["split"] != TEST:
        raise ValueError(f"row {row_id!r} is not a test row")
    rows = db.execute(_EXPLAIN, {"id": row_id}).fetchall()
    if not rows:
        return None
    r = rows[0]
    nodes = [
        {"label": lab, "id": i, "split": s, "kind": k, "key": key}
        for lab, i, s, k, key in zip(
            r["labels"], r["ids"], r["splits"], r["kinds"], r["keys"], strict=True
        )
    ]
    return Path(nodes=nodes, rels=list(r["rels"]))


def row_components(db: relate.Connection) -> dict[str, int]:
    """Number every row by its connected group: rows joined by any chain of links share one.

    Links are shared entities and near-duplicate edges. Two rows in the same group
    are connected by some path, so a leak-free split must keep each group whole.
    """
    rows = _ids(db, "MATCH (r:Row) RETURN r.id AS id")
    links = [
        (m["row"], m["uid"])
        for m in db.execute(
            "MATCH (r:Row)-[:BELONGS_TO]->(e:Entity) RETURN r.id AS row, e.uid AS uid"
        ).fetchall()
    ]
    links += [
        (n["a"], n["b"])
        for n in db.execute("MATCH (a:Row)-[:NEAR]->(b:Row) RETURN a.id AS a, b.id AS b").fetchall()
    ]
    component = components(rows, links)
    return {row: component[row] for row in rows}


def leak_free_split(db: relate.Connection, test_size: float = 0.2, seed: int = 0) -> dict[str, str]:
    """A split that keeps every connected group of rows on one side.

    Whole groups go to test, so no path can join a test row to a training row.
    """
    split = grouped_split(row_components(db), test_size=test_size, seed=seed)
    assert set(split.values()) <= {TRAIN, TEST}
    return split
