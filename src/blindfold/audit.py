"""Leak audit: which test rows can reach the training set, and through what.

A deployment scenario names the entity kinds that must be new at test time: new
patients, new drugs, new kinases, or several at once. By default every entity kind
in the store must be new. A test row leaks when

* one of its own entities of a scenario kind also belongs to a training row
  (a direct leak through that kind),
* it is an exact copy of a training row: the same feature fingerprint
  (a direct leak through "fingerprint"), or
* it is a copy of a row whose entities are in training, or it shares an entity
  with a copy of a training row (a transitive leak).

Sharing an entity with another *test* row is not a leak on its own. A model learns
nothing about a drug, a patient or a kinase from rows it never trains on, so chains
of shared entities only carry a leak through duplicates, which are the same record.
Rows whose split is "discard" are neither trained on nor tested.
"""

from __future__ import annotations

import shutil
import tempfile
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path as FilePath

import relate

from blindfold.graph import BATCH, FINGERPRINT, connect, set_split
from blindfold.splits import (
    DISCARD,
    TEST,
    TRAIN,
    components,
    grouped_split,
    partition_split,
)

DUPLICATE_KINDS = [FINGERPRINT]

_TRAIN_ENTITIES = """
MATCH (r:Row {split: 'train'})-[:BELONGS_TO]->(e:Entity)
WHERE e.kind IN $kinds
RETURN DISTINCT e.uid AS uid
"""

# Rows outside training that are exact copies of a training row.
_COPIES_OF_TRAIN = """
MATCH (f:Entity) WHERE f.kind IN $dup
MATCH (f)<-[:BELONGS_TO]-(:Row {split: 'train'})
MATCH (f)<-[:BELONGS_TO]-(c:Row) WHERE c.split <> 'train'
RETURN DISTINCT c.id AS id, c.split AS split
"""

# Copies of each test row that are not in training themselves.
_TEST_COPIES = """
MATCH (f:Entity) WHERE f.kind IN $dup
MATCH (f)<-[:BELONGS_TO]-(t:Row {split: 'test'})
MATCH (f)<-[:BELONGS_TO]-(c:Row) WHERE c.id <> t.id AND c.split <> 'train'
RETURN t.id AS id, c.id AS copy
"""

_TEST_MEMBERSHIPS = """
MATCH (t:Row {split: 'test'})-[:BELONGS_TO]->(e:Entity)
WHERE e.kind IN $kinds
RETURN t.id AS id, e.uid AS uid, e.kind AS kind
"""

_MEMBERSHIPS_OF = """
UNWIND $ids AS id
MATCH (r:Row {id: id})-[:BELONGS_TO]->(e:Entity)
WHERE e.kind IN $kinds
RETURN r.id AS id, e.uid AS uid
"""

_ROW = "{label: 'Row', id: {v}.id, split: {v}.split}"
_ENTITY = "{label: 'Entity', id: {v}.uid, kind: {v}.kind, key: {v}.key}"


def _row(v: str) -> str:
    return _ROW.replace("{v}", v)


def _entity(v: str) -> str:
    return _ENTITY.replace("{v}", v)


# Explanations, tried in order. Each returns whole paths as lists of node maps.
_EXPLAIN_DIRECT = f"""
MATCH (t:Row {{id: $id}})-[:BELONGS_TO]->(e:Entity)<-[:BELONGS_TO]-(r:Row {{split: 'train'}})
WHERE e.kind IN $kinds OR e.kind IN $dup
WITH t, e, min(r.id) AS rid
MATCH (r:Row {{id: rid}})
RETURN [{_row('t')}, {_entity('e')}, {_row('r')}] AS path
ORDER BY e.uid
"""

_EXPLAIN_VIA_COPY_OF_TRAIN = f"""
MATCH (t:Row {{id: $id}})-[:BELONGS_TO]->(e:Entity)<-[:BELONGS_TO]-(c:Row)
      -[:BELONGS_TO]->(f:Entity)<-[:BELONGS_TO]-(r:Row {{split: 'train'}})
WHERE e.kind IN $kinds AND f.kind IN $dup AND c.id <> t.id
RETURN [{_row('t')}, {_entity('e')}, {_row('c')}, {_entity('f')}, {_row('r')}] AS path
LIMIT 1
"""

_EXPLAIN_VIA_OWN_COPY = f"""
MATCH (t:Row {{id: $id}})-[:BELONGS_TO]->(f:Entity)<-[:BELONGS_TO]-(c:Row)
      -[:BELONGS_TO]->(e:Entity)<-[:BELONGS_TO]-(r:Row {{split: 'train'}})
WHERE f.kind IN $dup AND e.kind IN $kinds AND c.id <> t.id
RETURN [{_row('t')}, {_entity('f')}, {_row('c')}, {_entity('e')}, {_row('r')}] AS path
LIMIT 1
"""

_EXPLAIN_VIA_BOTH_COPIES = f"""
MATCH (t:Row {{id: $id}})-[:BELONGS_TO]->(f:Entity)<-[:BELONGS_TO]-(c:Row)
      -[:BELONGS_TO]->(e:Entity)<-[:BELONGS_TO]-(c2:Row)
      -[:BELONGS_TO]->(f2:Entity)<-[:BELONGS_TO]-(r:Row {{split: 'train'}})
WHERE f.kind IN $dup AND f2.kind IN $dup AND e.kind IN $kinds AND c.id <> t.id AND c2.id <> c.id
RETURN [{_row('t')}, {_entity('f')}, {_row('c')}, {_entity('e')}, {_row('c2')},
        {_entity('f2')}, {_row('r')}] AS path
LIMIT 1
"""


@dataclass(frozen=True)
class Leak:
    """How one test row reaches training.

    `kinds` are the kinds it shares directly with a training row ("fingerprint" when
    it is an exact copy of one). A transitive leak has no direct kinds.
    """

    kinds: frozenset[str]
    transitive: bool = False


@dataclass
class Path:
    """One explained leak: the nodes from the test row to a training row."""

    nodes: list[dict]

    @property
    def hops(self) -> int:
        """Row-to-row links on the path."""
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
    unseen: list[str]
    test_rows: int
    train_rows: int
    discarded: int
    leaking: int
    transitive: int
    clean: int
    by_kind: dict[str, int] = field(default_factory=dict)
    shared: dict[int, int] = field(default_factory=dict)

    @property
    def leaking_share(self) -> float:
        return self.leaking / self.test_rows if self.test_rows else 0.0


def entity_kinds(db: relate.Connection) -> list[str]:
    """The store's entity kinds in dataset order, without duplicate fingerprints."""
    meta = db.execute("MATCH (d:Dataset) RETURN d.entity_kinds AS kinds").fetchall()
    if meta and meta[0]["kinds"] is not None:
        return [kind for kind in meta[0]["kinds"] if kind not in DUPLICATE_KINDS]
    found = db.execute("MATCH (e:Entity) RETURN DISTINCT e.kind AS kind").fetchall()
    return sorted(r["kind"] for r in found if r["kind"] not in DUPLICATE_KINDS)


def scenario(db: relate.Connection, unseen: Sequence[str] | None = None) -> list[str]:
    """The entity kinds that must be new at test time (all kinds by default)."""
    kinds = entity_kinds(db)
    if unseen is None:
        return kinds
    unknown = [kind for kind in unseen if kind not in kinds]
    if unknown:
        raise ValueError(f"unknown entity kind(s) {unknown}; this store has {kinds}")
    return list(dict.fromkeys(unseen))


def _batched_rows(db: relate.Connection, query: str, ids: Iterable[str], **params) -> list[dict]:
    ids = sorted(ids)
    out: list[dict] = []
    for start in range(0, len(ids), BATCH):
        out += db.execute(query, {**params, "ids": ids[start : start + BATCH]}).fetchall()
    return out


def leaks(db: relate.Connection, unseen: Sequence[str] | None = None) -> dict[str, Leak]:
    """Every leaking test row in the store's current split, and how it leaks."""
    kinds = scenario(db, unseen)
    params = {"kinds": kinds, "dup": DUPLICATE_KINDS}
    seen_direct = {r["uid"] for r in db.execute(_TRAIN_ENTITIES, params).fetchall()}
    copies_of_train = db.execute(_COPIES_OF_TRAIN, params).fetchall()
    copied_test = {r["id"] for r in copies_of_train if r["split"] == TEST}
    seen_via_copy = {
        r["uid"] for r in _batched_rows(db, _MEMBERSHIPS_OF, [c["id"] for c in copies_of_train],
                                        kinds=kinds)
    } - seen_direct

    entities: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for r in db.execute(_TEST_MEMBERSHIPS, params).fetchall():
        entities[r["id"]].append((r["uid"], r["kind"]))
    test_copies: dict[str, set[str]] = defaultdict(set)
    for r in db.execute(_TEST_COPIES, params).fetchall():
        test_copies[r["id"]].add(r["copy"])
    copy_entities: dict[str, set[str]] = defaultdict(set)
    copy_ids = {c for copies in test_copies.values() for c in copies}
    for r in _batched_rows(db, _MEMBERSHIPS_OF, copy_ids, kinds=kinds):
        copy_entities[r["id"]].add(r["uid"])

    seen = seen_direct | seen_via_copy
    found: dict[str, Leak] = {}
    for row in set(entities) | copied_test | set(test_copies):
        direct = {kind for uid, kind in entities.get(row, []) if uid in seen_direct}
        if row in copied_test:
            direct.add(FINGERPRINT)
        if direct:
            found[row] = Leak(frozenset(direct))
            continue
        through_entity = any(uid in seen_via_copy for uid, _ in entities.get(row, []))
        through_copy = any(copy_entities[c] & seen for c in test_copies.get(row, ()))
        if through_entity or through_copy:
            found[row] = Leak(frozenset(), transitive=True)
    return found


def audit(db: relate.Connection, unseen: Sequence[str] | None = None) -> AuditReport:
    """Count direct, transitive and clean test rows in the store's current split."""
    kinds = scenario(db, unseen)
    meta = db.execute("MATCH (d:Dataset) RETURN d.name AS name, d.rows AS rows").fetchall()
    sides = {
        r["split"]: r["n"]
        for r in db.execute("MATCH (r:Row) RETURN r.split AS split, count(*) AS n").fetchall()
    }
    found = leaks(db, kinds)
    by_kind: dict[str, int] = {}
    shared = dict.fromkeys(range(len(kinds), -1, -1), 0)
    for leak in found.values():
        for kind in leak.kinds:
            by_kind[kind] = by_kind.get(kind, 0) + 1
        shared[len(leak.kinds - {FINGERPRINT})] += 1
    test_rows = sides.get(TEST, 0)
    shared[0] += test_rows - len(found)
    return AuditReport(
        dataset=meta[0]["name"] if meta else "unknown",
        rows=meta[0]["rows"] if meta else sum(sides.values()),
        unseen=kinds,
        test_rows=test_rows,
        train_rows=sides.get(TRAIN, 0),
        discarded=sides.get(DISCARD, 0),
        leaking=len(found),
        transitive=sum(1 for leak in found.values() if leak.transitive),
        clean=test_rows - len(found),
        by_kind=by_kind,
        shared=shared,
    )


def explain(
    db: relate.Connection, row_id: str, unseen: Sequence[str] | None = None
) -> list[Path]:
    """Paths from a test row to training: one per shared entity, or the copy chain.

    Returns an empty list when the row is clean.
    """
    found = db.execute("MATCH (r:Row {id: $id}) RETURN r.split AS split", {"id": row_id})
    found = found.fetchall()
    if not found:
        raise KeyError(f"no row with id {row_id!r}")
    if found[0]["split"] != TEST:
        raise ValueError(f"row {row_id!r} is not a test row")
    params = {"id": row_id, "kinds": scenario(db, unseen), "dup": DUPLICATE_KINDS}
    for query in (
        _EXPLAIN_DIRECT,
        _EXPLAIN_VIA_COPY_OF_TRAIN,
        _EXPLAIN_VIA_OWN_COPY,
        _EXPLAIN_VIA_BOTH_COPIES,
    ):
        paths = [Path(nodes=list(r["path"])) for r in db.execute(query, params).fetchall()]
        if paths:
            return paths
    return []


def _links(
    db: relate.Connection, kinds: Sequence[str]
) -> tuple[list[str], list[tuple[str, str, str]]]:
    """All row ids, and (row, entity uid, kind) links for the kinds plus duplicates."""
    rows = [r["id"] for r in db.execute("MATCH (r:Row) RETURN r.id AS id").fetchall()]
    links = [
        (m["row"], m["uid"], m["kind"])
        for m in db.execute(
            "MATCH (r:Row)-[:BELONGS_TO]->(e:Entity) WHERE e.kind IN $kinds "
            "RETURN r.id AS row, e.uid AS uid, e.kind AS kind",
            {"kinds": [*kinds, *DUPLICATE_KINDS]},
        ).fetchall()
    ]
    return rows, links


def row_components(db: relate.Connection, unseen: Sequence[str] | None = None) -> dict[str, int]:
    """Number every row by its connected group under the scenario's links.

    Rows are linked through shared entities of the scenario kinds and through
    duplicates. A split that keeps every group whole cannot leak.
    """
    rows, links = _links(db, scenario(db, unseen))
    component = components(rows, [(row, uid) for row, uid, _ in links])
    return {row: component[row] for row in rows}


def leak_free_split(
    db: relate.Connection,
    test_size: float = 0.2,
    seed: int = 0,
    unseen: Sequence[str] | None = None,
) -> dict[str, str]:
    """A split in which no test row can reach the training set.

    When the scenario's links leave groups small enough, whole groups go to test and
    no row is lost. When one group covers too much of the data (in drug and kinase
    pairs, every pair is connected to every other), whole entities of each kind are
    held out instead, and the rows that would bridge the two sides are discarded.
    """
    kinds = scenario(db, unseen)
    rows, links = _links(db, kinds)
    component = components(rows, [(row, uid) for row, uid, _ in links])
    split = grouped_split({row: component[row] for row in rows}, test_size=test_size, seed=seed)
    if sum(1 for side in split.values() if side == TEST) >= 0.9 * test_size * len(rows):
        return split

    copies = [(row, uid) for row, uid, kind in links if kind in DUPLICATE_KINDS]
    duplicates = components(rows, copies)
    unit_of = {row: duplicates[row] for row in rows}
    members: dict[int, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for row, uid, kind in links:
        if kind not in DUPLICATE_KINDS:
            members[unit_of[row]][kind].add(uid)
    units = {unit: members.get(unit, {}) for unit in set(unit_of.values())}
    sides = partition_split(units, Counter(unit_of.values()), test_size=test_size, seed=seed)
    return {row: sides[unit_of[row]] for row in rows}


def verify_split(
    store: FilePath | str, split: Mapping[str, str], unseen: Sequence[str] | None = None
) -> AuditReport:
    """Audit `split` on a temporary copy of the store, leaving the store itself untouched."""
    with tempfile.TemporaryDirectory() as tmp:
        copy = FilePath(tmp) / "verify.rl"
        shutil.copyfile(store, copy)
        with connect(copy) as db:
            set_split(db, split)
            return audit(db, unseen)
