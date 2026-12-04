import pandas as pd
import pytest
import relate

from blindfold.graph import build_store, connect
from blindfold.spec import DatasetSpec

SPEC = DatasetSpec(name="toy", id_column="row", entity_columns=("patient",), label_column="y")

# r1 (test) shares patient P1 with r2 (train): direct entity leak.
# r3 (test) has the same features as r6 (train): exact-duplicate leak.
# r4 and r5 share P3 but are both in test: no leak.
# r7 (test) shares P5 with r8 (test), and r8 duplicates r9 (train):
#   r8 leaks directly, r7 leaks only through the chain r7 -> P5 -> r8 -> twin -> r9.
ROWS = [
    ("r1", "P1", 1.0, 1.0, "test"),
    ("r2", "P1", 2.0, 2.0, "train"),
    ("r3", "P2", 3.0, 3.0, "test"),
    ("r4", "P3", 4.0, 4.0, "test"),
    ("r5", "P3", 5.0, 5.0, "test"),
    ("r6", "P4", 3.0, 3.0, "train"),
    ("r7", "P5", 7.0, 7.0, "test"),
    ("r8", "P5", 8.0, 8.0, "test"),
    ("r9", "P6", 8.0, 8.0, "train"),
    ("r10", "P7", 10.0, 10.0, "train"),
]


@pytest.fixture
def toy():
    df = pd.DataFrame(ROWS, columns=["row", "patient", "a", "b", "split"])
    df["y"] = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
    split = dict(zip(df["row"], df.pop("split"), strict=True))
    return df, split


@pytest.fixture
def store(tmp_path, toy):
    df, split = toy
    path = tmp_path / "toy.rl"
    build_store(path, df, SPEC, split)
    return path


def scalar(db, query, **params):
    return next(iter(db.execute(query, params).single().values()))


def test_every_row_becomes_a_row_node_with_its_split(store):
    with connect(store) as db:
        assert scalar(db, "MATCH (r:Row) RETURN count(r) AS n") == 10
        assert scalar(db, "MATCH (r:Row {split: 'test'}) RETURN count(r) AS n") == 6


def test_rows_belong_to_their_entities(store):
    with connect(store) as db:
        members = db.execute(
            "MATCH (r:Row)-[:BELONGS_TO]->(e:Entity {kind: 'patient', key: 'P1'}) "
            "RETURN r.id AS id ORDER BY id"
        ).fetchall()
        assert [m["id"] for m in members] == ["r1", "r2"]


def test_feature_identical_rows_share_a_fingerprint_entity(store):
    with connect(store) as db:
        twins = db.execute(
            "MATCH (a:Row {id: 'r3'})-[:BELONGS_TO]->(f:Entity {kind: 'fingerprint'})"
            "<-[:BELONGS_TO]-(b:Row) RETURN b.id AS id"
        ).fetchall()
        assert [t["id"] for t in twins] == ["r6"]


def test_unique_feature_rows_get_no_fingerprint(store):
    with connect(store) as db:
        assert scalar(db, "MATCH (f:Entity {kind: 'fingerprint'}) RETURN count(f) AS n") == 2


def test_no_node_is_a_hub_for_the_split(store):
    with connect(store) as db:
        assert scalar(db, "MATCH (s:Split) RETURN count(s) AS n") == 0


def test_dataset_metadata_records_the_build(store):
    with connect(store) as db:
        meta = db.execute("MATCH (d:Dataset) RETURN d.name AS name, d.rows AS rows").single()
        assert meta == {"name": "toy", "rows": 10}


def test_the_store_reopens_read_only(store):
    with connect(store, read_only=True) as db:
        assert scalar(db, "MATCH (r:Row) RETURN count(r) AS n") == 10
        with pytest.raises(relate.Error):
            db.execute("CREATE (:Row {id: 'x'})")


def test_building_twice_replaces_the_store(tmp_path, toy):
    df, split = toy
    path = tmp_path / "toy.rl"
    build_store(path, df, SPEC, split)
    build_store(path, df, SPEC, split)
    with connect(path) as db:
        assert scalar(db, "MATCH (r:Row) RETURN count(r) AS n") == 10
