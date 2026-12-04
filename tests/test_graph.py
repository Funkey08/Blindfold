import pytest
import relate

from blindfold.graph import connect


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
    from blindfold.graph import build_store
    from tests.conftest import TOY_SPEC

    df, split = toy
    path = tmp_path / "again.rl"
    build_store(path, df, TOY_SPEC, split)
    build_store(path, df, TOY_SPEC, split)
    with connect(path) as db:
        assert scalar(db, "MATCH (r:Row) RETURN count(r) AS n") == 10
