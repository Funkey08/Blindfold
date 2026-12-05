import pytest

from blindfold.audit import (
    audit,
    direct_leaks,
    explain,
    hops_to_train,
    leak_free_split,
    row_components,
)
from blindfold.graph import connect, set_split


def test_row_components_group_rows_that_any_path_connects(store):
    with connect(store, read_only=True) as db:
        comp = row_components(db)
    assert set(comp) == {f"r{i}" for i in range(1, 11)}
    assert comp["r7"] == comp["r8"] == comp["r9"]
    assert comp["r3"] == comp["r6"]
    assert comp["r1"] == comp["r2"]
    assert len({comp[r] for r in ["r1", "r3", "r4", "r7", "r10"]}) == 5


def test_direct_leaks_are_counted_per_entity_kind(store):
    with connect(store, read_only=True) as db:
        assert direct_leaks(db) == {"patient": {"r1"}, "fingerprint": {"r3", "r8"}}


def test_hops_measure_how_many_links_separate_a_test_row_from_training(store):
    with connect(store, read_only=True) as db:
        assert hops_to_train(db) == {"r1": 1, "r3": 1, "r8": 1, "r7": 2}


def test_audit_summarizes_direct_transitive_and_clean_test_rows(store):
    with connect(store, read_only=True) as db:
        report = audit(db)
    assert report.test_rows == 6
    assert report.leaking == 4
    assert report.transitive == 1
    assert report.clean == 2
    assert report.by_kind == {"patient": 1, "fingerprint": 2}


def test_explain_returns_the_chain_that_reaches_training(store):
    with connect(store, read_only=True) as db:
        path = explain(db, "r7")
    ids = [step["id"] for step in path.nodes]
    assert ids == ["r7", "patient:P5", "r8", path.nodes[3]["id"], "r9"]
    assert path.nodes[3]["kind"] == "fingerprint"
    assert path.nodes[-1]["split"] == "train"
    assert path.hops == 2


def test_explain_returns_none_for_a_clean_test_row(store):
    with connect(store, read_only=True) as db:
        assert explain(db, "r4") is None


def test_explain_rejects_a_training_row(store):
    with connect(store, read_only=True) as db:
        with pytest.raises(ValueError, match="not a test row"):
            explain(db, "r2")


def test_set_split_rewrites_row_splits(store):
    with connect(store) as db:
        set_split(db, {"r4": "train"})
        assert db.execute("MATCH (r:Row {id: 'r4'}) RETURN r.split AS s").single() == {"s": "train"}


def test_leak_free_split_leaves_no_path_from_test_to_training(store):
    with connect(store) as db:
        split = leak_free_split(db, test_size=0.4, seed=0)
        set_split(db, split)
        report = audit(db)
    assert report.test_rows > 0
    assert report.leaking == 0
