import pytest

from blindfold.audit import audit, entity_kinds, explain, leaks, row_components
from blindfold.graph import connect, set_split


def test_entity_kinds_exclude_duplicate_fingerprints(store, pair_store):
    with connect(store, read_only=True) as db:
        assert entity_kinds(db) == ["patient"]
    with connect(pair_store, read_only=True) as db:
        assert entity_kinds(db) == ["drug", "kinase"]


def test_leaks_follow_shared_entities_and_duplicates(store):
    with connect(store, read_only=True) as db:
        found = leaks(db)
    assert set(found) == {"r1", "r3", "r7", "r8"}
    assert found["r1"].kinds == {"patient"} and not found["r1"].transitive
    assert found["r3"].kinds == {"fingerprint"}
    assert found["r8"].kinds == {"fingerprint"}
    assert found["r7"].kinds == set() and found["r7"].transitive


def test_sharing_an_entity_with_another_test_row_is_not_a_leak(pair_store):
    with connect(pair_store, read_only=True) as db:
        found = leaks(db)
    assert set(found) == {"B", "E", "G"}
    assert found["B"].kinds == {"kinase"}
    assert found["E"].kinds == {"drug"}
    assert found["G"].kinds == {"drug", "kinase"}


def test_a_scenario_counts_only_the_kinds_that_must_be_unseen(pair_store):
    with connect(pair_store, read_only=True) as db:
        assert set(leaks(db, unseen=["drug"])) == {"E", "G"}
        assert set(leaks(db, unseen=["kinase"])) == {"B", "G"}


def test_an_unknown_kind_is_rejected(pair_store):
    with connect(pair_store, read_only=True) as db:
        with pytest.raises(ValueError, match="protein"):
            leaks(db, unseen=["protein"])


def test_audit_summarizes_direct_transitive_and_clean_test_rows(store):
    with connect(store, read_only=True) as db:
        report = audit(db)
    assert report.test_rows == 6
    assert report.leaking == 4
    assert report.transitive == 1
    assert report.clean == 2
    assert report.by_kind == {"patient": 1, "fingerprint": 2}


def test_audit_counts_test_rows_by_how_many_kinds_they_share(pair_store):
    with connect(pair_store, read_only=True) as db:
        report = audit(db)
    assert report.unseen == ["drug", "kinase"]
    assert (report.test_rows, report.leaking, report.clean) == (5, 3, 2)
    assert report.shared == {2: 1, 1: 2, 0: 2}
    assert report.by_kind == {"drug": 2, "kinase": 2}


def test_discarded_rows_are_not_training_rows(store):
    with connect(store) as db:
        set_split(db, {"r2": "discard"})
        report = audit(db)
    assert report.discarded == 1
    assert report.leaking == 3


def test_explain_shows_one_path_per_shared_kind(pair_store):
    with connect(pair_store, read_only=True) as db:
        paths = explain(db, "G")
    assert sorted(path.describe() for path in paths) == [
        "row G (test) -> drug D4 -> row D (train)",
        "row G (test) -> kinase K2 -> row C (train)",
    ]
    assert all(path.hops == 1 for path in paths)


def test_explain_follows_a_duplicate_for_a_transitive_leak(store):
    with connect(store, read_only=True) as db:
        [path] = explain(db, "r7")
    ids = [node["id"] for node in path.nodes]
    assert ids[:3] == ["r7", "patient:P5", "r8"]
    assert ids[-1] == "r9"
    assert path.nodes[3]["kind"] == "fingerprint"
    assert path.hops == 2


def test_explain_returns_no_path_for_a_clean_test_row(pair_store):
    with connect(pair_store, read_only=True) as db:
        assert explain(db, "A") == []


def test_explain_rejects_a_training_row(store):
    with connect(store, read_only=True) as db:
        with pytest.raises(ValueError, match="not a test row"):
            explain(db, "r2")


def test_row_components_group_rows_that_any_path_connects(store):
    with connect(store, read_only=True) as db:
        comp = row_components(db)
    assert set(comp) == {f"r{i}" for i in range(1, 11)}
    assert comp["r7"] == comp["r8"] == comp["r9"]
    assert comp["r3"] == comp["r6"]
    assert comp["r1"] == comp["r2"]
    assert len({comp[r] for r in ["r1", "r3", "r4", "r7", "r10"]}) == 5


def test_row_components_link_rows_only_through_the_scenario_kinds(pair_store):
    with connect(pair_store, read_only=True) as db:
        by_drug = row_components(db, unseen=["drug"])
        both = row_components(db)
    assert by_drug["D"] == by_drug["E"] == by_drug["G"]
    assert by_drug["A"] == by_drug["B"] != by_drug["C"]
    assert both["A"] == both["C"] == both["G"] != both["F"]


def test_set_split_rewrites_row_splits(store):
    with connect(store) as db:
        set_split(db, {"r4": "train"})
        assert db.execute("MATCH (r:Row {id: 'r4'}) RETURN r.split AS s").single() == {"s": "train"}
