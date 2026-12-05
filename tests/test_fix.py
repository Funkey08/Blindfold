from collections import Counter

from blindfold.audit import audit, leak_free_split
from blindfold.graph import connect, set_split
from blindfold.splits import DISCARD, TEST, TRAIN


def _entities(split, side, position):
    return {row.split("|")[position] for row, s in split.items() if s == side}


def test_small_groups_need_no_discards(store):
    with connect(store) as db:
        split = leak_free_split(db, test_size=0.4, seed=0)
        set_split(db, split)
        report = audit(db)
    assert DISCARD not in split.values()
    assert report.test_rows > 0
    assert report.leaking == 0


def test_one_group_covering_everything_forces_discards(grid_store):
    with connect(grid_store) as db:
        split = leak_free_split(db, test_size=0.2, seed=0)
        set_split(db, split)
        report = audit(db)
    counts = Counter(split.values())
    assert report.leaking == 0
    assert counts[TEST] > 0 and counts[DISCARD] > 0
    assert abs(counts[TEST] / (counts[TEST] + counts[TRAIN]) - 0.2) <= 0.05


def test_the_cut_discards_no_more_than_a_square_holdout(grid_store):
    # On a complete 6 x 6 grid, an 80/20 split of the kept rows needs 2 test drugs and
    # 2 test kinases: 4 test rows, 16 train rows and 16 discarded rows.
    with connect(grid_store) as db:
        split = leak_free_split(db, test_size=0.2, seed=0)
    assert Counter(split.values())[DISCARD] <= 16


def test_no_drug_or_kinase_sits_on_both_sides(grid_store):
    with connect(grid_store) as db:
        split = leak_free_split(db, test_size=0.2, seed=0)
    for position in (0, 1):
        assert not _entities(split, TEST, position) & _entities(split, TRAIN, position)


def test_a_single_kind_scenario_moves_whole_drugs_without_discards(grid_store):
    with connect(grid_store) as db:
        split = leak_free_split(db, test_size=0.2, seed=0, unseen=["drug"])
    assert DISCARD not in split.values()
    assert _entities(split, TEST, 0)
    assert not _entities(split, TEST, 0) & _entities(split, TRAIN, 0)


def test_the_fix_is_deterministic_for_a_seed(grid_store):
    with connect(grid_store) as db:
        assert leak_free_split(db, 0.2, seed=1) == leak_free_split(db, 0.2, seed=1)
