from collections import defaultdict

from sklearn.model_selection import train_test_split

from blindfold.splits import components, grouped_split, random_split


def test_random_split_reproduces_sklearn_train_test_split():
    ids = [f"r{i}" for i in range(50)]
    expected_train, expected_test = train_test_split(ids, test_size=0.2, random_state=7)
    split = random_split(ids, test_size=0.2, seed=7)
    assert sorted(r for r, s in split.items() if s == "test") == sorted(expected_test)
    assert sorted(r for r, s in split.items() if s == "train") == sorted(expected_train)


def test_components_follow_links_transitively():
    comp = components(["a", "b", "c", "d"], [("a", "b"), ("b", "c")])
    assert comp["a"] == comp["b"] == comp["c"]
    assert comp["d"] != comp["a"]


def test_grouped_split_never_divides_a_group():
    groups = {f"r{i}": i // 3 for i in range(300)}
    split = grouped_split(groups, test_size=0.2, seed=0)
    sides = defaultdict(set)
    for row, side in split.items():
        sides[groups[row]].add(side)
    assert all(len(s) == 1 for s in sides.values())


def test_grouped_split_hits_the_requested_test_share():
    groups = {f"r{i}": i // 3 for i in range(3000)}
    split = grouped_split(groups, test_size=0.2, seed=0)
    share = sum(1 for s in split.values() if s == "test") / len(split)
    assert abs(share - 0.2) < 0.01


def test_grouped_split_is_deterministic_for_a_seed():
    groups = {f"r{i}": i // 4 for i in range(400)}
    assert grouped_split(groups, seed=3) == grouped_split(groups, seed=3)
    assert grouped_split(groups, seed=3) != grouped_split(groups, seed=4)
