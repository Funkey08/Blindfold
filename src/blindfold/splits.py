"""Train/test split strategies: the naive row split, and a leak-free grouped split."""

from __future__ import annotations

from collections import Counter
from collections.abc import Hashable, Iterable, Mapping, Sequence

import numpy as np
from sklearn.model_selection import train_test_split

TRAIN, TEST, DISCARD = "train", "test", "discard"


def random_split(ids: Sequence[str], test_size: float = 0.2, seed: int = 0) -> dict[str, str]:
    """The naive split most notebooks use: scikit-learn's train_test_split over rows."""
    train, test = train_test_split(list(ids), test_size=test_size, random_state=seed)
    return {**{row: TRAIN for row in train}, **{row: TEST for row in test}}


def components(nodes: Iterable[str], links: Iterable[tuple[str, str]]) -> dict[str, int]:
    """Connected components of an undirected graph, numbered from 0 (union-find)."""
    parent: dict[str, str] = {node: node for node in nodes}

    def find(node: str) -> str:
        root = node
        while parent[root] != root:
            root = parent[root]
        while parent[node] != root:
            parent[node], node = root, parent[node]
        return root

    for a, b in links:
        parent.setdefault(a, a)
        parent.setdefault(b, b)
        root_a, root_b = find(a), find(b)
        if root_a != root_b:
            parent[root_b] = root_a
    numbering: dict[str, int] = {}
    return {node: numbering.setdefault(find(node), len(numbering)) for node in parent}


def grouped_split(
    groups: Mapping[str, Hashable], test_size: float = 0.2, seed: int = 0
) -> dict[str, str]:
    """Assign whole groups to test, in a seeded random order, without passing the target share.

    No group is ever divided between train and test, so no path through a group
    can connect a test row to a training row.
    """
    sizes = Counter(groups.values())
    order = list(sizes)
    np.random.default_rng(seed).shuffle(order)
    target = test_size * len(groups)
    test_groups, filled = set(), 0
    for group in order:
        if filled + sizes[group] <= target:
            test_groups.add(group)
            filled += sizes[group]
    return {row: TEST if group in test_groups else TRAIN for row, group in groups.items()}
