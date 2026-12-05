"""Train/test split strategies: the naive row split, and a leak-free grouped split."""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Hashable, Iterable, Mapping, Sequence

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


def partition_split(
    units: Mapping[Hashable, Mapping[str, Collection[str]]],
    sizes: Mapping[Hashable, int],
    test_size: float = 0.2,
    seed: int = 0,
    tolerance: float = 0.02,
    restarts: int = 16,
) -> dict[Hashable, str]:
    """Hold out whole entities of every kind, and discard the units that bridge the sides.

    Each unit (a row, or a group of duplicate rows) names its entities by kind. The
    split puts a set of entities of each kind on the test side: a unit is tested when
    all its entities are test entities, trained on when none are, and discarded
    otherwise. Entities are ranked in seeded random orders and every kind is cut at a
    grid of points; among cuts whose test share of the kept rows is within `tolerance`
    of `test_size`, the one that keeps the most rows wins.
    """
    rng = np.random.default_rng(seed)
    keys = list(units)
    kinds = sorted({kind for ents in units.values() for kind, uids in ents.items() if uids})
    index = {}
    for kind in kinds:
        uids = sorted({uid for ents in units.values() for uid in ents.get(kind, ())})
        index[kind] = {uid: i for i, uid in enumerate(uids)}
    triples = [
        (row, k, index[kind][uid])
        for row, key in enumerate(keys)
        for k, kind in enumerate(kinds)
        for uid in units[key].get(kind, ())
    ]
    unit_idx, kind_idx, entity_idx = (
        np.array(column, dtype=int) for column in zip(*triples, strict=True)
    )
    weight = np.array([sizes[key] for key in keys], dtype=float)
    isolated = np.ones(len(keys), dtype=bool)
    isolated[unit_idx] = False
    iso_test = isolated & (rng.random(len(keys)) < test_size)
    iso_train = isolated & ~iso_test
    per_kind = {1: 201, 2: 41, 3: 13}.get(len(kinds), 7)
    cuts = [min(len(index[kind]), per_kind) for kind in kinds]
    shape = tuple(c + 1 for c in cuts)
    linked = ~isolated

    best_key, best = None, None
    for _ in range(restarts):
        lo = np.full((len(keys), len(kinds)), np.inf)
        hi = np.full((len(keys), len(kinds)), -np.inf)
        for k, kind in enumerate(kinds):
            rank = (rng.permutation(len(index[kind])) + 0.5) / len(index[kind])
            on = kind_idx == k
            np.minimum.at(lo, (unit_idx[on], k), rank[entity_idx[on]])
            np.maximum.at(hi, (unit_idx[on], k), rank[entity_idx[on]])
        # Cut j of kind k sits at j / cuts[k]. A unit is tested at cut vector j when every
        # j_k >= first_k (its highest rank is below the cut) and trained on when every
        # j_k <= last_k (its lowest rank is at or above it). Histograms of first and last,
        # summed cumulatively along every axis, give the counts for all cuts at once.
        first = np.zeros((len(keys), len(kinds)), dtype=int)
        last = np.zeros((len(keys), len(kinds)), dtype=int)
        for k, c in enumerate(cuts):
            has = np.isfinite(hi[:, k])
            first[:, k] = np.where(has, np.floor(np.where(has, hi[:, k], 0) * c) + 1, 0)
            last[:, k] = np.where(has, np.floor(np.where(has, lo[:, k], 0) * c), c)
        tested = np.zeros(shape)
        trained = np.zeros(shape)
        np.add.at(tested, tuple(first[linked].T), weight[linked])
        np.add.at(trained, tuple(last[linked].T), weight[linked])
        for axis in range(len(kinds)):
            tested = np.cumsum(tested, axis=axis)
            trained = np.flip(np.cumsum(np.flip(trained, axis), axis=axis), axis)
        tested += weight[iso_test].sum()
        trained += weight[iso_train].sum()

        kept = tested + trained
        valid = (tested > 0) & (trained > 0)
        gap = np.abs(np.divide(tested, kept, out=np.zeros(shape), where=kept > 0) - test_size)
        within = valid & (gap <= tolerance)
        if within.any():
            top = kept[within].max()
            cell = np.unravel_index(np.argmin(np.where(within & (kept == top), gap, np.inf)), shape)
            key = (0, -top, gap[cell])
        elif valid.any():
            low = gap[valid].min()
            cell = np.unravel_index(np.argmax(np.where(valid & (gap == low), kept, -1)), shape)
            key = (1, low, -kept[cell])
        else:
            continue
        if best_key is None or key < best_key:
            chosen = np.array(cell)
            test = (first <= chosen).all(axis=1) & linked | iso_test
            train = (last >= chosen).all(axis=1) & linked | iso_train
            best_key, best = key, (test, train)
    if best is None:
        return dict.fromkeys(keys, TRAIN)
    test, train = best
    return {
        key: TEST if test[i] else TRAIN if train[i] else DISCARD for i, key in enumerate(keys)
    }
