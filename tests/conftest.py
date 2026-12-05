import pandas as pd
import pytest

from blindfold.graph import build_store
from blindfold.spec import DatasetSpec

TOY_SPEC = DatasetSpec(name="toy", id_column="row", entity_columns=("patient",), label_column="y")

# r1 (test) shares patient P1 with r2 (train): direct entity leak.
# r3 (test) has the same features as r6 (train): exact-duplicate leak.
# r4 and r5 share P3 but are both in test: no leak.
# r7 (test) shares P5 with r8 (test), and r8 duplicates r9 (train):
#   r8 leaks directly, r7 leaks only through the chain r7 -> P5 -> r8 -> twin -> r9.
TOY_ROWS = [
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

PAIR_SPEC = DatasetSpec(
    name="pairs", id_column="row", entity_columns=("drug", "kinase"), label_column="y"
)

# Each row is a (drug, kinase) pair, as in drug-target binding data.
# A (test): neither D1 nor K1 is in training, so A is clean, even though the chain
#   A -> D1 -> B -> K2 -> C reaches training: sharing a drug is not being the same record.
# B (test): kinase K2 is in training (C); its drug D1 is not.
# E (test): drug D4 is in training (D); its kinase K5 is not.
# G (test): both its drug D4 (D) and its kinase K2 (C) are in training.
# F (test): clean.
PAIR_ROWS = [
    ("A", "D1", "K1", 0.1, "test"),
    ("B", "D1", "K2", 0.2, "test"),
    ("C", "D3", "K2", 0.3, "train"),
    ("D", "D4", "K4", 0.4, "train"),
    ("E", "D4", "K5", 0.5, "test"),
    ("G", "D4", "K2", 0.6, "test"),
    ("F", "D6", "K6", 0.7, "test"),
]


@pytest.fixture
def toy():
    df = pd.DataFrame(TOY_ROWS, columns=["row", "patient", "a", "b", "split"])
    df["y"] = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
    split = dict(zip(df["row"], df.pop("split"), strict=True))
    return df, split


@pytest.fixture
def store(tmp_path, toy):
    df, split = toy
    path = tmp_path / "toy.rl"
    build_store(path, df, TOY_SPEC, split)
    return path


@pytest.fixture
def pair_store(tmp_path):
    df = pd.DataFrame(PAIR_ROWS, columns=["row", "drug", "kinase", "x", "split"])
    df["y"] = [0, 1, 0, 1, 0, 1, 0]
    split = dict(zip(df["row"], df.pop("split"), strict=True))
    path = tmp_path / "pairs.rl"
    build_store(path, df, PAIR_SPEC, split)
    return path


@pytest.fixture
def grid_store(tmp_path):
    """Every one of 6 drugs measured against every one of 6 kinases: one connected group."""
    rows = [(f"d{i}|k{j}", f"d{i}", f"k{j}", float(6 * i + j)) for i in range(6) for j in range(6)]
    df = pd.DataFrame(rows, columns=["row", "drug", "kinase", "x"])
    df["y"] = [(i + j) % 2 for i in range(6) for j in range(6)]
    path = tmp_path / "grid.rl"
    build_store(path, df, PAIR_SPEC, dict.fromkeys(df["row"], "train"))
    return path
