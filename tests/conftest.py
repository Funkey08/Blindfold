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
