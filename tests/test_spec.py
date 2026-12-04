import pandas as pd
import pytest

from blindfold.spec import DatasetSpec, prepare

SPEC = DatasetSpec(
    name="toy",
    id_column="row",
    entity_columns=("patient",),
    label_column="y",
    drop_columns=("race",),
)


def toy() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "row": [1, 2, 3],
            "patient": [10, 10, None],
            "race": ["a", "b", "c"],
            "x": [0.1, 0.2, 0.3],
            "y": [0, 1, 0],
        }
    )


def test_prepare_drops_sensitive_columns():
    assert "race" not in prepare(toy(), SPEC).columns


def test_prepare_casts_row_ids_and_entity_keys_to_strings():
    out = prepare(toy(), SPEC)
    assert out["row"].tolist() == ["1", "2", "3"]
    assert out["patient"].tolist()[:2] == ["10", "10"]


def test_missing_entity_values_stay_missing():
    assert prepare(toy(), SPEC)["patient"].isna().tolist() == [False, False, True]


def test_prepare_rejects_duplicate_row_ids():
    df = toy()
    df.loc[2, "row"] = 1
    with pytest.raises(ValueError, match="duplicate"):
        prepare(df, SPEC)


def test_prepare_rejects_a_missing_entity_column():
    with pytest.raises(KeyError, match="patient"):
        prepare(toy().drop(columns=["patient"]), SPEC)


def test_features_are_all_columns_except_ids_entities_and_label():
    assert SPEC.features(prepare(toy(), SPEC)) == ["x"]
