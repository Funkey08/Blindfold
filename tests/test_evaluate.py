import math

import numpy as np
import pandas as pd

from blindfold.evaluate import compare, summarize
from blindfold.spec import DatasetSpec

SPEC = DatasetSpec(name="memo", id_column="row", entity_columns=("group",), label_column="y")
FAST = {"max_iter": 40, "learning_rate": 0.3}  # small trees keep the suite quick


def memorizable(big_groups=40, size=30, singletons=400, seed=0):
    """Tight clusters of rows per group and one random label per group.

    The features carry nothing but the group's position, so a model can only beat
    chance on a test row if rows of the same group were in training.
    """
    rng = np.random.default_rng(seed)
    n_groups = big_groups + singletons
    centers = rng.normal(size=(n_groups, 4))
    labels = rng.integers(0, 2, size=n_groups)
    group = np.concatenate(
        [np.repeat(np.arange(big_groups), size), np.arange(big_groups, n_groups)]
    )
    features = centers[group] + rng.normal(scale=0.02, size=(len(group), 4))
    df = pd.DataFrame(features, columns=["x0", "x1", "x2", "x3"])
    df.insert(0, "row", [f"r{i}" for i in range(len(group))])
    df.insert(1, "group", [f"g{k}" for k in group])
    df["y"] = labels[group]
    return df, dict(zip(df["row"], df["group"], strict=True))


def test_a_random_split_inflates_auc_when_groups_can_be_memorized():
    df, groups = memorizable()
    [result] = compare(df, SPEC, groups, seeds=[0], model_params=FAST)
    assert result.random_auc > result.leak_free_auc + 0.2
    assert result.leak_free_auc < 0.7
    assert result.inflation == result.random_auc - result.leak_free_auc


def test_leaked_test_rows_score_higher_than_clean_ones_under_a_random_split():
    df, groups = memorizable()
    [result] = compare(df, SPEC, groups, seeds=[0], model_params=FAST)
    assert result.leaked_auc > result.clean_auc + 0.2
    assert 0 < result.leaking_share < 1


def test_compare_runs_one_comparison_per_seed():
    df, groups = memorizable(big_groups=10, singletons=100)
    assert [r.seed for r in compare(df, SPEC, groups, seeds=[0, 1], model_params=FAST)] == [0, 1]


def test_categorical_features_carry_real_signal_through_a_leak_free_split():
    df, groups = memorizable()
    df["code"] = np.where(df["y"] == 1, "high", "low")
    df["free_text_id"] = [f"c{i}" for i in range(len(df))]  # more levels than the model bins
    [result] = compare(df, SPEC, groups, seeds=[0], model_params=FAST)
    assert result.leak_free_auc > 0.95


def test_summarize_reports_the_mean_and_spread_of_each_metric():
    df, groups = memorizable(big_groups=10, singletons=100)
    summary = summarize(compare(df, SPEC, groups, seeds=[0, 1, 2], model_params=FAST))
    assert summary["seeds"] == 3
    assert set(summary["inflation"]) == {"mean", "sd", "min", "max"}
    assert not math.isnan(summary["random_auc"]["mean"])
