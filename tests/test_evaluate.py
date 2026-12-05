import math

import numpy as np
import pandas as pd
import pytest

from blindfold.evaluate import compare, summarize
from blindfold.spec import DatasetSpec
from blindfold.splits import DISCARD, TEST, TRAIN, grouped_split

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


def splitters(groups, test_size=0.2):
    """A leak-free splitter (whole groups) and a leak finder (test rows whose group trains)."""

    def leak_free(seed):
        return grouped_split(groups, test_size=test_size, seed=seed)

    def leaking(split):
        seen = {groups[row] for row, side in split.items() if side == TRAIN}
        return {row for row, side in split.items() if side == TEST and groups[row] in seen}

    return leak_free, leaking


def run(df, groups, seeds=(0,), model="boosting"):
    leak_free, leaking = splitters(groups)
    params = FAST if model == "boosting" else None
    return compare(df, SPEC, leak_free, leaking, seeds=seeds, model=model, model_params=params)


def test_a_random_split_inflates_auc_when_groups_can_be_memorized():
    df, groups = memorizable()
    [result] = run(df, groups)
    assert result.random_auc > result.leak_free_auc + 0.2
    assert result.leak_free_auc < 0.7
    assert result.inflation == result.random_auc - result.leak_free_auc


def test_leaked_test_rows_score_higher_than_clean_ones_under_a_random_split():
    df, groups = memorizable()
    [result] = run(df, groups)
    assert result.leaked_auc > result.clean_auc + 0.2
    assert 0 < result.leaking_share < 1


def test_compare_runs_one_comparison_per_seed():
    df, groups = memorizable(big_groups=10, singletons=100)
    assert [r.seed for r in run(df, groups, seeds=[0, 1])] == [0, 1]


def test_categorical_features_carry_real_signal_through_a_leak_free_split():
    df, groups = memorizable()
    df["code"] = np.where(df["y"] == 1, "high", "low")
    df["free_text_id"] = [f"c{i}" for i in range(len(df))]  # more levels than the model bins
    [result] = run(df, groups)
    assert result.leak_free_auc > 0.95


def test_an_identity_only_model_scores_chance_on_a_leak_free_split():
    df, groups = memorizable()
    [result] = run(df, groups, model="ids")
    assert result.model == "ids"
    assert result.leak_free_auc == pytest.approx(0.5)
    assert result.random_auc > 0.8


def test_discarded_rows_are_neither_trained_on_nor_tested():
    df, groups = memorizable(big_groups=10, singletons=100)

    def leak_free(seed):
        split = grouped_split(groups, test_size=0.2, seed=seed)
        dropped = [row for row, side in split.items() if side == TRAIN][:50]
        return {**split, **dict.fromkeys(dropped, DISCARD)}

    [result] = compare(df, SPEC, leak_free, splitters(groups)[1], model_params=FAST)
    assert result.leak_free_discarded == 50
    assert result.leak_free_test_rows == sum(
        1 for side in leak_free(0).values() if side == TEST
    )


def test_a_subset_without_both_classes_reports_no_auc():
    df, groups = memorizable(big_groups=10, singletons=0)  # every test row leaks: no clean rows
    [result] = run(df, groups)
    assert math.isnan(result.clean_auc)
    assert summarize([result])["clean_auc"] is None


def test_summarize_reports_the_mean_and_spread_of_each_metric():
    df, groups = memorizable(big_groups=10, singletons=100)
    summary = summarize(run(df, groups, seeds=[0, 1, 2]))
    assert summary["seeds"] == 3
    assert set(summary["inflation"]) == {"mean", "sd", "min", "max"}
    assert not math.isnan(summary["random_auc"]["mean"])
