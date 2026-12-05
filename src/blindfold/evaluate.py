"""How much does a leaky split inflate a test score? Train the same model both ways.

For each seed, one model is trained on scikit-learn's random row split (what most
notebooks report) and one on Blindfold's leak-free split for the deployment
scenario. Rows that the leak-free split discards are neither trained on nor tested.
Both runs use the same pipeline, and every preprocessing step is fitted on training
rows only, so the evaluation itself does not leak.

Two models are available:

* "boosting": gradient boosting on the dataset's features, a realistic model;
* "ids": logistic regression on one-hot entity identifiers and nothing else. It only
  knows which patient, drug or kinase a row belongs to, so its random-split score is
  what memorizing identities alone can buy. On a leak-free split every identity in the
  test set is new to it, and it scores exactly 0.5.

Within the random split, test rows are also scored separately by whether they leak
("leaked") or not ("clean").
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

from blindfold.spec import DatasetSpec
from blindfold.splits import DISCARD, TEST, TRAIN, random_split

# Native categorical splits overfit high-cardinality codes (UCI Diabetes has about 700
# diagnosis codes per column). Keeping the 19 most frequent levels per column plus one
# "infrequent" level scored AUC 0.670 on seed 0, against 0.637 with 250 levels and
# 0.672 for a one-hot encoding with min_frequency=20.
MAX_CATEGORIES = 20
MODEL_PARAMS = {"max_iter": 300, "learning_rate": 0.05, "early_stopping": False}
ID_MODEL_PARAMS = {"C": 1.0, "max_iter": 2000}
MODELS = ("boosting", "ids")

Splitter = Callable[[int], Mapping[str, str]]
LeakFinder = Callable[[Mapping[str, str]], Collection[str]]


@dataclass
class Comparison:
    model: str
    seed: int
    test_rows: int
    leaking_share: float
    random_auc: float
    leaked_auc: float
    clean_auc: float
    leak_free_test_rows: int
    leak_free_train_rows: int
    leak_free_discarded: int
    leak_free_auc: float

    @property
    def inflation(self) -> float:
        """How much higher the random split scores than the leak-free split."""
        return self.random_auc - self.leak_free_auc


def make_model(
    features: pd.DataFrame, seed: int, params: Mapping[str, object] | None = None
) -> Pipeline:
    """Gradient boosting with native categorical support, fitted on training rows only."""
    categorical = [c for c in features.columns if not pd.api.types.is_numeric_dtype(features[c])]
    numeric = [c for c in features.columns if c not in categorical]
    encode = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=np.nan,
        encoded_missing_value=np.nan,
        max_categories=MAX_CATEGORIES,
    )
    prepare = ColumnTransformer([("cat", encode, categorical), ("num", "passthrough", numeric)])
    boost = HistGradientBoostingClassifier(
        categorical_features=list(range(len(categorical))) or None,
        random_state=seed,
        **{**MODEL_PARAMS, **(params or {})},
    )
    return make_pipeline(prepare, boost)


def make_id_model(
    columns: Sequence[str], params: Mapping[str, object] | None = None
) -> Pipeline:
    """Logistic regression on one-hot identifiers; unseen identifiers encode as all zeros."""
    prepare = ColumnTransformer([("ids", OneHotEncoder(handle_unknown="ignore"), list(columns))])
    return make_pipeline(prepare, LogisticRegression(**{**ID_MODEL_PARAMS, **(params or {})}))


def _auc(y: np.ndarray, scores: np.ndarray) -> float:
    return float(roc_auc_score(y, scores)) if len(np.unique(y)) == 2 else math.nan


def compare(
    df: pd.DataFrame,
    spec: DatasetSpec,
    leak_free: Splitter,
    leaking: LeakFinder,
    seeds: Iterable[int] = (0,),
    test_size: float = 0.2,
    model: str = "boosting",
    model_params: Mapping[str, object] | None = None,
) -> list[Comparison]:
    """Score a random split against a leak-free split, once per seed.

    `leak_free(seed)` returns the leak-free split (train, test or discard per row id),
    and `leaking(split)` returns the test rows that leak under a given split.
    `model_params` override the chosen model's defaults.
    """
    if not spec.label_column:
        raise ValueError(f"dataset {spec.name!r} has no label column to evaluate")
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}; choose from {MODELS}")
    ids = df[spec.id_column].tolist()
    y = df[spec.label_column].to_numpy()
    if model == "ids":
        inputs = df[list(spec.entity_columns)].astype(str).reset_index(drop=True)
    else:
        inputs = df[spec.features(df)].reset_index(drop=True)

    def fit_score(train: np.ndarray, test: np.ndarray, seed: int) -> np.ndarray:
        if model == "ids":
            fitted = make_id_model(inputs.columns, model_params)
        else:
            fitted = make_model(inputs, seed, model_params)
        fitted.fit(inputs[train], y[train])
        return fitted.predict_proba(inputs[test])[:, 1]

    results = []
    for seed in seeds:
        naive = random_split(ids, test_size=test_size, seed=seed)
        is_test = np.array([naive[row] == TEST for row in ids])
        leak_set = set(leaking(naive))
        leaked = np.array([row in leak_set for row in ids])[is_test]
        scores = fit_score(~is_test, is_test, seed)
        y_test = y[is_test]

        fair = leak_free(seed)
        fair_test = np.array([fair.get(row) == TEST for row in ids])
        fair_train = np.array([fair.get(row) == TRAIN for row in ids])
        fair_scores = fit_score(fair_train, fair_test, seed)

        results.append(
            Comparison(
                model=model,
                seed=seed,
                test_rows=int(is_test.sum()),
                leaking_share=float(leaked.mean()) if leaked.size else math.nan,
                random_auc=_auc(y_test, scores),
                leaked_auc=_auc(y_test[leaked], scores[leaked]),
                clean_auc=_auc(y_test[~leaked], scores[~leaked]),
                leak_free_test_rows=int(fair_test.sum()),
                leak_free_train_rows=int(fair_train.sum()),
                leak_free_discarded=sum(1 for side in fair.values() if side == DISCARD),
                leak_free_auc=_auc(y[fair_test], fair_scores),
            )
        )
    return results


def _finite(value: float) -> float | None:
    return None if isinstance(value, float) and math.isnan(value) else value


def _spread(values: Sequence[float]) -> dict[str, float] | None:
    values = [v for v in values if not math.isnan(v)]
    if not values:
        return None
    return {
        "mean": statistics.fmean(values),
        "sd": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
    }


def summarize(results: Sequence[Comparison]) -> dict:
    """Mean, standard deviation and range of every metric across seeds (None if undefined)."""
    metrics = ["leaking_share", "random_auc", "leaked_auc", "clean_auc", "leak_free_auc"]
    summary: dict = {"seeds": len(results)}
    for metric in metrics:
        summary[metric] = _spread([getattr(r, metric) for r in results])
    summary["inflation"] = _spread([r.inflation for r in results])
    summary["per_seed"] = [
        {key: _finite(value) for key, value in {**asdict(r), "inflation": r.inflation}.items()}
        for r in results
    ]
    return summary
