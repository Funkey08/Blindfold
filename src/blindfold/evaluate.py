"""How much does a leaky split inflate a test score? Train the same model both ways.

For each seed, one model is trained on scikit-learn's random row split (what most
notebooks report) and one on Blindfold's leak-free split (whole connected groups on
one side). Both use the same pipeline, and every preprocessing step is fitted on
training rows only, so the evaluation itself does not leak.

Within the random split, test rows are also scored separately by whether a path
connects them to the training set ("leaked") or not ("clean").
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OrdinalEncoder

from blindfold.spec import DatasetSpec
from blindfold.splits import TEST, grouped_split, random_split

# Native categorical splits overfit high-cardinality codes (UCI Diabetes has about 700
# diagnosis codes per column). Keeping the 19 most frequent levels per column plus one
# "infrequent" level scored AUC 0.670 on seed 0, against 0.637 with 250 levels and
# 0.672 for a one-hot encoding with min_frequency=20.
MAX_CATEGORIES = 20
MODEL_PARAMS = {"max_iter": 300, "learning_rate": 0.05, "early_stopping": False}


@dataclass
class Comparison:
    seed: int
    test_rows: int
    leaking_share: float
    random_auc: float
    leaked_auc: float
    clean_auc: float
    leak_free_test_rows: int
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


def _auc(y: np.ndarray, scores: np.ndarray) -> float:
    return float(roc_auc_score(y, scores)) if len(np.unique(y)) == 2 else math.nan


def _fit_score(
    features: pd.DataFrame,
    y: np.ndarray,
    is_test: np.ndarray,
    seed: int,
    params: Mapping[str, object] | None,
) -> np.ndarray:
    model = make_model(features, seed, params).fit(features[~is_test], y[~is_test])
    return model.predict_proba(features[is_test])[:, 1]


def compare(
    df: pd.DataFrame,
    spec: DatasetSpec,
    groups: Mapping[str, Hashable],
    seeds: Iterable[int] = (0,),
    test_size: float = 0.2,
    model_params: Mapping[str, object] | None = None,
) -> list[Comparison]:
    """Score a random split against a leak-free split, once per seed.

    `groups` maps each row id to its connected group (see `audit.row_components`).
    `model_params` override the gradient-boosting settings in MODEL_PARAMS.
    """
    if not spec.label_column:
        raise ValueError(f"dataset {spec.name!r} has no label column to evaluate")
    ids = df[spec.id_column].tolist()
    features = df[spec.features(df)].reset_index(drop=True)
    y = df[spec.label_column].to_numpy()
    results = []
    for seed in seeds:
        naive = random_split(ids, test_size=test_size, seed=seed)
        is_test = np.array([naive[row] == TEST for row in ids])
        seen = {groups[row] for row in ids if naive[row] != TEST}
        leaked = np.array([groups[row] in seen for row in ids])[is_test]
        scores = _fit_score(features, y, is_test, seed, model_params)
        y_test = y[is_test]

        fair = grouped_split(groups, test_size=test_size, seed=seed)
        is_fair_test = np.array([fair[row] == TEST for row in ids])
        fair_scores = _fit_score(features, y, is_fair_test, seed, model_params)

        results.append(
            Comparison(
                seed=seed,
                test_rows=int(is_test.sum()),
                leaking_share=float(leaked.mean()),
                random_auc=_auc(y_test, scores),
                leaked_auc=_auc(y_test[leaked], scores[leaked]),
                clean_auc=_auc(y_test[~leaked], scores[~leaked]),
                leak_free_test_rows=int(is_fair_test.sum()),
                leak_free_auc=_auc(y[is_fair_test], fair_scores),
            )
        )
    return results


def _spread(values: Sequence[float]) -> dict[str, float]:
    return {
        "mean": statistics.fmean(values),
        "sd": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
    }


def summarize(results: Sequence[Comparison]) -> dict:
    """Mean, standard deviation and range of every metric across seeds."""
    metrics = ["leaking_share", "random_auc", "leaked_auc", "clean_auc", "leak_free_auc"]
    summary: dict = {"seeds": len(results)}
    for metric in metrics:
        summary[metric] = _spread([getattr(r, metric) for r in results])
    summary["inflation"] = _spread([r.inflation for r in results])
    summary["per_seed"] = [{**asdict(r), "inflation": r.inflation} for r in results]
    return summary
