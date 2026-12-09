"""Protocol tests: the split, the CV scheme and the absence of preprocessing leakage."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

from wine_classifier.config import FEATURE_NAMES, N_SPLITS, RANDOM_STATE
from wine_classifier.evaluation import select_best, stratified_cv
from wine_classifier.models import build_pipeline, candidate_models


def test_dataset_shape_and_order(dataset):
    X, y = dataset
    assert X.shape == (178, 13)
    assert tuple(X.columns) == FEATURE_NAMES
    assert sorted(y.unique()) == [0, 1, 2]
    assert not X.isna().any().any()


def test_split_is_80_20_stratified_and_deterministic(dataset, split):
    X, y = dataset
    assert len(split.X_train) == 142 and len(split.X_test) == 36
    assert set(split.X_train.index).isdisjoint(split.X_test.index)
    # class proportions preserved to within one sample per class
    for c in range(3):
        expected = (y == c).mean() * len(split.y_test)
        assert abs((split.y_test == c).sum() - expected) <= 1
    from wine_classifier.data import split_dataset

    again = split_dataset(X, y)
    assert list(again.X_test.index) == list(split.X_test.index)


def test_cv_protocol_matches_assessment():
    cv = stratified_cv()
    assert cv.n_splits == N_SPLITS == 5
    assert cv.shuffle is True
    assert cv.random_state == RANDOM_STATE == 42


def test_scaler_is_fit_on_training_fold_only(split):
    """The pipeline's scaler statistics must equal those of the training fold alone."""
    tr_idx, _ = next(stratified_cv().split(split.X_train, split.y_train))
    X_fold, y_fold = split.X_train.iloc[tr_idx], split.y_train.iloc[tr_idx]
    pipe = build_pipeline("knn", n_neighbors=5).fit(X_fold, y_fold)
    reference = StandardScaler().fit(X_fold)
    np.testing.assert_allclose(pipe.named_steps["scaler"].mean_, reference.mean_)
    np.testing.assert_allclose(pipe.named_steps["scaler"].scale_, reference.scale_)
    leaky = StandardScaler().fit(split.X_train)
    assert not np.allclose(pipe.named_steps["scaler"].mean_, leaky.mean_)


def test_required_candidates_present():
    families = {c.family for c in candidate_models()}
    assert {"baseline", "knn", "logreg"} <= families
    ks = [c.params["n_neighbors"] for c in candidate_models() if c.family == "knn"]
    assert len(ks) >= 2


def test_scaled_pipeline_is_invariant_to_feature_units(split):
    """Rescaling one feature consistently must not change scaled-KNN predictions."""

    def fit_predict(factor):
        Xtr, Xte = split.X_train.copy(), split.X_test.copy()
        Xtr["color_intensity"] *= factor
        Xte["color_intensity"] *= factor
        return build_pipeline("knn", n_neighbors=5).fit(Xtr, split.y_train).predict(Xte)

    np.testing.assert_array_equal(fit_predict(1.0), fit_predict(1000.0))


def test_model_beats_baseline_clearly(split, fitted_model):
    acc = (fitted_model.predict(split.X_test) == split.y_test.to_numpy()).mean()
    assert acc > 0.9


@pytest.mark.parametrize("winner", ["Logistic Regression", "KNN (k=7)"])
def test_selection_prefers_highest_cv_score(winner):
    import pandas as pd

    rows = pd.DataFrame(
        [
            {
                "model": "Baseline (most frequent)",
                "family": "baseline",
                "f1_macro_mean": 0.99,
                "f1_macro_std": 0.0,
                "param_n_neighbors": None,
            },
            {
                "model": "Logistic Regression",
                "family": "logreg",
                "f1_macro_mean": 0.98 if winner == "Logistic Regression" else 0.90,
                "f1_macro_std": 0.03,
                "param_n_neighbors": None,
            },
            {
                "model": "KNN (k=7)",
                "family": "knn",
                "f1_macro_mean": 0.98 if winner == "KNN (k=7)" else 0.90,
                "f1_macro_std": 0.04,
                "param_n_neighbors": 7,
            },
        ]
    )
    assert select_best(rows)["model"] == winner  # baseline is never eligible
