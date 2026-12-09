from __future__ import annotations

import pytest

from wine_classifier.data import load_dataset, split_dataset
from wine_classifier.models import build_pipeline


@pytest.fixture(scope="session")
def dataset():
    return load_dataset()


@pytest.fixture(scope="session")
def split(dataset):
    return split_dataset(*dataset)


@pytest.fixture(scope="session")
def fitted_model(split):
    """A model trained in-test, so the suite never depends on a stale artifact."""
    return build_pipeline("logreg", C=1.0).fit(split.X_train, split.y_train)
