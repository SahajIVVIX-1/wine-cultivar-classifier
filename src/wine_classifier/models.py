"""Model factory.

Every candidate is a complete :class:`~sklearn.pipeline.Pipeline`. Because the scaler is a
pipeline step, ``cross_validate`` refits it inside each training fold, so the validation
fold never contributes to the mean/variance used for standardisation (no leakage). The
same object is what gets serialised, so training and inference share one code path.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import KNN_NEIGHBORS, RANDOM_STATE


@dataclass(frozen=True)
class Candidate:
    """A named model configuration taking part in the comparison."""

    name: str
    family: str  # "baseline" | "knn" | "logreg"
    scaled: bool
    params: dict = field(default_factory=dict)
    description: str = ""

    def build(self) -> Pipeline:
        return build_pipeline(self.family, scaled=self.scaled, **self.params)


def _estimator(family: str, **params) -> BaseEstimator:
    if family == "baseline":
        return DummyClassifier(strategy="most_frequent")
    if family == "knn":
        return KNeighborsClassifier(n_neighbors=params.get("n_neighbors", 5))
    if family == "logreg":
        return LogisticRegression(
            C=params.get("C", 1.0),
            max_iter=5000,
            random_state=RANDOM_STATE,
        )
    raise ValueError(f"Unknown model family: {family!r}")


def build_pipeline(family: str, *, scaled: bool = True, **params) -> Pipeline:
    """Return ``[StandardScaler ->] estimator`` as one fit/predict object."""
    steps = []
    if scaled:
        steps.append(("scaler", StandardScaler()))
    steps.append(("clf", _estimator(family, **params)))
    return Pipeline(steps)


def candidate_models() -> list[Candidate]:
    """The required baseline plus both classifiers, with several KNN neighbourhood sizes."""
    candidates = [
        Candidate(
            "Baseline (most frequent)",
            "baseline",
            scaled=False,
            description="DummyClassifier that always predicts the majority cultivar.",
        ),
        Candidate(
            "Logistic Regression",
            "logreg",
            scaled=True,
            params={"C": 1.0},
            description="Multinomial logistic regression (L2, C=1) on standardised features.",
        ),
    ]
    candidates += [
        Candidate(
            f"KNN (k={k})",
            "knn",
            scaled=True,
            params={"n_neighbors": k},
            description=f"k-nearest neighbours, k={k}, Euclidean distance, standardised features.",
        )
        for k in KNN_NEIGHBORS
    ]
    return candidates


def unscaled_knn_candidates() -> list[Candidate]:
    """Ablation: identical KNN models without standardisation."""
    return [
        Candidate(
            f"KNN (k={k}, unscaled)",
            "knn",
            scaled=False,
            params={"n_neighbors": k},
            description=f"k-nearest neighbours, k={k}, raw feature units (ablation).",
        )
        for k in KNN_NEIGHBORS
    ]
