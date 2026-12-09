"""Dataset loading and the single, fixed train/test partition."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split

from .config import FEATURE_NAMES, RANDOM_STATE, TARGET_NAMES, TEST_SIZE


@dataclass(frozen=True)
class DataSplit:
    """The 80/20 stratified partition. The test part is touched only for final evaluation."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


def load_dataset() -> tuple[pd.DataFrame, pd.Series]:
    """Load the UCI wine data bundled with scikit-learn as a feature frame and target series.

    The feature order is asserted against :data:`config.FEATURE_NAMES` so that a future
    scikit-learn release that renamed or reordered columns fails loudly instead of
    silently corrupting inference.
    """
    bunch = load_wine(as_frame=True)
    X: pd.DataFrame = bunch.data
    y: pd.Series = bunch.target.rename("cultivar")

    if tuple(X.columns) != FEATURE_NAMES:
        raise RuntimeError(f"Unexpected feature order from load_wine(): {list(X.columns)}")
    if tuple(bunch.target_names) != TARGET_NAMES:
        raise RuntimeError(f"Unexpected target names: {list(bunch.target_names)}")
    return X, y


def split_dataset(X: pd.DataFrame, y: pd.Series) -> DataSplit:
    """Create the assessment's 80/20 stratified split with ``random_state=42``."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    return DataSplit(X_train, X_test, y_train, y_test)
