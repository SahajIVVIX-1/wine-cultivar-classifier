"""Task 5: validated inference on the serialised pipeline.

Shared by ``predict.py`` (CLI) and the FastAPI service so both apply identical checks.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from numbers import Real
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from .config import CLASS_LABELS, FEATURE_NAMES, MODEL_CARD_PATH, MODEL_PATH, N_FEATURES


class InputValidationError(ValueError):
    """Raised when a feature vector cannot be used for prediction."""


@dataclass
class Prediction:
    cultivar_id: int
    cultivar_label: str
    probabilities: dict[str, float]
    confidence: float
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


# ------------------------------------------------------------------------ loading
@lru_cache(maxsize=4)
def load_model(path: str | Path = MODEL_PATH) -> Pipeline:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model not found at {path}. Train it first with:  python train.py")
    model = joblib.load(path)
    if not hasattr(model, "predict_proba"):
        raise TypeError(f"{path} does not contain a probabilistic classifier pipeline.")
    n_in = getattr(model, "n_features_in_", N_FEATURES)
    if n_in != N_FEATURES:
        raise ValueError(f"Model expects {n_in} features, this code expects {N_FEATURES}.")
    return model


@lru_cache(maxsize=4)
def load_model_card(path: str | Path = MODEL_CARD_PATH) -> dict:
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


# --------------------------------------------------------------------- validation
def _is_number(v) -> bool:
    return isinstance(v, Real) and not isinstance(v, bool)


def validate_features(values: Sequence | Mapping) -> np.ndarray:
    """Return a (1, 13) float array or raise :class:`InputValidationError`.

    Accepts either an ordered sequence of 13 numbers or a mapping keyed by feature name.
    Numeric strings (e.g. from the command line) are converted; booleans, NaN, infinity
    and negative values are rejected because none of the 13 measurements can be negative.
    """
    if isinstance(values, Mapping):
        missing = [f for f in FEATURE_NAMES if f not in values]
        unknown = [k for k in values if k not in FEATURE_NAMES]
        if missing or unknown:
            raise InputValidationError(
                f"Feature names mismatch. Missing: {missing or 'none'}; "
                f"unknown: {unknown or 'none'}."
            )
        values = [values[f] for f in FEATURE_NAMES]
    elif isinstance(values, str | bytes) or not isinstance(values, Iterable):
        raise InputValidationError("Expected a list of 13 numbers or a name->value mapping.")

    values = list(values)
    if len(values) != N_FEATURES:
        raise InputValidationError(
            f"Expected exactly {N_FEATURES} values in this order: {', '.join(FEATURE_NAMES)}; "
            f"got {len(values)}."
        )

    out = np.empty(N_FEATURES, dtype=float)
    for i, (name, v) in enumerate(zip(FEATURE_NAMES, values, strict=True)):
        if isinstance(v, str):
            try:
                v = float(v.strip())
            except ValueError:
                raise InputValidationError(
                    f"Value #{i + 1} ({name}) is not numeric: {v!r}"
                ) from None
        if not _is_number(v):
            raise InputValidationError(
                f"Value #{i + 1} ({name}) must be a number, got {type(v).__name__}."
            )
        v = float(v)
        if not math.isfinite(v):
            raise InputValidationError(f"Value #{i + 1} ({name}) must be finite, got {v}.")
        if v < 0:
            raise InputValidationError(f"Value #{i + 1} ({name}) cannot be negative: {v}.")
        out[i] = v
    return out.reshape(1, -1)


def range_warnings(x: np.ndarray, card: dict | None = None, tolerance: float = 0.5) -> list[str]:
    """Flag values far outside the training range (likely unit errors, see REPORT §7).

    A value is flagged when it lies more than ``tolerance`` x (training range) beyond the
    observed min/max. The prediction is still returned; the warning makes the risk visible.
    """
    card = card if card is not None else load_model_card()
    ranges = card.get("training_feature_ranges", {})
    msgs = []
    for name, v in zip(FEATURE_NAMES, x.ravel(), strict=True):
        r = ranges.get(name)
        if not r:
            continue
        lo, hi = r["min"], r["max"]
        span = hi - lo
        if v < lo - tolerance * span or v > hi + tolerance * span:
            msgs.append(
                f"{name}={v:g} is far outside the training range [{lo:g}, {hi:g}]; "
                "check the units; predictions this far outside the training data are unreliable."
            )
    return msgs


# --------------------------------------------------------------------- prediction
def predict_one(values: Sequence | Mapping, model: Pipeline | None = None) -> Prediction:
    model = model if model is not None else load_model()
    x = validate_features(values)
    frame = pd.DataFrame(x, columns=list(FEATURE_NAMES))
    proba = model.predict_proba(frame)[0]
    classes = [int(c) for c in model.classes_]
    best = int(classes[int(np.argmax(proba))])
    return Prediction(
        cultivar_id=best,
        cultivar_label=CLASS_LABELS[best],
        probabilities={str(c): round(float(p), 6) for c, p in zip(classes, proba, strict=True)},
        confidence=round(float(proba.max()), 6),
        warnings=range_warnings(x),
    )
