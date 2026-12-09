"""Special reasoning question: what if colour intensity is on a very different scale?

Two distinct situations are tested, because they have different answers:

A. **Consistent rescaling** - the feature is recorded in other units for *both* training
   and inference (e.g. x1000). Without standardisation, Euclidean distance is dominated by
   that one feature and KNN's neighbours (and so its predictions) change. With a
   StandardScaler inside the pipeline the z-scores are identical, so predictions are
   unchanged: the model is scale-invariant per feature.

B. **Train/serve mismatch** - the model is trained on the documented units but a new
   sample arrives with colour intensity in different units. The scaler's stored mean/std
   are now wrong for that column, so the z-score is wildly off and predictions flip even
   for the scaled pipeline. Standardisation cannot fix a units bug; input validation can.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import CLASS_LABELS
from .models import build_pipeline
from .viz import ACCENT, SCALED_COLOR, UNSCALED_COLOR, plt, save, set_style

FEATURE = "color_intensity"
FACTORS = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)


def _rescale(X: pd.DataFrame, factor: float) -> pd.DataFrame:
    Xs = X.copy()
    Xs[FEATURE] = Xs[FEATURE] * factor
    return Xs


def consistent_rescaling(split, k: int) -> pd.DataFrame:
    """Scenario A: rescale the feature in train *and* test, refit, compare predictions."""
    base_raw = build_pipeline("knn", scaled=False, n_neighbors=k).fit(split.X_train, split.y_train)
    base_scaled = build_pipeline("knn", scaled=True, n_neighbors=k).fit(
        split.X_train, split.y_train
    )
    ref_raw, ref_scaled = base_raw.predict(split.X_test), base_scaled.predict(split.X_test)
    rows = []
    for f in FACTORS:
        Xtr, Xte = _rescale(split.X_train, f), _rescale(split.X_test, f)
        for scaled, ref in ((False, ref_raw), (True, ref_scaled)):
            pipe = build_pipeline("knn", scaled=scaled, n_neighbors=k).fit(Xtr, split.y_train)
            pred = pipe.predict(Xte)
            rows.append(
                {
                    "factor": f,
                    "scaled": scaled,
                    "test_accuracy": float((pred == split.y_test.to_numpy()).mean()),
                    "predictions_changed_vs_factor_1": int((pred != ref).sum()),
                    "share_changed": float((pred != ref).mean()),
                }
            )
    return pd.DataFrame(rows)


def train_serve_mismatch(final_pipe, split) -> pd.DataFrame:
    """Scenario B: the fitted final model receives mis-scaled colour intensity."""
    ref = final_pipe.predict(split.X_test)
    rows = []
    for f in FACTORS:
        pred = final_pipe.predict(_rescale(split.X_test, f))
        changed = pred != ref
        rows.append(
            {
                "factor": f,
                "test_accuracy": float((pred == split.y_test.to_numpy()).mean()),
                "predictions_changed": int(changed.sum()),
                "share_changed": float(changed.mean()),
                "predicted_class_distribution": {
                    CLASS_LABELS[c]: int((pred == c).sum()) for c in range(3)
                },
            }
        )
    return pd.DataFrame(rows)


def neighbour_dominance(split, factor: float = 1000.0) -> dict:
    """Median share of pairwise squared Euclidean distance owed to single features.

    Computed on raw training features: shows that, unscaled, proline alone decides who is
    a "neighbour", and that inflating colour intensity hands that role to colour intensity.
    """

    def share(X: pd.DataFrame, feature: str) -> float:
        Z = X.to_numpy()
        diffs = (Z[:, None, :] - Z[None, :, :]) ** 2
        total = diffs.sum(axis=2)
        mask = total > 0
        col = list(X.columns).index(feature)
        return float(np.median(diffs[:, :, col][mask] / total[mask]))

    Xtr = split.X_train
    return {
        "median_share_proline_raw": share(Xtr, "proline"),
        "median_share_color_intensity_raw": share(Xtr, FEATURE),
        f"median_share_color_intensity_x{int(factor)}": share(_rescale(Xtr, factor), FEATURE),
    }


def plot_scale_sensitivity(consistent: pd.DataFrame, mismatch: pd.DataFrame, out: Path) -> Path:
    set_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2), sharey=True)
    ax = axes[0]
    for scaled, color, label in (
        (False, UNSCALED_COLOR, "KNN, raw units"),
        (True, SCALED_COLOR, "KNN, standardised (pipeline)"),
    ):
        d = consistent[consistent["scaled"] == scaled]
        ax.plot(d["factor"], d["test_accuracy"], marker="o", color=color, linewidth=2, label=label)
    ax.set_xscale("log")
    ax.set_xlabel("Colour-intensity unit factor (train and test)")
    ax.set_ylabel("Held-out accuracy")
    ax.set_title("A. Consistent rescaling")
    ax.legend(loc="lower left")
    ax.set_ylim(0, 1.05)

    ax = axes[1]
    ax.plot(
        mismatch["factor"],
        mismatch["test_accuracy"],
        marker="o",
        color=ACCENT,
        linewidth=2,
        label="Final pipeline (fit on original units)",
    )
    ax.set_xscale("log")
    ax.set_xlabel("Colour-intensity unit factor (inference only)")
    ax.set_title("B. Train / serve unit mismatch")
    ax.legend(loc="lower left")
    for ax_ in axes:
        ax_.axvline(1, color="#D0D5DD", linestyle="--", linewidth=1)
    fig.suptitle(
        "How a mis-scaled colour intensity changes predictions",
        y=1.03,
        fontweight="bold",
        color=ACCENT,
    )
    return save(fig, out)
