"""Tasks 3 and 4: cross-validation, held-out evaluation, uncertainty and error analysis."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    make_scorer,
    precision_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
)
from sklearn.pipeline import Pipeline

from .config import (
    CLASS_LABELS,
    FEATURE_NAMES,
    KNN_NEIGHBORS,
    N_SPLITS,
    PRIMARY_METRIC,
    RANDOM_STATE,
)
from .models import Candidate, build_pipeline
from .viz import (
    ACCENT,
    CLASS_PALETTE,
    MUTED,
    SCALED_COLOR,
    UNSCALED_COLOR,
    plt,
    save,
    set_style,
    sns,
)

SCORING = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    # zero_division=0: the majority-class baseline never predicts two of the classes
    "precision_macro": make_scorer(precision_score, average="macro", zero_division=0),
    "recall_macro": "recall_macro",
    "f1_macro": "f1_macro",
}
CLASS_NAMES = [CLASS_LABELS[i] for i in range(3)]


def stratified_cv() -> StratifiedKFold:
    """The assessment's CV protocol: 5 folds, shuffled, seed 42."""
    return StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)


# ------------------------------------------------------------------ cross-validation
def cross_validate_candidates(
    candidates: list[Candidate], X: pd.DataFrame, y: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cross-validate every candidate on the *training* data with identical folds.

    Returns a summary table (mean/std per metric) and a long table of per-fold scores.
    Identical folds make the comparison paired: fold-to-fold differences reflect the
    models, not different data partitions.
    """
    cv = stratified_cv()
    summary_rows, fold_rows = [], []
    for cand in candidates:
        res = cross_validate(
            cand.build(), X, y, cv=cv, scoring=SCORING, return_train_score=True, error_score="raise"
        )
        row = {
            "model": cand.name,
            "family": cand.family,
            "scaled": cand.scaled,
            **{f"param_{k}": v for k, v in cand.params.items()},
        }
        for metric in SCORING:
            scores = res[f"test_{metric}"]
            row[f"{metric}_mean"] = scores.mean()
            row[f"{metric}_std"] = scores.std(ddof=1)
            for fold, s in enumerate(scores, start=1):
                fold_rows.append({"model": cand.name, "fold": fold, "metric": metric, "score": s})
        row["train_accuracy_mean"] = res["train_accuracy"].mean()
        row["fit_time_ms"] = res["fit_time"].mean() * 1000
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    return summary, pd.DataFrame(fold_rows)


def select_best(cv_summary: pd.DataFrame) -> pd.Series:
    """Pick the winner by mean CV macro-F1; ties -> lower std -> simpler model.

    "Simpler" is the model with fewer effective degrees of freedom: logistic regression
    before KNN, and among KNN the larger k (smoother decision boundary).
    """
    eligible = cv_summary[cv_summary["family"] != "baseline"].copy()
    eligible["_rounded"] = eligible[f"{PRIMARY_METRIC}_mean"].round(6)
    eligible["_family_rank"] = eligible["family"].map({"logreg": 0, "knn": 1})
    eligible["_k"] = -eligible.get("param_n_neighbors", pd.Series(0, index=eligible.index)).fillna(
        0
    )
    ordered = eligible.sort_values(
        ["_rounded", f"{PRIMARY_METRIC}_std", "_family_rank", "_k"],
        ascending=[False, True, True, True],
    )
    return ordered.iloc[0]


def paired_fold_test(
    fold_scores: pd.DataFrame, model_a: str, model_b: str, metric: str = PRIMARY_METRIC
) -> dict:
    """Paired comparison of two models on the same 5 folds (Wilcoxon + mean diff).

    With only 5 folds the test has very little power; it is reported to make the point
    that small CV differences are not evidence of a real difference.
    """
    a = fold_scores.query("model == @model_a and metric == @metric").sort_values("fold")
    b = fold_scores.query("model == @model_b and metric == @metric").sort_values("fold")
    diff = a["score"].to_numpy() - b["score"].to_numpy()
    identical = np.allclose(diff, 0)
    p = 1.0 if identical else float(stats.wilcoxon(diff, zero_method="zsplit").pvalue)
    return {
        "model_a": model_a,
        "model_b": model_b,
        "metric": metric,
        "mean_difference": float(diff.mean()),
        "wilcoxon_p": p,
        "folds_a_better": int((diff > 0).sum()),
        "folds_b_better": int((diff < 0).sum()),
    }


def repeated_cv(pipe: Pipeline, X: pd.DataFrame, y: pd.Series, n_repeats: int = 20) -> dict:
    """5-fold CV repeated with 20 different shuffles: shows how much one CV run can move."""
    rcv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=n_repeats, random_state=RANDOM_STATE)
    res = cross_validate(
        pipe, X, y, cv=rcv, scoring={"accuracy": "accuracy", "f1_macro": "f1_macro"}
    )
    out = {"n_repeats": n_repeats, "n_fits": n_repeats * N_SPLITS}
    for m in ("accuracy", "f1_macro"):
        s = res[f"test_{m}"]
        per_repeat = s.reshape(n_repeats, N_SPLITS).mean(axis=1)
        out[m] = {
            "mean": float(s.mean()),
            "std_over_folds": float(s.std(ddof=1)),
            "min_repeat_mean": float(per_repeat.min()),
            "max_repeat_mean": float(per_repeat.max()),
            "p2_5": float(np.percentile(s, 2.5)),
            "p97_5": float(np.percentile(s, 97.5)),
        }
    return out


def nested_cv(X: pd.DataFrame, y: pd.Series) -> dict:
    """Nested CV: inner 5-fold tuning, outer = the official 5 folds.

    Choosing k (or C) by CV and then quoting that same CV score is optimistically
    biased. The nested estimate is the honest number for "tune, then train".
    """
    inner = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE + 1)
    searches = {
        "KNN (tuned k)": GridSearchCV(
            build_pipeline("knn"),
            {"clf__n_neighbors": list(KNN_NEIGHBORS)},
            scoring=PRIMARY_METRIC,
            cv=inner,
        ),
        "Logistic Regression (tuned C)": GridSearchCV(
            build_pipeline("logreg"),
            {"clf__C": [0.01, 0.1, 1.0, 10.0, 100.0]},
            scoring=PRIMARY_METRIC,
            cv=inner,
        ),
    }
    out = {}
    for name, search in searches.items():
        res = cross_validate(
            search, X, y, cv=stratified_cv(), scoring=PRIMARY_METRIC, return_estimator=True
        )
        chosen = [list(est.best_params_.values())[0] for est in res["estimator"]]
        out[name] = {
            "f1_macro_mean": float(res["test_score"].mean()),
            "f1_macro_std": float(res["test_score"].std(ddof=1)),
            "params_chosen_per_outer_fold": [float(c) for c in chosen],
        }
    return out


# ----------------------------------------------------------------- held-out metrics
def wilson_interval(successes: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95 % Wilson score interval for a binomial proportion (well-behaved near 1.0)."""
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))


def _fast_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float((y_true == y_pred).mean())


def _fast_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 3) -> float:
    """Macro-F1 in NumPy (identical to sklearn, ~100x faster inside a bootstrap loop).

    A class absent from both y_true and y_pred in a resample contributes F1 = 0, matching
    ``f1_score(..., labels=[0, 1, 2], zero_division=0)``.
    """
    f1s = []
    for c in range(n_classes):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        denom = 2 * tp + fp + fn
        f1s.append(2 * tp / denom if denom else 0.0)
    return float(np.mean(f1s))


def bootstrap_ci(
    y_true: np.ndarray, y_pred: np.ndarray, metric, n_boot: int = 5000, seed: int = RANDOM_STATE
) -> tuple[float, float]:
    """Percentile bootstrap 95 % CI of a metric over test-set resamples."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        vals[i] = metric(y_true[idx], y_pred[idx])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def evaluate_on_test(
    pipe: Pipeline, X_test: pd.DataFrame, y_test: pd.Series, with_ci: bool = True
) -> dict:
    """All Task 4 metrics for one fitted pipeline on the untouched test partition."""
    y_true = y_test.to_numpy()
    y_pred = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test)
    report = classification_report(
        y_true, y_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    n_correct = int((y_true == y_pred).sum())

    def macro_f1(a, b):
        return f1_score(a, b, average="macro", labels=[0, 1, 2], zero_division=0)

    return {
        "n_test": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "accuracy_wilson_95ci": wilson_interval(n_correct, len(y_true)),
        "accuracy_bootstrap_95ci": bootstrap_ci(y_true, y_pred, _fast_accuracy)
        if with_ci
        else None,
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1_macro": float(macro_f1(y_true, y_pred)),
        "f1_macro_bootstrap_95ci": bootstrap_ci(y_true, y_pred, _fast_macro_f1)
        if with_ci
        else None,
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted")),
        "log_loss": float(log_loss(y_true, proba, labels=[0, 1, 2])),
        "roc_auc_ovr_macro": float(
            roc_auc_score(y_true, proba, multi_class="ovr", average="macro")
        ),
        "per_class": {
            name: {k: float(report[name][k]) for k in ("precision", "recall", "f1-score")}
            | {"support": int(report[name]["support"])}
            for name in CLASS_NAMES
        },
        "confusion_matrix": cm.tolist(),
        "n_errors": int(len(y_true) - n_correct),
        "predictions": y_pred.tolist(),
    }


# ------------------------------------------------------------------- error analysis
def explain_errors(
    pipe: Pipeline,
    X_ref: pd.DataFrame,
    y_ref: pd.Series,
    X_err: pd.DataFrame,
    y_err_true: pd.Series,
    y_err_pred: np.ndarray,
    proba: np.ndarray,
    source: str,
    k: int = 5,
) -> list[dict]:
    """Describe each misclassified sample: probabilities, nearest neighbours, odd features.

    Neighbours are found in the *standardised* space of the fitted pipeline, i.e. the
    space KNN actually uses. ``z_vs_true_class`` shows which measurements sit far from
    the sample's real cultivar, which is usually the story behind a mistake.
    """
    scaler = pipe.named_steps.get("scaler")
    Zr = scaler.transform(X_ref) if scaler is not None else X_ref.to_numpy()
    Ze = scaler.transform(X_err) if scaler is not None else X_err.to_numpy()
    out = []
    for i, (idx, row) in enumerate(X_err.iterrows()):
        d = np.linalg.norm(Zr - Ze[i], axis=1)
        nn = np.argsort(d)[:k]
        true_c, pred_c = int(y_err_true.loc[idx]), int(y_err_pred[i])
        cls = X_ref[y_ref == true_c]
        z_true = ((row - cls.mean()) / cls.std()).sort_values(key=np.abs, ascending=False)
        out.append(
            {
                "source": source,
                "sample_index": int(idx),
                "true": true_c,
                "predicted": pred_c,
                "probabilities": [round(float(p), 4) for p in proba[i]],
                "margin": round(float(np.sort(proba[i])[-1] - np.sort(proba[i])[-2]), 4),
                "nearest_neighbours": [
                    {
                        "index": int(X_ref.index[j]),
                        "label": int(y_ref.iloc[j]),
                        "distance": round(float(d[j]), 3),
                    }
                    for j in nn
                ],
                "most_atypical_features_vs_true_class": {
                    f: round(float(z), 2) for f, z in z_true.head(3).items()
                },
                "logit_drivers_towards_prediction": _logit_drivers(pipe, Ze[i], true_c, pred_c),
                "features": {f: float(row[f]) for f in FEATURE_NAMES},
            }
        )
    return out


def _logit_drivers(
    pipe: Pipeline, z: np.ndarray, true_c: int, pred_c: int, top: int = 3
) -> dict[str, float] | None:
    """For linear models: features that most raised logit(pred) - logit(true).

    Contribution of feature j = (w_pred,j - w_true,j) * z_j, computed on the standardised
    input. Positive values pushed the sample towards the wrong (predicted) class.
    """
    clf = pipe.named_steps["clf"]
    if not hasattr(clf, "coef_") or true_c == pred_c:
        return None
    contrib = (clf.coef_[pred_c] - clf.coef_[true_c]) * z
    order = np.argsort(-contrib)[:top]
    return {FEATURE_NAMES[j]: round(float(contrib[j]), 3) for j in order}


def out_of_fold_errors(pipe: Pipeline, X: pd.DataFrame, y: pd.Series) -> list[dict]:
    """Misclassifications made during CV on the training data (out-of-fold predictions)."""
    cv = stratified_cv()
    proba = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")
    pred = proba.argmax(axis=1)
    wrong = np.flatnonzero(pred != y.to_numpy())
    errors = []
    for j in wrong:
        # explain each error relative to the model trained without that sample's fold
        train_idx = next(tr for tr, te in cv.split(X, y) if j in te)
        fold_pipe = clone(pipe).fit(X.iloc[train_idx], y.iloc[train_idx])
        errors += explain_errors(
            fold_pipe,
            X.iloc[train_idx],
            y.iloc[train_idx],
            X.iloc[[j]],
            y.iloc[[j]],
            pred[[j]],
            proba[[j]],
            source="cross-validation (out-of-fold)",
        )
    return errors


# ------------------------------------------------------------------------- figures
def plot_k_curve(cv_scaled: pd.DataFrame, cv_unscaled: pd.DataFrame, out: Path) -> Path:
    set_style()
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    for df, label, color in (
        (cv_scaled, "Standardised", SCALED_COLOR),
        (cv_unscaled, "Raw units (no scaling)", UNSCALED_COLOR),
    ):
        d = df.sort_values("param_n_neighbors")
        k = d["param_n_neighbors"].astype(int)
        m, s = d["f1_macro_mean"], d["f1_macro_std"]
        ax.plot(k, m, marker="o", color=color, linewidth=2, label=label)
        ax.fill_between(k, m - s, np.minimum(m + s, 1.0), color=color, alpha=0.15)
    ax.set_xticks(list(KNN_NEIGHBORS))
    ax.set_xlabel("n_neighbors (k)")
    ax.set_ylabel("CV macro-F1 (mean ± 1 sd)")
    ax.set_ylim(0.5, 1.02)
    ax.set_title("KNN: effect of k and of feature scaling (5-fold CV)")
    ax.legend(loc="lower right")
    return save(fig, out)


def plot_model_comparison(fold_scores: pd.DataFrame, order: list[str], out: Path) -> Path:
    set_style()
    d = fold_scores[(fold_scores["metric"] == PRIMARY_METRIC) & fold_scores["model"].isin(order)]
    fig, ax = plt.subplots(figsize=(8.4, 0.42 * len(order) + 1.6))
    sns.boxplot(
        data=d,
        y="model",
        x="score",
        order=order,
        ax=ax,
        color="#DCE5F3",
        linewidth=0.9,
        fliersize=0,
        width=0.55,
    )
    sns.stripplot(
        data=d,
        y="model",
        x="score",
        order=order,
        ax=ax,
        color=ACCENT,
        size=4.2,
        jitter=0.12,
        alpha=0.85,
    )
    means = d.groupby("model")["score"].mean().reindex(order)
    ax.scatter(
        means.values, range(len(order)), marker="D", color="#D55E00", s=28, zorder=5, label="Mean"
    )
    ax.set_xlabel("Macro-F1 on each of the 5 validation folds")
    ax.set_ylabel("")
    ax.set_title("Cross-validated model comparison (training data only)")
    ax.legend(loc="lower left")
    return save(fig, out)


def plot_confusion(cm: list[list[int]], title: str, out: Path) -> Path:
    set_style()
    cm = np.asarray(cm)
    norm = cm / cm.sum(axis=1, keepdims=True)
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2))
    for ax, data, fmt, sub in (
        (axes[0], cm, "d", "Counts"),
        (axes[1], norm, ".0%", "Row-normalised (recall)"),
    ):
        sns.heatmap(
            data,
            annot=True,
            fmt=fmt,
            cmap="Blues",
            cbar=False,
            square=True,
            xticklabels=CLASS_NAMES,
            yticklabels=CLASS_NAMES,
            linewidths=1,
            linecolor="white",
            annot_kws={"size": 13},
            ax=ax,
            vmin=0,
            vmax=cm.max() if fmt == "d" else 1,
        )
        ax.set_xlabel("Predicted cultivar")
        ax.set_ylabel("True cultivar")
        ax.set_title(sub)
        ax.grid(False)
    fig.suptitle(title, fontweight="bold", color=ACCENT, y=1.03)
    return save(fig, out)


def plot_per_class(test_metrics: dict, out: Path) -> Path:
    set_style()
    rows = [
        {
            "class": c,
            "metric": m.replace("-score", "").capitalize().replace("F1", "F1"),
            "value": v[m],
        }
        for c, v in test_metrics["per_class"].items()
        for m in ("precision", "recall", "f1-score")
    ]
    d = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    sns.barplot(
        data=d, x="class", y="value", hue="metric", ax=ax, palette=["#14213D", "#5B7DB1", "#A9BCDB"]
    )
    for cont in ax.containers:
        ax.bar_label(cont, fmt="%.2f", fontsize=8, padding=2)
    ax.set_ylim(0, 1.12)
    ax.set_xlabel("")
    ax.set_ylabel("Score")
    ax.set_title("Per-class precision / recall / F1 on the held-out test set")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    return save(fig, out)


def plot_probability_confidence(proba: np.ndarray, y_true: np.ndarray, out: Path) -> Path:
    """Predicted probability of the true class for each test sample, sorted."""
    set_style()
    p_true = proba[np.arange(len(y_true)), y_true]
    order = np.argsort(p_true)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    colors = [CLASS_PALETTE[c] for c in y_true[order]]
    ax.bar(range(len(order)), p_true[order], color=colors, width=0.85)
    ax.axhline(0.5, color=MUTED, linestyle="--", linewidth=1)
    ax.set_xlabel("Test samples (sorted by confidence)")
    ax.set_ylabel("P(true cultivar)")
    ax.set_ylim(0, 1.03)
    ax.set_xticks([])
    ax.set_title("Probability assigned to the correct cultivar (held-out test set)")
    from matplotlib.patches import Patch

    ax.legend(
        handles=[Patch(color=CLASS_PALETTE[c], label=CLASS_NAMES[c]) for c in range(3)],
        ncol=3,
        loc="lower right",
    )
    return save(fig, out)
