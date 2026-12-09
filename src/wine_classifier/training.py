"""End-to-end experiment: EDA -> CV model comparison -> selection -> held-out test ->
error analysis -> scaling study -> serialisation. Invoked by ``python train.py``.

Order of operations guarantees the test set is used exactly once per model, after every
modelling decision has been made from training-data cross-validation.
"""

from __future__ import annotations

import json
import logging
import platform
import time
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from . import __version__
from .config import (
    CLASS_LABELS,
    DATASET_SOURCE,
    EXAMPLES_DIR,
    FEATURE_NAMES,
    FIGURES_DIR,
    KNN_NEIGHBORS,
    METRICS_DIR,
    MODEL_CARD_PATH,
    MODEL_PATH,
    N_SPLITS,
    PRIMARY_METRIC,
    RANDOM_STATE,
    TEST_SIZE,
    ensure_dirs,
)
from .data import DataSplit, load_dataset, split_dataset
from .eda import run_eda
from .evaluation import (
    cross_validate_candidates,
    evaluate_on_test,
    explain_errors,
    nested_cv,
    out_of_fold_errors,
    paired_fold_test,
    plot_confusion,
    plot_k_curve,
    plot_model_comparison,
    plot_per_class,
    plot_probability_confidence,
    repeated_cv,
    select_best,
)
from .models import candidate_models, unscaled_knn_candidates
from .scaling import (
    consistent_rescaling,
    neighbour_dominance,
    plot_scale_sensitivity,
    train_serve_mismatch,
)

log = logging.getLogger("wine_classifier")


def _json_default(o):
    if isinstance(o, np.integer | np.bool_):
        return o.item()
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"Not JSON serialisable: {type(o)}")


def write_json(obj, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=2, default=_json_default), encoding="utf-8")


def _fmt(m: float, s: float | None = None) -> str:
    return f"{m:.4f}" if s is None else f"{m:.4f} ± {s:.4f}"


def write_examples(split: DataSplit, pred_test: np.ndarray) -> None:
    """Real held-out samples in every format predict.py accepts.

    One correctly classified sample per cultivar, plus the held-out sample(s) the model
    gets wrong, so a misclassification can be reproduced and explained on demand.
    """
    EXAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    correct = pd.Series(pred_test == split.y_test.to_numpy(), index=split.y_test.index)
    rows = []
    for idx in split.y_test.index[~correct.to_numpy()]:
        values = [float(v) for v in split.X_test.loc[idx, list(FEATURE_NAMES)]]
        (EXAMPLES_DIR / f"misclassified_test_sample_{idx}.json").write_text(
            json.dumps(dict(zip(FEATURE_NAMES, values, strict=True)), indent=2), encoding="utf-8"
        )
    for c in range(3):
        idx = split.y_test[(split.y_test == c) & correct].index[0]
        values = [float(v) for v in split.X_test.loc[idx, list(FEATURE_NAMES)]]
        rows.append({"dataset_index": int(idx), "true_cultivar": c, "values": values})
        (EXAMPLES_DIR / f"sample_cultivar_{c}.json").write_text(
            json.dumps(dict(zip(FEATURE_NAMES, values, strict=True)), indent=2), encoding="utf-8"
        )
    write_json(
        {"feature_order": list(FEATURE_NAMES), "examples": rows}, EXAMPLES_DIR / "examples.json"
    )
    pd.DataFrame([r["values"] for r in rows], columns=list(FEATURE_NAMES)).to_csv(
        EXAMPLES_DIR / "batch_example.csv", index=False
    )
    (EXAMPLES_DIR / "example_input.txt").write_text(
        " ".join(f"{v:g}" for v in rows[0]["values"]) + "\n", encoding="utf-8"
    )


def run(verbose: bool = True) -> dict:
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    t0 = time.perf_counter()
    ensure_dirs()

    # 1. data -------------------------------------------------------------------------
    X, y = load_dataset()
    split = split_dataset(X, y)
    log.info(
        "Loaded %d samples x %d features; train=%d, test=%d (stratified, seed=%d)",
        len(X),
        X.shape[1],
        len(split.X_train),
        len(split.X_test),
        RANDOM_STATE,
    )

    # 2. EDA --------------------------------------------------------------------------
    eda = run_eda(X, y, split.X_train, split.y_train)
    eda["split"] = {
        "train_size": len(split.X_train),
        "test_size": len(split.X_test),
        "train_class_counts": {
            int(k): int(v) for k, v in split.y_train.value_counts().sort_index().items()
        },
        "test_class_counts": {
            int(k): int(v) for k, v in split.y_test.value_counts().sort_index().items()
        },
    }
    write_json(eda, METRICS_DIR / "eda_summary.json")
    log.info(
        "EDA: %d missing values, %d duplicate rows, figures written",
        eda["missing_values_total"],
        eda["duplicate_rows"],
    )

    # 3. cross-validation (training data only) -----------------------------------------
    candidates = candidate_models()
    ablation = unscaled_knn_candidates()
    cv_main, folds_main = cross_validate_candidates(candidates, split.X_train, split.y_train)
    cv_abl, folds_abl = cross_validate_candidates(ablation, split.X_train, split.y_train)
    cv_all = pd.concat([cv_main, cv_abl], ignore_index=True)
    fold_scores = pd.concat([folds_main, folds_abl], ignore_index=True)
    cv_all.to_csv(METRICS_DIR / "cv_results.csv", index=False)
    fold_scores.to_csv(METRICS_DIR / "cv_fold_scores.csv", index=False)
    for _, r in cv_main.iterrows():
        log.info(
            "CV %-26s acc=%s  macroF1=%s",
            r["model"],
            _fmt(r["accuracy_mean"], r["accuracy_std"]),
            _fmt(r["f1_macro_mean"], r["f1_macro_std"]),
        )

    # 4. selection ---------------------------------------------------------------------
    best_row = select_best(cv_main)
    best_cand = next(c for c in candidates if c.name == best_row["model"])
    knn_rows = cv_main[cv_main["family"] == "knn"]
    best_knn = knn_rows.sort_values(
        ["f1_macro_mean", "f1_macro_std"], ascending=[False, True]
    ).iloc[0]["model"]
    logreg_name = "Logistic Regression"
    comparisons = [paired_fold_test(fold_scores, best_knn, logreg_name)]
    comparisons.append(paired_fold_test(fold_scores, best_knn, "KNN (k=5, unscaled)"))
    log.info("Selected by CV %s: %s", PRIMARY_METRIC, best_cand.name)

    stability = {
        best_cand.name: repeated_cv(best_cand.build(), split.X_train, split.y_train),
    }
    runner_up = logreg_name if best_cand.name != logreg_name else best_knn
    runner_cand = next(c for c in candidates if c.name == runner_up)
    stability[runner_up] = repeated_cv(runner_cand.build(), split.X_train, split.y_train)
    nested = nested_cv(split.X_train, split.y_train)

    # 5. held-out test (each model fitted once on the full training partition) ----------
    fitted, test_rows, test_all = {}, [], {}
    for cand in candidates + [next(c for c in ablation if c.params["n_neighbors"] == 5)]:
        pipe = cand.build().fit(split.X_train, split.y_train)
        fitted[cand.name] = pipe
        m = evaluate_on_test(pipe, split.X_test, split.y_test, with_ci=cand.name == best_cand.name)
        test_all[cand.name] = m
        test_rows.append(
            {
                "model": cand.name,
                "accuracy": m["accuracy"],
                "balanced_accuracy": m["balanced_accuracy"],
                "f1_macro": m["f1_macro"],
                "log_loss": m["log_loss"],
                "n_errors": m["n_errors"],
            }
        )
    test_table = pd.DataFrame(test_rows)
    test_table.to_csv(METRICS_DIR / "test_results_all_models.csv", index=False)

    final_pipe = fitted[best_cand.name]
    final = test_all[best_cand.name]
    write_json(final, METRICS_DIR / "test_metrics.json")
    log.info(
        "Held-out test (%s): accuracy=%.4f macroF1=%.4f errors=%d/%d",
        best_cand.name,
        final["accuracy"],
        final["f1_macro"],
        final["n_errors"],
        final["n_test"],
    )

    # 6. error analysis ----------------------------------------------------------------
    proba_test = final_pipe.predict_proba(split.X_test)
    pred_test = proba_test.argmax(axis=1)
    wrong = np.flatnonzero(pred_test != split.y_test.to_numpy())
    test_errors = explain_errors(
        final_pipe,
        split.X_train,
        split.y_train,
        split.X_test.iloc[wrong],
        split.y_test.iloc[wrong],
        pred_test[wrong],
        proba_test[wrong],
        source="held-out test",
    )
    oof_errors = out_of_fold_errors(best_cand.build(), split.X_train, split.y_train)
    # lowest-margin correct test predictions = the cases closest to being wrong
    margins = np.sort(proba_test, axis=1)[:, -1] - np.sort(proba_test, axis=1)[:, -2]
    borderline_idx = [i for i in np.argsort(margins) if i not in wrong][:3]
    borderline = explain_errors(
        final_pipe,
        split.X_train,
        split.y_train,
        split.X_test.iloc[borderline_idx],
        split.y_test.iloc[borderline_idx],
        pred_test[borderline_idx],
        proba_test[borderline_idx],
        source="held-out test (correct, lowest margin)",
    )
    errors = {
        "model": best_cand.name,
        "test_errors": test_errors,
        "cv_out_of_fold_errors": oof_errors,
        "test_borderline_correct": borderline,
    }
    write_json(errors, METRICS_DIR / "error_analysis.json")
    log.info(
        "Error analysis: %d test errors, %d out-of-fold CV errors",
        len(test_errors),
        len(oof_errors),
    )

    # 7. scaling study (special reasoning question) --------------------------------------
    k_study = 5
    consistent = consistent_rescaling(split, k=k_study)
    mismatch = train_serve_mismatch(final_pipe, split)
    dominance = neighbour_dominance(split)
    write_json(
        {
            "knn_k": k_study,
            "consistent_rescaling": consistent.to_dict("records"),
            "train_serve_mismatch_final_model": mismatch.to_dict("records"),
            "distance_share": dominance,
        },
        METRICS_DIR / "scaling_experiment.json",
    )

    # 8. figures -----------------------------------------------------------------------
    plot_k_curve(
        cv_main[cv_main["family"] == "knn"], cv_abl, FIGURES_DIR / "07_knn_k_and_scaling.png"
    )
    order = (
        ["Baseline (most frequent)", logreg_name]
        + [f"KNN (k={k})" for k in KNN_NEIGHBORS]
        + ["KNN (k=5, unscaled)"]
    )
    plot_model_comparison(fold_scores, order, FIGURES_DIR / "08_cv_model_comparison.png")
    plot_confusion(
        final["confusion_matrix"],
        f"Held-out confusion matrix - {best_cand.name} (n = {final['n_test']})",
        FIGURES_DIR / "09_confusion_matrix.png",
    )
    plot_per_class(final, FIGURES_DIR / "10_per_class_metrics.png")
    plot_probability_confidence(
        proba_test, split.y_test.to_numpy(), FIGURES_DIR / "11_test_confidence.png"
    )
    plot_scale_sensitivity(consistent, mismatch, FIGURES_DIR / "12_scale_sensitivity.png")

    # 9. serialise ---------------------------------------------------------------------
    joblib.dump(final_pipe, MODEL_PATH, compress=3)
    card = {
        "model_name": best_cand.name,
        "description": best_cand.description,
        "pipeline_steps": [f"{n}: {type(s).__name__}" for n, s in final_pipe.steps],
        "params": best_cand.params,
        "feature_order": list(FEATURE_NAMES),
        "classes": {str(k): v for k, v in CLASS_LABELS.items()},
        "training_feature_ranges": {
            f: {
                "min": float(split.X_train[f].min()),
                "max": float(split.X_train[f].max()),
                "mean": float(split.X_train[f].mean()),
                "std": float(split.X_train[f].std()),
            }
            for f in FEATURE_NAMES
        },
        "selection": {
            "criterion": f"highest mean {N_SPLITS}-fold CV {PRIMARY_METRIC}, "
            "ties -> lower std -> simpler model",
            "cv_f1_macro_mean": float(best_row["f1_macro_mean"]),
            "cv_f1_macro_std": float(best_row["f1_macro_std"]),
            "cv_accuracy_mean": float(best_row["accuracy_mean"]),
        },
        "test_metrics": {
            k: final[k]
            for k in (
                "accuracy",
                "balanced_accuracy",
                "f1_macro",
                "log_loss",
                "roc_auc_ovr_macro",
                "accuracy_wilson_95ci",
                "f1_macro_bootstrap_95ci",
            )
        },
        "protocol": {
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "cv": f"StratifiedKFold(n_splits={N_SPLITS}, shuffle=True, "
            f"random_state={RANDOM_STATE})",
            "trained_on": "training partition only (n=142)",
        },
        "dataset_source": DATASET_SOURCE,
        "environment": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "package_version": __version__,
        },
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    write_json(card, MODEL_CARD_PATH)
    write_examples(split, pred_test)

    summary = {
        "selected_model": best_cand.name,
        "cv_summary": cv_all.round(6).to_dict("records"),
        "test_all_models": test_table.round(6).to_dict("records"),
        "paired_fold_tests": comparisons,
        "repeated_cv": stability,
        "nested_cv": nested,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }
    write_json(summary, METRICS_DIR / "experiment_summary.json")
    write_results_markdown(
        cv_main,
        cv_abl,
        test_table,
        final,
        best_cand.name,
        nested,
        stability,
        comparisons,
        consistent,
        mismatch,
    )
    log.info(
        "Saved %s and model card. Total runtime %.1fs", MODEL_PATH.name, summary["runtime_seconds"]
    )
    return summary


def write_results_markdown(
    cv_main,
    cv_abl,
    test_table,
    final,
    best_name,
    nested,
    stability,
    comparisons,
    consistent,
    mismatch,
) -> None:
    """Auto-generated tables (artifacts/metrics/RESULTS.md) so docs never drift from runs."""
    lines = [
        "# Auto-generated results",
        "",
        "_Regenerated by `python train.py`. Do not edit by hand._",
        "",
        "## Cross-validation on the training partition (5-fold stratified, seed 42)",
        "",
        "| Model | Accuracy | Balanced acc. | Macro-F1 |",
        "|---|---|---|---|",
    ]
    for _, r in pd.concat([cv_main, cv_abl]).iterrows():
        lines.append(
            f"| {r['model']} | {_fmt(r['accuracy_mean'], r['accuracy_std'])} | "
            f"{_fmt(r['balanced_accuracy_mean'], r['balanced_accuracy_std'])} | "
            f"{_fmt(r['f1_macro_mean'], r['f1_macro_std'])} |"
        )
    lines += [
        "",
        f"**Selected model:** {best_name}",
        "",
        "## Held-out test set (n = 36, used once)",
        "",
        "| Model | Accuracy | Balanced acc. | Macro-F1 | Log-loss | Errors |",
        "|---|---|---|---|---|---|",
    ]
    for _, r in test_table.iterrows():
        lines.append(
            f"| {r['model']} | {r['accuracy']:.4f} | {r['balanced_accuracy']:.4f} | "
            f"{r['f1_macro']:.4f} | {r['log_loss']:.4f} | {int(r['n_errors'])} |"
        )
    lo, hi = final["accuracy_wilson_95ci"]
    flo, fhi = final["f1_macro_bootstrap_95ci"]
    lines += [
        "",
        f"Selected model: accuracy {final['accuracy']:.4f} "
        f"(Wilson 95% CI {lo:.3f}-{hi:.3f}), macro-F1 {final['f1_macro']:.4f} "
        f"(bootstrap 95% CI {flo:.3f}-{fhi:.3f}).",
        "",
        "### Per-class (selected model)",
        "",
        "| Class | Precision | Recall | F1 | Support |",
        "|---|---|---|---|---|",
    ]
    for c, v in final["per_class"].items():
        lines.append(
            f"| {c} | {v['precision']:.4f} | {v['recall']:.4f} | "
            f"{v['f1-score']:.4f} | {v['support']} |"
        )
    lines += [
        "",
        "### Confusion matrix (rows = true, columns = predicted)",
        "",
        "| | Pred 0 | Pred 1 | Pred 2 |",
        "|---|---|---|---|",
    ]
    for i, row in enumerate(final["confusion_matrix"]):
        lines.append(f"| True {i} | " + " | ".join(str(v) for v in row) + " |")
    lines += [
        "",
        "## Nested CV (tuning inside each outer fold)",
        "",
        "| Model | Macro-F1 | Parameter chosen per outer fold |",
        "|---|---|---|",
    ]
    for k, v in nested.items():
        lines.append(
            f"| {k} | {_fmt(v['f1_macro_mean'], v['f1_macro_std'])} | "
            f"{v['params_chosen_per_outer_fold']} |"
        )
    lines += [
        "",
        "## Repeated CV (20 x 5-fold)",
        "",
        "| Model | Macro-F1 mean | sd over 100 folds | Range of repeat means |",
        "|---|---|---|---|",
    ]
    for k, v in stability.items():
        f = v["f1_macro"]
        lines.append(
            f"| {k} | {f['mean']:.4f} | {f['std_over_folds']:.4f} | "
            f"{f['min_repeat_mean']:.4f}-{f['max_repeat_mean']:.4f} |"
        )
    lines += [
        "",
        "## Paired fold comparisons (Wilcoxon, 5 folds)",
        "",
        "| A | B | Mean diff (A-B) | p |",
        "|---|---|---|---|",
    ]
    for c in comparisons:
        lines.append(
            f"| {c['model_a']} | {c['model_b']} | {c['mean_difference']:+.4f} | "
            f"{c['wilcoxon_p']:.3f} |"
        )
    lines += [
        "",
        "## Colour-intensity scale study",
        "",
        "| Factor | KNN raw acc. | KNN scaled acc. | Raw preds changed | "
        "Final model, mismatched units: acc. | changed |",
        "|---|---|---|---|---|---|",
    ]
    for f in consistent["factor"].unique():
        raw = consistent[(consistent.factor == f) & (~consistent.scaled)].iloc[0]
        sc = consistent[(consistent.factor == f) & (consistent.scaled)].iloc[0]
        mm = mismatch[mismatch.factor == f].iloc[0]
        lines.append(
            f"| ×{f:g} | {raw.test_accuracy:.3f} | {sc.test_accuracy:.3f} | "
            f"{int(raw.predictions_changed_vs_factor_1)} | {mm.test_accuracy:.3f} | "
            f"{int(mm.predictions_changed)} |"
        )
    (METRICS_DIR / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
