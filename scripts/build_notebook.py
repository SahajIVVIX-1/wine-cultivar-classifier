"""Generate and execute notebooks/01_exploration_and_results.ipynb.

The notebook is a readable walkthrough of Task 1 (EDA) and of the results produced by
``python train.py``. It calls the same package functions as the training script, so it
cannot drift from the code that produced the model.

    python scripts/build_notebook.py
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "01_exploration_and_results.ipynb"

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md("""# Wine cultivar classification: exploration and results

This notebook walks through **Task 1 (exploratory data analysis)** and then reads the results
written by `python train.py` (Tasks 3 and 4). Every number comes from the package in `src/wine_classifier`,
the same code that trains and serves the model.

> Run `python train.py` first so that `artifacts/` exists."""),
    code("""import json, sys
from pathlib import Path
import pandas as pd
from IPython.display import Image, Markdown, display

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
from wine_classifier.data import load_dataset, split_dataset
from wine_classifier import eda
from wine_classifier.config import FIGURES_DIR, METRICS_DIR
pd.set_option("display.width", 160, "display.max_columns", 20, "display.precision", 3)"""),
    md("## 1. Load the data: first 10 rows, size and target names"),
    code("""X, y = load_dataset()
print(f"Shape: {X.shape[0]} samples x {X.shape[1]} features")
print("Target names:", ["class_0", "class_1", "class_2"])
X.assign(cultivar=y).head(10)"""),
    md("## 2. Data quality: types, missing values, duplicates and class balance"),
    code("""ov = eda.overview(X, y)
print("dtypes:", ov["dtypes"])
print("missing values (total):", ov["missing_values_total"])
print("duplicate rows:", ov["duplicate_rows"], "| duplicate feature vectors:", ov["duplicate_feature_vectors"])
pd.DataFrame({"count": ov["class_counts"], "share": ov["class_proportions"]}).rename_axis("cultivar")"""),
    code("""eda.describe(X)[["mean", "std", "min", "max", "cv", "skew"]]"""),
    code("""display(Image(FIGURES_DIR / "01_class_balance.png", width=480))"""),
    md("""The classes are mildly imbalanced (59 / 71 / 48, max/min ratio 1.48). That is not enough to need resampling,
but it is why the split and CV are **stratified** and why **macro-F1** is the selection metric."""),
    md("## 3. Distributions of three chemical features and the correlation heatmap"),
    code("""display(Image(FIGURES_DIR / "02_feature_distributions.png"))
display(Image(FIGURES_DIR / "03_correlation_heatmap.png", width=720))"""),
    code("""eda.top_correlations(X)"""),
    md("## 4. Which features discriminate the cultivars? (training split only)"),
    code("""split = split_dataset(X, y)
rank = eda.discriminative_ranking(split.X_train, split.y_train)
rank.style.format({"anova_F": "{:.1f}", "anova_p": "{:.1e}", "kruskal_H": "{:.1f}", "kruskal_p": "{:.1e}", "eta_squared": "{:.3f}"})"""),
    code(
        """eda.class_means(X, y).loc[["proline", "flavanoids", "color_intensity", "od280/od315_of_diluted_wines", "alcohol", "hue"]]"""
    ),
    code("""display(Image(FIGURES_DIR / "05_discriminative_power.png", width=620))
display(Image(FIGURES_DIR / "06_pca_projection.png", width=620))
display(Image(FIGURES_DIR / "04_feature_scales.png", width=700))"""),
    md("""### Observations

1. **Flavanoids order all three cultivars** (cultivar 0 high ≈ 2.98, cultivar 1 middle ≈ 2.08, cultivar 2 low ≈ 0.78)
   and have the largest effect size (η² ≈ 0.76 on the training split). **Proline isolates cultivar 0** (mean ≈ 1,116 vs ≈ 520–630),
   while **colour intensity isolates cultivar 1** (≈ 3.1 vs 5.5–7.4). No single feature separates all pairs, but
   these three together do, which the PCA plot confirms: two components already give three nearly separate clusters.
2. **The phenolic features are strongly collinear**: flavanoids correlate with total phenols (r ≈ 0.86) and with OD280/OD315
   (r ≈ 0.79). They carry overlapping information, which a regularised linear model handles well and which
   double-counts the same signal inside a Euclidean KNN distance.
3. **The raw scales differ by orders of magnitude.** Proline's standard deviation is ~2,500× that of non-flavanoid phenols,
   so unscaled Euclidean distance is almost entirely proline. This motivates standardisation inside the pipeline (Task 2)."""),
    md("## 5. Results from `train.py` (Tasks 3 and 4)"),
    code("""display(Markdown((METRICS_DIR / "RESULTS.md").read_text(encoding="utf-8")))"""),
    code("""for f in ["07_knn_k_and_scaling.png", "08_cv_model_comparison.png", "09_confusion_matrix.png", "12_scale_sensitivity.png"]:
    display(Image(FIGURES_DIR / f, width=760))"""),
    md("## 6. Error analysis: the single held-out misclassification"),
    code("""errs = json.loads((METRICS_DIR / "error_analysis.json").read_text())
pd.json_normalize(errs["test_errors"] + errs["cv_out_of_fold_errors"])[
    ["source", "sample_index", "true", "predicted", "probabilities", "margin"]]"""),
    md("The full discussion is in [`docs/REPORT.md`](../docs/REPORT.md)."),
]

nb = nbf.v4.new_notebook(
    cells=cells,
    metadata={
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "language_info": {"name": "python"},
    },
)
ExecutePreprocessor(timeout=300, kernel_name="python3").preprocess(
    nb, {"metadata": {"path": str(OUT.parent)}}
)
OUT.parent.mkdir(exist_ok=True)
nbf.write(nb, OUT)
print(f"wrote {OUT.relative_to(ROOT)}")
