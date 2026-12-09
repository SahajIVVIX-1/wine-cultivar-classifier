<div align="center">

# 🍷 Wine Cultivar Classification

**Leakage-safe multiclass classification of three wine cultivars from 13 chemical measurements,<br>with a study of how feature scaling governs distance-based models.**

[![CI](https://github.com/SahajIVVIX-1/wine-cultivar-classifier/actions/workflows/ci.yml/badge.svg)](https://github.com/SahajIVVIX-1/wine-cultivar-classifier/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.166-009688?logo=fastapi&logoColor=white)
![Tests](https://img.shields.io/badge/tests-34%20passing-2EA44F)
![License](https://img.shields.io/badge/license-MIT-blue)

[**Technical report**](docs/REPORT.md) · [**Notebook**](notebooks/01_exploration_and_results.ipynb) · [**Results tables**](artifacts/metrics/RESULTS.md) · [**API**](#-rest-api-bonus) · [**Dashboard**](#-web-dashboard)

<img src="docs/images/dashboard.png" alt="Web dashboard of the wine cultivar classifier" width="860">

</div>

---

## At a glance

| | |
|---|---|
| **Task** | Predict 1 of 3 cultivars from 13 chemical features (`sklearn.datasets.load_wine`, n = 178) |
| **Protocol** | 80/20 stratified split (`random_state=42`) · 5-fold `StratifiedKFold(shuffle=True, random_state=42)` on training data only · scaler inside `Pipeline` |
| **Models compared** | Majority-class baseline · Logistic regression · KNN with k ∈ {1, 3, 5, 7, 9, 11, 15, 21} · unscaled-KNN ablation |
| **Selected model** | `StandardScaler → LogisticRegression` (highest mean CV macro-F1) |
| **CV macro-F1** | **0.980 ± 0.031** (nested CV 0.979 · 20×5 repeated CV 0.984) |
| **Held-out test** | **97.2 % accuracy** (35/36, Wilson 95 % CI 85.8–99.5 %) · **macro-F1 0.971** · log-loss 0.074 · ROC-AUC 1.000 |
| **Scaling effect** | Standardisation lifts KNN macro-F1 from 0.68 to 0.95 at k = 5 |
| **Deliverables** | `train.py` · `predict.py` · `artifacts/model.joblib` · FastAPI `/predict` · web dashboard · 34 tests · CI · Docker |

## Contents

1. [Quick start](#-quick-start)
2. [Usage](#-usage)
3. [Project structure](#-project-structure)
4. [Methodology](#-methodology)
5. [Results](#-results)
6. [Special reasoning question](#-special-reasoning-question)
7. [Assessment checklist](#-assessment-checklist)
8. [Design decisions](#-design-decisions)
9. [Known limitations](#-known-limitations)
10. [Reproducibility](#-reproducibility)
11. [AI assistance disclosure](#-ai-assistance-disclosure)

---

## 🚀 Quick start

**Requirements:** Python **3.12** (tested on 3.12.10) on Windows, macOS or Linux, plus `git`. A GPU is not needed. Training takes about 20 s on a laptop CPU.

<details open>
<summary><b>Windows (PowerShell)</b></summary>

```powershell
git clone https://github.com/SahajIVVIX-1/wine-cultivar-classifier.git
cd wine-cultivar-classifier
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
</details>

<details>
<summary><b>macOS / Linux</b></summary>

```bash
git clone https://github.com/SahajIVVIX-1/wine-cultivar-classifier.git
cd wine-cultivar-classifier
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```
</details>

Then run the three commands that matter:

```bash
python train.py                                         # EDA, CV, selection, test, figures, model.joblib
python predict.py --json examples/sample_cultivar_0.json  # predict one sample
uvicorn api.main:app --reload                           # API + dashboard at http://127.0.0.1:8000
```

> The repository already contains a trained `artifacts/model.joblib`, so `predict.py` works immediately. `train.py` regenerates it, and every metric, figure and example, deterministically.

---

## 🧪 Usage

### Train

```bash
python train.py          # full run with progress logging
python train.py --quiet  # warnings only
```

It writes:

| Output | Contents |
|---|---|
| `artifacts/model.joblib` | The complete selected pipeline (`StandardScaler → LogisticRegression`) |
| `artifacts/model_card.json` | Feature order, training ranges, selection criterion, metrics, library versions |
| `artifacts/metrics/RESULTS.md` | All result tables in human-readable form (auto-generated) |
| `artifacts/metrics/*.json, *.csv` | CV summary and per-fold scores, test metrics, nested and repeated CV, error analysis, scaling study, EDA summary |
| `artifacts/figures/*.png` | 12 figures (EDA, model comparison, confusion matrix, scaling study…) |
| `examples/` | Real held-out samples in every input format, including the misclassified one |

### Predict

The 13 values must be given in the `load_wine()` feature order:

```
 1 alcohol            5 magnesium              9 proanthocyanins     13 proline
 2 malic_acid         6 total_phenols         10 color_intensity
 3 ash                7 flavanoids            11 hue
 4 alcalinity_of_ash  8 nonflavanoid_phenols  12 od280/od315_of_diluted_wines
```

```bash
# 13 positional numbers
python predict.py 14.1 2.16 2.3 18 105 2.95 3.32 0.22 2.38 5.75 1.25 3.17 1510

# a JSON file: list of 13 numbers or {feature_name: value}
python predict.py --json examples/sample_cultivar_2.json

# batch prediction from a CSV with a header row
python predict.py --csv examples/batch_example.csv

# machine-readable output, and the feature order
python predict.py --json examples/sample_cultivar_1.json --format json
python predict.py --list-features
```

```text
Predicted cultivar: 0  (Cultivar 0, confidence 100.0%)
Class probabilities:
  cultivar 0:  0.9997  ##############################  <- predicted
  cultivar 1:  0.0003
  cultivar 2:  0.0000
```

**Validation:** the input must have exactly 13 values. Each must be numeric, finite and non-negative. Booleans and `null` are rejected. Values far outside the training range produce a **units warning** (see the [scaling study](#-special-reasoning-question)). Exit codes: `0` success, `2` invalid input, `3` model file missing.

### 🌐 REST API (bonus)

```bash
uvicorn api.main:app --reload
```

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/predict` | Predict one sample (JSON object keyed by feature name) |
| `POST` | `/predict/batch` | Up to 1000 samples |
| `GET` | `/health` | Liveness and model-loaded status |
| `GET` | `/model` | Model card |
| `GET` | `/features` | Feature order, labels and training ranges |
| `GET` | `/metrics` | All experiment results (feeds the dashboard) |
| `GET` | `/docs` | Interactive Swagger UI |

```bash
curl -X POST http://127.0.0.1:8000/predict \
     -H "Content-Type: application/json" \
     -d @examples/sample_cultivar_1.json
```

```json
{
  "cultivar_id": 1,
  "cultivar_label": "Cultivar 1",
  "probabilities": {"0": 0.289967, "1": 0.707467, "2": 0.002565},
  "confidence": 0.707467,
  "warnings": [],
  "model_name": "Logistic Regression"
}
```

Missing, extra, negative, non-finite or non-numeric fields return **HTTP 422** with a field-level message.

### 📊 Web dashboard

Open **http://127.0.0.1:8000** while the API runs. A single page (vanilla HTML, CSS and JS, no build step, light and dark themes, keyboard-accessible) offers:

* **Live prediction** with probability bars, a low-confidence notice, range warnings, and one-click loading of real test samples, including the misclassified one.
* **Results:** CV and test tables, an interactive confusion matrix, per-class metrics and uncertainty notes.
* **Exploration, scaling study and error analysis**, rendered from the same JSON the training run writes.

### 🐳 Docker

```bash
docker build -t wine-classifier .
docker run --rm -p 8000:8000 wine-classifier   # trains at build time, serves on :8000
```

### Tests, lint, notebook

```bash
pip install -r requirements-dev.txt
pytest                          # 34 tests: protocol, leakage, validation, CLI, API
ruff check . && ruff format --check .
python scripts/build_notebook.py  # re-executes notebooks/01_exploration_and_results.ipynb
```

---

## 🗂 Project structure

```
wine-cultivar-classifier/
├── train.py                     # Entry point: full experiment, then artifacts/
├── predict.py                   # Entry point: CLI inference with input validation
├── src/wine_classifier/         # Reusable, tested package
│   ├── config.py                #   single source of truth: seeds, split, CV, feature order, paths
│   ├── data.py                  #   load_wine() + the fixed 80/20 stratified split
│   ├── eda.py                   #   Task 1: summaries, ANOVA/Kruskal ranking, 6 EDA figures
│   ├── models.py                #   Pipeline factory: baseline, logistic regression, KNN (+ unscaled ablation)
│   ├── evaluation.py            #   Tasks 3-4: CV, selection, nested/repeated CV, test metrics, CIs, error analysis
│   ├── scaling.py               #   Special question: colour-intensity unit experiments
│   ├── inference.py             #   Task 5: model loading, validation, range warnings, prediction
│   ├── training.py              #   Orchestrates the run and writes every artifact
│   └── viz.py                   #   Shared, colour-blind-safe figure style
├── api/                         # Bonus: FastAPI service + dashboard
│   ├── main.py                  #   /predict, /predict/batch, /health, /model, /features, /metrics
│   ├── schemas.py               #   Pydantic request/response models
│   └── static/                  #   index.html, css/, js/ (no build step)
├── artifacts/
│   ├── model.joblib             # Serialized selected pipeline (scaler + classifier)
│   ├── model_card.json          # Metadata used for validation and reporting
│   ├── figures/                 # 12 PNG figures
│   └── metrics/                 # RESULTS.md + JSON/CSV results
├── examples/                    # Valid example inputs (JSON, CSV, TXT), incl. a misclassified sample
├── notebooks/                   # Executed walkthrough of EDA and results
├── docs/
│   ├── REPORT.md                # Research-paper style technical report
│   └── images/                  # README screenshot
├── tests/                       # pytest suite
├── scripts/build_notebook.py    # Regenerates the notebook from package code
├── .github/workflows/ci.yml     # Lint, train, test and predict on every push
├── Dockerfile · Makefile
├── requirements.txt · requirements-dev.txt · pyproject.toml
└── LICENSE
```

---

## 🔬 Methodology

```mermaid
flowchart LR
    A[load_wine<br/>178 × 13] --> B{Stratified split<br/>80/20, seed 42}
    B -->|142 train| C[5-fold StratifiedKFold<br/>shuffle, seed 42]
    B -->|36 test<br/>locked| G
    C --> D[Pipeline per fold<br/>StandardScaler → model]
    D --> E[Compare by<br/>mean macro-F1]
    E --> F[Refit winner on<br/>all 142 training rows]
    F --> G[Score test set<br/>exactly once]
    F --> H[(model.joblib)]
    H --> I[predict.py]
    H --> J[FastAPI /predict]
```

1. **No leakage.** The scaler is a pipeline step, so it is refit inside each CV training fold. A unit test asserts its statistics equal the training fold's and differ from the full training set's. The test set is used once, after selection.
2. **Why scaling matters for KNN.** Euclidean distance adds squared differences in raw units. Proline (278–1,680 mg/L) supplies a median **99.7 %** of the squared distance between two wines, so unscaled KNN is effectively a proline-only classifier. Standardisation gives every feature unit variance.
3. **Selection rule, fixed in advance:** the highest mean CV macro-F1, ties broken by lower standard deviation and then by the simpler model. Macro-F1 weights the three cultivars equally despite the 59/71/48 imbalance.
4. **Robustness:** nested CV (tuning inside each outer fold), 20 × 5-fold repeated CV, paired Wilcoxon tests on folds, Wilson and bootstrap confidence intervals on the test set.

Full derivations and discussion are in **[docs/REPORT.md](docs/REPORT.md)**.

---

## 📈 Results

### Cross-validation (training data, 5 folds, mean ± sd)

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Baseline (most frequent) | 0.401 ± 0.011 | 0.191 ± 0.004 |
| **Logistic regression** ✅ | **0.979 ± 0.031** | **0.980 ± 0.031** |
| KNN k = 1 | 0.923 ± 0.037 | 0.924 ± 0.040 |
| KNN k = 3 | 0.937 ± 0.028 | 0.939 ± 0.030 |
| KNN k = 5 | 0.951 ± 0.039 | 0.951 ± 0.041 |
| KNN k = 7 | 0.958 ± 0.045 | 0.958 ± 0.046 |
| KNN k = 15 | 0.958 ± 0.038 | 0.959 ± 0.039 |
| KNN k = 5, **unscaled** | 0.705 ± 0.043 | 0.685 ± 0.038 |

The full table, including k = 9, 11, 21 and every unscaled k, is in [`artifacts/metrics/RESULTS.md`](artifacts/metrics/RESULTS.md).

### Held-out test set (n = 36)

| Metric | Value |
|---|---|
| Accuracy | **0.972** (35/36) · Wilson 95 % CI 0.858–0.995 |
| Balanced accuracy | 0.967 |
| Macro-F1 | **0.971** · bootstrap 95 % CI 0.893–1.000 |
| Log-loss · ROC-AUC (OvR, macro) | 0.074 · 1.000 |

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Cultivar 0 | 1.000 | 1.000 | 1.000 | 12 |
| Cultivar 1 | 0.933 | 1.000 | 0.966 | 14 |
| Cultivar 2 | 1.000 | 0.900 | 0.947 | 10 |

<p align="center"><img src="artifacts/figures/09_confusion_matrix.png" width="720" alt="Confusion matrix"></p>

<p align="center">
<img src="artifacts/figures/07_knn_k_and_scaling.png" width="430" alt="KNN k and scaling">
<img src="artifacts/figures/08_cv_model_comparison.png" width="430" alt="CV model comparison">
</p>

<details>
<summary><b>Exploratory figures</b></summary>

<p align="center">
<img src="artifacts/figures/02_feature_distributions.png" width="860" alt="Feature distributions"><br>
<img src="artifacts/figures/03_correlation_heatmap.png" width="430" alt="Correlation heatmap">
<img src="artifacts/figures/06_pca_projection.png" width="430" alt="PCA projection"><br>
<img src="artifacts/figures/01_class_balance.png" width="330" alt="Class balance">
<img src="artifacts/figures/04_feature_scales.png" width="430" alt="Feature scales">
<img src="artifacts/figures/05_discriminative_power.png" width="400" alt="Discriminative power">
</p>
</details>

**Two key EDA observations.**
**(1)** Flavanoids order all three cultivars (η² = 0.76). Proline isolates cultivar 0 and colour intensity isolates cultivar 1, so the three features are complementary.
**(2)** The phenolic features are strongly collinear (flavanoids vs total phenols r = 0.87), and raw scales differ by a factor of about 2,500 in standard deviation, which is the motivation for standardisation.

**Why logistic regression, when KNN k ≥ 7 scores 36/36 on test?** The test set differs by one sample (2.8 points), well inside its 95 % interval, which is about 14 points wide. CV, nested CV and repeated CV all favour logistic regression, and it has the best probability quality (lowest log-loss). Re-ranking models on the test set would turn it into a validation set. See [REPORT §5.4](docs/REPORT.md#54-model-selection-why-logistic-regression-although-knn-k--7-scores-3636-on-test).

**The one misclassification** (test sample #134, true 2 → predicted 1, P = 0.54 vs 0.45) has cultivar-2 phenolics but cultivar-1-like malic acid, alcalinity and magnesium. It is a genuine boundary case. Reproduce it with `python predict.py --json examples/misclassified_test_sample_134.json`. The explanation is in [REPORT §7](docs/REPORT.md#7-error-analysis).

---

## 🧭 Special reasoning question

> *How might the predicted class change if colour intensity is recorded on a very different scale from the other attributes?*

<p align="center"><img src="artifacts/figures/12_scale_sensitivity.png" width="860" alt="Scale sensitivity study"></p>

* **Without scaling (KNN):** distance is dominated by whichever feature has the largest units. Recording colour intensity ×1000 raises its share of squared distance from 0.004 % to **97.7 %**, so neighbours, and therefore predictions, are chosen by colour intensity alone. 12 of 36 test predictions change. Shrinking its units makes it invisible.
* **With `StandardScaler` in the pipeline:** a *consistent* unit change (in training and inference) changes **zero** predictions, because z-scores do not depend on units.
* **But a train/serve mismatch still breaks it:** if the model was trained on the documented units and inputs arrive ×10, every test wine is predicted as cultivar 2, the high-colour cultivar, and accuracy falls to **27.8 %**. Scaling cannot fix a units bug. That is why `predict.py` and the API **warn on out-of-range inputs**.

---

## ✅ Assessment checklist

| Task (marks) | Requirement | Where |
|---|---|---|
| **1. EDA (15)** | First 10 rows, size, target names | [notebook §1](notebooks/01_exploration_and_results.ipynb), `eda_summary.json` |
| | Missing values, duplicates, balance | `eda.overview()`, Fig. 1 |
| | Distributions of 3 features + correlation heatmap | Figs. 2, 3 |
| | Discriminating features + two observations | Fig. 5, [REPORT §3](docs/REPORT.md#3-exploratory-data-analysis-task-1) |
| **2. Preprocessing (10)** | 80/20 stratified split, `random_state=42` | `data.split_dataset()` |
| | Standardise inside `Pipeline`, justify KNN scale-sensitivity | `models.build_pipeline()`, [REPORT §4.1](docs/REPORT.md#41-leakage-safe-preprocessing-task-2) |
| | Transform fitted only on training folds | `test_scaler_is_fit_on_training_fold_only` |
| **3. Models (15)** | Baseline + both classifiers | `models.candidate_models()` |
| | ≥ 2 values of `n_neighbors` | 8 values: 1 to 21 |
| | 5-fold `StratifiedKFold(shuffle=True, random_state=42)` | `evaluation.stratified_cv()`, Figs. 7, 8 |
| **4. Evaluation (15)** | Accuracy, per-class P/R, macro-F1, labelled 3×3 CM | `test_metrics.json`, Figs. 9, 10 |
| | Macro-F1 vs accuracy; small-data uncertainty | [REPORT §6](docs/REPORT.md#6-discussion-of-metrics-and-uncertainty-task-4) |
| | Select best using held-out + CV | [REPORT §5.4](docs/REPORT.md#54-model-selection-why-logistic-regression-although-knn-k--7-scores-3636-on-test) |
| **5. Inference (10)** | Full pipeline saved with joblib | `artifacts/model.joblib` |
| | `predict.py` with 13 ordered values, ID + probabilities, shape/type validation | `predict.py`, `inference.validate_features()` |
| **6. README (5)** | Requirements, install, exact commands, data source, CV + final metrics, decisions, limitations | this file |
| **Special question** | Colour intensity on a different scale | [above](#-special-reasoning-question), [REPORT §8](docs/REPORT.md#8-special-reasoning-question-colour-intensity-on-a-very-different-scale) |
| **Bonus (+5)** | FastAPI `/predict` | `api/main.py`, `tests/test_api.py` |

---

## 🧩 Design decisions

| Decision | Rationale |
|---|---|
| One `Pipeline` object from CV to serving | The evaluated object is the served object. Scaling can never be forgotten or fitted on the wrong data. |
| Macro-F1 as the selection metric | Classes are imbalanced (59/71/48). Macro-F1 gives each cultivar equal weight. |
| Select on CV, confirm on test | 142 CV samples carry more evidence than 36 test samples, and selecting on test would bias the reported score. |
| Nested + repeated CV | Quantifies selection optimism and shuffle variance instead of assuming them away. |
| Final model trained on the 142 training rows | The reported test metrics describe exactly the shipped model. |
| `config.py` as single source of truth | Seeds, split, folds and feature order cannot drift between training, CLI, API and tests. |
| Range warnings at inference | The scaling study shows train/serve unit mismatches silently break predictions. |
| Auto-generated `RESULTS.md` | Documentation numbers come from the run, not from hand copying. |

## ⚠️ Known limitations

* **Small data:** test-set 95 % intervals are about 14 points wide. Differences of one or two test samples are not meaningful.
* **Narrow provenance:** one region, one historical study and one laboratory. Performance on new vintages or instruments is untested. The range check catches only gross shift.
* **Restricted model set:** as required, a baseline, KNN and logistic regression. Tree ensembles, SVMs and distance-weighted or Mahalanobis KNN were not explored.
* **Probabilities are not formally calibrated**, since n = 36 is too small for a reliable calibration curve.
* **Pickle coupling:** `model.joblib` should be loaded with the scikit-learn version in `model_card.json`. `python train.py` regenerates it in about 20 s for any environment.

## 🔁 Reproducibility

* **Determinism:** the split, CV shuffle, models and bootstrap are all seeded. Re-running `train.py` reproduces every number in this README and in the report.
* **Pinned environment:** `requirements.txt`, tested with Python 3.12.10, scikit-learn 1.9.1, NumPy 2.5.5 and pandas 3.1.2. Versions are also recorded in `artifacts/model_card.json`.
* **CI:** GitHub Actions lints the code, retrains from scratch, runs the 34 tests and a prediction smoke test on every push.
* **Dataset source:** UCI Wine via [`sklearn.datasets.load_wine`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html), bundled with scikit-learn, so no download is needed. Original: [UCI ML Repository #109](https://archive.ics.uci.edu/dataset/109/wine).

## 🤖 AI assistance disclosure

As the assessment requires: this project was developed with substantive help from an AI coding assistant (Anthropic's Claude), which was used to scaffold code, write the dashboard and draft documentation. All design decisions, results and explanations were reviewed by the author, who can explain and defend every part of the solution. All metrics come from running the code in this repository.

## 📚 References

* Aeberhard, S. & Forina, M. (1991). *Wine* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5PC7J
* Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR* 12, 2825–2830.
* Cawley, G. C. & Talbot, N. L. C. (2010). On over-fitting in model selection and subsequent selection bias in performance evaluation. *JMLR* 11, 2079–2107.
* scikit-learn: [Common pitfalls and recommended practices](https://scikit-learn.org/stable/common_pitfalls.html).

## License

[MIT](LICENSE) © 2026 SahajS
