<div align="center">

<img src="docs/images/banner.svg" alt="Wine Cultivar Classification: leakage-safe multiclass learning on 13 chemical measurements" width="100%">

<br>

![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.166-009688?logo=fastapi&logoColor=white)
![Tests](https://img.shields.io/badge/tests-34%20passing-2EA44F)
![Code style](https://img.shields.io/badge/code%20style-ruff-D7FF64)
![License](https://img.shields.io/badge/license-MIT-blue)

**[Download v1.0.0](https://github.com/SahajIVVIX-1/wine-cultivar-classifier/releases/tag/v1.0.0)** &nbsp;·&nbsp; **[Technical report](docs/REPORT.md)** &nbsp;·&nbsp; **[PDF](docs/REPORT.pdf)** &nbsp;·&nbsp; **[Notebook](notebooks/01_exploration_and_results.ipynb)** &nbsp;·&nbsp; **[Results tables](artifacts/metrics/RESULTS.md)** &nbsp;·&nbsp; **[Assessment compliance](#1-assessment-brief-and-compliance)**

</div>

---

## Overview

This repository is a complete, reproducible solution to **Set B of the AI/ML Engineer technical assessment: Wine Cultivar Classification**.
It predicts which of three cultivars a wine comes from, using 13 chemical measurements from the UCI Wine data set.

The work focuses on what the assessment emphasises: a training workflow free of data leakage, defensible multiclass evaluation, and a
clear demonstration of how **feature scaling governs distance-based models**. All preprocessing lives inside a single scikit-learn
`Pipeline`. That same object is cross-validated, tested once on held-out data, serialised, and served through a validated CLI, a
FastAPI service and a web dashboard.

| | |
|---|---|
| **Data** | `sklearn.datasets.load_wine()`: 178 samples, 13 continuous features, 3 classes (59 / 71 / 48) |
| **Protocol** | 80/20 stratified split (`random_state=42`); 5-fold `StratifiedKFold(shuffle=True, random_state=42)` on training data only; scaler fitted inside each fold |
| **Candidates** | Majority-class baseline · logistic regression · KNN with k ∈ {1, 3, 5, 7, 9, 11, 15, 21}, each with and without scaling |
| **Selected model** | `StandardScaler → LogisticRegression` (highest mean CV macro-F1) |
| **Cross-validation** | Macro-F1 **0.980 ± 0.031** · nested CV 0.979 · 20 × 5 repeated CV 0.984 |
| **Held-out test (n = 36)** | Accuracy **97.2 %** (35/36, Wilson 95 % CI 85.8–99.5 %) · macro-F1 **0.971** · log-loss 0.074 · ROC-AUC 1.000 |
| **Scaling effect** | Standardisation lifts KNN macro-F1 from 0.685 to 0.951 at k = 5. Unscaled, proline accounts for 99.7 % of every distance |
| **Deliverables** | `train.py` · `predict.py` · `artifacts/model.joblib` · FastAPI `/predict` · dashboard · 34 tests · Docker · report |

> [!NOTE]
> The repository ships with a trained model, so `predict.py` works immediately after installation.
> `python train.py` regenerates the model and every number, table and figure in about 16 seconds.

---

## Contents

1. [Assessment brief and compliance](#1-assessment-brief-and-compliance)
2. [Research overview](#2-research-overview)
3. [Getting started](#3-getting-started)
4. [Usage](#4-usage)
5. [Methodology](#5-methodology)
6. [Results](#6-results)
7. [Special reasoning question](#7-special-reasoning-question)
8. [Error analysis](#8-error-analysis)
9. [Project structure](#9-project-structure)
10. [Engineering decisions](#10-engineering-decisions)
11. [Limitations](#11-limitations)
12. [Testing and reproducibility](#12-testing-and-reproducibility)
13. [Documentation](#13-documentation)
14. [AI assistance disclosure](#14-ai-assistance-disclosure)
15. [References and licence](#15-references-and-licence)

---

## 1. Assessment brief and compliance

> **Set B: Wine Cultivar Classification.**
> Build a model that recognises one of three wine cultivars from chemical measurements, with a focus on **multiclass evaluation**
> and on **the effect of feature scaling on distance-based models**. Deliver data exploration, a leakage-safe training workflow,
> defensible evaluation, a serialised inference pipeline and a working prediction script.

### 1.1 Compliance summary

| Task | Scope | Status | Details |
|:---:|---|:---:|:---:|
| **1** | Data exploration | ✅ Complete | [Task 1](#task-1--data-exploration) |
| **2** | Preprocessing and split | ✅ Complete | [Task 2](#task-2--preprocessing-and-split) |
| **3** | Model development and cross-validation | ✅ Complete | [Task 3](#task-3--model-development-and-cross-validation) |
| **4** | Evaluation and error analysis | ✅ Complete | [Task 4](#task-4--evaluation-and-error-analysis) |
| **5** | Model serialisation and inference | ✅ Complete | [Task 5](#task-5--model-serialisation-and-inference) |
| **6** | README and reproducibility | ✅ Complete | [Task 6](#task-6--readme-and-reproducibility) |
| — | Special reasoning question | ✅ Complete | [Special question](#special-reasoning-question) |
| — | FastAPI `/predict` endpoint | ✅ Complete | [REST API](#rest-api) |
| — | Submission deliverables | ✅ Complete | [Deliverables](#submission-deliverables) |

### 1.2 Mandatory conditions

| Condition | How it is met |
|---|---|
| **Environment**<br>Python 3.10+, open-source libraries, no GPU | Python 3.12 with scikit-learn, pandas, SciPy and FastAPI. Runs on a CPU in about 16 s.<br>📄 [`requirements.txt`](requirements.txt) |
| **Data split**<br>80/20, stratified, `random_state=42`; test data for final evaluation only | Split once in `data.split_dataset()`. The test set is scored only after the model is selected.<br>📄 [`data.py`](src/wine_classifier/data.py) · 🧪 `test_split_is_80_20_stratified_and_deterministic` |
| **Validation**<br>5-fold stratified CV on training data; preprocessing kept inside CV | `StratifiedKFold(5, shuffle=True, random_state=42)`. The scaler is a `Pipeline` step, refitted in every fold.<br>📄 [`evaluation.py`](src/wine_classifier/evaluation.py) · 🧪 `test_scaler_is_fit_on_training_fold_only` |
| **Integrity**<br>Cite external work; disclose AI assistance | Sources cited in the report; disclosure in [§14](#14-ai-assistance-disclosure).<br>📄 [Report references](docs/REPORT.md#references) |

### 1.3 Task-by-task compliance

---

#### Task 1 · Data exploration

> **Goal:** understand the data before modelling: its size, quality, balance, distributions and which features separate the cultivars.

| Requirement | How it is addressed |
|---|---|
| **1.1** Load the data; show the first 10 rows, the size and the target names | 178 samples × 13 features; targets `class_0`, `class_1`, `class_2`; first 10 rows printed.<br>📄 [Notebook](notebooks/01_exploration_and_results.ipynb) · [`eda_summary.json`](artifacts/metrics/eda_summary.json) · [Report §2.3](docs/REPORT.md#23-first-rows-task-11) |
| **1.2** Check missing values, duplicates and class balance | 0 missing values, 0 duplicate rows or feature vectors; classes 59 / 71 / 48 (max/min ratio 1.48, mild).<br>📊 [Fig. 1](artifacts/figures/01_class_balance.png) · 📄 [Report §3.1](docs/REPORT.md#31-data-quality-task-12) |
| **1.3** Plot three feature distributions and a correlation heatmap | Class-conditional histograms with KDEs for proline, flavanoids and colour intensity; annotated Pearson heatmap.<br>📊 [Fig. 2](artifacts/figures/02_feature_distributions.png) · [Fig. 3](artifacts/figures/03_correlation_heatmap.png) |
| **1.4** Identify discriminating features; explain two observations | ANOVA F, Kruskal–Wallis H and η² for all 13 features (training split only) and PCA. Observations: (1) the discriminators are complementary; (2) the phenolics are collinear and scales differ about 2,500-fold.<br>📊 [Fig. 5](artifacts/figures/05_discriminative_power.png) · [Fig. 6](artifacts/figures/06_pca_projection.png) · 📄 [Report §3.7](docs/REPORT.md#37-two-written-observations-task-14) |

---

#### Task 2 · Preprocessing and split

> **Goal:** prepare the data so that no information from validation or test data leaks into training.

| Requirement | How it is addressed |
|---|---|
| **2.1** 80/20 stratified split with `random_state=42` | 142 training samples (47 / 57 / 38) and 36 test samples (12 / 14 / 10); deterministic.<br>📄 `data.split_dataset()` · 🧪 unit test |
| **2.2** Standardise inside a `Pipeline`; justify why KNN is scale-sensitive | Every model is `Pipeline([StandardScaler, classifier])`. KNN uses Euclidean distance, and in raw units proline supplies 99.7 % of it.<br>📄 `models.build_pipeline()` · [Report §4.3](docs/REPORT.md#43-why-knn-is-scale-sensitive-task-22-justification) |
| **2.3** Learn transforms from training folds only | The scaler is refitted in each CV fold; a test checks its mean and SD equal that fold's statistics.<br>🧪 `test_scaler_is_fit_on_training_fold_only` |

---

#### Task 3 · Model development and cross-validation

> **Goal:** compare a baseline with logistic regression and KNN under one fair, repeatable validation protocol.

| Requirement | How it is addressed |
|---|---|
| **3.1** Train the baseline and both classifiers | `DummyClassifier(most_frequent)`, `LogisticRegression` and `KNeighborsClassifier`.<br>📄 `models.candidate_models()` |
| **3.2** Evaluate at least two `n_neighbors` values | Eight values, k ∈ {1, 3, 5, 7, 9, 11, 15, 21}, each also without scaling to measure its effect.<br>📊 [Fig. 7](artifacts/figures/07_knn_k_and_scaling.png) |
| **3.3** 5-fold `StratifiedKFold(shuffle=True, random_state=42)`; compare scores | All 18 configurations on identical folds; mean ± SD of six metrics; nested CV, repeated CV and paired Wilcoxon tests.<br>📊 [Fig. 8](artifacts/figures/08_cv_model_comparison.png) · 📄 [`cv_results.csv`](artifacts/metrics/cv_results.csv) |

---

#### Task 4 · Evaluation and error analysis

> **Goal:** measure performance honestly on held-out data, explain the metrics and their uncertainty, and justify the final model.

| Requirement | How it is addressed |
|---|---|
| **4.1** Accuracy, per-class precision and recall, macro-F1, labelled 3 × 3 confusion matrix | Accuracy 0.972, macro-F1 0.971, per-class precision/recall/F1 and the confusion matrix, plus balanced accuracy, log-loss, ROC-AUC and 95 % intervals.<br>📊 [Fig. 9](artifacts/figures/09_confusion_matrix.png) · 📄 [`test_metrics.json`](artifacts/metrics/test_metrics.json) |
| **4.2** Explain macro-F1 versus accuracy | Macro-F1 weights every class equally; accuracy weights by class size. The baseline shows the gap: 0.389 accuracy but 0.187 macro-F1.<br>📄 [Report §6.1](docs/REPORT.md#61-macro-f1-versus-accuracy-task-42) |
| **4.3** Discuss uncertainty from the small data set | Wilson and bootstrap intervals, 2.8-point granularity, fold variance, selection optimism and statistical power.<br>📄 [Report §6.2](docs/REPORT.md#62-uncertainty-from-the-small-data-set-task-43) |
| **4.4** Select the best model using held-out results and CV | Logistic regression selected on CV and confirmed on the test set; a one-sample test difference is not used to re-rank.<br>📄 [§6.3](#63-why-logistic-regression-is-selected) · [Report §5](docs/REPORT.md#5-results) |
| **Error analysis** | Every test and CV error explained with probabilities, nearest neighbours, atypical features and logit drivers.<br>📄 [§8](#8-error-analysis) · [Report §7](docs/REPORT.md#7-error-analysis) |

---

#### Task 5 · Model serialisation and inference

> **Goal:** ship the exact evaluated pipeline with a safe, validated way to make predictions.

| Requirement | How it is addressed |
|---|---|
| **5.1** Save the full inference pipeline with joblib | Scaler and classifier saved together in `model.joblib` (about 2 KB) with a JSON model card; also exported to verified `.safetensors` and `.onnx`.<br>📄 [`model.joblib`](artifacts/model.joblib) · [`model_card.json`](artifacts/model_card.json) |
| **5.2** `predict.py` accepts 13 ordered numeric values | Positional values, `--json` (a list or a name-to-value object) or `--csv` batches.<br>📄 [`predict.py`](predict.py) |
| **5.3** Return the cultivar ID and probabilities; validate shape and types | Text or JSON output. Rejects a wrong count and non-numeric, boolean, NaN, infinite or negative values (exit code 2); warns on out-of-range units.<br>📄 `inference.validate_features()` · 🧪 17 tests |

---

#### Task 6 · README and reproducibility

> **Goal:** let anyone install, train and predict from this README alone.

| Requirement | How it is addressed |
|---|---|
| **6.1** System requirements and installation | Requirements table and step-by-step setup for Windows, macOS and Linux.<br>📄 [§3 Getting started](#3-getting-started) |
| **6.2** Exact commands to train and predict | `python train.py` and `python predict.py …`, with sample output.<br>📄 [§4 Usage](#4-usage) |
| **6.3** Data source, CV results, final metrics, decisions and limitations | 📄 [§6 Results](#6-results) · [§10 Decisions](#10-engineering-decisions) · [§11 Limitations](#11-limitations) · [§12 Reproducibility](#12-testing-and-reproducibility) |

---

#### Special reasoning question

| Question | How it is addressed |
|---|---|
| How might the predicted class change if colour intensity is recorded on a very different scale? | A controlled experiment with two scenarios (consistent rescaling, and a units mismatch at prediction time) and a written answer.<br>📄 [§7](#7-special-reasoning-question) · [Report §8](docs/REPORT.md#8-special-reasoning-question-colour-intensity-on-a-very-different-scale) |

#### REST API

| Requirement | How it is addressed |
|---|---|
| A working FastAPI `/predict` endpoint | `POST /predict` and `/predict/batch`, metadata endpoints, Swagger UI and a web dashboard.<br>📄 [§4.4 REST API](#44-rest-api) |

#### Submission deliverables

| Deliverable | Location |
|---|---|
| Training code | [`train.py`](train.py) and the [`src/wine_classifier/`](src/wine_classifier) package |
| Prediction script | [`predict.py`](predict.py) |
| Serialised pipeline | [`artifacts/model.joblib`](artifacts/model.joblib) (+ `.safetensors`, `.onnx`) |
| Figures and metrics | [`artifacts/figures/`](artifacts/figures) (12 figures) · [`artifacts/metrics/`](artifacts/metrics) |
| Dependencies | [`requirements.txt`](requirements.txt) |
| Documentation | This README · [technical report](docs/REPORT.md) ([PDF](docs/REPORT.pdf)) · [notebook](notebooks/01_exploration_and_results.ipynb) |
| Example inputs | [`examples/`](examples) (7 files) |

---

## 2. Research overview

The research map summarises the eight strands of the study and the key result of each.

<p align="center"><img src="docs/images/mindmap.svg" alt="Research map: data, exploration, preprocessing, models, validation, evaluation, scaling study and deployment" width="100%"></p>

The evaluation protocol keeps every modelling decision inside the training data. The test set is opened exactly once.

<p align="center"><img src="docs/images/protocol.svg" alt="Leakage-safe evaluation protocol: one stratified split, five stratified folds with the scaler fitted on training folds, then refit and test once" width="100%"></p>

The system architecture shows how one fitted pipeline flows from training to every interface.

<p align="center"><img src="docs/images/architecture.svg" alt="System architecture: data, core package, artifacts, interfaces and quality gates" width="100%"></p>

---

## 3. Getting started

### 3.1 System requirements

| Component | Requirement |
|---|---|
| Python | **3.12** or later (developed and tested on 3.12.10; the assessment's minimum is 3.10) |
| Operating system | Windows, macOS or Linux |
| Hardware | Any modern CPU and about 500 MB of disk space for the virtual environment. No GPU |
| Tools | `git`. Docker is optional |

### 3.2 Installation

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
<summary><b>macOS and Linux</b></summary>

```bash
git clone https://github.com/SahajIVVIX-1/wine-cultivar-classifier.git
cd wine-cultivar-classifier
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

</details>

`requirements.txt` pins every runtime dependency and installs the `wine_classifier` package in editable mode.
For tests, linting and the notebook, install `requirements-dev.txt` instead.

### 3.3 Quick start

```bash
python train.py                                            # run the full experiment and save the model
python predict.py --json examples/sample_cultivar_0.json   # predict one wine
uvicorn api.main:app                                       # API and dashboard at http://127.0.0.1:8000
```

---

## 4. Usage

### 4.1 Training

```bash
python train.py            # full run with progress output
python train.py --quiet    # warnings only
```

One run performs the EDA, cross-validates all 18 configurations, selects the model, runs the nested and repeated CV, evaluates the
test set, explains the errors, runs the scaling experiment and writes:

| Output | Contents |
|---|---|
| `artifacts/model.joblib` | The selected pipeline (`StandardScaler → LogisticRegression`) |
| `artifacts/model_card.json` | Feature order, training ranges, parameters, metrics and library versions |
| `artifacts/metrics/RESULTS.md` | Every result table, generated automatically |
| `artifacts/metrics/*.json`, `*.csv` | EDA summary, CV summary and per-fold scores, test metrics, nested and repeated CV, error analysis, scaling study |
| `artifacts/figures/*.png` | 12 figures |
| `examples/` | Real held-out samples in every input format, including the misclassified one |

### 4.2 Prediction

The 13 values must follow the `load_wine()` feature order (print it with `python predict.py --list-features`):

| # | Feature | # | Feature | # | Feature |
|---|---|---|---|---|---|
| 1 | `alcohol` | 6 | `total_phenols` | 11 | `hue` |
| 2 | `malic_acid` | 7 | `flavanoids` | 12 | `od280/od315_of_diluted_wines` |
| 3 | `ash` | 8 | `nonflavanoid_phenols` | 13 | `proline` |
| 4 | `alcalinity_of_ash` | 9 | `proanthocyanins` | | |
| 5 | `magnesium` | 10 | `color_intensity` | | |

```bash
# 13 positional values
python predict.py 14.1 2.16 2.3 18 105 2.95 3.32 0.22 2.38 5.75 1.25 3.17 1510

# a JSON file holding a list of 13 numbers or a {feature_name: value} object
python predict.py --json examples/sample_cultivar_2.json

# a CSV batch with a header row
python predict.py --csv examples/batch_example.csv

# machine-readable output
python predict.py --json examples/sample_cultivar_0.json --format json
```

Text output:

```text
Predicted cultivar: 0  (Cultivar 0, confidence 100.0%)
Class probabilities:
  cultivar 0:  0.9997  ##############################  <- predicted
  cultivar 1:  0.0003
  cultivar 2:  0.0000
```

JSON output:

```json
{
  "cultivar_id": 0,
  "cultivar_label": "Cultivar 0",
  "probabilities": {"0": 0.999671, "1": 0.000307, "2": 2.3e-05},
  "confidence": 0.999671,
  "warnings": []
}
```

**Input validation.** Exactly 13 values are required. Each must be numeric, finite and non-negative, and booleans and `null` are rejected.
A value far outside the training range is accepted but returned with a **units warning** (see [§7](#7-special-reasoning-question)).

| Exit code | Meaning |
|---|---|
| `0` | Success |
| `2` | Invalid input. The message names the failing value |
| `3` | Model file not found. Run `python train.py` |

### 4.3 Portable model formats

Besides `model.joblib`, the trained model is exported in two formats that do not require scikit-learn or pickle.
`python scripts/export_model.py` writes both and checks them against the original pipeline on all 178 samples
(identical predicted classes; probability differences of 0 for safetensors and under 1 × 10⁻⁶ for ONNX).

| File | Format | Use |
|---|---|---|
| `artifacts/model.safetensors` | Named tensors: `scaler.mean`, `scaler.scale`, `classifier.coef`, `classifier.intercept`, `classifier.classes`, with feature order and class labels in the metadata | Safe to load from any source. Inference is a few lines of NumPy (below) |
| `artifacts/model.onnx` | ONNX graph of the full pipeline (opset 17), input `float32[N, 13]` | ONNX Runtime in Python, C++, C#, Java or JavaScript |

```python
import numpy as np
from safetensors.numpy import load_file

t = load_file("artifacts/model.safetensors")
x = np.array([[13.2, 1.78, 2.14, 11.2, 100, 2.65, 2.76, 0.26, 1.28, 4.38, 1.05, 3.40, 1050]])
logits = ((x - t["scaler.mean"]) / t["scaler.scale"]) @ t["classifier.coef"].T + t["classifier.intercept"]
p = np.exp(logits - logits.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
print(t["classifier.classes"][p.argmax(1)], p.round(3))
```

```python
import numpy as np, onnxruntime as ort

sess = ort.InferenceSession("artifacts/model.onnx")
label, proba = sess.run(None, {sess.get_inputs()[0].name: x.astype(np.float32)})
```

### 4.4 REST API

```bash
uvicorn api.main:app --reload
```

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/predict` | Predict one sample, given as a JSON object keyed by feature name |
| `POST` | `/predict/batch` | Predict 1 to 1,000 samples |
| `GET` | `/health` | Service status and whether the model is loaded |
| `GET` | `/model` | Model card |
| `GET` | `/features` | Feature order, labels and training ranges |
| `GET` | `/metrics` | All experiment results |
| `GET` | `/examples` | Real held-out samples for each cultivar |
| `GET` | `/docs` | Interactive Swagger documentation |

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

Requests are validated with Pydantic. A missing, extra, negative, non-finite or non-numeric field returns **HTTP 422** with a message naming the field.

### 4.5 Web dashboard

With the API running, open **http://127.0.0.1:8000**. The single-page dashboard (plain HTML, CSS and JavaScript, light and dark
themes, keyboard accessible) provides live prediction with probability bars and warnings, one-click loading of real test samples,
CV and test results with an interactive confusion matrix, and the exploration, scaling and error-analysis findings.

<details>
<summary><b>Dashboard screenshot</b></summary>
<p align="center"><img src="docs/images/dashboard.png" alt="Web dashboard of the wine cultivar classifier" width="860"></p>
</details>

### 4.6 Docker

```bash
docker build -t wine-classifier .
docker run --rm -p 8000:8000 wine-classifier    # trains during the build, serves on port 8000
```

The image is based on `python:3.12-slim` and runs as a non-root user.

### 4.7 Make targets

| Command | Action |
|---|---|
| `make install` | Install runtime and development dependencies |
| `make train` | Run the full experiment |
| `make export` | Export the model to `.safetensors` and `.onnx`, verified against the original |
| `make predict` | Predict the bundled example |
| `make serve` | Start the API and dashboard |
| `make test` | Run the test suite |
| `make lint` | Run Ruff |
| `make notebook` | Regenerate the executed notebook |
| `make all` | Train, test and lint |

---

## 5. Methodology

1. **Leakage-safe preprocessing.** Each model is `Pipeline([StandardScaler(), estimator])`. Cross-validation refits the whole pipeline
   on each training fold, so the scaling statistics never see validation or test data. A unit test asserts this.
2. **Why scaling matters for KNN.** Euclidean distance sums squared differences in raw units. Proline (278 to 1,680 mg/L) supplies a
   median **99.7 %** of the squared distance between two wines, so unscaled KNN is effectively a proline-only classifier.
   Standardisation gives every feature unit variance and lets all 13 contribute.
3. **Candidates.** A majority-class baseline, multinomial logistic regression (L2, C = 1), and KNN for eight values of k, each also
   without scaling to isolate the effect of scaling.
4. **Selection rule, fixed in advance.** The highest mean CV macro-F1, with ties broken by the lower SD and then by the simpler model.
   Macro-F1 weights the three cultivars equally despite the 59 / 71 / 48 imbalance.
5. **Robustness checks.** Nested CV for selection optimism, 20 × 5-fold repeated CV for shuffle variance, Wilcoxon signed-rank tests on
   paired folds, Wilson and bootstrap intervals on the test set.
6. **Error analysis.** For each error: probabilities, nearest neighbours, the features most atypical for the true class, and the logit
   terms that drove the decision.

The full derivations, formulas and discussion are in the **[technical report](docs/REPORT.md#4-methodology-tasks-2-and-3)**.

---

## 6. Results

### 6.1 Cross-validation (142 training samples, 5 folds, mean ± SD)

| Model | Accuracy | Balanced accuracy | Macro-F1 |
|---|---|---|---|
| Baseline (most frequent) | 0.401 ± 0.011 | 0.333 | 0.191 ± 0.004 |
| **Logistic regression (selected)** | **0.979 ± 0.031** | **0.983** | **0.980 ± 0.031** |
| KNN, k = 1 | 0.923 ± 0.037 | 0.936 | 0.924 ± 0.040 |
| KNN, k = 3 | 0.937 ± 0.028 | 0.948 | 0.939 ± 0.030 |
| KNN, k = 5 | 0.951 ± 0.039 | 0.959 | 0.951 ± 0.041 |
| KNN, k = 7 | 0.958 ± 0.045 | 0.965 | 0.958 ± 0.046 |
| KNN, k = 15 | 0.958 ± 0.038 | 0.965 | 0.959 ± 0.039 |
| KNN, k = 5, **unscaled** | 0.705 ± 0.043 | 0.695 | 0.685 ± 0.038 |

All 18 configurations are listed in [`RESULTS.md`](artifacts/metrics/RESULTS.md).

| Robustness check | Logistic regression | KNN |
|---|---|---|
| Nested CV (hyper-parameter tuned inside each fold) | **0.979 ± 0.019** | 0.951 ± 0.041 |
| Repeated CV, 20 × 5 folds | **0.984** | 0.967 (k = 15) |

<p align="center">
<img src="artifacts/figures/07_knn_k_and_scaling.png" width="430" alt="KNN macro-F1 against k, with and without scaling">
<img src="artifacts/figures/08_cv_model_comparison.png" width="430" alt="Per-fold macro-F1 of every candidate">
</p>

### 6.2 Held-out test set (n = 36, used once)

| Metric | Value | 95 % interval |
|---|---|---|
| Accuracy | **0.972** (35 / 36) | Wilson 0.858–0.995 |
| Macro-F1 | **0.971** | Bootstrap 0.893–1.000 |
| Balanced accuracy | 0.967 | |
| Log-loss | 0.074 | |
| ROC-AUC (one-vs-rest, macro) | 1.000 | |

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Cultivar 0 | 1.000 | 1.000 | 1.000 | 12 |
| Cultivar 1 | 0.933 | 1.000 | 0.966 | 14 |
| Cultivar 2 | 1.000 | 0.900 | 0.947 | 10 |
| **Macro average** | **0.978** | **0.967** | **0.971** | 36 |

<p align="center"><img src="artifacts/figures/09_confusion_matrix.png" width="720" alt="Labelled confusion matrix of the selected model on the test set"></p>

### 6.3 Why logistic regression is selected

KNN with k ≥ 7 classifies all 36 test wines correctly, one more than logistic regression. The selection nevertheless stays with
logistic regression:

* **A one-sample difference is not evidence.** It is 2.8 percentage points, inside a test interval about 14 points wide.
* **All cross-validation evidence agrees.** Standard, nested and repeated CV, on four times as many samples, rank logistic regression first.
* **Re-ranking on the test set would leak.** It would turn the test set into a validation set and bias the reported score.
* **Better probabilities.** Logistic regression has the lowest test log-loss (0.074), and its only error is a low-confidence prediction.

### 6.4 Exploratory findings

* **The discriminators complement each other.** Flavanoids order all three cultivars (η² = 0.76). Proline isolates cultivar 0, and colour
  intensity isolates cultivar 1. No single feature separates every pair, but together they do.
* **Collinearity and scale.** The phenolic features are strongly correlated (flavanoids and total phenols, r = 0.87), and feature standard
  deviations differ by a factor of about 2,500. Both findings motivate standardisation.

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

---

## 7. Special reasoning question

> *How might the predicted class change if colour intensity is recorded on a very different scale from the other attributes?*

<p align="center"><img src="artifacts/figures/12_scale_sensitivity.png" width="860" alt="Colour-intensity scaling experiment"></p>

| Colour intensity × | KNN without scaling: accuracy (predictions changed) | Standardised pipeline (changed) | Deployed model, units changed only at inference: accuracy (changed) |
|---|---|---|---|
| 0.001 | 0.778 (1) | 0.972 (0) | 0.778 (7) |
| 1 | 0.806 (0) | 0.972 (0) | 0.972 (0) |
| 10 | 0.944 (5) | 0.972 (0) | **0.278 (27)** |
| 1000 | 0.806 (12) | 0.972 (0) | **0.278 (27)** |

* **Without scaling**, the distance is dominated by the feature with the largest units. At × 1000, colour intensity's share of the squared
  distance rises from 0.004 % to **97.7 %**, so neighbours, and with them predictions, are chosen by colour intensity alone. Up to 12 of
  36 predictions change. At small factors the feature simply disappears from the distance.
* **With the scaler inside the pipeline**, a consistent change of units changes **no** predictions, because z-scores do not depend on units.
* **A mismatch between training and serving is still destructive.** A model trained on the documented units that receives colour intensity
  × 10 predicts every wine as cultivar 2, the high-colour cultivar, and its accuracy falls to **27.8 %**. Scaling cannot correct a units
  error, so `predict.py` and the API attach a warning to any input far outside the training range.

The complete analysis is in [Report §8](docs/REPORT.md#8-special-reasoning-question-colour-intensity-on-a-very-different-scale).

---

## 8. Error analysis

The selected model makes **one** test error and **three** out-of-fold CV errors (97.9 % out-of-fold accuracy).

**Test sample #134 (true cultivar 2, predicted cultivar 1, P = 0.007 / 0.540 / 0.453).** Its phenolic profile (flavanoids 0.58, hue 0.75,
OD280/OD315 1.51) is typical of cultivar 2. Its malic acid (z = −2.2), alcalinity of ash (z = −1.8) and magnesium (z = −1.3) are typical
of cultivar 1. The margin between the top two classes is only 0.09, and three of its five nearest neighbours are cultivar 2. It is a
boundary sample, and its low confidence would flag it for review. To reproduce it:

```bash
python predict.py --json examples/misclassified_test_sample_134.json
```

All three CV errors are true cultivar-1 wines, the class that lies between the other two. Each has at least one feature more than 1.7 SD
from its class mean, and none was predicted with a probability above 0.66. See [Report §7](docs/REPORT.md#7-error-analysis).

---

## 9. Project structure

```text
wine-cultivar-classifier/
├── train.py                    Entry point: run the full experiment and write artifacts/
├── predict.py                  Entry point: command-line inference with validation
├── src/wine_classifier/        Installable, tested package
│   ├── config.py               Seeds, split, folds, k grid, feature order, paths
│   ├── data.py                 load_wine() and the fixed stratified split
│   ├── eda.py                  Task 1: summaries, statistical ranking, EDA figures
│   ├── models.py               Pipeline factory: baseline, logistic regression, KNN, unscaled ablation
│   ├── evaluation.py           Tasks 3–4: CV, selection, nested and repeated CV, intervals, error analysis
│   ├── scaling.py              Special question: colour-intensity unit experiments
│   ├── inference.py            Task 5: loading, validation, range warnings, prediction
│   ├── training.py             Orchestration and artifact writing
│   └── viz.py                  Shared colour-blind-safe figure style
├── api/                        FastAPI service and dashboard
│   ├── main.py                 Endpoints
│   ├── schemas.py              Pydantic request and response models
│   └── static/                 Dashboard (HTML, CSS, JavaScript)
├── artifacts/
│   ├── model.joblib            Serialised selected pipeline (scikit-learn)
│   ├── model.safetensors       The same parameters as named tensors (no pickle)
│   ├── model.onnx              The same pipeline as an ONNX graph
│   ├── model_card.json         Model metadata
│   ├── figures/                12 figures
│   └── metrics/                RESULTS.md and JSON/CSV results
├── examples/                   Example inputs (JSON, CSV, TXT), including the misclassified sample
├── notebooks/                  Executed walkthrough of the EDA and results
├── docs/
│   ├── REPORT.md, REPORT.pdf   Technical report
│   └── images/                 README diagrams and dashboard screenshot
├── scripts/                    Notebook and PDF builders
├── tests/                      34 pytest cases
├── Dockerfile, Makefile, pyproject.toml
├── requirements.txt, requirements-dev.txt
├── SECURITY.md
└── LICENSE
```

---

## 10. Engineering decisions

| Decision | Rationale |
|---|---|
| One `Pipeline` from cross-validation to serving | The evaluated object is the served object. Scaling cannot be skipped or fitted on the wrong data |
| Macro-F1 as the selection metric | It weights the three imbalanced classes equally |
| Select on CV, confirm on the test set | 142 CV samples carry more evidence than 36 test samples, and selecting on the test set would bias the estimate |
| Nested and repeated CV | Measures selection optimism and shuffle variance instead of assuming them away |
| Final model fitted on the 142 training rows | The reported test metrics describe exactly the shipped model |
| `config.py` as the single source of truth | Seeds, split, folds and feature order cannot drift between training, CLI, API and tests |
| Range warnings at inference | The scaling study shows that a units mismatch at serving time silently breaks predictions |
| Generated `RESULTS.md` | Documented numbers come from the run, not from manual copying |

---

## 11. Limitations

* **Small sample.** The test intervals are about 14 points wide, so differences of one or two test samples carry no weight.
* **Narrow provenance.** One region, one historical study and one laboratory. Behaviour on other vintages or instruments is untested, and
  the range check detects only gross shifts.
* **Restricted model set.** As specified, only a baseline, KNN and logistic regression were compared.
* **No formal calibration.** 36 test samples are too few for a reliable calibration curve.
* **Pickle compatibility.** `model.joblib` should be loaded with the scikit-learn version recorded in the model card. Regenerate it with
  `python train.py` in any other environment, and load only model files from trusted sources ([SECURITY.md](SECURITY.md)).

---

## 12. Testing and reproducibility

```bash
pip install -r requirements-dev.txt
pytest -q                               # 34 passed
ruff check . && ruff format --check .
```

| Test module | Coverage |
|---|---|
| `test_data_and_pipeline.py` (9) | Data shape and order, deterministic stratified split, CV protocol, no scaler leakage, unit invariance, beating the baseline, selection rule |
| `test_inference.py` (17) | Accepted and rejected inputs, probabilities, range warnings, CLI output, shipped examples, exit codes, CSV batches |
| `test_api.py` (8) | Health, prediction, HTTP 422 validation, batch and metadata endpoints, warnings |

* **Determinism.** The split, CV shuffle, repeated CV, model and bootstrap are seeded (`random_state=42`). Every run reproduces the same metrics.
* **Pinned environment.** Python 3.12.10 with scikit-learn 1.9.1, NumPy 2.5.5, pandas 3.1.2 and SciPy 1.18.1. Versions are recorded in the model card.
* **Data source.** UCI Wine, loaded with [`sklearn.datasets.load_wine`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html).
  It is bundled with scikit-learn, so no download is needed. Original: [UCI ML Repository, data set 109](https://archive.ics.uci.edu/dataset/109/wine), CC BY 4.0.

---

## 13. Documentation

| Document | Contents |
|---|---|
| [Technical report](docs/REPORT.md) ([PDF](docs/REPORT.pdf)) | Research-paper style write-up: 15 sections, 12 figures and 7 appendices, covering every number and decision |
| [Notebook](notebooks/01_exploration_and_results.ipynb) | Executed walkthrough of the EDA and results |
| [Results tables](artifacts/metrics/RESULTS.md) | Every result table, generated by the training run |
| [Model card](artifacts/model_card.json) | Pipeline, parameters, feature ranges, metrics and versions |
| [Security policy](SECURITY.md) | Scope, private vulnerability reporting and safe-use notes |

---

## 14. AI assistance disclosure

As the assessment requires: this project was developed with substantial help from an AI coding assistant (Anthropic's Claude), used to
scaffold code, build the dashboard and draft documentation. The author reviewed every design decision, result and explanation, and can
explain and defend every part of the solution. All metrics come from running the code in this repository.

---

## 15. References and licence

1. Aeberhard, S., & Forina, M. (1991). *Wine* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5PC7J
2. Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
3. Cawley, G. C., & Talbot, N. L. C. (2010). On over-fitting in model selection and subsequent selection bias in performance evaluation. *Journal of Machine Learning Research*, 11, 2079–2107.
4. scikit-learn developers. [Common pitfalls and recommended practices](https://scikit-learn.org/stable/common_pitfalls.html).

The full reference list is in the [technical report](docs/REPORT.md#references).

Released under the [MIT License](LICENSE). © 2026 SahajS.
