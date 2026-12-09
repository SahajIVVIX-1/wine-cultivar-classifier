# Scale-Aware Multiclass Classification of Wine Cultivars: A Leakage-Safe Comparison of k-Nearest Neighbours and Logistic Regression

**Technical report · AI/ML Engineer assessment, Set B**<br>
**Author:** SahajS · **Date:** December 2026 · **Code:** this repository (`python train.py` regenerates every number below)

---

## Abstract

We study the recognition of three Italian wine cultivars from 13 chemical measurements (UCI Wine,
n = 178) with emphasis on two questions: how to evaluate a small, mildly imbalanced multiclass problem
defensibly, and how feature scaling governs a distance-based classifier. All preprocessing is placed
inside a scikit-learn `Pipeline`, so standardisation statistics are re-estimated inside every
cross-validation training fold and the 36-sample held-out test set is used exactly once. Under
5-fold stratified cross-validation on the 142 training samples, standardised k-nearest neighbours (KNN)
reaches a macro-F1 of 0.924–0.959 across k ∈ {1,…,21}, versus 0.674–0.747 without scaling. Logistic
regression reaches **0.980 ± 0.031** and is selected. Nested CV (0.979) and 20× repeated CV (0.984) confirm
the choice. On the held-out set the selected model attains **97.2 % accuracy** (35/36; Wilson 95 % CI
85.8–99.5 %) and **macro-F1 0.971** (bootstrap 95 % CI 0.893–1.000), with log-loss 0.074 and a macro
one-vs-rest ROC-AUC of 1.000. A controlled experiment answers the assessment's reasoning question.
Recording colour intensity in different units changes up to a third of unscaled-KNN predictions, has
no effect on the standardised pipeline when applied consistently, and collapses the deployed model to
27.8 % accuracy when the units differ only at inference time. Input-range validation is therefore part
of the serving layer.

**Keywords:** multiclass classification, feature scaling, k-nearest neighbours, cross-validation, data leakage, model evaluation.

---

## 1. Introduction

The task is to assign a wine to one of three cultivars (`class_0`, `class_1`, `class_2`) from chemical
analyses. The data set is small (178 samples) and clean, so almost any reasonable model scores highly.
The engineering question is therefore not *"how high can accuracy go?"* but:

1. Is the estimate of performance **free of leakage** and **honest about its uncertainty**?
2. Do we understand **why** a distance-based model behaves as it does, in particular its dependence on feature scale?
3. Is the resulting model **packaged** so that the exact object evaluated is the object served, with inputs validated?

Contributions of this work:

* A single `Pipeline` (`StandardScaler → classifier`) used for CV, testing, the CLI and the HTTP API.
* A comparison of a majority-class baseline, logistic regression and eight KNN configurations on identical folds,
  supplemented by nested CV, repeated CV and paired fold tests.
* A two-scenario study separating *consistent* unit changes, which standardisation fixes, from *train/serve unit
  mismatch*, which it does not.
* Per-error explanations (probabilities, nearest neighbours, atypical features, logit drivers) for every
  misclassification in CV and test.

## 2. Data

| Property | Value |
|---|---|
| Source | UCI Machine Learning Repository, *Wine* (Forina et al.), loaded with `sklearn.datasets.load_wine()` |
| Samples / features / classes | 178 / 13 continuous / 3 |
| Class counts | cultivar 0: 59 (33.1 %), cultivar 1: 71 (39.9 %), cultivar 2: 48 (27.0 %) |
| Missing values / duplicate rows | 0 / 0 |
| Split | 80 / 20 stratified, `random_state=42` → 142 train (47/57/38), 36 test (12/14/10) |

The 13 features, in the canonical order the model expects, are: alcohol, malic acid, ash, alcalinity of ash,
magnesium, total phenols, flavanoids, non-flavanoid phenols, proanthocyanins, colour intensity, hue,
OD280/OD315 of diluted wines, and proline.

## 3. Exploratory data analysis (Task 1)

**Data quality.** All features are `float64`. There are no missing values and no duplicated rows or feature
vectors. The largest-to-smallest class ratio is 1.48. That is mild imbalance: resampling is not justified, but
the split and CV are stratified and selection uses macro-F1.

**Scale.** Raw feature scales differ by orders of magnitude (Fig. 4). Proline ranges from 278 to 1,680, while
non-flavanoid phenols range from 0.13 to 0.66. The ratio of the largest to the smallest standard deviation is about **2,530**.

**Distributions** (Fig. 2) and **univariate separation** (Fig. 5, training split only):

| Rank | Feature | ANOVA F | η² | Class means (0 / 1 / 2) |
|---|---|---|---|---|
| 1 | Flavanoids | 224.8 | 0.764 | 2.98 / 2.08 / 0.78 |
| 2 | Proline | 161.5 | 0.699 | 1116 / 520 / 630 |
| 3 | OD280/OD315 | 144.8 | 0.676 | 3.16 / 2.79 / 1.68 |
| 4 | Colour intensity | 103.9 | 0.599 | 5.53 / 3.09 / 7.40 |
| 5 | Alcohol | 98.5 | 0.586 | 13.75 / 12.28 / 13.15 |

Class means are over the full data set. η² is the share of a feature's variance explained by cultivar.
Kruskal–Wallis tests are significant for all 13 features (p < 10⁻⁴), so the conclusions do not hinge on normality.

<p align="center"><img src="../artifacts/figures/02_feature_distributions.png" width="900" alt="Feature distributions"><br><em>Figure 2. Class-conditional distributions of proline, flavanoids and colour intensity.</em></p>

**Observation 1: complementary discriminators.** Flavanoids order all three cultivars. Proline isolates
cultivar 0 (≈ 1,116 vs 520–630). Colour intensity isolates cultivar 1 (≈ 3.1 vs 5.5–7.4). No single feature
separates every pair, but the combination does. The PCA projection of standardised training data (Fig. 6)
shows three nearly disjoint clusters in two components (35.8 % + 19.3 % of variance), which already suggests a
linear model will do well.

**Observation 2: collinear phenolics.** Flavanoids correlate strongly with total phenols (r = 0.865) and with
OD280/OD315 (r = 0.787) (Fig. 3). These features carry overlapping information. A regularised linear model
shares weight across them. A Euclidean KNN counts the shared phenolic signal roughly three times.

<p align="center"><img src="../artifacts/figures/03_correlation_heatmap.png" width="560" alt="Correlation heatmap"> <img src="../artifacts/figures/06_pca_projection.png" width="430" alt="PCA"><br><em>Figures 3 and 6. Correlation matrix, and PCA of standardised training features with the top loadings.</em></p>

## 4. Method

### 4.1 Leakage-safe preprocessing (Task 2)

Every model is a `Pipeline([("scaler", StandardScaler()), ("clf", estimator)])`. `cross_validate` clones and
refits the whole pipeline on each training fold, so each fold's mean and standard deviation come only from
that fold's training rows. The validation fold is never used for them. A unit test asserts this
(`tests/test_data_and_pipeline.py::test_scaler_is_fit_on_training_fold_only`). The final model is refit on
the 142 training samples only. The test set contributes no statistics to anything.

**Why KNN is scale-sensitive.** KNN ranks training points by Euclidean distance
d(x, x′) = √Σⱼ (xⱼ − x′ⱼ)². Each feature's contribution is proportional to the square of its units. In raw units
proline's differences are hundreds of mg/L, while hue differs by tenths. We measured that proline alone accounts for a
median **99.7 %** of the squared pairwise distance between training wines (§8). Unscaled KNN is effectively a
one-feature classifier. Standardisation (z = (x − μ)/σ) gives each feature unit variance, so all 13 measurements
can influence who counts as a neighbour. Logistic regression is not scale-*invariant* either: its L2 penalty
shrinks all coefficients equally, so scaling decides which features are penalised most. It is scaled for the
same reason.

### 4.2 Models (Task 3)

| Model | Configuration | Role |
|---|---|---|
| Baseline | `DummyClassifier(strategy="most_frequent")` | Floor any model must beat. Always predicts cultivar 1 |
| Logistic regression | multinomial, L2, C = 1, lbfgs | Parametric, linear decision boundaries, calibrated probabilities |
| KNN | k ∈ {1, 3, 5, 7, 9, 11, 15, 21}, uniform weights, Euclidean | Non-parametric, local, scale-dependent |
| KNN (ablation) | same k, **no scaler** | Measures the effect of scaling |

Odd k avoids two-way ties. With three classes, three-way ties are broken by scikit-learn's class order.

### 4.3 Evaluation protocol

* **CV:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, the same folds for every model, so comparisons are paired.
* **Metrics:** accuracy, balanced accuracy, macro precision/recall and **macro-F1 (selection criterion)**.
* **Selection rule:** highest mean CV macro-F1, ties broken by lower standard deviation, then by the simpler model.
  The rule was fixed before the test set was scored.
* **Robustness checks:** nested CV (inner 5-fold grid search over k or C), 20 × 5-fold repeated CV, and Wilcoxon signed-rank tests on fold scores.
* **Held-out test:** each candidate is refit once on all training data and scored once. Uncertainty is reported as Wilson
  intervals (accuracy) and 5,000-resample percentile bootstrap intervals (macro-F1).

## 5. Results

### 5.1 Cross-validation (training data, 5 folds)

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Baseline (most frequent) | 0.401 ± 0.011 | 0.191 ± 0.004 |
| **Logistic regression** | **0.979 ± 0.031** | **0.980 ± 0.031** |
| KNN k = 1 | 0.923 ± 0.037 | 0.924 ± 0.040 |
| KNN k = 3 | 0.937 ± 0.028 | 0.939 ± 0.030 |
| KNN k = 5 | 0.951 ± 0.039 | 0.951 ± 0.041 |
| KNN k = 7 | 0.958 ± 0.045 | 0.958 ± 0.046 |
| KNN k = 9 | 0.951 ± 0.039 | 0.951 ± 0.041 |
| KNN k = 11 | 0.958 ± 0.045 | 0.958 ± 0.046 |
| KNN k = 15 | 0.958 ± 0.038 | 0.959 ± 0.039 |
| KNN k = 21 | 0.958 ± 0.045 | 0.958 ± 0.046 |
| KNN k = 5, unscaled | 0.705 ± 0.043 | 0.685 ± 0.038 |

Mean ± sample standard deviation over 5 folds. The full table, including every unscaled k, is in `artifacts/metrics/RESULTS.md`.

<p align="center"><img src="../artifacts/figures/07_knn_k_and_scaling.png" width="560" alt="KNN k curve"> <img src="../artifacts/figures/08_cv_model_comparison.png" width="430" alt="Model comparison"><br><em>Figures 7 and 8. KNN macro-F1 against k, with and without scaling, and per-fold scores for all candidates.</em></p>

Findings:

* **Scaling is the single largest effect in the study.** It adds +0.18 macro-F1 at k = 1 and +0.26 to +0.28 at every k ≥ 3.
  Unscaled KNN is at its best with k = 1 (0.747), consistent with a proline-only distance where only the closest point is reliable.
* **Choice of k matters little once features are scaled.** For k ≥ 5 all scaled configurations lie within 0.008 of each other,
  far inside one fold standard deviation (≈ 0.04). k = 1 is worst: with no averaging, single noisy neighbours decide.
* **Logistic regression is best on average.** Against the best KNN (k = 15) it is better on 3 folds and tied on 2. The paired
  difference (Δ = 0.021) is still not significant with five folds (Wilcoxon p = 0.25).

### 5.2 Robustness of the selection

| Check | Logistic regression | KNN |
|---|---|---|
| Nested CV, tuned hyper-parameter | **0.979 ± 0.019** (C chosen: 0.01, 0.01, 0.1, 0.01, 1) | 0.951 ± 0.041 (k chosen: 7, 7, 15, 5, 15) |
| Repeated CV, 20 × 5 folds | **0.984** (repeat means 0.973–0.993) | 0.967 (k = 15; 0.951–0.980) |

Nested CV removes the optimism of reporting the CV score of a hyper-parameter chosen by that same CV. For logistic
regression the nested estimate (0.979) is within 0.001 of the plain one (0.980). For KNN, choosing the best k from the
plain table (0.959) is optimistic by about 0.008: the honest tuned-KNN estimate is 0.951, which widens the gap to logistic
regression. Repeated CV shows a single 5-fold run can move by about ±0.01 through the shuffle alone. The repeat-mean ranges
overlap, but logistic regression's mean is higher by 0.016.

### 5.3 Held-out test set (n = 36, used once)

| Model | Accuracy | Macro-F1 | Log-loss | Errors |
|---|---|---|---|---|
| Baseline | 0.389 | 0.187 | 22.03 | 22 |
| **Logistic regression (selected)** | **0.972** | **0.971** | **0.074** | **1** |
| KNN k = 1 / 3 / 5 | 0.972 | 0.972–0.974 | 0.076–1.001 | 1 |
| KNN k = 7 … 21 | 1.000 | 1.000 | 0.082–0.145 | 0 |
| KNN k = 5, unscaled | 0.806 | 0.803 | 0.440 | 7 |

<p align="center"><img src="../artifacts/figures/09_confusion_matrix.png" width="720" alt="Confusion matrix"><br><em>Figure 9. Labelled 3 × 3 confusion matrix of the selected model on the test set.</em></p>

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Cultivar 0 | 1.000 | 1.000 | 1.000 | 12 |
| Cultivar 1 | 0.933 | 1.000 | 0.966 | 14 |
| Cultivar 2 | 1.000 | 0.900 | 0.947 | 10 |
| **Macro avg.** | 0.978 | 0.967 | **0.971** | 36 |

Accuracy 0.972 (Wilson 95 % CI 0.858–0.995) · balanced accuracy 0.967 · macro-F1 0.971 (bootstrap 95 % CI 0.893–1.000) ·
log-loss 0.074 · macro OvR ROC-AUC 1.000.

### 5.4 Model selection: why logistic regression although KNN k ≥ 7 scores 36/36 on test

Several KNN configurations make zero test errors where logistic regression makes one. We still select logistic regression:

1. **The difference is one sample.** One of 36 test predictions is 2.8 percentage points. The Wilson intervals of 35/36
   (0.858–0.995) and 36/36 (0.904–1.000) overlap almost entirely. The test set cannot distinguish the models.
2. **CV has four times the evidence.** It uses 142 samples in 5 folds, plus nested and 100-fold repeated estimates, and it favours
   logistic regression every time.
3. **Choosing by test score would leak.** Picking the model that happens to do best on the test set turns the test set into
   a validation set, and its score is then no longer an unbiased estimate.
4. **Probability quality.** Logistic regression has the lowest test log-loss (0.074) and ROC-AUC 1.000. Its single error is a
   low-confidence call (§7). KNN probabilities are vote fractions with only k + 1 possible values.

The held-out results are therefore used to confirm that the CV-selected model generalises, not to re-rank models.
That is the joint use of "held-out results and cross-validation" the assessment asks for.

## 6. Discussion of metrics and uncertainty (Task 4)

**Macro-F1 versus accuracy.** Accuracy is the share of all predictions that are correct. It weights each class by its
frequency, so a model can look good while failing a small class. Macro-F1 computes F1 = 2PR/(P + R) per class and
averages the three with **equal weight**, so every cultivar counts the same regardless of size. The baseline makes the
gap obvious. Its accuracy is 0.389, because it always says "cultivar 1", the largest class. Its macro-F1 is 0.187, because
it never finds cultivars 0 or 2. For the selected model the two agree (0.972 vs 0.971). The small gap reflects the one error
falling on the smallest class (cultivar 2 recall 0.90), which macro-F1 weighs slightly more than accuracy does.

**Uncertainty on a small data set.**

* *Granularity.* With 36 test samples, accuracy can only move in steps of 2.8 points. With 10 cultivar-2 samples, that class's
  recall moves in steps of 10 points.
* *Width of intervals.* The 95 % interval for test accuracy spans about 14 points (85.8–99.5 %). Any claimed difference between
  models smaller than that is not supported by the test set.
* *Split variance.* The CV fold standard deviations (≈ 0.03–0.05) show that results depend noticeably on which samples land in
  which fold. Repeated CV quantifies this: repeat means for logistic regression range 0.973–0.993.
* *Optimism from selection.* Choosing the best of ten configurations by CV inflates the winner's score. Nested CV shows the
  inflation is negligible for logistic regression (0.979 vs 0.980) and about 0.008 for KNN. It must be checked rather than assumed.
* *External validity.* All wines come from one region and one 1980s study. Accuracy on other vintages, laboratories or
  measurement protocols is unknown (§10).

## 7. Error analysis

The selected model makes **one** test error and **three** out-of-fold CV errors (139/142 = 97.9 % OOF accuracy).
`artifacts/metrics/error_analysis.json` explains each one. `examples/misclassified_test_sample_134.json` reproduces the test error:

```bash
python predict.py --json examples/misclassified_test_sample_134.json
# Predicted cultivar: 1  (confidence 54.0%)   P = [0.007, 0.540, 0.453]   true cultivar: 2
```

**Test sample #134 (true 2 → predicted 1).** The sample's phenolic profile is typical of cultivar 2: flavanoids 0.58, hue 0.75,
OD280/OD315 1.51. But several other measurements are atypical for cultivar 2 and typical of cultivar 1. Malic acid is 1.24
(z = −2.2 relative to cultivar 2), alcalinity of ash is 17.5 (z = −1.8), magnesium is 85 (z = −1.3), and colour intensity is
5.45, below cultivar 2's mean of 7.4. In the linear model the logit difference toward cultivar 1 is driven by malic acid (+0.86),
alcohol (+0.58) and ash (+0.50). The model is visibly uncertain: P(1) = 0.540 against P(2) = 0.453, a margin of 0.09. Two of its
three nearest training neighbours in standardised space are cultivar 2. That is why KNN with k ≥ 7, which averages more local
evidence, classifies it correctly. In other words, this is a boundary sample on which a global linear boundary and a local vote
disagree. It is not a systematic failure.

**CV out-of-fold errors.** #73 (1 → 0) has extreme alcalinity of ash, proline and magnesium for cultivar 1 (z = +3.4, +3.0, +2.6),
so it looks like cultivar 0. #83 (1 → 2) has unusually high non-flavanoid phenols and colour intensity for cultivar 1
(z ≈ +2.5 each), the two features that identify cultivar 2. #68 (1 → 0) is a near tie (P = 0.46 / 0.16 / 0.39). All three errors
come from cultivar 1, the most heterogeneous class: it sits between the other two on most features (Fig. 2).

## 8. Special reasoning question: colour intensity on a very different scale

> *How might the predicted class change if colour intensity is recorded on a very different scale from the other attributes?*

**Mechanism.** For an unscaled distance model, a feature's influence grows with the square of its units. In the raw data proline
supplies a median 99.7 % of squared pairwise distance and colour intensity 0.004 %. Recording colour intensity ×1,000 (for
example in different units) raises its share to **97.7 %**. The neighbour sets then change, and so do the predicted classes,
because neighbours are now chosen by colour intensity alone. Colour intensity mainly separates cultivar 1 from the rest, so
cultivars 0 and 2 become hard to tell apart.

We tested two distinct scenarios (`src/wine_classifier/scaling.py`, Fig. 12):

| Unit factor | A. KNN raw: acc. (preds changed) | A. KNN standardised: acc. (changed) | B. Deployed model, units differ only at inference: acc. (changed) |
|---|---|---|---|
| ×0.001 | 0.778 (1) | 0.972 (0) | 0.778 (7) |
| ×0.1 | 0.778 (1) | 0.972 (0) | 0.833 (5) |
| ×1 | 0.806 (0) | 0.972 (0) | 0.972 (0) |
| ×10 | 0.944 (5) | 0.972 (0) | **0.278 (27)** |
| ×1000 | 0.806 (12) | 0.972 (0) | **0.278 (27)** |

<p align="center"><img src="../artifacts/figures/12_scale_sensitivity.png" width="900" alt="Scale sensitivity"><br><em>Figure 12. A: consistent rescaling (train and test). B: unit mismatch between training and serving.</em></p>

* **A. Consistent rescaling, no scaler.** Up to 12 of 36 predictions change. The effect is not monotone. ×10 happens to help
  (0.944), because it raises a genuinely useful feature from irrelevant to comparable with proline. ×1000 overshoots and colour
  intensity dominates. The model's behaviour is decided by an arbitrary unit choice.
* **A. Consistent rescaling, standardised pipeline.** Zero predictions change at any factor. z-scores do not depend on units,
  which a unit test checks. This is the main reason to put the scaler inside the pipeline.
* **B. Train/serve mismatch.** If the model was trained in the documented units and a sample arrives with colour intensity ×10,
  the stored μ and σ turn a normal value into an extreme z-score (about +20). Every test wine is then predicted as cultivar 2, the
  high-colour cultivar, and accuracy drops to 27.8 %. Shrinking the value (×0.001) pushes predictions toward cultivar 1, the low-colour cultivar (22 of 36), instead.
  **Standardisation cannot fix a units bug.** The defence is at the interface: `predict.py` and `/predict` attach a warning when any
  input lies more than half a training-range outside the training data (`colour_intensity = 5040` is flagged).

**Answer.** Without scaling, the prediction can change because colour intensity either disappears from the distance (small units)
or dominates it (large units), so the predicted class follows whichever wines are nearest in that single attribute. With
standardisation fitted inside the pipeline, a consistent unit change has no effect. A change that happens only at inference
time still shifts predictions toward the cultivar at the extreme of colour intensity, so inputs must be validated against the
training units.

## 9. Inference and packaging (Task 5)

* `artifacts/model.joblib` is the complete fitted pipeline (scaler + classifier, 4 KB), saved with `joblib.dump(..., compress=3)`.
  `artifacts/model_card.json` records the feature order, the training ranges used for warnings, metrics and library versions.
* `predict.py` accepts 13 positional numbers, `--json` (list or name→value object) or `--csv` (batch). It validates count,
  numeric type, finiteness and non-negativity before predicting. It returns the cultivar ID, the probabilities, the
  confidence and any range warnings, as text or JSON. Exit codes are 0 for success, 2 for invalid input and 3 for a missing model.
* `api/main.py` (bonus) is a FastAPI service with `POST /predict` and `/predict/batch`. Validation uses typed Pydantic
  schemas (missing, extra, negative, non-finite or non-numeric fields give 422). It also serves `/health`, `/model`,
  `/features`, `/metrics` and a web dashboard at `/`.
* 34 automated tests cover the split, the CV protocol, the absence of scaler leakage, scale invariance, validation edge cases,
  the CLI and the API.

## 10. Limitations and future work

* **Sample size.** Test-set estimates carry intervals about 14 points wide. Claims finer than that rest on CV, which is itself noisy at n = 142.
* **Provenance.** One region, one historical study and one laboratory. The 13 features are a reduced version of an original
  set of about 30. Distribution shift (new vintages, other instruments) is untested, and the range check catches only gross shifts.
* **Model set.** As required, only a baseline, KNN and logistic regression were compared. Tree ensembles, SVMs or LDA might match
  them but are not needed at this ceiling. Distance-weighted KNN and a Mahalanobis metric, which would reduce the double counting of
  collinear phenolics, are natural extensions.
* **Calibration.** Probabilities are reported but not formally calibrated. With n = 36 a reliability diagram would not be informative.
* **Final refit.** The served model is trained on the 142 training samples, so it matches the reported test metrics exactly. Refitting
  on all 178 samples would use about 25 % more data, but then the model would no longer have an untouched evaluation.
* **Version coupling.** A joblib pickle should be loaded with the scikit-learn version that created it (recorded in the model card).
  Re-running `python train.py`, which takes about 20 s, regenerates it for any environment.

## 11. Reproducibility

Python 3.12 · scikit-learn 1.9.1 · NumPy 2.5.5 · pandas 3.1.2 (exact pins in `requirements.txt`). All randomness is seeded
(`random_state=42` for the split, CV shuffle and model; bootstrap seeded separately). `python train.py` regenerates every table,
figure, metric file, example and the model in about 20 s on a laptop CPU. A GPU is not required.

## References

1. Forina, M., Leardi, R., Armanino, C., & Lanteri, S. (1988). *PARVUS: An extendable package of programs for data exploration, classification and correlation.* Elsevier.
2. Aeberhard, S., & Forina, M. (1991). *Wine* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5PC7J
3. Pedregosa, F. et al. (2011). Scikit-learn: Machine learning in Python. *JMLR*, 12, 2825–2830.
4. Cawley, G. C., & Talbot, N. L. C. (2010). On over-fitting in model selection and subsequent selection bias in performance evaluation. *JMLR*, 11, 2079–2107.
5. Varma, S., & Simon, R. (2006). Bias in error estimation when using cross-validation for model selection. *BMC Bioinformatics*, 7, 91.
6. Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. *JASA*, 22(158), 209–212.
7. Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: formulation, detection, and avoidance. *ACM TKDD*, 6(4).
8. scikit-learn documentation: *Common pitfalls and recommended practices (data leakage)*. https://scikit-learn.org/stable/common_pitfalls.html
