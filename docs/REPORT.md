# Scale-Aware Multiclass Classification of Wine Cultivars: A Leakage-Safe Comparison of k-Nearest Neighbours and Logistic Regression

**Technical report · Wine cultivar classification (Set B)**<br>
**Author:** SahajS · **Version:** 1.1 · **Date:** December 2026<br>
**Code and data:** this repository. `python train.py` regenerates every number, table and figure in this report in about 16 seconds.

---

## Abstract

We study the recognition of three Italian wine cultivars from 13 chemical measurements in the UCI Wine data set
(n = 178). The work has two aims. The first is to evaluate a small, mildly imbalanced multiclass problem in a way
that can be defended. The second is to show how feature scaling governs a distance-based classifier.

All preprocessing sits inside a scikit-learn `Pipeline`. The standardisation statistics are therefore re-estimated
inside every cross-validation training fold, and the 36-sample held-out test set is used exactly once. We compare a
majority-class baseline, multinomial logistic regression and k-nearest neighbours (KNN) for eight values of
k ∈ {1, 3, 5, 7, 9, 11, 15, 21}, each with and without scaling. All candidates use the same five stratified folds.

Under 5-fold stratified cross-validation (CV) on the 142 training samples:

* Standardised KNN reaches a macro-F1 of 0.924 to 0.959. Without scaling it reaches 0.674 to 0.747.
* Logistic regression reaches **0.980 ± 0.031** and is selected.
* Nested CV (0.979) and 20 × 5-fold repeated CV (0.984) confirm the choice.

On the held-out set the selected model attains:

* **97.2 % accuracy** (35 of 36; Wilson 95 % CI 85.8 % to 99.5 %);
* **macro-F1 0.971** (bootstrap 95 % CI 0.893 to 1.000);
* a log-loss of 0.074 and a macro one-vs-rest ROC-AUC of 1.000.

The single test error is a low-confidence boundary case (P = 0.540 against 0.453), and we explain it feature by feature.

A controlled experiment answers the assessment's reasoning question about the scale of colour intensity:

* Recording colour intensity in different units changes up to a third of the unscaled-KNN predictions.
* The same change has no effect at all on the standardised pipeline when it is applied consistently.
* If the units differ only at inference time, the deployed model collapses to 27.8 % accuracy.

Input-range validation is therefore part of the serving layer, not an afterthought.

**Keywords:** multiclass classification · feature scaling · k-nearest neighbours · logistic regression · cross-validation · data leakage · model selection · uncertainty quantification · model serving.

---

### Key findings at a glance

| # | Finding | Evidence |
|---|---|---|
| F1 | Standardisation is the largest single effect in the study. It raises KNN macro-F1 by 0.18 at k = 1 and by 0.26 to 0.28 at every k ≥ 3. | §5.1, Fig. 7 |
| F2 | In raw units, proline accounts for a median **99.7 %** of the squared Euclidean distance, so unscaled KNN is effectively a one-feature classifier. | §4.3, §8 |
| F3 | Logistic regression has the highest mean CV macro-F1 (0.980), with or without tuning (nested 0.979), and over 100 resampled folds (0.984). | §5.1, §5.4 |
| F4 | On the test set, one error in 36 separates logistic regression from KNN with k ≥ 7. That gap lies far inside the 14-point width of the test confidence interval. | §5.8 |
| F5 | The only test error (#134) and the three CV errors are atypical samples. All three CV errors come from cultivar 1, the class that sits between the other two. | §7 |
| F6 | A consistent unit change is harmless to a standardised pipeline. A unit change at serving time alone is catastrophic (27.8 % accuracy). | §8 |

---

## Contents

1. [Introduction](#1-introduction)
2. [Data](#2-data)
3. [Exploratory data analysis (Task 1)](#3-exploratory-data-analysis-task-1)
4. [Methodology (Tasks 2 and 3)](#4-methodology-tasks-2-and-3)
5. [Results](#5-results)
6. [Discussion of metrics and uncertainty (Task 4)](#6-discussion-of-metrics-and-uncertainty-task-4)
7. [Error analysis](#7-error-analysis)
8. [Special reasoning question: colour intensity on a very different scale](#8-special-reasoning-question-colour-intensity-on-a-very-different-scale)
9. [Inference and packaging (Task 5)](#9-inference-and-packaging-task-5)
10. [Software quality and verification](#10-software-quality-and-verification)
11. [Threats to validity and limitations](#11-threats-to-validity-and-limitations)
12. [Reproducibility (Task 6)](#12-reproducibility-task-6)
13. [Conclusion](#13-conclusion)
14. [Declaration of AI assistance](#14-declaration-of-ai-assistance)
15. [References](#references)
16. [Appendices A to G](#appendix-a-descriptive-statistics-of-all-13-features)

---

## 1. Introduction

### 1.1 Problem statement

The task is to assign a wine to one of three cultivars (`class_0`, `class_1`, `class_2`, which we write as cultivars 0, 1 and 2)
from a chemical analysis. The data set is small (178 samples), complete and well separated, so almost any reasonable model
scores highly. The engineering questions are therefore not *"how high can accuracy go?"* but these:

* **RQ1 (validity).** Is the estimate of performance free of leakage, and honest about its uncertainty?
* **RQ2 (mechanism).** Do we understand *why* a distance-based model behaves as it does, in particular its dependence on feature scale?
* **RQ3 (choice).** Which model should be deployed, using the held-out results and cross-validation together?
* **RQ4 (deployment).** Is the model packaged so that the object evaluated is the object served, with inputs validated?

### 1.2 Contributions

1. **One pipeline everywhere.** A single `Pipeline(StandardScaler → classifier)` is used for CV, the test evaluation, the
   command-line interface (CLI) and the HTTP API. The scaler cannot be skipped or fitted on the wrong data.
2. **A paired comparison.** All 18 configurations (baseline, logistic regression, and 8 KNN settings with and without scaling)
   are scored on identical folds. Nested CV, 20-fold repeated CV and Wilcoxon signed-rank tests supplement the comparison.
3. **A two-scenario scaling study.** It separates a *consistent* unit change, which standardisation neutralises, from a
   *train/serve unit mismatch*, which it cannot fix. It also quantifies how much of the distance each feature contributes.
4. **Error explanations.** Every misclassification in CV and test is explained with its probabilities, its nearest
   neighbours, its most atypical features and the logit terms that drove the prediction.
5. **A tested deliverable.** It includes a validated CLI, a FastAPI service, a dashboard, 34 automated tests, Docker and a
   model card.

### 1.3 How this report maps to the assessment

| Assessment item | Section |
|---|---|
| Task 1: data exploration | §2, §3, Appendices A and B |
| Task 2: preprocessing and split | §4.2, §4.3 |
| Task 3: model development and CV | §4.4 to §4.7, §5.1 to §5.4 |
| Task 4: evaluation and error analysis | §5.5 to §5.8, §6, §7 |
| Task 5: serialisation and inference | §9 |
| Task 6: README and reproducibility | §12 and the repository README |
| Special reasoning question | §8 |
| FastAPI `/predict` | §9.4 |

---

## 2. Data

### 2.1 Provenance

The data are the results of a chemical analysis of 178 wines grown in the same region of Italy, from three cultivars. They come
from the PARVUS study by Forina et al. [1] and are distributed by the UCI Machine Learning Repository [2]. We load them with
`sklearn.datasets.load_wine()`, which bundles the data with scikit-learn, so no download is needed. The original study
measured about 30 constituents, and the public version keeps 13 of them.

| Property | Value |
|---|---|
| Samples / features / classes | 178 / 13 continuous / 3 |
| Feature data type | `float64` for all 13 features |
| Target encoding | integers 0, 1, 2 (`target_names` = `class_0`, `class_1`, `class_2`) |
| Class counts | cultivar 0: 59 (33.1 %) · cultivar 1: 71 (39.9 %) · cultivar 2: 48 (27.0 %) |
| Majority-class rate | 39.9 % (the accuracy of always guessing cultivar 1) |
| Imbalance ratio (largest / smallest class) | 1.48 |
| Missing values | 0 in every feature |
| Duplicate rows / duplicate feature vectors | 0 / 0 |
| Licence | CC BY 4.0 (UCI Machine Learning Repository) |

### 2.2 Feature dictionary

The model expects the features in exactly this order. The order is asserted when the data are loaded, recorded in the model
card and enforced by `predict.py`.

| # | Name in code | Meaning | Unit used in this report |
|---|---|---|---|
| 1 | `alcohol` | Alcohol content | % v/v |
| 2 | `malic_acid` | Malic acid, an organic acid that contributes sourness | g/L |
| 3 | `ash` | Inorganic residue after incineration | g/L |
| 4 | `alcalinity_of_ash` | Alkalinity of that residue | not documented |
| 5 | `magnesium` | Magnesium content | mg/L |
| 6 | `total_phenols` | All phenolic compounds | not documented |
| 7 | `flavanoids` | Flavonoid phenols, linked to bitterness and astringency | not documented |
| 8 | `nonflavanoid_phenols` | Non-flavonoid phenols | not documented |
| 9 | `proanthocyanins` | Condensed tannins | not documented |
| 10 | `color_intensity` | Colour intensity, an absorbance-based measure | arbitrary units |
| 11 | `hue` | Colour hue, an absorbance ratio | ratio |
| 12 | `od280/od315_of_diluted_wines` | Ratio of absorbance at 280 nm and 315 nm, a phenolic and protein indicator | ratio |
| 13 | `proline` | Proline, the most abundant amino acid in wine | mg/L |

The UCI documentation does not state units. The units shown are the customary ones for these measurements and are used only
as labels. The analysis never depends on them, which is precisely the point of §8.

### 2.3 First rows (Task 1.1)

The first five of the ten rows that `eda_summary.json` and the notebook print:

| alcohol | malic acid | ash | alc. of ash | Mg | tot. phenols | flavanoids | non-flav. | proanth. | colour | hue | OD ratio | proline | cultivar |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 14.23 | 1.71 | 2.43 | 15.6 | 127 | 2.80 | 3.06 | 0.28 | 2.29 | 5.64 | 1.04 | 3.92 | 1065 | 0 |
| 13.20 | 1.78 | 2.14 | 11.2 | 100 | 2.65 | 2.76 | 0.26 | 1.28 | 4.38 | 1.05 | 3.40 | 1050 | 0 |
| 13.16 | 2.36 | 2.67 | 18.6 | 101 | 2.80 | 3.24 | 0.30 | 2.81 | 5.68 | 1.03 | 3.17 | 1185 | 0 |
| 14.37 | 1.95 | 2.50 | 16.8 | 113 | 3.85 | 3.49 | 0.24 | 2.18 | 7.80 | 0.86 | 3.45 | 1480 | 0 |
| 13.24 | 2.59 | 2.87 | 21.0 | 118 | 2.80 | 2.69 | 0.39 | 1.82 | 4.32 | 1.04 | 2.93 | 735 | 0 |

The rows are ordered by class in the source file. A split without shuffling would therefore be badly unrepresentative, which is
one reason the split is shuffled and stratified.

### 2.4 Train/test split (Task 2.1)

`train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)` is called once, in `data.split_dataset()`.

| Partition | n | Cultivar 0 | Cultivar 1 | Cultivar 2 | Share |
|---|---|---|---|---|---|
| Training | 142 | 47 | 57 | 38 | 79.8 % |
| Test (locked) | 36 | 12 | 14 | 10 | 20.2 % |
| All | 178 | 59 | 71 | 48 | 100 % |

Stratification keeps each class within one sample of its population share in both partitions. A unit test checks the sizes,
the class proportions and that two calls give identical indices.

---

## 3. Exploratory data analysis (Task 1)

To avoid "peeking", every statistic used to *rank* or *select* features is computed on the 142 training samples only. Descriptive
plots of the whole data set (Fig. 1 to 3) are used only for description.

### 3.1 Data quality (Task 1.2)

* **Completeness.** 0 missing values in 178 × 13 = 2,314 cells.
* **Duplicates.** 0 duplicated rows and 0 duplicated feature vectors. No sample appears in both training and test.
* **Types.** All features are continuous `float64`. There are no categorical columns to encode.
* **Balance.** 59 / 71 / 48 samples (Fig. 1). With a largest-to-smallest ratio of 1.48 the imbalance is mild. Resampling would
  add variance for no benefit, but the split and folds are stratified and selection uses macro-F1, which weights classes equally.
* **Outliers.** No values are physically impossible. The most extreme value is malic acid at 5.80 (about 3.1 SD above the
  mean). Outliers were kept, because they are plausible chemistry and the test set should reflect real variation. Their effect is
  examined in the error analysis (§7).

<p align="center"><img src="../artifacts/figures/01_class_balance.png" width="520" alt="Class balance"><br><em>Figure 1. Class counts in the full data set and in each partition.</em></p>

### 3.2 Scale and shape

Raw feature scales differ by orders of magnitude (Fig. 4; Appendix A):

* Proline ranges from 278 to 1,680 mg/L with a standard deviation of 315.
* Non-flavanoid phenols range from 0.13 to 0.66 with a standard deviation of 0.124.
* The largest standard deviation is about **2,530 times** the smallest.

Several features are right-skewed: magnesium (skewness +1.09), malic acid (+1.03), colour intensity (+0.86) and proline (+0.76).
Neither model assumes normal inputs, so no transformation was applied. A log transform of these features is a possible
extension (§11).

<p align="center"><img src="../artifacts/figures/04_feature_scales.png" width="760" alt="Feature scales"><br><em>Figure 4. Raw feature ranges on a logarithmic axis. Without scaling, proline dominates any Euclidean distance.</em></p>

### 3.3 Distributions of three features (Task 1.3)

We plot proline, flavanoids and colour intensity, the three features that between them separate every pair of cultivars (Fig. 2).

<p align="center"><img src="../artifacts/figures/02_feature_distributions.png" width="900" alt="Feature distributions"><br><em>Figure 2. Class-conditional histograms and kernel density estimates of proline, flavanoids and colour intensity.</em></p>

| Feature | Cultivar 0 mean | Cultivar 1 mean | Cultivar 2 mean | What it separates |
|---|---|---|---|---|
| Proline | 1,116 | 520 | 630 | Cultivar 0 from the other two |
| Flavanoids | 2.98 | 2.08 | 0.78 | All three, in order |
| Colour intensity | 5.53 | 3.09 | 7.40 | Cultivar 1 (low) from cultivar 2 (high) |

### 3.4 Univariate discriminative power (Task 1.4)

For each feature we compute, on the training split only:

* the one-way **ANOVA F** statistic;
* the **Kruskal–Wallis H** statistic, a rank-based test that does not assume normality;
* the effect size **η² = SS_between / SS_total**, the share of the feature's variance explained by the cultivar.

| Rank | Feature | ANOVA F | η² | Kruskal H | p (Kruskal) |
|---|---|---|---|---|---|
| 1 | Flavanoids | 224.8 | **0.764** | 104.6 | 1.9 × 10⁻²³ |
| 2 | Proline | 161.5 | 0.699 | 92.5 | 8.0 × 10⁻²¹ |
| 3 | OD280/OD315 | 144.8 | 0.676 | 84.8 | 3.9 × 10⁻¹⁹ |
| 4 | Colour intensity | 103.9 | 0.599 | 96.3 | 1.2 × 10⁻²¹ |
| 5 | Alcohol | 98.5 | 0.586 | 85.4 | 2.9 × 10⁻¹⁹ |
| … | (8 more, see Appendix B) | | | | |
| 13 | Magnesium | 9.2 | 0.117 | 34.5 | 3.1 × 10⁻⁸ |

All 13 features differ significantly between cultivars (the largest Kruskal p is 6.8 × 10⁻⁵, for ash), so the conclusions do not
rest on normality. The two tests agree closely on the ranking. The one exception is colour intensity, which ranks 2nd by Kruskal H
but 4th by ANOVA F, a sign of its skewed, unequal-variance distribution.

<p align="center"><img src="../artifacts/figures/05_discriminative_power.png" width="760" alt="Discriminative power"><br><em>Figure 5. η² for every feature on the training split.</em></p>

### 3.5 Correlation structure (Task 1.3)

<p align="center"><img src="../artifacts/figures/03_correlation_heatmap.png" width="560" alt="Correlation heatmap"> <img src="../artifacts/figures/06_pca_projection.png" width="430" alt="PCA"><br><em>Figures 3 and 6. Pearson correlation matrix, and PCA of the standardised training features with the top loadings.</em></p>

The strongest pairwise correlations (|r|, full data set) are:

| Feature pair | r |
|---|---|
| Total phenols – Flavanoids | +0.865 |
| Flavanoids – OD280/OD315 | +0.787 |
| Total phenols – OD280/OD315 | +0.700 |
| Flavanoids – Proanthocyanins | +0.653 |
| Alcohol – Proline | +0.644 |
| Total phenols – Proanthocyanins | +0.612 |
| Hue – OD280/OD315 | +0.565 |
| Malic acid – Hue | −0.561 |

### 3.6 Principal components

PCA of the standardised training data shows the following:

* The first two components explain 35.8 % and 19.3 % of the variance, 55.1 % together. Six components are needed to pass 85 %.
* **PC1** is a phenolic axis: flavanoids +0.43, total phenols +0.39, OD280/OD315 +0.38, proanthocyanins +0.31.
* **PC2** is a colour, alcohol and proline axis: colour intensity +0.52, alcohol +0.49, proline +0.36, ash +0.31.
* In the PC1–PC2 plane the three cultivars form nearly disjoint clusters. Cultivar 1 sits between the other two on PC1.

### 3.7 Two written observations (Task 1.4)

**Observation 1: the discriminators complement each other.** No single feature separates all three pairs of cultivars, but a few
features together do. Flavanoids order all three cultivars, with some overlap between cultivars 0 and 1. Proline isolates
cultivar 0 (≈ 1,116 against 520 to 630). Colour intensity isolates cultivar 1 (≈ 3.1 against 5.5 to 7.4). Because the PCA projection
is already almost separable in two linear components, we expect a linear classifier to perform very well. This expectation was
recorded before any model was trained, and §5 confirms it.

**Observation 2: the phenolic features are collinear and the scales are wildly unequal.** Flavanoids, total phenols, OD280/OD315
and proanthocyanins correlate at r = 0.61 to 0.87, so they carry overlapping information. Two consequences follow for modelling:

* A Euclidean KNN counts the shared phenolic signal about three times, while a regularised linear model spreads weight across
  the correlated features.
* The 2,530-fold spread in feature scale means an unscaled distance is decided almost entirely by proline.

Both points make standardisation inside the pipeline necessary (§4.3).

### 3.8 What the EDA implied for modelling

| EDA finding | Modelling decision |
|---|---|
| Mild imbalance (1.48) | Stratified split and folds, macro-F1 as the selection metric, no resampling |
| No missing values or duplicates | No imputation step. Validation rejects missing values at inference instead |
| Scales differ by about 2,500× | `StandardScaler` inside the pipeline, plus an unscaled-KNN ablation to measure the effect |
| Near-linear separability (PCA) | Logistic regression is a strong candidate |
| Collinear phenolics | Use the L2 penalty. Note the double counting in KNN as a limitation |
| Class 1 lies between classes 0 and 2 | Expect most errors on cultivar 1, and check per-class recall |

---

## 4. Methodology (Tasks 2 and 3)

### 4.1 Notation

x ∈ ℝ¹³ is a feature vector, y ∈ {0, 1, 2} its cultivar. μⱼ and σⱼ are the mean and standard deviation of feature j, estimated on
training data. The standardised value is zⱼ = (xⱼ − μⱼ) / σⱼ.

### 4.2 Leakage-safe preprocessing (Task 2.2 and 2.3)

Every model is the same two-step object:

```python
Pipeline(
    [
        ("scaler", StandardScaler()),  # omitted only in the unscaled-KNN ablation
        ("clf", estimator),
    ]
)
```

`cross_validate` clones and refits the *whole* pipeline on each training fold. Each fold's μ and σ therefore come only from that
fold's 113 or 114 fitting rows, never from the 28 or 29 validation rows. The final model is refitted on the 142 training rows, and the test
set contributes no statistic to anything.

Two unit tests enforce this:

* `test_scaler_is_fit_on_training_fold_only` fits the pipeline on a fold and compares the scaler's `mean_` and `scale_` with the
  fold's own statistics. They must agree to 1 × 10⁻¹², and they must differ from the full-data statistics.
* `test_scaled_pipeline_is_invariant_to_feature_units` multiplies a feature by 1,000 in both training and test data and checks
  that not a single prediction changes.

**What would leak, and why we avoid it.** Calling `StandardScaler().fit(X)` on all 178 rows before splitting would let the test
samples influence μ and σ. The effect on this data set would be small, but the reported score would no longer estimate performance
on unseen data, and the habit fails badly on larger pipelines that do imputation, feature selection or target encoding [7, 8].

### 4.3 Why KNN is scale-sensitive (Task 2.2, justification)

KNN classifies x by a majority vote among the k training points nearest to it in Euclidean distance:

  d(x, x′)² = Σⱼ (xⱼ − x′ⱼ)²

Each feature contributes in proportion to the *square of its units*. If a feature is measured in units 1,000 times smaller, its
contribution grows a million-fold. In raw units:

* proline differences between wines are hundreds of mg/L, so squared differences are around 10⁵;
* hue differences are tenths, so squared differences are around 10⁻².

We measured the share of each feature in the squared distance over all pairs of training wines (`scaling.neighbour_dominance`):

| Quantity | Median share of d² |
|---|---|
| Proline, raw units | **99.69 %** |
| Colour intensity, raw units | 0.004 % |
| Colour intensity × 1,000 (other features raw) | 97.7 % |

Unscaled KNN is therefore effectively a *proline-only* nearest-neighbour rule. That explains its accuracy of about 70 %: proline
separates cultivar 0 but cannot tell cultivars 1 and 2 apart. Standardisation gives every feature unit variance, so all 13
measurements can influence which wines count as neighbours.

Logistic regression is not scale-*invariant* either. Its L2 penalty (λ‖w‖²) shrinks all coefficients equally, so the units decide
which features are penalised most heavily. Scaling makes the penalty treat every feature alike, and it also helps the lbfgs
solver converge (17 iterations on the final fit).

### 4.4 Models (Task 3.1)

| Model | Configuration | Role |
|---|---|---|
| Baseline | `DummyClassifier(strategy="most_frequent")` | The floor any model must beat. It always predicts cultivar 1 |
| Logistic regression | multinomial (softmax), L2 penalty, C = 1, `lbfgs`, `max_iter = 5000`, `random_state = 42` | Parametric model with linear decision boundaries and well-calibrated probabilities |
| KNN | k ∈ {1, 3, 5, 7, 9, 11, 15, 21}, uniform weights, Euclidean (Minkowski p = 2), `algorithm="auto"` | Non-parametric, local, scale-dependent |
| KNN, unscaled (ablation) | the same 8 values of k, **no scaler** | Measures the effect of scaling |

**Logistic regression.** For each class c it learns a weight vector w_c and intercept b_c. It predicts
P(y = c | z) = exp(w_cᵀz + b_c) / Σ_c′ exp(w_c′ᵀz + b_c′), and minimises the cross-entropy plus (1 / 2C) Σ_c ‖w_c‖².

**KNN.** It predicts the class most frequent among the k nearest training points. Its "probability" for a class is the fraction of
the k neighbours in that class, so it can take only k + 1 distinct values.

**Choice of k.** The assessment asks for at least two values. We evaluate eight, from k = 1 (no smoothing) to k = 21 (≈ 18 % of
a training fold). Odd values avoid two-way ties. When the three classes tie, scikit-learn picks the class that comes first.

### 4.5 Evaluation protocol (Task 3.3)

| Element | Setting |
|---|---|
| Cross-validation | `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on the 142 training rows |
| Fold sizes | validation folds of 29, 29, 28, 28 and 28 samples (113 or 114 for fitting) |
| Pairing | The same 5 folds for all 18 configurations, so differences are paired by fold |
| Metrics recorded | accuracy, balanced accuracy, macro precision, macro recall, **macro-F1**, training accuracy, fit time |
| Selection criterion | highest mean CV macro-F1; ties go to the lower SD, then to the simpler model |
| Nested CV | outer = the official 5 folds; inner = 5-fold `GridSearchCV` (seed 43) over k ∈ {1…21} or C ∈ {0.01, 0.1, 1, 10, 100} |
| Repeated CV | `RepeatedStratifiedKFold(5 folds × 20 repeats, seed 42)`, 100 fits per model |
| Paired test | Wilcoxon signed-rank test on the 5 per-fold macro-F1 differences |
| Held-out test | each candidate is refitted once on all 142 training rows and scored once on the 36 test rows |

The selection rule was written into `evaluation.select_best()` and fixed *before* the test set was scored. A unit test checks that
the selected model is the one with the highest CV score.

### 4.6 Metric definitions (Task 4.1)

For class c, with TP_c, FP_c and FN_c its true positives, false positives and false negatives:

| Metric | Definition | Notes |
|---|---|---|
| Accuracy | (number correct) / n | Weights each class by its frequency |
| Precision_c | TP_c / (TP_c + FP_c) | Of the samples predicted c, how many are c |
| Recall_c | TP_c / (TP_c + FN_c) | Of the true c samples, how many were found |
| F1_c | 2 · P_c · R_c / (P_c + R_c) | Harmonic mean of the two |
| **Macro-F1** | (F1₀ + F1₁ + F1₂) / 3 | Every class counts equally, whatever its size |
| Balanced accuracy | (R₀ + R₁ + R₂) / 3 | Macro recall |
| Log-loss | −(1/n) Σᵢ log p̂(yᵢ) | Penalises confident mistakes; measures probability quality |
| ROC-AUC (macro, one-vs-rest) | the mean of the three one-vs-rest AUCs | Ranking quality, independent of the threshold |

When a class is never predicted, its precision is undefined. We set it to 0 (`zero_division=0`) rather than let the scorer warn, which
is how the baseline's macro precision of 0.134 arises.

### 4.7 Uncertainty quantification

* **Wilson score interval** for test accuracy [6]: for k correct out of n with z = 1.96,
  (p̂ + z²/2n ± z·√(p̂(1−p̂)/n + z²/4n²)) / (1 + z²/n). Unlike the normal approximation it stays inside [0, 1] and behaves well near 100 %.
* **Percentile bootstrap** for macro-F1 and accuracy: 5,000 resamples of the 36 test predictions with replacement, seed 42, with the
  2.5th and 97.5th percentiles reported. It is implemented in vectorised NumPy and computed only for the final model. Together these changes brought a full training run down from 157 s to about 16 s.
* **Fold dispersion**: the sample SD over the 5 folds, and the range of the 20 repeat means in repeated CV.

### 4.8 Error-analysis method

For every misclassified sample (test errors, and out-of-fold errors from `cross_val_predict` on the same 5 folds) we record:

1. its class probabilities and the margin between the top two;
2. its 5 nearest training neighbours in standardised space, with their labels and distances;
3. the 3 features that are most atypical for its *true* class, as z-scores against that class's training mean and SD;
4. for logistic regression, the **logit drivers**: the per-feature terms (w_pred,j − w_true,j) · zⱼ, which sum (with the intercept
   difference) to the log-odds of the predicted class over the true class.

### 4.9 Design of the scaling experiment (special question)

Colour intensity is multiplied by a factor s ∈ {0.001, 0.01, 0.1, 1, 10, 100, 1000} in two scenarios, with KNN fixed at k = 5:

* **A, consistent rescaling.** Training and test data both use the new units. This answers "what if the attribute had simply been
  recorded on another scale?"
* **B, train/serve mismatch.** The deployed model (trained in the original units) receives test inputs with colour intensity × s.
  This answers "what if a client sends the wrong units?"

For each factor we report the test accuracy and the number of the 36 predictions that change relative to s = 1.

---

## 5. Results

### 5.1 Cross-validation (Task 3.3)

All values are the mean ± sample SD over the 5 folds of the 142 training samples. Train accuracy is the mean accuracy on each fold's
own fitting rows.

| Model | Accuracy | Balanced acc. | Macro P | Macro R | **Macro-F1** | Train acc. | Fit (ms) |
|---|---|---|---|---|---|---|---|
| Baseline (most frequent) | 0.401 ± 0.011 | 0.333 | 0.134 | 0.333 | 0.191 ± 0.004 | 0.401 | 1.0 |
| **Logistic regression** | **0.979 ± 0.031** | **0.983** | **0.979** | **0.983** | **0.980 ± 0.031** | 1.000 | 9.4 |
| KNN k = 1 | 0.923 ± 0.037 | 0.936 | 0.929 | 0.936 | 0.924 ± 0.040 | 1.000 | 3.8 |
| KNN k = 3 | 0.937 ± 0.028 | 0.948 | 0.941 | 0.948 | 0.939 ± 0.030 | 0.974 | 3.6 |
| KNN k = 5 | 0.951 ± 0.039 | 0.959 | 0.953 | 0.959 | 0.951 ± 0.041 | 0.977 | 3.5 |
| KNN k = 7 | 0.958 ± 0.045 | 0.965 | 0.959 | 0.965 | 0.958 ± 0.046 | 0.965 | 3.3 |
| KNN k = 9 | 0.951 ± 0.039 | 0.959 | 0.953 | 0.959 | 0.951 ± 0.041 | 0.967 | 3.7 |
| KNN k = 11 | 0.958 ± 0.045 | 0.965 | 0.959 | 0.965 | 0.958 ± 0.046 | 0.968 | 3.6 |
| KNN k = 15 | 0.958 ± 0.038 | 0.965 | 0.960 | 0.965 | 0.959 ± 0.039 | 0.972 | 3.5 |
| KNN k = 21 | 0.958 ± 0.045 | 0.965 | 0.959 | 0.965 | 0.958 ± 0.046 | 0.972 | 3.8 |
| KNN k = 1, unscaled | 0.754 ± 0.076 | 0.752 | 0.782 | 0.752 | 0.747 ± 0.072 | 1.000 | 2.4 |
| KNN k = 3, unscaled | 0.698 ± 0.069 | 0.686 | 0.718 | 0.686 | 0.682 ± 0.066 | 0.833 | 2.3 |
| KNN k = 5, unscaled | 0.705 ± 0.043 | 0.695 | 0.723 | 0.695 | 0.685 ± 0.038 | 0.789 | 2.0 |
| KNN k = 7, unscaled | 0.697 ± 0.033 | 0.694 | 0.700 | 0.694 | 0.674 ± 0.033 | 0.773 | 2.1 |
| KNN k = 9, unscaled | 0.697 ± 0.063 | 0.705 | 0.713 | 0.705 | 0.684 ± 0.058 | 0.745 | 2.3 |
| KNN k = 11, unscaled | 0.704 ± 0.052 | 0.710 | 0.725 | 0.710 | 0.693 ± 0.050 | 0.724 | 2.1 |
| KNN k = 15, unscaled | 0.711 ± 0.046 | 0.712 | 0.717 | 0.712 | 0.694 ± 0.059 | 0.720 | 2.3 |
| KNN k = 21, unscaled | 0.704 ± 0.069 | 0.705 | 0.711 | 0.705 | 0.693 ± 0.072 | 0.720 | 1.9 |

<p align="center"><img src="../artifacts/figures/07_knn_k_and_scaling.png" width="560" alt="KNN k curve"> <img src="../artifacts/figures/08_cv_model_comparison.png" width="430" alt="Model comparison"><br><em>Figures 7 and 8. KNN macro-F1 against k with and without scaling, and per-fold scores for all candidates.</em></p>

What the table shows:

* **Scaling dominates everything else.** The gain from scaling is +0.18 macro-F1 at k = 1 and between +0.26 and +0.28 at every k ≥ 3.
  It is larger than the gap between any two scaled models.
* **Unscaled KNN gets worse as k grows**, from 0.747 at k = 1 to about 0.68 to 0.69. With a proline-only distance, only the very
  nearest wine is informative, and wider neighbourhoods pull in wines of other cultivars that have similar proline.
* **Scaled KNN improves from k = 1 to k = 7 and then plateaus.** For k ≥ 5 all scaled settings lie within 0.008 of each other, far
  inside one fold SD (≈ 0.04). k = 1 is the worst scaled setting, because a single noisy neighbour decides.
* **Logistic regression is the best model on average** and has the lowest fold SD among the top models after nested tuning (§5.4).
* **The baseline does exactly what it should.** It reaches the majority rate (0.401), a balanced accuracy of exactly 1/3 and
  macro-F1 0.191. Every other model beats it by a wide margin, which a unit test also asserts.
* **Cost is negligible.** Every fit takes under 10 ms. The choice between models need not consider compute.

### 5.2 Per-fold scores

Macro-F1 on each of the 5 official folds (selected rows; all 18 are in Appendix C):

| Model | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|
| **Logistic regression** | **0.932** | **1.000** | **1.000** | **1.000** | **0.967** |
| KNN k = 15 | 0.894 | 1.000 | 0.967 | 0.967 | 0.967 |
| KNN k = 7 | 0.894 | 1.000 | 1.000 | 0.930 | 0.967 |
| KNN k = 1 | 0.859 | 0.970 | 0.933 | 0.930 | 0.930 |
| KNN k = 5, unscaled | 0.657 | 0.660 | 0.736 | 0.655 | 0.717 |

Fold 1 is the hardest fold for every scaled model. It contains cultivar-1 wines that look like cultivar 0 or 2 (§7.3).
Logistic regression is never worse than KNN k = 15 on any fold. It is better on folds 1, 3 and 4 and tied on folds 2 and 5.

### 5.3 Fit diagnostics

* **Logistic regression has a training accuracy of 1.000** while scoring 0.979 in CV. The training data are linearly separable,
  and the 2-point gap is the normal optimism of evaluating on fitted data, not harmful overfitting. Nested CV confirms this: the
  inner search often picks a *stronger* penalty (C = 0.01) with no loss in score.
* **KNN k = 1 also scores 1.000 on its training data**, trivially, because every point is its own nearest neighbour. Training
  accuracy is therefore not informative for k = 1.
* **Unscaled KNN fits its training data poorly** (0.72 to 0.83 for k ≥ 3). That is underfitting caused by the distorted
  distance, not overfitting.

### 5.4 Robustness of the selection

| Check | Logistic regression | KNN |
|---|---|---|
| Nested CV, tuned hyper-parameter | **0.979 ± 0.019** (C chosen per outer fold: 0.01, 0.01, 0.1, 0.01, 1) | 0.951 ± 0.041 (k chosen: 7, 7, 15, 5, 15) |
| Repeated CV, 20 × 5 folds, macro-F1 | **0.984** (SD over 100 folds 0.020; repeat means 0.973 to 0.993) | 0.967 for k = 15 (SD 0.028; 0.951 to 0.980) |
| Repeated CV, 2.5th to 97.5th percentile of fold scores | 0.935 to 1.000 | 0.900 to 1.000 |
| Paired Wilcoxon test against LR (5 folds) | — | KNN k = 15 is lower by 0.021 on average; LR better on 3 folds, tied on 2; p = 0.25 |
| Paired Wilcoxon, KNN scaled vs unscaled | — | +0.274 for scaled KNN on all 5 folds; p = 0.0625 (the smallest p possible with 5 pairs) |

How to read these checks:

* **Nested CV removes selection optimism.** Quoting the plain CV score of a hyper-parameter chosen by that same CV is optimistic [4, 5].
  For logistic regression the nested estimate (0.979) is within 0.001 of the plain one (0.980). For KNN, picking the best k from the
  plain table (0.959) is optimistic by about 0.008. The honest tuned-KNN estimate is 0.951, which *widens* the gap to logistic regression.
* **Repeated CV measures shuffle noise.** A single 5-fold run can move by about ±0.01 depending on the shuffle seed alone. The
  ranges of repeat means overlap, but logistic regression's mean is higher by 0.016 and its spread is smaller.
* **Significance tests have little power at n = 5.** With five pairs, the smallest two-sided p a Wilcoxon test can give is 0.0625,
  so "not significant" here means "the five folds cannot prove it", not "no difference". That is why the decision rests on the
  consistency of the evidence across all checks rather than on any one p-value.

### 5.5 Held-out test set (Task 4.1)

The test set was opened once, after the selection rule had chosen logistic regression. Every candidate was then scored for completeness.

| Model | Accuracy | Balanced acc. | Macro-F1 | Log-loss | Errors |
|---|---|---|---|---|---|
| Baseline | 0.389 | 0.333 | 0.187 | 22.03 | 22 |
| **Logistic regression (selected)** | **0.972** | **0.967** | **0.971** | **0.074** | **1** |
| KNN k = 1 | 0.972 | 0.976 | 0.974 | 1.001 | 1 |
| KNN k = 3 | 0.972 | 0.976 | 0.974 | 0.076 | 1 |
| KNN k = 5 | 0.972 | 0.976 | 0.972 | 0.091 | 1 |
| KNN k = 7, 9, 11, 15, 21 | 1.000 | 1.000 | 1.000 | 0.082 to 0.145 | 0 |
| KNN k = 5, unscaled | 0.806 | 0.805 | 0.803 | 0.440 | 7 |

KNN k = 1 has a large log-loss (1.001) because it gives probabilities of exactly 0 or 1: any error is "certain" and is
penalised heavily (scikit-learn clips p to a small ε before taking the log).

**Selected model: full metrics.**

| Metric | Value | 95 % interval |
|---|---|---|
| Accuracy | **0.972** (35 / 36) | Wilson 0.858 to 0.995 · bootstrap 0.917 to 1.000 |
| Macro-F1 | **0.971** | bootstrap 0.893 to 1.000 |
| Weighted F1 | 0.972 | — |
| Balanced accuracy | 0.967 | — |
| Log-loss | 0.074 | — |
| ROC-AUC (macro, one-vs-rest) | 1.000 | — |

**Per-class metrics.**

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Cultivar 0 | 1.000 | 1.000 | 1.000 | 12 |
| Cultivar 1 | 0.933 | 1.000 | 0.966 | 14 |
| Cultivar 2 | 1.000 | 0.900 | 0.947 | 10 |
| **Macro average** | **0.978** | **0.967** | **0.971** | 36 |

**Confusion matrix (rows = true class, columns = predicted class).**

| | Predicted 0 | Predicted 1 | Predicted 2 |
|---|---|---|---|
| **True 0** | **12** | 0 | 0 |
| **True 1** | 0 | **14** | 0 |
| **True 2** | 0 | 1 | **9** |

<p align="center"><img src="../artifacts/figures/09_confusion_matrix.png" width="720" alt="Confusion matrix"><br><em>Figure 9. Labelled 3 × 3 confusion matrix of the selected model on the test set, as counts and as row-normalised recall.</em></p>

<p align="center"><img src="../artifacts/figures/10_per_class_metrics.png" width="640" alt="Per-class metrics"><br><em>Figure 10. Per-class precision, recall and F1 of the selected model.</em></p>

The single error (true 2, predicted 1) explains every imperfect number in the table. It lowers cultivar 2's recall to 9/10 and
cultivar 1's precision to 14/15. An ROC-AUC of 1.000 alongside an accuracy below 1 is not a contradiction: AUC measures *ranking*,
and the misclassified wine still has a higher P(cultivar 2) than every true non-cultivar-2 wine. Only the argmax threshold was crossed.

### 5.6 Confidence of the test predictions

<p align="center"><img src="../artifacts/figures/11_test_confidence.png" width="640" alt="Test confidence"><br><em>Figure 11. Highest class probability for each test sample, with the misclassified sample marked.</em></p>

* The median highest-class probability is 0.996, and the mean is 0.943.
* 31 of 36 predictions have a probability above 0.90.
* Exactly **one** prediction has a probability below 0.60, and it is the one error (P = 0.540).
* The next least confident predictions are all correct: #130 (0.601), #38 (0.659) and #121 (0.707).

The model's confidence is therefore informative: low confidence marks the risky cases. In production, a threshold around 0.6 would
send the single error, and three correct but borderline cases, for manual review. Appendix E lists every test prediction.

### 5.7 Interpreting the selected model

The standardised coefficients of the final logistic regression (full table in Appendix D) show which measurements push a wine
towards each cultivar. Each coefficient is the change in that class's logit per +1 SD of the feature.

| Cultivar | Strongest positive evidence | Strongest negative evidence |
|---|---|---|
| 0 | proline (+0.93), alcohol (+0.72), flavanoids (+0.71), OD280/OD315 (+0.70) | alcalinity of ash (−0.84) |
| 1 | hue (+0.63), alcalinity of ash (+0.47), proanthocyanins (+0.37) | colour intensity (−1.10), proline (−1.01), alcohol (−0.86), ash (−0.81) |
| 2 | colour intensity (+0.88), alcalinity of ash (+0.37), ash (+0.35), malic acid (+0.35) | flavanoids (−0.90), hue (−0.71), OD280/OD315 (−0.57), proanthocyanins (−0.50) |

These weights agree with the EDA. High proline means cultivar 0, low colour intensity means cultivar 1, and a high colour
intensity with low phenolics means cultivar 2. Total phenols receives only a small weight (|w| ≤ 0.29), because its information
is already carried by the correlated flavanoids and OD280/OD315. That is the L2 penalty spreading weight across collinear features
(Observation 2).

### 5.8 Model selection: why logistic regression, although KNN with k ≥ 7 scores 36/36 on test (Task 4.4)

Five KNN settings make no test errors, while logistic regression makes one. We still select logistic regression, for four reasons:

1. **The difference is one sample.** One of 36 test predictions is 2.8 percentage points. The Wilson intervals of 35/36
   (0.858 to 0.995) and 36/36 (0.904 to 1.000) overlap almost entirely, so the test set cannot distinguish the models.
2. **Cross-validation has far more evidence.** It uses 142 samples in 5 folds, plus nested and 100-fold repeated estimates, and
   every one of them favours logistic regression.
3. **Choosing by test score would leak.** Picking whichever model happens to do best on the test set turns the test set into a
   validation set, and its score then stops being an unbiased estimate.
4. **Probability quality.** Logistic regression has the lowest test log-loss (0.074) and an ROC-AUC of 1.000. Its single error is
   a low-confidence call (§7.1), so it would be flagged in practice. KNN probabilities are vote fractions with only k + 1 possible values.

The held-out results therefore *confirm* that the CV-selected model generalises. They are not used to re-rank the models. This is the
joint use of "held-out results and cross-validation" that the assessment asks for.

Secondary reasons also favour logistic regression for deployment:

* it is a compact model of 42 numbers (13 × 3 weights plus 3 intercepts), while KNN must store all 142 training rows;
* its predictions are explainable per feature;
* inference cost does not depend on the size of the training set.

---

## 6. Discussion of metrics and uncertainty (Task 4)

### 6.1 Macro-F1 versus accuracy (Task 4.2)

**Accuracy** is the share of all predictions that are correct. Each class is weighted by its frequency, so a model can look good
while failing a small class. **Macro-F1** computes F1 for each class and averages the three with *equal weight*, so every cultivar
counts the same however many samples it has.

The baseline shows the difference clearly. Its test accuracy is 0.389, because it always says "cultivar 1", the largest class. Its
macro-F1 is only 0.187, because it never finds cultivars 0 or 2 (F1 = 0 for both) and reaches F1 = 0.56 for cultivar 1.
Accuracy rewards it for the class proportions. Macro-F1 exposes that it has learned nothing.

For the selected model the two metrics nearly agree (0.972 and 0.971). The small gap arises because the one error falls on the
smallest class: cultivar 2's recall is 0.90, and macro-F1 weighs that class a little more than accuracy does. With this mild
imbalance, the two metrics would diverge sharply only for a model that systematically neglected one cultivar. Macro-F1 was
chosen as the selection criterion to guard against exactly that.

### 6.2 Uncertainty from the small data set (Task 4.3)

* **Granularity.** With 36 test samples, accuracy can move only in steps of 2.8 points. With 10 cultivar-2 samples, that class's
  recall moves in steps of 10 points. One wine changes the headline number visibly.
* **Width of the intervals.** The 95 % Wilson interval for test accuracy spans about 14 points (85.8 % to 99.5 %). The bootstrap
  interval for macro-F1 spans 0.893 to 1.000. Any difference between models smaller than these widths is not supported by the test set.
* **Dependence on the split.** CV fold SDs of about 0.03 to 0.05 show that results depend noticeably on which samples land in which
  fold. Repeated CV quantifies this: over 20 shuffles, logistic regression's 5-fold mean ranges from 0.973 to 0.993.
* **Optimism from selection.** Choosing the best of 18 configurations by CV inflates the winner's score. Nested CV shows that the
  inflation is negligible for logistic regression (0.979 against 0.980) and about 0.008 for KNN. This had to be checked, not assumed.
* **Statistical power.** The paired tests cannot reach p < 0.05 with five folds. That is a limit of the design, not evidence of equal
  performance.
* **External validity.** All the wines come from one region, one historical study and one laboratory. Accuracy on other vintages,
  laboratories or measurement protocols is unknown (§11). Statistical intervals do not cover this kind of uncertainty at all.

In short, the defensible claim is "about 97 to 98 % accuracy on wines like these, plausibly anywhere from the mid-80s to 100 %". It
is not "97.2 %".

---

## 7. Error analysis

The selected model makes **1 test error** and **3 out-of-fold CV errors**, which is 139/142 = 97.9 % out-of-fold accuracy. Every
error is explained in `artifacts/metrics/error_analysis.json`.

### 7.1 Test sample #134 (true cultivar 2, predicted cultivar 1)

```text
$ python predict.py --json examples/misclassified_test_sample_134.json
Predicted cultivar: 1  (confidence 54.0%)
P = [0.007, 0.540, 0.453]   true cultivar: 2
```

| Aspect | Observation |
|---|---|
| Probabilities | P(0) = 0.007, **P(1) = 0.540**, P(2) = 0.453. The margin is only 0.088, so the model is visibly uncertain |
| Typical for cultivar 2 | flavanoids 0.58, hue 0.75, OD280/OD315 1.51 (all phenolic and colour-tone markers agree with cultivar 2) |
| Atypical for cultivar 2 | malic acid 1.24 (z = −2.20), alcalinity of ash 17.5 (z = −1.77), magnesium 85 (z = −1.34). Colour intensity 5.45 is below cultivar 2's mean of 7.4 |
| Logit drivers towards cultivar 1 | malic acid +0.86, alcohol +0.58, ash +0.50 |
| 5 nearest training neighbours | cultivars 2, 2, 1, 1, 2 (distances 1.74, 2.21, 2.38, 2.51, 2.77) |

**Explanation.** The wine's phenolic profile says cultivar 2, but its low malic acid, low alcalinity and moderate colour say
cultivar 1. The global linear boundary tips it to cultivar 1 by a small margin. Locally, three of its five nearest neighbours are
cultivar 2, which is why KNN with k ≥ 7, averaging more local evidence, classifies it correctly. It is a boundary sample on which a
global linear model and a local vote disagree, not a systematic failure. The low confidence would flag it for review.

### 7.2 Correct but borderline test predictions

| Sample | True | P(0), P(1), P(2) | Why it is borderline |
|---|---|---|---|
| #130 | 2 | 0.017, 0.382, **0.601** | Magnesium high for cultivar 2 (z = +2.18) and malic acid low (z = −2.08). 4 of 5 neighbours are cultivar 2 |
| #38 | 0 | **0.659**, 0.340, 0.001 | Low ash, colour intensity and OD280/OD315 for cultivar 0 (z ≈ −1.3 to −1.5). 4 of 5 neighbours are cultivar 0 |
| #121 | 1 | 0.290, **0.707**, 0.003 | An outlier: flavanoids z = +5.11, colour intensity +3.52, ash +3.48 against cultivar 1. Its 2 nearest neighbours are cultivar 0 |

### 7.3 Out-of-fold CV errors

| Sample | True → predicted | P(0), P(1), P(2) | Most atypical vs true class (z) | Main logit drivers |
|---|---|---|---|---|
| #73 | 1 → 0 | 0.654, 0.340, 0.006 | alcalinity of ash +3.39, proline +3.00, magnesium +2.59 | proline +1.70, OD280/OD315 +1.20, magnesium +1.15 |
| #83 | 1 → 2 | 0.021, 0.319, 0.660 | non-flavanoid phenols +2.52, colour intensity +2.48, malic acid +1.81 | non-flavanoid phenols +1.20, malic acid +0.90, OD280/OD315 +0.65 |
| #68 | 1 → 0 | 0.456, 0.157, 0.388 | proanthocyanins −2.24, non-flavanoid phenols +1.97, alcohol +1.95 | proanthocyanins +1.10, alcalinity of ash +0.98, alcohol +0.70 |

* **#73** has proline and magnesium far above normal for cultivar 1. Since high proline is the defining trait of cultivar 0, it is
  "chemically" a cultivar-0 wine, and 4 of its 5 neighbours agree.
* **#83** has high colour intensity and non-flavanoid phenols, the two traits that identify cultivar 2.
* **#68** is nearly a three-way tie (0.46 / 0.16 / 0.39), and all 4 of its nearest neighbours are cultivar 2.

### 7.4 What the errors have in common

* All three CV errors are true **cultivar 1**, the most heterogeneous class. It lies between cultivars 0 and 2 on PC1 and on most
  features (Fig. 2, Fig. 6), so its edges overlap with both neighbours.
* Every error has at least one feature more than 1.7 SD from its class mean. These are atypical wines, not systematic blind spots.
* Every error is a low- or medium-confidence prediction (max P ≤ 0.66). None of them is a confident mistake.

---

## 8. Special reasoning question: colour intensity on a very different scale

> *How might the predicted class change if colour intensity is recorded on a very different scale from the other attributes?*

### 8.1 Mechanism

For an unscaled distance model, a feature's influence grows with the *square* of its units. In the raw data, proline supplies a
median 99.7 % of the squared pairwise distance and colour intensity only 0.004 %. Recording colour intensity × 1,000 raises its
share to **97.7 %**. The neighbour sets then change, and with them the predicted classes, because neighbours are now chosen by
colour intensity alone. Colour intensity separates cultivar 1 (low) from cultivar 2 (high) but barely separates cultivar 0, so the
model starts confusing cultivar 0 with the others.

### 8.2 Experiment

We ran both scenarios from §4.9 with KNN at k = 5 (`src/wine_classifier/scaling.py`; Fig. 12):

| Factor s | A. Raw KNN: accuracy (predictions changed) | A. Standardised KNN: accuracy (changed) | B. Deployed model, mismatched units: accuracy (changed) |
|---|---|---|---|
| × 0.001 | 0.778 (1) | 0.972 (0) | 0.778 (7) |
| × 0.01 | 0.778 (1) | 0.972 (0) | 0.778 (7) |
| × 0.1 | 0.778 (1) | 0.972 (0) | 0.833 (5) |
| × 1 (reference) | 0.806 (0) | 0.972 (0) | 0.972 (0) |
| × 10 | 0.944 (5) | 0.972 (0) | **0.278 (27)** |
| × 100 | 0.917 (10) | 0.972 (0) | **0.278 (27)** |
| × 1000 | 0.806 (12) | 0.972 (0) | **0.278 (27)** |

<p align="center"><img src="../artifacts/figures/12_scale_sensitivity.png" width="900" alt="Scale sensitivity"><br><em>Figure 12. A: consistent rescaling of colour intensity in training and test data. B: the deployed model receiving mismatched units.</em></p>

### 8.3 Interpretation

* **A. Consistent rescaling without a scaler.** Up to 12 of the 36 predictions change. The effect is not monotone.
  * Shrinking colour intensity (s ≤ 0.1) removes it from the distance. Only one prediction changes, because it barely contributed anyway.
  * × 10 *improves* accuracy to 0.944, because it lifts a genuinely useful feature from irrelevant to comparable with proline. That is accidental feature weighting.
  * × 1000 overshoots: colour intensity now dominates, and accuracy falls back to 0.806 with 12 changed predictions.

  In short, the model's behaviour is decided by an arbitrary choice of units.
* **A. Consistent rescaling with a standardised pipeline.** **Zero** predictions change at any factor. A z-score does not depend on
  units, because (s·x − s·μ) / (s·σ) = (x − μ) / σ. A unit test verifies this. It is the main argument for keeping the scaler inside the pipeline.
* **B. Train/serve mismatch.** The model learned μ and σ in the documented units. If a client sends colour intensity × 10, a
  normal value of 5 becomes 50, which is a z-score of about +20. Since colour intensity is cultivar 2's strongest positive evidence
  (w = +0.88), **every** test wine is predicted as cultivar 2, and accuracy falls to 27.8 % (only the 10 true cultivar-2 wines are
  correct). Shrinking the value (× 0.001) pushes predictions toward cultivar 1, the low-colour cultivar, instead. **Standardisation
  cannot fix a units bug at serving time.**

### 8.4 Mitigation in this project

`predict.py` and `/predict` compare each input with the training range stored in the model card. A value more than half a training
range outside [min, max] produces a warning. For colour intensity (training range 1.28 to 13.0) that means anything outside about
−4.6 to 18.9. The prediction is still returned, but the warning travels with it. For example, `colour_intensity = 5040` is flagged.
A unit test covers this case.

### 8.5 Answer

> Without scaling, the predicted class can change because colour intensity either drops out of the distance (small units) or
> dominates it (large units). The prediction then follows whichever wines are nearest in that one attribute, which pushes samples
> towards cultivar 1 (low colour) or cultivar 2 (high colour) and up to a third of the predictions change. With standardisation
> fitted inside the pipeline, a consistent change of units has **no effect at all**. But if the units change only when the model is
> used, the stored scaling turns ordinary values into extreme ones and predictions shift wholesale towards the cultivar at the
> extreme of colour intensity. So inputs must also be validated against the training units.

---

## 9. Inference and packaging (Task 5)

### 9.1 Serialized artifact (Task 5.1)

| File | Contents |
|---|---|
| `artifacts/model.joblib` | The complete fitted `Pipeline(StandardScaler → LogisticRegression)`, saved with `joblib.dump(..., compress=3)`. About 2 KB |
| `artifacts/model.safetensors` | The same learned parameters as named tensors (scaler mean and scale, weights, intercepts, classes), with the feature order and class labels as metadata. Loads without pickle or scikit-learn. Reproduces the joblib probabilities exactly on all 178 samples |
| `artifacts/model.onnx` | The complete pipeline as an ONNX graph (opset 17) for ONNX Runtime. Same predicted class on all 178 samples; probabilities within 1 × 10⁻⁶ |
| `artifacts/model_card.json` | Model name and parameters, pipeline steps, feature order, class labels, training ranges (min, max, mean, SD per feature), CV and test metrics, protocol and library versions |

Saving the *whole* pipeline means a client can never forget to scale or scale with the wrong statistics. The scaler's μ and σ travel
inside the same file as the weights.

### 9.2 Command-line interface (Task 5.2 and 5.3)

```bash
python predict.py 13.2 1.78 2.14 11.2 100 2.65 2.76 0.26 1.28 4.38 1.05 3.40 1050      # 13 positional values
python predict.py --json examples/sample_cultivar_0.json                                # list or {name: value}
python predict.py --csv examples/batch_example.csv --format json                        # batch, JSON output
python predict.py --list-features                                                       # print the expected order
```

| Option | Effect |
|---|---|
| 13 positional numbers | One sample in canonical order |
| `--json FILE` | A JSON list of 13 numbers, or an object mapping each feature name to its value |
| `--csv FILE` | A CSV with a header of the 13 feature names; one prediction per row |
| `--format text\|json` | Human-readable output (default) or machine-readable JSON |
| `--model PATH` | Use another model file |
| `--list-features` | Print the 13 feature names in order |

**Input validation** (`inference.validate_features`):

| Check | Rejected example | Message (abridged) |
|---|---|---|
| Exactly 13 values | 12 numbers | "Expected exactly 13 values in this order: …" |
| Numeric type | `"abc"`, `true`, `null` | "Value #i (name) is not numeric" / "must be a number" |
| Finite | `NaN`, `inf` | "Value #i (name) must be finite" |
| Non-negative | `-1.0` | "Value #i (name) cannot be negative" |
| Known names (mapping input) | a missing or unknown key | "Feature names mismatch. Missing: …" |
| Plausible range | `colour_intensity = 5040` | accepted, but a range warning is attached |

**Output.** The cultivar ID, its label, the probability of each cultivar, the confidence (the highest probability) and any range warnings.

| Exit code | Meaning |
|---|---|
| 0 | Success |
| 2 | Invalid input (the message says which check failed) |
| 3 | Model file missing (run `python train.py`) |

### 9.3 Examples shipped with the code

| File | Purpose |
|---|---|
| `examples/example_input.txt` | 13 values for the positional form |
| `examples/sample_cultivar_{0,1,2}.json` | One correctly classified test wine per cultivar |
| `examples/misclassified_test_sample_134.json` | Reproduces the single test error (§7.1) |
| `examples/batch_example.csv` | Several wines for `--csv` |
| `examples/examples.json` | All of the above with their true labels (used by the dashboard) |

### 9.4 REST API

`uvicorn api.main:app` starts a FastAPI service. Swagger documentation is at `/docs`.

| Method and path | Purpose |
|---|---|
| `POST /predict` | One sample as a JSON object with the 13 named fields. Returns the cultivar, probabilities, confidence and warnings |
| `POST /predict/batch` | 1 to 1,000 samples in one call |
| `GET /health` | Status (`ok` or `degraded`), whether the model is loaded, its name and the package version |
| `GET /model` | The model card |
| `GET /features` | Feature order, labels and training ranges |
| `GET /metrics` | All experiment results (used by the dashboard) |
| `GET /examples` | Real held-out samples for each cultivar |
| `GET /` | The web dashboard |

Validation uses Pydantic schemas with `extra="forbid"`, `ge=0` and `allow_inf_nan=False`. A missing, extra, negative, non-finite or
non-numeric field is rejected with HTTP 422 and a message naming the field. The OD280/OD315 field accepts its original name,
`od280/od315_of_diluted_wines`, as an alias.

---

## 10. Software quality and verification

| Area | Implementation |
|---|---|
| Structure | An installable package `src/wine_classifier/` with one responsibility per module: `config`, `data`, `eda`, `models`, `evaluation`, `scaling`, `inference`, `training`, `viz` |
| Single source of truth | Seeds, split size, number of folds, the k grid and the feature order live only in `config.py` |
| Tests | 34 pytest cases (21 test functions, some parametrised) |
| Linting | Ruff (pyflakes, pycodestyle, isort, bugbear, pyupgrade, simplify, pep8-naming), plus `ruff format` |
| Container | `Dockerfile` (python:3.12-slim, trains at build time, non-root user) |
| Task runner | `make install`, `make train`, `make predict`, `make test`, `make lint`, `make serve`, `make notebook`, `make all` |

What the tests check:

| Test file | What is verified |
|---|---|
| `test_data_and_pipeline.py` (9) | Data shape and feature order; split is 80/20, stratified and deterministic; CV object matches the assessment; scaler is fitted on training folds only; all required candidates exist; the scaled pipeline is invariant to feature units; the model beats the baseline clearly; selection picks the top CV score |
| `test_inference.py` (17) | Accepts lists, mappings and numeric strings; rejects each kind of bad input; returns an ID and probabilities that sum to 1; warns on unit errors; CLI JSON output; every shipped example predicts its true cultivar; exit code 2 on a wrong count; CSV batches |
| `test_api.py` (8) | `/health`; a valid `/predict`; 422 for each malformed payload; batch and metadata endpoints; range warnings over HTTP |

---

## 11. Threats to validity and limitations

**Internal validity**

* *Sample size.* The test-set estimates have intervals about 14 points wide. Claims finer than that rest on CV, which is itself noisy at n = 142.
* *A single split.* The 80/20 split is fixed by the assessment (seed 42). A different seed would move test accuracy by a step or two. Repeated CV covers this for model *comparison*, not for the final reported number.
* *Selection over 18 configurations.* This is handled by nested CV, but only for the two tuned families.

**External validity**

* *Provenance.* One region, one historical study and one laboratory, and only 13 of the original ≈ 30 measurements. Performance on new
  vintages, other instruments or other regions is untested. The range check catches only gross shifts, not subtle drift.
* *Units.* The source does not document units, so a deployment must agree on them explicitly (§8).

**Construct and modelling choices**

* *Model set.* As the assessment requires, only a baseline, KNN and logistic regression were compared. LDA, SVMs or tree ensembles might
  match them, but there is little headroom at this ceiling.
* *Distance metric.* Distance-weighted KNN, or a Mahalanobis metric that would undo the double counting of collinear phenolics, are natural extensions.
* *Skewed features.* A log transform of proline, magnesium and malic acid could tighten the neighbourhoods. It was not needed here.
* *Calibration.* Probabilities are reported but not formally calibrated. With n = 36, a reliability diagram would not be informative.

**Engineering**

* *The final model is trained on 142 samples.* It therefore matches the reported test metrics exactly. Refitting on all 178 samples would
  use about 25 % more data, but would leave no untouched evaluation. That trade-off is documented rather than hidden.
* *Version coupling.* A joblib pickle should be loaded with the scikit-learn version that created it (recorded in the model card).
  Re-running `python train.py` regenerates it for any environment in about 16 s. Only load model files from a trusted source (see `SECURITY.md`).

---

## 12. Reproducibility (Task 6)

| Item | Value |
|---|---|
| Hardware | A laptop CPU. No GPU is needed |
| Operating systems tested | Windows 11 (development). The Docker image uses Debian (python:3.12-slim) |
| Python | 3.12.10 (the package requires 3.12 or later, above the assessment's minimum of 3.10) |
| Key libraries | scikit-learn 1.9.1 · NumPy 2.5.5 · pandas 3.1.2 · SciPy 1.18.1 · matplotlib 3.11.2 · seaborn 0.13.2 · joblib 1.6.0 · FastAPI 0.166.0 · Pydantic 2.14.4 |
| Seeds | `random_state = 42` for the split, CV shuffle, repeated CV, logistic regression and the bootstrap. Seed 43 for the inner nested-CV folds |
| Runtime of `python train.py` | about 16 s, including all 12 figures, nested and repeated CV and the bootstrap |
| Determinism | Two runs produce identical metrics and model coefficients |

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python train.py                                        # writes artifacts/, figures and metrics
python predict.py --json examples/sample_cultivar_0.json
pytest -q                                              # 34 passed
```

**Outputs of one training run:**

| Path | Contents |
|---|---|
| `artifacts/model.joblib`, `artifacts/model_card.json` | The deployed pipeline and its metadata |
| `artifacts/figures/01…12_*.png` | The 12 figures in this report |
| `artifacts/metrics/eda_summary.json` | Shape, missing values, duplicates, class balance, first 10 rows |
| `artifacts/metrics/cv_results.csv`, `cv_fold_scores.csv` | CV summary and every per-fold score |
| `artifacts/metrics/test_metrics.json`, `test_results_all_models.csv` | Test metrics of the selected model and of every candidate |
| `artifacts/metrics/experiment_summary.json` | Nested CV, repeated CV, paired tests and runtime |
| `artifacts/metrics/error_analysis.json` | Every error, explained |
| `artifacts/metrics/scaling_experiment.json` | The special-question experiment |
| `artifacts/metrics/RESULTS.md` | All of the above as tables |
| `examples/*` | Ready-to-use inputs |

---

## 13. Conclusion

The four research questions are answered as follows:

* **RQ1 (validity).** Fitting every transformation inside a `Pipeline`, using identical stratified folds and opening the test set once
  gives an estimate free of leakage. Wilson and bootstrap intervals, nested CV and repeated CV show how far that estimate can be trusted.
* **RQ2 (mechanism).** KNN's dependence on scale is not a nuance but the dominant effect. Without scaling, one feature (proline) decides
  99.7 % of every distance, and standardisation adds about +0.27 macro-F1.
* **RQ3 (choice).** Logistic regression is selected on cross-validation (0.980 macro-F1) and confirmed by nested CV, repeated CV and the
  held-out test (97.2 % accuracy, macro-F1 0.971). A one-sample test advantage for KNN is not grounds to re-rank.
* **RQ4 (deployment).** The evaluated pipeline is the served pipeline, with validated inputs and range warnings. The special-question
  experiment shows why that last safeguard matters: a units mismatch at serving time costs 70 points of accuracy, and no amount of
  modelling can prevent it.

---

## 14. Declaration of AI assistance

An AI coding assistant (Claude, by Anthropic) was used to help write code, tests and documentation. All design decisions,
experimental results and claims in this report were reviewed by the author and verified by running the code. Every number above is
produced by `python train.py`.

---

## References

1. Forina, M., Leardi, R., Armanino, C., & Lanteri, S. (1988). *PARVUS: An extendable package of programs for data exploration, classification and correlation.* Elsevier, Amsterdam.
2. Aeberhard, S., & Forina, M. (1991). *Wine* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5PC7J
3. Pedregosa, F., Varoquaux, G., Gramfort, A., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
4. Cawley, G. C., & Talbot, N. L. C. (2010). On over-fitting in model selection and subsequent selection bias in performance evaluation. *Journal of Machine Learning Research*, 11, 2079–2107.
5. Varma, S., & Simon, R. (2006). Bias in error estimation when using cross-validation for model selection. *BMC Bioinformatics*, 7, 91.
6. Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. *Journal of the American Statistical Association*, 22(158), 209–212.
7. Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data*, 6(4), 1–21.
8. scikit-learn developers. *Common pitfalls and recommended practices.* https://scikit-learn.org/stable/common_pitfalls.html
9. Cover, T., & Hart, P. (1967). Nearest neighbor pattern classification. *IEEE Transactions on Information Theory*, 13(1), 21–27.
10. Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap.* Chapman & Hall.
11. Wilcoxon, F. (1945). Individual comparisons by ranking methods. *Biometrics Bulletin*, 1(6), 80–83.
12. Sokolova, M., & Lapalme, G. (2009). A systematic analysis of performance measures for classification tasks. *Information Processing & Management*, 45(4), 427–437.

---

## Appendix A. Descriptive statistics of all 13 features

Full data set (n = 178). CV = coefficient of variation (SD / mean). Class means are per cultivar.

| Feature | Min | Max | Mean | SD | CV % | Skew | Mean c0 | Mean c1 | Mean c2 |
|---|---|---|---|---|---|---|---|---|---|
| Alcohol | 11.03 | 14.83 | 13.00 | 0.812 | 6.2 | −0.05 | 13.74 | 12.28 | 13.15 |
| Malic acid | 0.74 | 5.80 | 2.336 | 1.12 | 47.8 | +1.03 | 2.011 | 1.933 | 3.334 |
| Ash | 1.36 | 3.23 | 2.367 | 0.274 | 11.6 | −0.18 | 2.456 | 2.245 | 2.437 |
| Alcalinity of ash | 10.6 | 30.0 | 19.49 | 3.34 | 17.1 | +0.21 | 17.04 | 20.24 | 21.42 |
| Magnesium | 70 | 162 | 99.74 | 14.3 | 14.3 | +1.09 | 106.3 | 94.55 | 99.31 |
| Total phenols | 0.98 | 3.88 | 2.295 | 0.626 | 27.3 | +0.09 | 2.840 | 2.259 | 1.679 |
| Flavanoids | 0.34 | 5.08 | 2.029 | 0.999 | 49.2 | +0.03 | 2.982 | 2.081 | 0.782 |
| Non-flavanoid phenols | 0.13 | 0.66 | 0.362 | 0.124 | 34.4 | +0.45 | 0.290 | 0.364 | 0.448 |
| Proanthocyanins | 0.41 | 3.58 | 1.591 | 0.572 | 36.0 | +0.51 | 1.899 | 1.630 | 1.154 |
| Colour intensity | 1.28 | 13.0 | 5.058 | 2.32 | 45.8 | +0.86 | 5.528 | 3.087 | 7.396 |
| Hue | 0.48 | 1.71 | 0.957 | 0.229 | 23.9 | +0.02 | 1.062 | 1.056 | 0.683 |
| OD280/OD315 | 1.27 | 4.00 | 2.612 | 0.710 | 27.2 | −0.30 | 3.158 | 2.785 | 1.684 |
| Proline | 278 | 1,680 | 746.9 | 315 | 42.2 | +0.76 | 1,116 | 519.5 | 629.9 |

## Appendix B. Univariate tests for all 13 features (training split, n = 142)

| Rank | Feature | ANOVA F | p (ANOVA) | Kruskal H | p (Kruskal) | η² |
|---|---|---|---|---|---|---|
| 1 | Flavanoids | 224.8 | 2.8 × 10⁻⁴⁴ | 104.6 | 1.9 × 10⁻²³ | 0.764 |
| 2 | Proline | 161.5 | 5.7 × 10⁻³⁷ | 92.5 | 8.0 × 10⁻²¹ | 0.699 |
| 3 | OD280/OD315 | 144.8 | 1.0 × 10⁻³⁴ | 84.8 | 3.9 × 10⁻¹⁹ | 0.676 |
| 4 | Colour intensity | 103.9 | 2.5 × 10⁻²⁸ | 96.3 | 1.2 × 10⁻²¹ | 0.599 |
| 5 | Alcohol | 98.5 | 2.3 × 10⁻²⁷ | 85.4 | 2.9 × 10⁻¹⁹ | 0.586 |
| 6 | Hue | 79.5 | 9.4 × 10⁻²⁴ | 73.3 | 1.2 × 10⁻¹⁶ | 0.534 |
| 7 | Total phenols | 72.3 | 2.9 × 10⁻²² | 73.6 | 1.0 × 10⁻¹⁶ | 0.510 |
| 8 | Malic acid | 29.1 | 2.8 × 10⁻¹¹ | 43.8 | 3.1 × 10⁻¹⁰ | 0.295 |
| 9 | Alcalinity of ash | 27.5 | 8.5 × 10⁻¹¹ | 45.3 | 1.5 × 10⁻¹⁰ | 0.284 |
| 10 | Proanthocyanins | 23.3 | 1.8 × 10⁻⁹ | 47.4 | 5.1 × 10⁻¹¹ | 0.251 |
| 11 | Non-flavanoid phenols | 20.8 | 1.3 × 10⁻⁸ | 30.4 | 2.5 × 10⁻⁷ | 0.230 |
| 12 | Ash | 12.9 | 7.5 × 10⁻⁶ | 19.2 | 6.8 × 10⁻⁵ | 0.156 |
| 13 | Magnesium | 9.2 | 1.7 × 10⁻⁴ | 34.5 | 3.1 × 10⁻⁸ | 0.117 |

PCA of the standardised training data, cumulative explained variance: PC1 35.8 %, PC2 55.1 %, PC3 66.1 %, PC4 73.4 %, PC5 80.1 %, PC6 85.2 %.

## Appendix C. Macro-F1 on each CV fold, all 18 configurations

| Model | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|
| Baseline (most frequent) | 0.195 | 0.195 | 0.188 | 0.188 | 0.188 |
| Logistic regression | 0.932 | 1.000 | 1.000 | 1.000 | 0.967 |
| KNN k = 1 | 0.859 | 0.970 | 0.933 | 0.930 | 0.930 |
| KNN k = 3 | 0.894 | 0.939 | 0.967 | 0.965 | 0.930 |
| KNN k = 5 | 0.894 | 1.000 | 0.967 | 0.930 | 0.967 |
| KNN k = 7 | 0.894 | 1.000 | 1.000 | 0.930 | 0.967 |
| KNN k = 9 | 0.894 | 1.000 | 0.967 | 0.930 | 0.967 |
| KNN k = 11 | 0.894 | 1.000 | 1.000 | 0.930 | 0.967 |
| KNN k = 15 | 0.894 | 1.000 | 0.967 | 0.967 | 0.967 |
| KNN k = 21 | 0.894 | 1.000 | 1.000 | 0.930 | 0.967 |
| KNN k = 1, unscaled | 0.665 | 0.738 | 0.767 | 0.707 | 0.857 |
| KNN k = 3, unscaled | 0.585 | 0.687 | 0.745 | 0.655 | 0.738 |
| KNN k = 5, unscaled | 0.657 | 0.660 | 0.736 | 0.655 | 0.717 |
| KNN k = 7, unscaled | 0.695 | 0.689 | 0.667 | 0.619 | 0.700 |
| KNN k = 9, unscaled | 0.626 | 0.748 | 0.720 | 0.619 | 0.707 |
| KNN k = 11, unscaled | 0.667 | 0.718 | 0.720 | 0.619 | 0.742 |
| KNN k = 15, unscaled | 0.731 | 0.679 | 0.720 | 0.597 | 0.742 |
| KNN k = 21, unscaled | 0.764 | 0.650 | 0.720 | 0.589 | 0.742 |

## Appendix D. Coefficients of the deployed logistic regression

Standardised features, so each value is the change in the class logit per +1 SD. `lbfgs` converged in 17 iterations.

| Feature | Cultivar 0 | Cultivar 1 | Cultivar 2 |
|---|---|---|---|
| Alcohol | +0.717 | −0.862 | +0.144 |
| Malic acid | +0.168 | −0.512 | +0.345 |
| Ash | +0.460 | −0.807 | +0.347 |
| Alcalinity of ash | −0.835 | +0.466 | +0.369 |
| Magnesium | +0.039 | −0.144 | +0.105 |
| Total phenols | +0.226 | +0.062 | −0.289 |
| Flavanoids | +0.705 | +0.198 | −0.903 |
| Non-flavanoid phenols | −0.108 | +0.111 | −0.002 |
| Proanthocyanins | +0.125 | +0.370 | −0.496 |
| Colour intensity | +0.220 | −1.096 | +0.876 |
| Hue | +0.075 | +0.630 | −0.706 |
| OD280/OD315 | +0.700 | −0.131 | −0.569 |
| Proline | +0.927 | −1.010 | +0.083 |
| *Intercept* | +0.313 | +0.886 | −1.198 |

## Appendix E. Every test prediction of the deployed model

Index = row in `load_wine()`. ✗ marks the one error.

| Index | True | Pred. | P(0) | P(1) | P(2) | | Index | True | Pred. | P(0) | P(1) | P(2) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 7 | 0 | 0 | 0.999 | 0.000 | 0.000 | | 98 | 1 | 1 | 0.048 | 0.952 | 0.000 |
| 10 | 0 | 0 | 1.000 | 0.000 | 0.000 | | 100 | 1 | 1 | 0.002 | 0.997 | 0.000 |
| 14 | 0 | 0 | 1.000 | 0.000 | 0.000 | | 102 | 1 | 1 | 0.031 | 0.961 | 0.007 |
| 18 | 0 | 0 | 1.000 | 0.000 | 0.000 | | 105 | 1 | 1 | 0.001 | 0.997 | 0.002 |
| 20 | 0 | 0 | 0.993 | 0.007 | 0.000 | | 108 | 1 | 1 | 0.000 | 1.000 | 0.000 |
| 22 | 0 | 0 | 0.993 | 0.007 | 0.000 | | 112 | 1 | 1 | 0.050 | 0.910 | 0.039 |
| 28 | 0 | 0 | 0.992 | 0.008 | 0.000 | | 121 | 1 | 1 | 0.290 | 0.707 | 0.003 |
| 38 | 0 | 0 | 0.659 | 0.340 | 0.001 | | 129 | 1 | 1 | 0.011 | 0.943 | 0.047 |
| 42 | 0 | 0 | 1.000 | 0.000 | 0.000 | | 130 | 2 | 2 | 0.017 | 0.382 | 0.601 |
| 48 | 0 | 0 | 0.992 | 0.007 | 0.001 | | 132 | 2 | 2 | 0.001 | 0.045 | 0.954 |
| 51 | 0 | 0 | 0.999 | 0.001 | 0.000 | | **134** | **2** | **1 ✗** | **0.007** | **0.540** | **0.453** |
| 58 | 0 | 0 | 1.000 | 0.000 | 0.000 | | 143 | 2 | 2 | 0.042 | 0.091 | 0.868 |
| 60 | 1 | 1 | 0.005 | 0.981 | 0.014 | | 155 | 2 | 2 | 0.001 | 0.001 | 0.998 |
| 62 | 1 | 1 | 0.033 | 0.962 | 0.005 | | 164 | 2 | 2 | 0.001 | 0.001 | 0.998 |
| 64 | 1 | 1 | 0.001 | 0.999 | 0.001 | | 166 | 2 | 2 | 0.002 | 0.000 | 0.997 |
| 66 | 1 | 1 | 0.043 | 0.957 | 0.000 | | 173 | 2 | 2 | 0.003 | 0.000 | 0.997 |
| 93 | 1 | 1 | 0.003 | 0.997 | 0.000 | | 176 | 2 | 2 | 0.004 | 0.001 | 0.996 |
| 94 | 1 | 1 | 0.002 | 0.998 | 0.000 | | 177 | 2 | 2 | 0.001 | 0.000 | 0.999 |

## Appendix F. Figure index

| Figure | File | Shows |
|---|---|---|
| 1 | `01_class_balance.png` | Class counts, overall and per partition |
| 2 | `02_feature_distributions.png` | Distributions of proline, flavanoids and colour intensity per cultivar |
| 3 | `03_correlation_heatmap.png` | Pearson correlation matrix |
| 4 | `04_feature_scales.png` | Raw feature ranges on a log axis |
| 5 | `05_discriminative_power.png` | η² per feature |
| 6 | `06_pca_projection.png` | PCA of standardised training data |
| 7 | `07_knn_k_and_scaling.png` | KNN macro-F1 against k, scaled and unscaled |
| 8 | `08_cv_model_comparison.png` | Per-fold macro-F1 of every candidate |
| 9 | `09_confusion_matrix.png` | Test confusion matrix, counts and normalised |
| 10 | `10_per_class_metrics.png` | Test precision, recall and F1 per class |
| 11 | `11_test_confidence.png` | Highest probability per test sample |
| 12 | `12_scale_sensitivity.png` | The colour-intensity scaling experiment |

## Appendix G. Glossary

| Term | Meaning in this report |
|---|---|
| Cultivar | A grape variety. The three classes to predict |
| Data leakage | Information from the evaluation data influencing training, which makes scores optimistic |
| Stratified | A split or fold that keeps the class proportions of the full data set |
| Pipeline | A scikit-learn object that chains preprocessing and a model, so both are fitted together |
| Standardisation | Rescaling each feature to mean 0 and SD 1, using training statistics |
| Macro-F1 | The unweighted mean of the per-class F1 scores |
| Nested CV | CV whose inner loop tunes hyper-parameters and whose outer loop evaluates the tuned procedure |
| Out-of-fold prediction | The prediction for a training sample made by the CV model that did not see it |
| Wilson interval | A confidence interval for a proportion that remains accurate for small n and values near 0 or 1 |
| Logit driver | One feature's contribution to the log-odds between two classes in logistic regression |
| Train/serve mismatch | A difference between how features are produced at training time and at prediction time |
