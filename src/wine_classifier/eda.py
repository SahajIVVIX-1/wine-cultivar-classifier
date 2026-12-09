"""Task 1: exploratory data analysis (tables, statistics and figures).

Descriptive checks (shape, missing values, duplicates, balance) use the full dataset, as
the task asks. Anything that could inform modelling, i.e. the ranking of discriminating
features, is computed on the training partition only so the held-out test set stays unseen.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from .config import CLASS_LABELS, FEATURE_LABELS, FEATURE_NAMES, FIGURES_DIR, TARGET_NAMES
from .viz import ACCENT, CLASS_COLORS, CLASS_PALETTE, plt, save, set_style, sns

# The three features plotted for Task 1: one with strong separation of cultivar 0
# (proline), one that orders all three cultivars (flavanoids) and the feature the
# special reasoning question is about (colour intensity).
DISTRIBUTION_FEATURES = ("proline", "flavanoids", "color_intensity")


# ----------------------------------------------------------------------------- tables
def overview(X: pd.DataFrame, y: pd.Series) -> dict:
    """Size, target names, missing values, duplicates and class balance."""
    frame = X.assign(cultivar=y)
    counts = y.value_counts().sort_index()
    return {
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "n_classes": int(y.nunique()),
        "target_names": list(TARGET_NAMES),
        "feature_names": list(FEATURE_NAMES),
        "dtypes": sorted({str(t) for t in X.dtypes}),
        "missing_values_total": int(X.isna().sum().sum()),
        "missing_values_per_feature": {c: int(v) for c, v in X.isna().sum().items()},
        "duplicate_rows": int(frame.duplicated().sum()),
        "duplicate_feature_vectors": int(X.duplicated().sum()),
        "class_counts": {int(k): int(v) for k, v in counts.items()},
        "class_proportions": {int(k): round(float(v), 4) for k, v in (counts / len(y)).items()},
        "imbalance_ratio_max_to_min": round(float(counts.max() / counts.min()), 3),
        "majority_class_rate": round(float(counts.max() / len(y)), 4),
    }


def describe(X: pd.DataFrame) -> pd.DataFrame:
    """Summary statistics plus coefficient of variation and skewness."""
    desc = X.describe().T
    desc["cv"] = desc["std"] / desc["mean"]
    desc["skew"] = X.skew()
    desc["range"] = desc["max"] - desc["min"]
    return desc


def class_means(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    return X.groupby(y).mean().T.rename(columns=CLASS_LABELS)


def discriminative_ranking(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Rank features by one-way ANOVA F and Kruskal-Wallis H across cultivars.

    ANOVA assumes normal, equal-variance groups; Kruskal-Wallis is the rank-based check
    that does not, so agreement between the two makes the ranking more trustworthy.
    The eta-squared effect size gives the share of a feature's variance explained by class.
    """
    rows = []
    groups = [X[y == c] for c in sorted(y.unique())]
    grand = X.mean()
    for feat in X.columns:
        samples = [g[feat].to_numpy() for g in groups]
        f_stat, f_p = stats.f_oneway(*samples)
        h_stat, h_p = stats.kruskal(*samples)
        ss_between = sum(len(s) * (s.mean() - grand[feat]) ** 2 for s in samples)
        ss_total = float(((X[feat] - grand[feat]) ** 2).sum())
        rows.append(
            {
                "feature": feat,
                "anova_F": f_stat,
                "anova_p": f_p,
                "kruskal_H": h_stat,
                "kruskal_p": h_p,
                "eta_squared": ss_between / ss_total,
            }
        )
    out = pd.DataFrame(rows).sort_values("anova_F", ascending=False).reset_index(drop=True)
    out.index = out.index + 1
    out.index.name = "rank"
    return out


def top_correlations(X: pd.DataFrame, n: int = 8) -> pd.DataFrame:
    corr = X.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    pairs = corr.where(mask).stack().rename("pearson_r").reset_index()
    pairs.columns = ["feature_a", "feature_b", "pearson_r"]
    pairs["abs_r"] = pairs["pearson_r"].abs()
    return pairs.sort_values("abs_r", ascending=False).head(n).drop(columns="abs_r")


# ---------------------------------------------------------------------------- figures
def _legend_handles():
    from matplotlib.patches import Patch

    return [Patch(color=CLASS_COLORS[c], label=CLASS_LABELS[c]) for c in range(3)]


def plot_class_balance(y: pd.Series, out: Path) -> Path:
    set_style()
    counts = y.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    bars = ax.bar(
        [CLASS_LABELS[i] for i in counts.index], counts.values, color=CLASS_PALETTE, width=0.62
    )
    for bar, n in zip(bars, counts.values, strict=True):
        ax.annotate(
            f"{n}  ({n / len(y):.1%})",
            (bar.get_x() + bar.get_width() / 2, n),
            ha="center",
            va="bottom",
            xytext=(0, 3),
            textcoords="offset points",
            fontsize=10,
        )
    ax.set_ylabel("Samples")
    ax.set_title("Cultivar balance (n = 178)")
    ax.set_ylim(0, counts.max() * 1.18)
    return save(fig, out)


def plot_distributions(X: pd.DataFrame, y: pd.Series, out: Path) -> Path:
    """Class-conditional histograms + KDEs for the three chosen features."""
    set_style()
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.9))
    for ax, feat in zip(axes, DISTRIBUTION_FEATURES, strict=True):
        for c in range(3):
            sns.histplot(
                X.loc[y == c, feat],
                ax=ax,
                color=CLASS_COLORS[c],
                stat="density",
                alpha=0.28,
                bins=16,
                edgecolor="white",
                linewidth=0.4,
            )
            sns.kdeplot(
                X.loc[y == c, feat], ax=ax, color=CLASS_COLORS[c], linewidth=2, warn_singular=False
            )
        ax.set_xlabel(FEATURE_LABELS[feat])
        ax.set_ylabel("Density" if feat == DISTRIBUTION_FEATURES[0] else "")
        ax.set_title(FEATURE_LABELS[feat].split(" (")[0])
    fig.legend(handles=_legend_handles(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.06))
    fig.suptitle(
        "Class-conditional distributions of three chemical features",
        y=1.13,
        fontweight="bold",
        color=ACCENT,
    )
    return save(fig, out)


def plot_correlation_heatmap(X: pd.DataFrame, out: Path) -> Path:
    set_style()
    corr = X.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    labels = [FEATURE_LABELS[c].split(" (")[0] for c in corr.columns]
    fig, ax = plt.subplots(figsize=(9.5, 8))
    sns.heatmap(
        corr,
        mask=mask,
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        center=0,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 7.5},
        square=True,
        linewidths=0.6,
        linecolor="white",
        cbar_kws={"shrink": 0.75, "label": "Pearson r"},
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
    )
    ax.set_title("Feature correlation matrix (Pearson)")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    ax.grid(False)
    return save(fig, out)


def plot_feature_scales(X: pd.DataFrame, out: Path) -> Path:
    """Raw feature ranges on a log axis: motivates standardisation for distance models."""
    set_style()
    order = X.median().sort_values().index
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.boxplot(data=X[order], orient="h", ax=ax, color="#C9D6EA", fliersize=2.5, linewidth=0.9)
    ax.set_xscale("log")
    ax.set_yticks(range(len(order)), [FEATURE_LABELS[c] for c in order])
    ax.set_xlabel("Raw value (log scale)")
    ax.set_title("Raw feature scales span ~4 orders of magnitude")
    ax.axvline(1, color="#D0D5DD", linewidth=0.8)
    return save(fig, out)


def plot_discriminative_power(ranking: pd.DataFrame, out: Path) -> Path:
    set_style()
    r = ranking.sort_values("eta_squared")
    fig, ax = plt.subplots(figsize=(7.5, 5))
    colors = [ACCENT if v >= 0.5 else "#9DB2D6" for v in r["eta_squared"]]
    ax.barh([FEATURE_LABELS[f] for f in r["feature"]], r["eta_squared"], color=colors)
    for i, (eta, f_stat) in enumerate(zip(r["eta_squared"], r["anova_F"], strict=True)):
        ax.text(eta + 0.01, i, f"F={f_stat:.0f}", va="center", fontsize=8.5, color="#475467")
    ax.set_xlabel(r"$\eta^2$ (share of variance explained by cultivar)")
    ax.set_xlim(0, 1)
    ax.set_title("Univariate discriminative power (training split)")
    return save(fig, out)


def plot_pca(X: pd.DataFrame, y: pd.Series, out: Path) -> tuple[Path, list[float]]:
    """2-D PCA of standardised training features with the top loadings drawn as arrows."""
    set_style()
    Z = StandardScaler().fit_transform(X)
    pca = PCA(n_components=2).fit(Z)
    P = pca.transform(Z)
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    for c in range(3):
        m = (y == c).to_numpy()
        ax.scatter(
            P[m, 0],
            P[m, 1],
            s=30,
            alpha=0.85,
            color=CLASS_COLORS[c],
            edgecolor="white",
            linewidth=0.5,
            label=CLASS_LABELS[c],
        )
    loadings = pca.components_.T * np.sqrt(pca.explained_variance_)
    top = np.argsort(-np.linalg.norm(loadings, axis=1))[:5]
    for i in top:
        ax.arrow(
            0,
            0,
            loadings[i, 0] * 2.6,
            loadings[i, 1] * 2.6,
            color="#475467",
            width=0.012,
            head_width=0.11,
            alpha=0.75,
            length_includes_head=True,
        )
        ax.text(
            loadings[i, 0] * 2.9,
            loadings[i, 1] * 2.9,
            FEATURE_LABELS[X.columns[i]].split(" (")[0],
            fontsize=8.5,
            color="#344054",
            ha="center",
        )
    ev = pca.explained_variance_ratio_
    ax.set_xlabel(f"PC1 ({ev[0]:.1%} variance)")
    ax.set_ylabel(f"PC2 ({ev[1]:.1%} variance)")
    ax.set_title("PCA of standardised features (training split)")
    ax.legend(loc="best")
    return save(fig, out), [float(v) for v in ev]


def run_eda(
    X: pd.DataFrame,
    y: pd.Series,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    figures_dir: Path = FIGURES_DIR,
) -> dict:
    """Run every Task 1 analysis and write the figures. Returns a JSON-safe summary."""
    summary = overview(X, y)
    ranking = discriminative_ranking(X_train, y_train)
    figs = {
        "class_balance": plot_class_balance(y, figures_dir / "01_class_balance.png"),
        "distributions": plot_distributions(X, y, figures_dir / "02_feature_distributions.png"),
        "correlation": plot_correlation_heatmap(X, figures_dir / "03_correlation_heatmap.png"),
        "feature_scales": plot_feature_scales(X, figures_dir / "04_feature_scales.png"),
        "discriminative": plot_discriminative_power(
            ranking, figures_dir / "05_discriminative_power.png"
        ),
    }
    pca_path, pca_ev = plot_pca(X_train, y_train, figures_dir / "06_pca_projection.png")
    figs["pca"] = pca_path

    desc = describe(X)
    summary.update(
        {
            "first_10_rows": X.assign(cultivar=y).head(10).round(3).to_dict(orient="records"),
            "describe": desc.round(4).reset_index(names="feature").to_dict(orient="records"),
            "class_means": class_means(X, y)
            .round(3)
            .reset_index(names="feature")
            .to_dict(orient="records"),
            "discriminative_ranking": ranking.round(6).reset_index().to_dict(orient="records"),
            "top_correlations": top_correlations(X).round(3).to_dict(orient="records"),
            "pca_explained_variance_ratio": [round(v, 4) for v in pca_ev],
            "scale_ratio_max_std_to_min_std": round(float(X.std().max() / X.std().min()), 1),
            "figures": {k: str(v.name) for k, v in figs.items()},
        }
    )
    return summary
