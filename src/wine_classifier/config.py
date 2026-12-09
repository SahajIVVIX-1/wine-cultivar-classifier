"""Single source of truth for constants, paths and the assessment's fixed protocol.

Every value that the assessment fixes (split ratio, seeds, fold count) lives here so
that training, evaluation, inference and tests cannot drift apart.
"""

from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
FIGURES_DIR = ARTIFACTS_DIR / "figures"
METRICS_DIR = ARTIFACTS_DIR / "metrics"
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
MODEL_CARD_PATH = ARTIFACTS_DIR / "model_card.json"
EXAMPLES_DIR = PROJECT_ROOT / "examples"

# ------------------------------------------------------------------------ protocol
RANDOM_STATE = 42  # fixed by the assessment for the split and the CV shuffle
TEST_SIZE = 0.20  # 80 % train / 20 % held-out test
N_SPLITS = 5  # 5-fold StratifiedKFold on the training partition only
PRIMARY_METRIC = "f1_macro"  # model-selection criterion (class-balanced)

# Candidate neighbourhood sizes for KNN. Odd values avoid exact two-way vote ties.
KNN_NEIGHBORS = (1, 3, 5, 7, 9, 11, 15, 21)

# ------------------------------------------------------------------------- dataset
# Canonical feature order. predict.py and the API rely on this exact order.
FEATURE_NAMES: tuple[str, ...] = (
    "alcohol",
    "malic_acid",
    "ash",
    "alcalinity_of_ash",
    "magnesium",
    "total_phenols",
    "flavanoids",
    "nonflavanoid_phenols",
    "proanthocyanins",
    "color_intensity",
    "hue",
    "od280/od315_of_diluted_wines",
    "proline",
)
N_FEATURES = len(FEATURE_NAMES)

# Human-readable labels with units, used in figures, the CLI and the web UI.
FEATURE_LABELS: dict[str, str] = {
    "alcohol": "Alcohol (% v/v)",
    "malic_acid": "Malic acid (g/L)",
    "ash": "Ash (g/L)",
    "alcalinity_of_ash": "Alcalinity of ash",
    "magnesium": "Magnesium (mg/L)",
    "total_phenols": "Total phenols",
    "flavanoids": "Flavanoids",
    "nonflavanoid_phenols": "Non-flavanoid phenols",
    "proanthocyanins": "Proanthocyanins",
    "color_intensity": "Colour intensity",
    "hue": "Hue",
    "od280/od315_of_diluted_wines": "OD280/OD315 ratio",
    "proline": "Proline (mg/L)",
}

TARGET_NAMES: tuple[str, ...] = ("class_0", "class_1", "class_2")
CLASS_LABELS: dict[int, str] = {0: "Cultivar 0", 1: "Cultivar 1", 2: "Cultivar 2"}

DATASET_SOURCE = "https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html"
UCI_SOURCE = "https://archive.ics.uci.edu/dataset/109/wine"


def ensure_dirs() -> None:
    """Create every output directory used by the pipeline."""
    for directory in (ARTIFACTS_DIR, FIGURES_DIR, METRICS_DIR, EXAMPLES_DIR):
        directory.mkdir(parents=True, exist_ok=True)
