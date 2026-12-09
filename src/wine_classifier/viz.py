"""Shared, publication-style plotting defaults so every figure looks like one family."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: figures are written to disk, never shown

import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402

# Colour-blind-safe class palette (Okabe-Ito subset) used consistently everywhere.
CLASS_COLORS = {0: "#0072B2", 1: "#E69F00", 2: "#009E73"}
CLASS_PALETTE = [CLASS_COLORS[i] for i in range(3)]
ACCENT = "#14213D"
MUTED = "#8A94A6"
SCALED_COLOR = "#0072B2"
UNSCALED_COLOR = "#D55E00"


def set_style() -> None:
    sns.set_theme(context="paper", style="whitegrid", font_scale=1.15)
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
            "axes.titleweight": "bold",
            "axes.titlesize": 12.5,
            "axes.labelsize": 11,
            "axes.edgecolor": "#D0D5DD",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.color": "#EEF0F4",
            "legend.frameon": False,
            "font.family": "DejaVu Sans",
        }
    )


def save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path
