"""Shared look of all static figures (notebooks, report, slides)."""
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns

BLUE, INK, MUTED, GREY = "#257de0", "#191919", "#666666", "#b5b5b5"
STATIC, ML = "#f47230", "#6a4ce2"      # the two compared policies keep these colours everywhere
FIGURES = Path(__file__).resolve().parent / "figures"


def use_style():
    FIGURES.mkdir(exist_ok=True)
    sns.set_theme(style="whitegrid", rc={
        "font.size": 11, "axes.titlesize": 12.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelcolor": MUTED, "axes.edgecolor": "#cccccc", "grid.color": "#ececec", "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False, "figure.constrained_layout.use": True,
        "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False})


def save(name):
    plt.savefig(FIGURES / f"{name}.png", dpi=300, bbox_inches="tight")
