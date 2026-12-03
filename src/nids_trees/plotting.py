"""Style graphique commun et helpers de sauvegarde."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import FIG_DIR

PALETTE = ["#2E5EAA", "#E07A1F", "#3A9D5D", "#C23B4E", "#7B5EA7",
           "#8C6D46", "#D17BB0", "#6E7B8B", "#B5A82E", "#2AA3B8"]

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
    "axes.prop_cycle": matplotlib.cycler(color=PALETTE), "font.size": 10,
})


def save(fig, name: str) -> str:
    path = FIG_DIR / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def heatmap(ax, df: pd.DataFrame, title: str = "", fmt: str = "{:.2f}", cmap="Blues"):
    """Heatmap annotée (matrice de confusion normalisée)."""
    ax.imshow(df.values, cmap=cmap, vmin=0, vmax=1)
    ax.set_xticks(range(df.shape[1]), df.columns, rotation=45, ha="right")
    ax.set_yticks(range(df.shape[0]), df.index)
    ax.grid(False)
    for i in range(df.shape[0]):
        for j in range(df.shape[1]):
            v = df.values[i, j]
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8,
                    color="white" if v > 0.6 else "black")
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Classe réelle")
    ax.set_title(title)
