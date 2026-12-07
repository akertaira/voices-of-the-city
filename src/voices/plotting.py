"""One consistent, print-friendly figure style for the whole report.

Colours are the validated categorical palette (fixed slot order, never cycled).
Scatter plots never use more than three hues: 6 languages / 7 topics are shown as
small multiples (one highlighted group per panel, everything else in light grey).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .config import FIGURES  # noqa: E402

PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUE, ORANGE, AQUA, YELLOW = PALETTE[:4]
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
BACKGROUND_POINTS = "#dcdcdc"
SEQ_BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def setup() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 220,
            "font.family": "DejaVu Sans",
            "font.size": 7.5,
            "axes.titlesize": 8,
            "axes.titleweight": "bold",
            "axes.titlecolor": INK,
            "axes.labelsize": 7.5,
            "axes.labelcolor": INK2,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.5,
            "grid.linestyle": "-",
            "xtick.color": INK2,
            "ytick.color": INK2,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "legend.fontsize": 7,
            "legend.frameon": False,
            "lines.linewidth": 1.6,
            "lines.markersize": 4,
            "text.color": INK,
        }
    )


def savefig(fig, name: str) -> Path:
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / f"{name}.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def highlight_strip(
    axes,
    xy: np.ndarray,
    groups: np.ndarray,
    order: list[str],
    titles: list[str] | None = None,
    color: str = BLUE,
    size: float = 2.0,
) -> None:
    """Small multiples: panel i shows group order[i] in colour over all points in grey."""
    titles = titles or order
    for ax, g, title in zip(axes, order, titles, strict=True):
        mask = groups == g
        ax.scatter(xy[~mask, 0], xy[~mask, 1], s=size * 0.6, c=BACKGROUND_POINTS, linewidths=0, rasterized=True)
        ax.scatter(xy[mask, 0], xy[mask, 1], s=size, c=color, linewidths=0, rasterized=True)
        ax.set_title(title, fontsize=7.5)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)


def errorbar_kw(color: str = BLUE) -> dict:
    return dict(fmt="o", color=color, ecolor=color, elinewidth=1.0, capsize=2.5, markersize=4, linewidth=0)
