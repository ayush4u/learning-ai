"""Matplotlib helpers for consistent, publication-quality plots."""
from __future__ import annotations
import matplotlib as mpl
import matplotlib.pyplot as plt


def set_mpl_style(font_size: int = 12) -> None:
    mpl.rcParams.update({
        "figure.figsize": (7, 4),
        "axes.grid": True,
        "axes.grid.which": "both",
        "grid.alpha": 0.3,
        "font.size": font_size,
        "axes.titlesize": font_size + 1,
        "axes.labelsize": font_size,
        "legend.fontsize": font_size - 1,
        "xtick.labelsize": font_size - 1,
        "ytick.labelsize": font_size - 1,
    })

__all__ = ["set_mpl_style", "plt"]
