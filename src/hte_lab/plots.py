"""Figures saved as run artifacts."""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure


def save_parity_plot(
    actual: np.ndarray, predicted: np.ndarray, path: Path, title: str
) -> None:
    """Scatter of predicted against measured yields, with the ideal diagonal.

    Points on the diagonal are perfect predictions; the spread around it shows
    the error at a glance, including where in the yield range it is largest.
    """
    figure = Figure(figsize=(4.5, 4.5), layout="constrained")
    axes = figure.subplots()
    axes.scatter(actual, predicted, s=8, alpha=0.5)
    axes.plot([0, 100], [0, 100], color="gray", linestyle="--", linewidth=1)
    axes.set(
        xlim=(0, 100),
        ylim=(0, 100),
        xlabel="Measured yield, %",
        ylabel="Predicted yield, %",
        title=title,
        aspect="equal",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
