"""The article's two figures, drawn with the shared article style."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

from utility_data_prep.config import (
    CONSUMPTION_COLUMN,
    FREQUENCY_COLUMN,
    TIMESTAMP_COLUMN,
)

STYLE_PATH = Path(__file__).with_name("article.mplstyle")  # shared Medium article style
FIGURE_SIZE_IN = (12, 4)  # width, height in inches, as in the article
DATA_COLOR = "black"
SMART_METER_FIGURE = "smart_meter_hourly.png"
SCADA_FIGURE = "scada_frequency.png"
PNG_METADATA = {"Software": None}  # drop the matplotlib version so reruns are byte-identical


def apply_article_style() -> None:
    """Load the shared article style for every figure drawn afterwards."""
    plt.style.use(STYLE_PATH)


def save_figure(fig: Figure, path: Path, show: bool) -> Path:
    """Save a figure, then optionally show it, then close it.

    Args:
        fig: Figure to save.
        path: Output file path; parent directories are created.
        show: Display the figure after saving.

    Returns:
        The path written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, metadata=PNG_METADATA)
    if show:
        plt.show()
    plt.close(fig)
    return path


def plot_consumption(hourly: pd.DataFrame, figures_dir: Path, show: bool) -> Path:
    """Plot hourly smart meter consumption.

    Args:
        hourly: Output of ``clean_and_resample`` (indexed by hour).
        figures_dir: Directory for the PNG.
        show: Display the figure after saving.

    Returns:
        Path of the saved figure.
    """
    fig, ax = plt.subplots(figsize=FIGURE_SIZE_IN)
    ax.plot(hourly.index, hourly[CONSUMPTION_COLUMN], color=DATA_COLOR)
    ax.set_xlabel("Time")
    ax.set_ylabel("Consumption (kWh)")
    ax.set_title("Hourly Smart Meter Consumption")
    return save_figure(fig, figures_dir / SMART_METER_FIGURE, show)


def plot_scada(scada: pd.DataFrame, figures_dir: Path, show: bool) -> Path:
    """Plot SCADA grid frequency.

    Args:
        scada: Frame with ``timestamp`` and ``frequency_hz`` columns.
        figures_dir: Directory for the PNG.
        show: Display the figure after saving.

    Returns:
        Path of the saved figure.
    """
    fig, ax = plt.subplots(figsize=FIGURE_SIZE_IN)
    ax.plot(scada[TIMESTAMP_COLUMN], scada[FREQUENCY_COLUMN], color=DATA_COLOR)
    ax.set_xlabel("Time")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_title("Synthetic SCADA Grid Frequency")
    return save_figure(fig, figures_dir / SCADA_FIGURE, show)
