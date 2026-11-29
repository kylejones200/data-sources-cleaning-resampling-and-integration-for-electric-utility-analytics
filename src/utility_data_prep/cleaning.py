"""Load, clean and resample smart meter readings; summarise SCADA frequency.

These are the article's ``load_smart_meter_data`` and ``clean_and_resample``
steps, with the result reported through logging instead of print.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from utility_data_prep.config import (
    CONSUMPTION_COLUMN,
    FREQUENCY_COLUMN,
    RAW_CONSUMPTION_COLUMN,
    TIMESTAMP_COLUMN,
)


@dataclass(frozen=True)
class SeriesSummary:
    """Count and spread of one numeric series.

    Attributes:
        count: Number of values.
        mean: Mean, in the series unit.
        std: Sample standard deviation, in the series unit.
        minimum: Smallest value.
        maximum: Largest value.
    """

    count: int
    mean: float
    std: float
    minimum: float
    maximum: float


def load_smart_meter_data(file_path: Path) -> pd.DataFrame:
    """Read smart meter readings and rename the consumption column as the article does.

    Args:
        file_path: CSV with ``timestamp`` and ``consumption_kwh`` columns.

    Returns:
        Frame with ``timestamp`` and ``Consumption_kWh`` columns.
    """
    frame = pd.read_csv(file_path, parse_dates=[TIMESTAMP_COLUMN])
    return frame.rename(columns={RAW_CONSUMPTION_COLUMN: CONSUMPTION_COLUMN})


def clean_and_resample(frame: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Sort by time, average to ``rule`` intervals, and forward-fill empty intervals.

    Forward fill carries the last good hourly mean across a gap, so a missing
    reading never becomes zero consumption.

    Args:
        frame: Readings with a ``timestamp`` column and ``Consumption_kWh``.
        rule: pandas offset alias of the target interval (``"h"`` in the article).

    Returns:
        Frame indexed by interval start with the mean ``Consumption_kWh``.
    """
    resampled = frame.set_index(TIMESTAMP_COLUMN).sort_index().resample(rule).mean()
    resampled[CONSUMPTION_COLUMN] = resampled[CONSUMPTION_COLUMN].ffill()
    return resampled


def summarize_series(values: pd.Series) -> SeriesSummary:
    """Summarise a numeric series.

    Args:
        values: Series to summarise.

    Returns:
        Count, mean, standard deviation, minimum and maximum.
    """
    return SeriesSummary(
        count=int(values.count()),
        mean=float(values.mean()),
        std=float(values.std()),
        minimum=float(values.min()),
        maximum=float(values.max()),
    )


def summarize_frequency(scada: pd.DataFrame) -> SeriesSummary:
    """Summarise the SCADA grid frequency column.

    Args:
        scada: Frame with a ``frequency_hz`` column.

    Returns:
        Summary in Hz.
    """
    return summarize_series(scada[FREQUENCY_COLUMN])
