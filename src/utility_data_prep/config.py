"""Run settings and fixed names for the smart meter and SCADA examples.

The defaults are the article's values, so ``python -m utility_data_prep``
reproduces the post's workflow on the published datasets files.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# Column names: the raw CSV uses ``consumption_kwh``; the article renames it on load.
TIMESTAMP_COLUMN = "timestamp"
RAW_CONSUMPTION_COLUMN = "consumption_kwh"
CONSUMPTION_COLUMN = "Consumption_kWh"
FREQUENCY_COLUMN = "frequency_hz"

# Files in kylejones200/datasets (synthetic/smart-meter-scada-cleaning). generate.py there runs
# the article's own data code with np.random.seed(42), because the article sets no seed.
DATASETS_BASE_URL = (
    "https://raw.githubusercontent.com/kylejones200/datasets/main/synthetic/"
    "smart-meter-scada-cleaning"
)
SMART_METER_FILE = "smart_meter_sample.csv"
SCADA_FILE = "scada_frequency.csv"
SMART_METER_SHA256 = "68e275bd757e4e021832b3eb996c9ad7c6c5b9c86d2babfa15c6355558198e3e"
SCADA_SHA256 = "ab7fa842644c5be2e5aa8bd67c861ad7d62048d458d82a226b50987799594a24"

OUTPUT_LOG = Path("output.log")  # results file at the repo root, rewritten by every CLI run
DATA_SOURCES = ("datasets", "generate")  # where the CLI gets its two CSV files


@dataclass(frozen=True)
class SmartMeterConfig:
    """Synthetic smart meter (AMI) readings, as in the article's ``__main__`` block.

    Attributes:
        start: First timestamp (ISO date).
        periods: Number of readings (96 x 15 min = one day).
        interval: Reading interval as a pandas frequency string (15 minutes).
        low_kwh: Lower bound of the uniform consumption draw, kWh per interval.
        high_kwh: Upper bound of the uniform consumption draw, kWh per interval.
    """

    start: str = "2022-01-01"
    periods: int = 96
    interval: str = "15min"
    low_kwh: float = 0.2
    high_kwh: float = 1.5


@dataclass(frozen=True)
class ScadaConfig:
    """Synthetic SCADA grid frequency, as in ``generate_synthetic_scada_data``.

    Attributes:
        start: First timestamp (ISO date).
        periods: Number of readings (1,440 x 1 min = one day).
        interval: Reading interval as a pandas frequency string (1 minute).
        nominal_hz: Nominal grid frequency, Hz.
        noise_std_hz: Standard deviation of the Gaussian noise, Hz.
    """

    start: str = "2022-01-01"
    periods: int = 1440
    interval: str = "min"
    nominal_hz: float = 60.0
    noise_std_hz: float = 0.02


@dataclass(frozen=True)
class GeneratorConfig:
    """Seeded generator that reproduces the datasets files offline.

    Attributes:
        seed: Seed for NumPy's legacy global generator (the datasets repo uses 42).
    """

    seed: int = 42


@dataclass(frozen=True)
class ResampleConfig:
    """Cleaning and resampling settings.

    Attributes:
        rule: Target interval as a pandas offset alias (hourly).
    """

    rule: str = "h"


@dataclass(frozen=True)
class OutputConfig:
    """Where the CLI writes files.

    Attributes:
        data_dir: Directory for the smart meter CSV the workflow writes and reloads.
        figures_dir: Directory for the two figures.
        show: Display figures after saving them.
    """

    data_dir: Path = Path("data")
    figures_dir: Path = Path("figures")
    show: bool = False


@dataclass(frozen=True)
class RunConfig:
    """All settings for one CLI run."""

    meter: SmartMeterConfig = field(default_factory=SmartMeterConfig)
    scada: ScadaConfig = field(default_factory=ScadaConfig)
    generator: GeneratorConfig = field(default_factory=GeneratorConfig)
    resample: ResampleConfig = field(default_factory=ResampleConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
