"""Get the smart meter and SCADA data: download from kylejones200/datasets or generate.

Both routes give the same bytes. The datasets files were written by the article's
own generator code with ``np.random.seed(42)``; ``generate_article_data`` makes the
same draws in the same order (uniform meter readings first, then Gaussian
frequency noise) from a ``RandomState`` seeded the same way.
"""

from __future__ import annotations

import hashlib
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

from utility_data_prep.config import (
    DATASETS_BASE_URL,
    FREQUENCY_COLUMN,
    RAW_CONSUMPTION_COLUMN,
    SCADA_FILE,
    SCADA_SHA256,
    SMART_METER_FILE,
    SMART_METER_SHA256,
    TIMESTAMP_COLUMN,
    GeneratorConfig,
    ScadaConfig,
    SmartMeterConfig,
)

DOWNLOAD_TIMEOUT_SECONDS = 60


class ChecksumMismatchError(ValueError):
    """Raised when downloaded bytes do not match the expected SHA-256."""


@dataclass(frozen=True)
class ArticleData:
    """The two raw tables the article works with.

    Attributes:
        smart_meter: 15-minute readings with ``timestamp`` and ``consumption_kwh``.
        scada: 1-minute readings with ``timestamp`` and ``frequency_hz``.
    """

    smart_meter: pd.DataFrame
    scada: pd.DataFrame


def generate_smart_meter_data(config: SmartMeterConfig, rng: np.random.RandomState) -> pd.DataFrame:
    """Draw uniform 15-minute consumption readings, as the article's ``__main__`` block does.

    Args:
        config: Smart meter settings.
        rng: Random generator; the draw consumes ``config.periods`` uniforms.

    Returns:
        Frame with ``timestamp`` and ``consumption_kwh`` columns.
    """
    stamps = pd.date_range(config.start, periods=config.periods, freq=config.interval)
    # Same draws as rng.uniform(low, high): one random_sample per reading, scaled and shifted.
    # Written out as separate multiply and add because NumPy's uniform may fuse them (FMA) on
    # some CPUs, which changes the last bit and breaks byte equality with the datasets file.
    unit = rng.random_sample(config.periods)
    consumption = config.low_kwh + (config.high_kwh - config.low_kwh) * unit
    return pd.DataFrame({TIMESTAMP_COLUMN: stamps, RAW_CONSUMPTION_COLUMN: consumption})


def generate_scada_data(config: ScadaConfig, rng: np.random.RandomState) -> pd.DataFrame:
    """Draw nominal frequency plus Gaussian noise, as ``generate_synthetic_scada_data`` does.

    Args:
        config: SCADA settings.
        rng: Random generator; the draw consumes ``config.periods`` normals.

    Returns:
        Frame with ``timestamp`` and ``frequency_hz`` columns.
    """
    stamps = pd.date_range(config.start, periods=config.periods, freq=config.interval)
    frequency = config.nominal_hz + rng.normal(0, config.noise_std_hz, size=config.periods)
    return pd.DataFrame({TIMESTAMP_COLUMN: stamps, FREQUENCY_COLUMN: frequency})


def generate_article_data(
    meter: SmartMeterConfig, scada: ScadaConfig, generator: GeneratorConfig
) -> ArticleData:
    """Generate both tables in the article's draw order from one seeded stream.

    Args:
        meter: Smart meter settings.
        scada: SCADA settings.
        generator: Seed settings.

    Returns:
        The smart meter and SCADA tables.
    """
    rng = np.random.RandomState(generator.seed)
    smart_meter = generate_smart_meter_data(meter, rng)
    return ArticleData(smart_meter=smart_meter, scada=generate_scada_data(scada, rng))


def download_bytes(url: str) -> bytes:
    """Download ``url`` and return the response body.

    Args:
        url: HTTPS URL of the file.

    Returns:
        Raw bytes of the response.
    """
    with urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response:
        return response.read()


def verify_sha256(content: bytes, expected: str) -> None:
    """Check that ``content`` hashes to ``expected``.

    Args:
        content: Bytes to check.
        expected: Lowercase hex SHA-256.

    Raises:
        ChecksumMismatchError: If the digest differs.
    """
    actual = hashlib.sha256(content).hexdigest()
    if actual != expected:
        raise ChecksumMismatchError(f"SHA-256 {actual} does not match expected {expected}")


def parse_csv(content: bytes) -> pd.DataFrame:
    """Parse CSV bytes with the timestamp column as datetimes.

    Args:
        content: CSV file contents.

    Returns:
        Parsed frame.
    """
    return pd.read_csv(
        BytesIO(content), parse_dates=[TIMESTAMP_COLUMN], float_precision="round_trip"
    )


def fetch_article_data(fetch: Callable[[str], bytes] = download_bytes) -> ArticleData:
    """Download both CSV files from kylejones200/datasets and verify their SHA-256.

    Args:
        fetch: Function that returns the bytes at a URL (replaced in tests).

    Returns:
        The smart meter and SCADA tables.
    """
    tables = []
    for name, sha256 in ((SMART_METER_FILE, SMART_METER_SHA256), (SCADA_FILE, SCADA_SHA256)):
        content = fetch(f"{DATASETS_BASE_URL}/{name}")
        verify_sha256(content, sha256)
        tables.append(parse_csv(content))
    return ArticleData(smart_meter=tables[0], scada=tables[1])


def render_csv(frame: pd.DataFrame) -> bytes:
    """Serialise a frame the way the datasets generator does (``to_csv(index=False)``).

    Args:
        frame: Table to serialise.

    Returns:
        UTF-8 CSV bytes.
    """
    return frame.to_csv(index=False).encode("utf-8")


def write_smart_meter_csv(frame: pd.DataFrame, data_dir: Path) -> Path:
    """Write the raw smart meter readings to ``data_dir/smart_meter_sample.csv``.

    This is the file the article's code writes and then reloads.

    Args:
        frame: Raw smart meter readings.
        data_dir: Destination directory, created if missing.

    Returns:
        Path of the written file.
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / SMART_METER_FILE
    path.write_bytes(render_csv(frame))
    return path
