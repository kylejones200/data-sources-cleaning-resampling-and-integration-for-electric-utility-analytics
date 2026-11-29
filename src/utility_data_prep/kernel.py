"""Hourly bucket means as a plain loop: the reference for the Rust port in ``rust/``.

``bucket_hourly_means`` is the numeric core of ``resample("h").mean()``: assign each
reading to an hour bucket and average per bucket. ``rust/core`` implements the same
function and ``rust/py`` exposes it to Python; ``benchmark_rust.py`` times both.
"""

from __future__ import annotations

import importlib
from types import ModuleType

import numpy as np
import pandas as pd

RUST_MODULE = "data_sources_cleaning_resampling_and_integration_for_electric_utility_analytics_rs"


def bucket_hourly_means(values: np.ndarray, bucket_ids: np.ndarray, n_buckets: int) -> np.ndarray:
    """Average ``values`` per bucket index; empty buckets are 0.

    Bucket ids outside ``[0, n_buckets)`` are ignored, matching the Rust kernel.

    Args:
        values: Readings.
        bucket_ids: Bucket index of each reading.
        n_buckets: Number of buckets.

    Returns:
        Mean per bucket.
    """
    v = np.asarray(values, dtype=float)
    b = np.asarray(bucket_ids, dtype=np.int64)
    sums = np.zeros(n_buckets, dtype=float)
    counts = np.zeros(n_buckets, dtype=int)
    for val, bid in zip(v, b, strict=True):
        idx = int(bid)
        if 0 <= idx < n_buckets:
            sums[idx] += val
            counts[idx] += 1
    out = np.zeros(n_buckets, dtype=float)
    mask = counts > 0
    out[mask] = sums[mask] / counts[mask]
    return out


def assign_buckets(timestamps: pd.Series, rule: str) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """Map timestamps to bucket indices of width ``rule`` from the first bucket.

    Args:
        timestamps: Reading times.
        rule: pandas offset alias of the bucket width (``"h"``).

    Returns:
        Bucket start times and the bucket index of each reading.
    """
    floored = pd.DatetimeIndex(timestamps).floor(rule)
    starts = pd.date_range(floored.min(), floored.max(), freq=rule)
    ids = starts.get_indexer(floored)
    return starts, ids.astype(np.int64)


def resample_with_kernel(timestamps: pd.Series, values: pd.Series, rule: str) -> pd.Series:
    """Resample to ``rule`` means with ``bucket_hourly_means`` (no forward fill).

    Args:
        timestamps: Reading times.
        values: Readings.
        rule: pandas offset alias of the bucket width.

    Returns:
        Mean per bucket, indexed by bucket start.
    """
    starts, ids = assign_buckets(timestamps, rule)
    means = bucket_hourly_means(values.to_numpy(dtype=float), ids, len(starts))
    return pd.Series(means, index=starts, name=values.name)


def load_rust_kernel() -> ModuleType | None:
    """Import the PyO3 extension if it has been built with maturin.

    Returns:
        The extension module, or None when it is not installed.
    """
    try:
        return importlib.import_module(RUST_MODULE)
    except ImportError:
        return None
