"""Time the Python bucket kernel against the Rust port and check they agree.

Build the extension first: ``maturin develop --release -m rust/py/Cargo.toml``.
Without it, only the Python timing is reported.
"""

from __future__ import annotations

import logging
import sys
import time

import numpy as np

from utility_data_prep.kernel import bucket_hourly_means, load_rust_kernel

N_VALUES = 10_000  # readings per kernel call
N_BUCKETS = 24  # hours in a day
SIGNAL_STEP = 0.01  # radians per reading of the test sine wave
SIGNAL_OFFSET = 50.0  # level of the test signal
PYTHON_ITERATIONS = 200  # timed Python calls
RUST_ITERATIONS = 5_000  # timed Rust calls (inside the extension)
RELATIVE_TOLERANCE = 1e-10  # Python and Rust results must agree to this
MIN_SECONDS = 1e-9  # guards the speedup ratio against a zero timer reading

logger = logging.getLogger(__name__)


def build_benchmark_inputs() -> tuple[np.ndarray, np.ndarray]:
    """Return a deterministic sine signal and its hour-of-day bucket ids.

    Returns:
        Values and bucket ids, both C-contiguous.
    """
    values = np.ascontiguousarray(np.sin(np.arange(N_VALUES) * SIGNAL_STEP) + SIGNAL_OFFSET)
    bucket_ids = np.ascontiguousarray(np.arange(N_VALUES) % N_BUCKETS, dtype=np.int64)
    return values, bucket_ids


def time_python_kernel(values: np.ndarray, bucket_ids: np.ndarray) -> float:
    """Time ``PYTHON_ITERATIONS`` calls of the Python kernel.

    Args:
        values: Readings.
        bucket_ids: Bucket index of each reading.

    Returns:
        Elapsed seconds.
    """
    start = time.perf_counter()
    for _ in range(PYTHON_ITERATIONS):
        bucket_hourly_means(values, bucket_ids, N_BUCKETS)
    return time.perf_counter() - start


def main() -> None:
    """Run the benchmark and log timings and the correctness check."""
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    values, bucket_ids = build_benchmark_inputs()
    python_s = time_python_kernel(values, bucket_ids)
    rust = load_rust_kernel()
    if rust is None:
        logger.info("Build: maturin develop --release -m rust/py/Cargo.toml")
        logger.info("Python %.3fs", python_s)
        return
    rust_s = rust.bench_kernel_py(values, bucket_ids, N_BUCKETS, RUST_ITERATIONS)
    speedup = python_s / max(rust_s, MIN_SECONDS)
    logger.info("Python %.3fs Rust %.3fs speedup %.1fx", python_s, rust_s, speedup)
    np.testing.assert_allclose(
        bucket_hourly_means(values, bucket_ids, N_BUCKETS),
        np.asarray(rust.bucket_hourly_means_py(values, bucket_ids, N_BUCKETS)),
        rtol=RELATIVE_TOLERANCE,
    )
    logger.info("Correctness: OK")


if __name__ == "__main__":
    main()
