"""Command line entry point: run the article's smart meter and SCADA workflow.

``python -m utility_data_prep`` downloads the two synthetic CSV files from
kylejones200/datasets (SHA-256 checked), writes and reloads the smart meter CSV,
resamples it to hourly means, summarises SCADA frequency, and saves both figures.
``--source generate`` builds the same bytes offline from the seeded generator.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np

from utility_data_prep import cleaning, data, kernel, plotting
from utility_data_prep.config import (
    CONSUMPTION_COLUMN,
    DATA_SOURCES,
    DATASETS_BASE_URL,
    OUTPUT_LOG,
    TIMESTAMP_COLUMN,
    GeneratorConfig,
    RunConfig,
)

LOG_FORMAT = "%(message)s"  # bare report lines, no timestamps, so output.log is reproducible
SIMULATED_NOTICE = (
    "SIMULATED data: synthetic smart meter and SCADA readings from the article's generator "
    "(seed {seed}); no real utility measurements."
)

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser; defaults are the article's values.

    Returns:
        Configured parser.
    """
    defaults = RunConfig()
    parser = argparse.ArgumentParser(
        prog="python -m utility_data_prep",
        description="Reproduce 'Data sources, cleaning, resampling, and integration "
        "for Electric Utility Analytics'.",
    )
    parser.add_argument(
        "--source",
        choices=DATA_SOURCES,
        default=DATA_SOURCES[0],
        help="download from kylejones200/datasets, or generate the same data offline",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=defaults.generator.seed,
        help="generator seed, used with --source generate",
    )
    parser.add_argument("--resample-rule", default=defaults.resample.rule)
    parser.add_argument("--data-dir", type=Path, default=defaults.output.data_dir)
    parser.add_argument("--figures-dir", type=Path, default=defaults.output.figures_dir)
    parser.add_argument("--show", action="store_true", help="display figures after saving")
    parser.add_argument(
        "--output-log",
        type=Path,
        default=OUTPUT_LOG,
        help=f"file that receives a copy of every reported line (default: {OUTPUT_LOG})",
    )
    return parser


def build_config(args: argparse.Namespace) -> RunConfig:
    """Apply command line overrides to the default ``RunConfig``.

    Args:
        args: Parsed arguments from ``build_parser``.

    Returns:
        Frozen run configuration.
    """
    defaults = RunConfig()
    return RunConfig(
        generator=replace(defaults.generator, seed=args.seed),
        resample=replace(defaults.resample, rule=args.resample_rule),
        output=replace(
            defaults.output, data_dir=args.data_dir, figures_dir=args.figures_dir, show=args.show
        ),
    )


def get_article_data(source: str, config: RunConfig) -> data.ArticleData:
    """Return the raw tables from the chosen source and log where they came from.

    Args:
        source: ``"datasets"`` (download) or ``"generate"`` (offline).
        config: Run configuration.

    Returns:
        The smart meter and SCADA tables.
    """
    if source == "generate":
        logger.info("Data source: seeded generator (same bytes as the datasets files)")
        return data.generate_article_data(config.meter, config.scada, config.generator)
    logger.info("Data source: %s (SHA-256 verified)", DATASETS_BASE_URL)
    return data.fetch_article_data()


def log_summary(label: str, summary: cleaning.SeriesSummary, unit: str) -> None:
    """Log one series summary on a single line.

    Args:
        label: Series name.
        summary: Values to report.
        unit: Unit shown after the numbers.
    """
    logger.info(
        "%s (%s): n=%d mean=%.4f std=%.4f min=%.4f max=%.4f",
        label,
        unit,
        summary.count,
        summary.mean,
        summary.std,
        summary.minimum,
        summary.maximum,
    )


def run_smart_meter(raw: data.ArticleData, config: RunConfig) -> None:
    """Write, reload, clean and resample the smart meter readings; save the figure.

    Args:
        raw: Raw tables.
        config: Run configuration.
    """
    logger.info("== Smart meter (AMI): load, clean, resample ==")
    path = data.write_smart_meter_csv(raw.smart_meter, config.output.data_dir)
    logger.info("Wrote %s", path)
    readings = cleaning.load_smart_meter_data(path)
    logger.info("Smart meter data loaded: %d rows", readings.shape[0])
    log_summary(
        "15-minute consumption", cleaning.summarize_series(readings[CONSUMPTION_COLUMN]), "kWh"
    )
    hourly = cleaning.clean_and_resample(readings, config.resample.rule)
    logger.info("Hourly rows after resample: %d", len(hourly))
    log_summary("Hourly consumption", cleaning.summarize_series(hourly[CONSUMPTION_COLUMN]), "kWh")
    by_kernel = kernel.resample_with_kernel(
        readings[TIMESTAMP_COLUMN], readings[CONSUMPTION_COLUMN], config.resample.rule
    )
    matches = np.allclose(by_kernel.to_numpy(), hourly[CONSUMPTION_COLUMN].to_numpy())
    logger.info("Bucket kernel (rust/ reference) matches pandas resample: %s", matches)
    logger.info(
        "Saved %s", plotting.plot_consumption(hourly, config.output.figures_dir, config.output.show)
    )


def run_scada(raw: data.ArticleData, config: RunConfig) -> None:
    """Summarise SCADA frequency and save the figure.

    Args:
        raw: Raw tables.
        config: Run configuration.
    """
    logger.info("== SCADA grid frequency ==")
    log_summary("Grid frequency", cleaning.summarize_frequency(raw.scada), "Hz")
    logger.info(
        "Saved %s", plotting.plot_scada(raw.scada, config.output.figures_dir, config.output.show)
    )


def configure_logging(output_log: Path) -> logging.FileHandler:
    """Send report lines to stdout and to ``output_log`` (rewritten each run).

    Library warnings use the ``warnings`` module and go to stderr, so they stay
    out of the file.

    Args:
        output_log: File that receives a copy of every reported line.

    Returns:
        The file handler, for the caller to remove and close when the run ends.
    """
    output_log.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(output_log, mode="w", encoding="utf-8")
    file_handler.setFormatter(logging.Formatter(LOG_FORMAT))
    logging.basicConfig(
        level=logging.INFO,
        format=LOG_FORMAT,
        handlers=[logging.StreamHandler(sys.stdout), file_handler],
    )
    root = logging.getLogger()
    root.setLevel(logging.INFO)  # basicConfig is a no-op once root has handlers
    if file_handler not in root.handlers:
        root.addHandler(file_handler)
    return file_handler


def run(args: argparse.Namespace) -> None:
    """Run the whole workflow.

    Args:
        args: Parsed arguments from ``build_parser``.
    """
    config = build_config(args)
    # The datasets files were written with the default seed; --seed applies to --source generate.
    seed = config.generator.seed if args.source == "generate" else GeneratorConfig().seed
    logger.info(SIMULATED_NOTICE.format(seed=seed))
    raw = get_article_data(args.source, config)
    logger.info(
        "Raw columns: smart meter %s | SCADA %s",
        list(raw.smart_meter.columns),
        list(raw.scada.columns),
    )
    plotting.apply_article_style()
    run_smart_meter(raw, config)
    run_scada(raw, config)


def main(argv: Sequence[str] | None = None) -> None:
    """Parse arguments and run the workflow, writing results to ``output.log``.

    Args:
        argv: Command line arguments (defaults to ``sys.argv[1:]``).
    """
    args = build_parser().parse_args(argv)
    file_handler = configure_logging(args.output_log)
    try:
        run(args)
    finally:
        logging.getLogger().removeHandler(file_handler)
        file_handler.close()


if __name__ == "__main__":
    main()
