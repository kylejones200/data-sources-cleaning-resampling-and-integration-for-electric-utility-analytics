# Data sources, cleaning, resampling, and integration for Electric Utility Analytics

Companion code for the Medium article
[Data sources, cleaning, resampling, and integration for Electric Utility Analytics](https://medium.com/@kyle-t-jones/data-sources-cleaning-resampling-and-integration-for-electric-utility-analytics-4efb4d20ee01)
(published 2025-10-06). The post as published, with its code, is in [`article.md`](article.md).

## What the article shows

Utility data arrives from separate systems at different intervals: AMI smart meters every
15 minutes, SCADA telemetry every few seconds or minutes. The article's demo prepares two such
series for analysis:

- **Smart meter (AMI)**: one day of 15-minute consumption readings is written to CSV, loaded
  back, sorted, averaged to hourly intervals, and forward-filled so an empty hour carries the
  last hourly mean instead of becoming zero.
- **SCADA**: one day of 1-minute grid frequency readings around the 60 Hz nominal.
- A plot of each series.

## Quick start

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync --frozen
uv run python -m utility_data_prep                    # download data, run, write output.log + figures/
uv run python -m utility_data_prep --source generate  # same bytes, no network
uv run pytest -q
```

Options (defaults are the article's values): `--source {datasets,generate}`, `--seed`,
`--resample-rule`, `--data-dir`, `--figures-dir`, `--show`, `--output-log`. All settings live in
`src/utility_data_prep/config.py`.

## Results

`uv run python -m utility_data_prep` writes [`output.log`](output.log):

```
SIMULATED data: synthetic smart meter and SCADA readings from the article's generator (seed 42); no real utility measurements.
Smart meter data loaded: 96 rows
15-minute consumption (kWh): n=96 mean=0.8220 std=0.3871 min=0.2072 max=1.4830
Hourly rows after resample: 24
Hourly consumption (kWh): n=24 mean=0.8220 std=0.1933 min=0.4129 max=1.2901
Bucket kernel (rust/ reference) matches pandas resample: True
Grid frequency (Hz): n=1440 mean=60.0011 std=0.0199 min=59.9352 max=60.0771
```

(Excerpt; the full file also lists the data source, the raw columns and the saved paths.)

The article prints one number, `Smart meter data loaded: 96 rows`, which the code reproduces;
the hourly series has 24 rows, as in the article's figure.

### Figures

| Figure | Generated | Published (archive copy) |
|---|---|---|
| Hourly smart meter consumption | [`figures/smart_meter_hourly.png`](figures/smart_meter_hourly.png) | [`figures/smart_meter_hourly-published.png`](figures/smart_meter_hourly-published.png) |
| SCADA grid frequency | [`figures/scada_frequency.png`](figures/scada_frequency.png) | [`figures/scada_frequency-published.png`](figures/scada_frequency-published.png) |

The article's code draws its random numbers without a seed, so the published curves come from
a different draw; the generated figures use the seed-42 data and the shared article style.

## Article section to code

| Article step | Function |
|---|---|
| Synthetic smart meter readings (`__main__` block) | `data.generate_smart_meter_data` |
| `generate_synthetic_scada_data` | `data.generate_scada_data` |
| Write `data/smart_meter_sample.csv` | `data.write_smart_meter_csv` |
| `load_smart_meter_data` | `cleaning.load_smart_meter_data` |
| `clean_and_resample` | `cleaning.clean_and_resample` |
| `plot_consumption`, `plot_scada` | `plotting.plot_consumption`, `plotting.plot_scada` |
| Whole demo | `cli.run` (`python -m utility_data_prep`) |

## Data

**SIMULATED.** The article's demo uses synthetic smart meter and SCADA data; there are no real
utility measurements. The two files are in
[kylejones200/datasets `synthetic/smart-meter-scada-cleaning`](https://github.com/kylejones200/datasets/tree/main/synthetic/smart-meter-scada-cleaning),
written by the article's own generator code with `np.random.seed(42)` added (the article sets no
seed):

| File | Rows | SHA-256 |
|---|---|---|
| `smart_meter_sample.csv` | 96 | `68e275bd757e4e021832b3eb996c9ad7c6c5b9c86d2babfa15c6355558198e3e` |
| `scada_frequency.csv` | 1,440 | `ab7fa842644c5be2e5aa8bd67c861ad7d62048d458d82a226b50987799594a24` |

The CLI downloads both and checks the SHA-256 before use. `--source generate` makes the same
draws in the same order offline; `tests/test_data.py` checks that its output hashes to the
values above.

## Run the article's code as published

The article's code block is self-contained: it generates its own readings, writes
`data/smart_meter_sample.csv`, reads it back, and saves `chapter2_smart_meter_plot.png` and
`chapter2_scada_frequency.png` in the working directory (all gitignored). Copy the block from
[`article.md`](article.md) into a file and run it with `uv run python <file>`. It uses
`np.random` without a seed, so each run draws new values. `tests/test_article_code.py` runs the
block in a temporary directory.

## Rust port

`rust/` holds a Rust version of the hourly bucket-mean kernel behind `resample("h").mean()`;
`src/utility_data_prep/kernel.py` is the Python reference, and the CLI checks that it matches
pandas on the article data.

| Path | Role |
|------|------|
| `src/utility_data_prep/kernel.py` | Python reference kernel and resampler |
| `rust/core/` | Pure Rust library |
| `rust/py/` | PyO3 bindings |
| `rust/bench/` | Standalone CLI benchmark |
| `benchmark_rust.py` | Python vs Rust timing + correctness check (`utility_data_prep.benchmark`) |

```bash
# Rust-only CLI benchmark
cd rust && cargo run --release -p data_sources_cleaning_resampling_and_integration_for_electric_utility_analytics_bench

# Python vs Rust (PyO3)
uv pip install maturin
uv run maturin develop --release -m rust/py/Cargo.toml
uv run python benchmark_rust.py
```

## Layout

```
article.md                 the post as published
src/utility_data_prep/     config.py, data.py, cleaning.py, kernel.py, plotting.py, cli.py, benchmark.py
tests/                     data, cleaning, kernel parity, CLI, and the article's code block
figures/                   generated figures and the published archive copies
rust/                      Rust port of the bucket-mean kernel
```

## Disclaimer

Educational/demo code only. Not financial, safety, or engineering advice. Verify results
independently before any production or operational use.

## License

MIT, see [LICENSE](LICENSE).
