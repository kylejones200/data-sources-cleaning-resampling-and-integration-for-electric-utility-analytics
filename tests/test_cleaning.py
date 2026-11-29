"""Tests for loading, cleaning and resampling."""

import numpy as np
import pandas as pd

from utility_data_prep import cleaning, data, kernel


def test_load_renames_consumption_column(tmp_path, article_data) -> None:
    path = data.write_smart_meter_csv(article_data.smart_meter, tmp_path)
    loaded = cleaning.load_smart_meter_data(path)
    assert list(loaded.columns) == ["timestamp", "Consumption_kWh"]
    assert loaded.shape[0] == 96
    assert pd.api.types.is_datetime64_any_dtype(loaded["timestamp"])


def test_resample_averages_four_quarter_hours() -> None:
    stamps = pd.date_range("2022-01-01", periods=8, freq="15min")
    frame = pd.DataFrame({"timestamp": stamps, "Consumption_kWh": [1, 2, 3, 4, 5, 6, 7, 8]})
    hourly = cleaning.clean_and_resample(frame.iloc[::-1], "h")  # unsorted input
    assert hourly["Consumption_kWh"].tolist() == [2.5, 6.5]


def test_resample_forward_fills_empty_hour() -> None:
    # No readings between 01:00 and 02:00: the hour takes the previous hourly mean.
    stamps = pd.to_datetime(["2022-01-01 00:00", "2022-01-01 00:30", "2022-01-01 02:15"])
    frame = pd.DataFrame({"timestamp": stamps, "Consumption_kWh": [1.0, 3.0, 5.0]})
    hourly = cleaning.clean_and_resample(frame, "h")
    assert hourly["Consumption_kWh"].tolist() == [2.0, 2.0, 5.0]


def test_article_data_resamples_to_24_hours(article_data) -> None:
    readings = article_data.smart_meter.rename(columns={"consumption_kwh": "Consumption_kWh"})
    hourly = cleaning.clean_and_resample(readings, "h")
    assert len(hourly) == 24
    assert not hourly["Consumption_kWh"].isna().any()


def test_kernel_matches_pandas_resample(article_data) -> None:
    readings = article_data.smart_meter.rename(columns={"consumption_kwh": "Consumption_kWh"})
    hourly = cleaning.clean_and_resample(readings, "h")
    by_kernel = kernel.resample_with_kernel(readings["timestamp"], readings["Consumption_kWh"], "h")
    assert by_kernel.index.equals(hourly.index)
    np.testing.assert_allclose(by_kernel.to_numpy(), hourly["Consumption_kWh"].to_numpy())


def test_kernel_ignores_out_of_range_buckets() -> None:
    means = kernel.bucket_hourly_means(np.array([1.0, 3.0, 9.0]), np.array([0, 0, 5]), 2)
    assert means.tolist() == [2.0, 0.0]


def test_frequency_summary(article_data) -> None:
    summary = cleaning.summarize_frequency(article_data.scada)
    assert summary.count == 1440
    assert abs(summary.mean - 60.0) < 0.01
