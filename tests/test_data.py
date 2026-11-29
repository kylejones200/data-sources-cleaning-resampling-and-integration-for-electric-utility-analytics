"""Tests for data generation and the checksummed datasets download (offline)."""

import hashlib

import pytest

from utility_data_prep import data
from utility_data_prep.config import SCADA_SHA256, SMART_METER_SHA256


def test_generator_reproduces_datasets_files_byte_for_byte(article_data) -> None:
    # SHA-256 values are those recorded in kylejones200/datasets catalog.yaml.
    meter_bytes = data.render_csv(article_data.smart_meter)
    scada_bytes = data.render_csv(article_data.scada)
    assert hashlib.sha256(meter_bytes).hexdigest() == SMART_METER_SHA256
    assert hashlib.sha256(scada_bytes).hexdigest() == SCADA_SHA256


def test_generated_shapes_match_article(article_data) -> None:
    # Article: 96 readings at 15 min, 1,440 readings at 1 min, both starting 2022-01-01.
    assert article_data.smart_meter.shape == (96, 2)
    assert article_data.scada.shape == (1440, 2)
    assert str(article_data.smart_meter["timestamp"].iloc[0]) == "2022-01-01 00:00:00"
    assert article_data.smart_meter["consumption_kwh"].between(0.2, 1.5).all()


def test_fetch_verifies_and_parses(offline_fetch, article_data) -> None:
    fetched = data.fetch_article_data(fetch=offline_fetch)
    assert fetched.smart_meter.equals(article_data.smart_meter)
    assert fetched.scada.equals(article_data.scada)


def test_fetch_rejects_altered_bytes() -> None:
    with pytest.raises(data.ChecksumMismatchError):
        data.fetch_article_data(fetch=lambda url: b"timestamp,consumption_kwh\n")


def test_write_smart_meter_csv_round_trips(tmp_path, article_data) -> None:
    path = data.write_smart_meter_csv(article_data.smart_meter, tmp_path / "data")
    assert path == tmp_path / "data" / "smart_meter_sample.csv"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SMART_METER_SHA256
