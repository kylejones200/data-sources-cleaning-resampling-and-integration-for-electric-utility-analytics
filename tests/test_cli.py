"""Tests for the CLI: output.log contents, figures, reproducibility (offline)."""

import logging

from utility_data_prep import cli


def run_cli(tmp_path, *extra: str) -> str:
    output_log = tmp_path / "output.log"
    cli.main(
        [
            "--source",
            "generate",
            "--data-dir",
            str(tmp_path / "data"),
            "--figures-dir",
            str(tmp_path / "figures"),
            "--output-log",
            str(output_log),
            *extra,
        ]
    )
    return output_log.read_text(encoding="utf-8")


def test_output_log_reports_article_steps(tmp_path, caplog) -> None:
    caplog.set_level(logging.INFO)
    text = run_cli(tmp_path)
    assert text.startswith("SIMULATED data:")
    assert "Smart meter data loaded: 96 rows" in text
    assert "Hourly rows after resample: 24" in text
    assert "matches pandas resample: True" in text
    assert (tmp_path / "figures" / "smart_meter_hourly.png").is_file()
    assert (tmp_path / "figures" / "scada_frequency.png").is_file()
    assert text == "".join(f"{record.getMessage()}\n" for record in caplog.records)


def test_reruns_are_byte_identical(tmp_path) -> None:
    first = run_cli(tmp_path)
    first_png = (tmp_path / "figures" / "scada_frequency.png").read_bytes()
    assert run_cli(tmp_path) == first
    assert (tmp_path / "figures" / "scada_frequency.png").read_bytes() == first_png


def test_datasets_source_downloads_verified_files(tmp_path, monkeypatch, offline_fetch) -> None:
    original = cli.data.fetch_article_data
    monkeypatch.setattr(cli.data, "fetch_article_data", lambda: original(fetch=offline_fetch))
    text = run_cli(tmp_path, "--source", "datasets")
    assert "SHA-256 verified" in text
    assert "Smart meter data loaded: 96 rows" in text
