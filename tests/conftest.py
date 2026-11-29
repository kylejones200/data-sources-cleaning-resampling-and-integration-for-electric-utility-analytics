"""Shared fixtures: headless matplotlib and the generated article data."""

import pytest

from utility_data_prep import data
from utility_data_prep.config import GeneratorConfig, ScadaConfig, SmartMeterConfig


@pytest.fixture(autouse=True)
def headless_matplotlib(monkeypatch) -> None:
    monkeypatch.setenv("MPLBACKEND", "Agg")
    import matplotlib

    matplotlib.use("Agg")


@pytest.fixture
def article_data() -> data.ArticleData:
    return data.generate_article_data(SmartMeterConfig(), ScadaConfig(), GeneratorConfig())


@pytest.fixture
def offline_fetch(article_data):
    """Serve the generated CSV bytes in place of the datasets download."""
    files = {
        "smart_meter_sample.csv": data.render_csv(article_data.smart_meter),
        "scada_frequency.csv": data.render_csv(article_data.scada),
    }
    return lambda url: files[url.rsplit("/", 1)[-1]]
