"""The article's code block runs as published, writing its own data file."""

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
FENCE_PATTERN = re.compile(r"```[^\n]*\n(.*?)```", re.S)


def test_article_block_runs_as_published(tmp_path, monkeypatch) -> None:
    fence = FENCE_PATTERN.findall((REPO_ROOT / "article.md").read_text(encoding="utf-8"))[0]
    monkeypatch.chdir(tmp_path)
    exec(compile(fence, "article.md", "exec"), {"__name__": "__main__"})
    assert (tmp_path / "data" / "smart_meter_sample.csv").is_file()
    assert (tmp_path / "chapter2_smart_meter_plot.png").is_file()
    assert (tmp_path / "chapter2_scada_frequency.png").is_file()
