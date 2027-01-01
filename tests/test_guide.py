"""Every code snippet in the storytelling guide runs (added in 0.5.0).

The snippets of one guide run in order in one namespace, like a notebook, inside a temporary folder.
Snippets that start with ``# GUI`` open the Colab menus: they run only where ``pm.gui`` and ipywidgets exist.
The numbers the guide quotes are checked against what the code prints.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import re
from pathlib import Path

import pytest

import plainmetrics as pm

GUIDE = Path(__file__).resolve().parents[1] / "docs" / "guide"
STORIES = ["coffee-shop-story.md", "kisah-kedai-kopi.md"]


def gui_available() -> bool:
    """The Colab menus can be built here: pm.gui exists and ipywidgets is installed."""
    return hasattr(pm, "gui") and importlib.util.find_spec("ipywidgets") is not None


def snippets(name: str) -> list[str]:
    text = (GUIDE / name).read_text(encoding="utf-8")
    return re.findall(r"```python\n(.*?)```", text, flags=re.S)


@pytest.mark.parametrize("name", STORIES)
def test_guide_snippets_run(name, tmp_path, monkeypatch):
    pytest.importorskip("docx")
    pytest.importorskip("openpyxl")
    monkeypatch.chdir(tmp_path)
    blocks = snippets(name)
    assert len(blocks) >= 12
    namespace: dict[str, object] = {}
    out = io.StringIO()
    ran = 0
    try:
        for block in blocks:
            if block.lstrip().startswith("# GUI") and not gui_available():
                continue
            with contextlib.redirect_stdout(out):
                exec(block, namespace)  # noqa: S102 - the guide's own snippets
            ran += 1
    finally:
        pm.language("en")
    assert ran >= 12
    printed = out.getvalue()
    # Numbers the guide quotes.
    assert namespace["plan"].sample_size == 155  # type: ignore[attr-defined]
    for number in ("0.223", "0.263", "0.458", "0.551", "0.121", "0.869", "0.816"):
        assert number in printed
    made = {p.name for p in tmp_path.iterdir()}
    assert {"questionnaire.docx", "questionnaire.xlsx", "answers.xlsx"} <= made or {
        "kuesioner.docx",
        "kuesioner.xlsx",
        "jawaban.xlsx",
    } <= made
    assert sum(name.startswith(("chapter4", "bab4")) and name.endswith(".docx") for name in made) == 2


def test_guide_files_are_built():
    for stem in ("coffee-shop-story", "kisah-kedai-kopi"):
        pdf = GUIDE / f"{stem}.pdf"
        word = GUIDE / f"{stem}.docx"
        assert pdf.read_bytes()[:5] == b"%PDF-"
        assert word.stat().st_size > 10_000
        docx = pytest.importorskip("docx")
        headings = [p.text for p in docx.Document(str(word)).paragraphs if p.style.name.startswith("Heading")]
        assert len(headings) >= 6
