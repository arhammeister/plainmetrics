"""The student notebooks in notebooks/ must run from top to bottom.

Each code cell is run in order in one namespace, the way Colab runs them.
Lines that start with % (pip installs) are skipped, because the test
environment already has the packages. Cells that only work inside Google
Colab are written to fall back quietly elsewhere.
"""

import json
import re
from pathlib import Path

import pytest

import plainmetrics as pm

NOTEBOOKS = sorted((Path(__file__).resolve().parent.parent / "notebooks").glob("*.ipynb"))


@pytest.fixture(autouse=True)
def _reset_options():
    yield
    pm.set_options(level="standard", language="en", show_guide_links=True)


def _code_cells(path):
    nb = json.loads(path.read_text(encoding="utf-8"))
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            yield "\n".join(line for line in source.splitlines() if not line.lstrip().startswith("%"))


def test_notebooks_exist():
    names = {p.name for p in NOTEBOOKS}
    assert {
        "panduan_skripsi_id.ipynb",
        "thesis_guide_en.ipynb",
        "quick_start_en.ipynb",
        "mulai_cepat_id.ipynb",
    } <= names


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_pins_a_released_version(path):
    text = path.read_text(encoding="utf-8")
    pins = set(re.findall(r"plainmetrics\[[a-z,]+\]==([0-9]+\.[0-9]+\.[0-9]+)", text))
    assert len(pins) == 1, "the install cell should pin exactly one plainmetrics version"


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_runs_top_to_bottom(path, tmp_path, monkeypatch):
    matplotlib = pytest.importorskip("matplotlib")
    pytest.importorskip("linearmodels")
    pytest.importorskip("openpyxl")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    monkeypatch.chdir(tmp_path)
    namespace: dict = {}
    for i, source in enumerate(_code_cells(path)):
        exec(compile(source, f"{path.name} cell {i}", "exec"), namespace)  # noqa: S102
    plt.close("all")

    # The sample data run should reach every step and save the Excel file.
    assert "model" in namespace
    report = namespace.get("laporan", namespace.get("report"))
    assert isinstance(report, pm.Report)
    assert len(report) >= 4
    assert list(tmp_path.glob("*.xlsx"))
    if path.name in {"quick_start_en.ipynb", "mulai_cepat_id.ipynb"}:
        # Added in 0.4.0: the quick starts also ask in plain words and save a Word report.
        assert namespace.get("answer", namespace.get("jawaban")).understood
        assert list(tmp_path.glob("*.docx"))
