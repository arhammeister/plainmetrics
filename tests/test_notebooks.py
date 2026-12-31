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

ALL_NOTEBOOKS = sorted((Path(__file__).resolve().parent.parent / "notebooks").glob("*.ipynb"))
# The step-by-step guides; the app notebooks (app_*.ipynb, added in 0.5.0) are tested at the end.
NOTEBOOKS = [p for p in ALL_NOTEBOOKS if not p.name.startswith("app_")]
APP_NOTEBOOKS = [p for p in ALL_NOTEBOOKS if p.name.startswith("app_")]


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


# ---------------------------------------------------------------------------------------------------
# Added in 0.5.0: one app notebook per module of the no-code app
# ---------------------------------------------------------------------------------------------------


def test_one_app_notebook_per_module():
    from plainmetrics._gui_registry import modules

    assert {p.name for p in APP_NOTEBOOKS} == {f"app_{m.key}.ipynb" for m in modules()}


@pytest.mark.parametrize("path", APP_NOTEBOOKS, ids=lambda p: p.name)
def test_app_notebook_pins_a_version_and_opens_the_app(path):
    pytest.importorskip("ipywidgets")
    text = path.read_text(encoding="utf-8")
    pins = set(re.findall(r"plainmetrics\[[a-z_,]+\]==([0-9]+\.[0-9]+\.[0-9]+)", text))
    assert len(pins) == 1
    assert "Open In Colab" in text and "Kirim masukan" in text
    namespace: dict = {}
    result = None
    for i, source in enumerate(_code_cells(path)):
        lines = source.rstrip().splitlines()
        exec(compile("\n".join(lines[:-1]), f"{path.name} cell {i}", "exec"), namespace)  # noqa: S102
        result = eval(compile(lines[-1], f"{path.name} cell {i}", "eval"), namespace)  # noqa: S307
    assert isinstance(result, pm.App)
    module = path.stem.removeprefix("app_")
    assert module in result.modules
