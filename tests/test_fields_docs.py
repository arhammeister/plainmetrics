"""The field and geoscience docs run as written, and their explanations stay easy to read."""

import re
from pathlib import Path

import numpy as np
import pytest

import plainmetrics as pm

DOCS = Path(__file__).resolve().parents[1] / "docs"
PAGES = ("tutorials/fields-geoscience.md", "how-to/fields-geoscience.md", "id/teknik-dan-geosains.md")


@pytest.fixture(autouse=True)
def _agg():
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    import matplotlib.pyplot as plt

    yield
    plt.close("all")
    pm.set_options(language="en")


@pytest.mark.parametrize("page", PAGES)
def test_code_in_docs_runs(page, capsys):
    text = (DOCS / page).read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)```", text, flags=re.S)
    assert blocks
    namespace: dict = {}
    for i, block in enumerate(blocks):
        exec(compile(block, f"{page}#{i}", "exec"), namespace)  # noqa: S102  (our own docs)
    assert capsys.readouterr().out


def _syllables(word: str) -> int:
    w = re.sub(r"e$", "", word.lower())
    return max(1, len(re.findall(r"[aeiouy]+", w)))


def _fk_grade(text: str) -> float:
    text = re.sub(r"\([^)]*\)", "", text)
    sentences = [s for s in re.split(r"[.!?]+\s", text) if s.strip()]
    words = re.findall(r"[A-Za-z][A-Za-z'-]*", text)
    return (
        0.39 * len(words) / max(1, len(sentences))
        + 11.8 * sum(map(_syllables, words)) / max(1, len(words))
        - 15.59
    )


def test_explanation_page_reads_at_grade_8():
    text = (DOCS / "explanation/fields-geoscience.md").read_text(encoding="utf-8")
    paras = [p for p in re.split(r"\n\s*\n", text) if p.strip() and not p.startswith("#")]
    assert np.mean([_fk_grade(p.replace("\n", " ")) for p in paras]) <= 8.0


def test_report_advice_reads_at_grade_8():
    data = pm.datasets.load
    reports = [
        pm.flood_frequency(data("annual_max_rain")["rain_mm"]),
        pm.krige(data("ore_grades"), "grade"),
        pm.well_log(data("well_log")),
        pm.orientation_stats(data("joint_orientations")["strike"], data("joint_orientations")["dip"]),
        pm.b_value(data("earthquake_catalogue")["magnitude"]),
        pm.pumping_test(data("pumping_test")["time_day"], data("pumping_test")["drawdown_m"], 500, 30),
        pm.anomaly_threshold(data("stream_sediments")["cu_ppm"]),
    ]
    texts = []
    for rep in reports:
        body = rep.explain()
        texts += [p.replace("\n", " ") for p in body.split("\n  - ")[1:]]
    assert np.mean([_fk_grade(t) for t in texts]) <= 8.0
