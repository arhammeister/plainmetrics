"""Every code block in the 0.5.0 engineering and operations docs runs."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

DOCS = Path(__file__).parent.parent / "docs"
PAGES = [
    "tutorials/engineering-operations.md",
    "how-to/engineering-operations.md",
    "id/teknik-dan-operasi.md",
]


@pytest.mark.parametrize("page", PAGES)
def test_doc_snippets_run(page):
    import plainmetrics as pm

    text = (DOCS / page).read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)```", text, flags=re.S)
    assert blocks
    namespace: dict = {}
    try:
        for block in blocks:
            exec(compile(block, page, "exec"), namespace)  # noqa: S102 - our own documentation
    finally:
        pm.language("en")


def test_reference_lists_every_function():
    import plainmetrics as pm

    ref = (DOCS / "reference/engineering-operations.md").read_text(encoding="utf-8")
    for name in ["control_chart", "capability", "gage_rr", "weibull", "forecast", "eoq", "queue", "ahp", "topsis",
                 "linear_program", "transportation", "line_balancing", "oee", "fmea", "monte_carlo", "servqual", "calibration_curve", "bland_altman", "grubbs",
                 "sampling_plan", "tolerance_interval", "factorial_design", "analyze_factorial", "response_surface"]:  # fmt: skip
        assert name in ref and hasattr(pm, name)
