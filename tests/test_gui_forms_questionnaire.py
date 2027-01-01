"""The no-code app's questionnaire forms (part a) run the tested functions."""

from __future__ import annotations

import importlib.util

import plainmetrics as pm
from plainmetrics._gui_registry import form, run_form


def test_plan_form_runs_without_data(tmp_path):
    f = form("management.questionnaire")
    assert not f.needs_data
    out = run_form(
        f,
        None,
        {
            "technique": "pls_sem",
            "constructs": "service quality, price, loyalty",
            "target": "this coffee shop",
        },
    )
    assert out.ok, (out.problems, out.error)
    assert out.result.sample_size == 155
    assert out.result.items[0].en == "Staff at this coffee shop serve me quickly."
    # The app's "Make a Word report" button calls result.save_word: for a plan that is the questionnaire.
    if importlib.util.find_spec("docx") is not None:  # python-docx is an optional extra
        assert out.result.save_word(str(tmp_path / "report.docx")).exists()
    assert (
        "pm.questionnaire('pls_sem', 'service quality, price, loyalty', target='this coffee shop')"
        in out.code
    )
    out7 = run_form(
        f,
        None,
        {
            "technique": "regression",
            "constructs": "trust, loyalty",
            "items": 3,
            "scale_points": 7,
            "reverse": True,
        },
    )
    assert (
        out7.ok and out7.result.scale_points == 7 and "reverse=True" in out7.code and "items=3" in out7.code
    )


def test_plan_form_reports_problems():
    f = form("management.questionnaire")
    assert run_form(f, None, {"technique": "pls_sem"}).problems  # no constructs
    bad = run_form(f, None, {"technique": "mediation", "constructs": "trust, loyalty"})
    assert bad.error and "three constructs" in bad.error


def test_read_form_runs_on_answers():
    f = form("management.read_questionnaire")
    out = run_form(f, pm.datasets.load("coffee_shop"), {})
    assert out.ok, (out.problems, out.error)
    assert len(out.result.constructs) == 4
    assert "pm.read_questionnaire(data)" in out.code
    assert run_form(f, None, {}).problems
