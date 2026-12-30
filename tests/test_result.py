import json

import pytest

import plainmetrics as pm
from plainmetrics._result import Report, Result, format_number, format_p


def _r(problem=True, p=0.01):
    return Result(
        test="Demo test",
        checks="Something.",
        statistic=1.2345,
        p_value=p,
        alpha=0.05,
        problem=problem,
        verdict="A verdict.",
        meaning="A meaning.",
        next_step="A step.",
        guide={"title": "Guide", "url": "https://example.com/g"},
    )


def test_format_p():
    assert format_p(0.0001) == "< 0.001"
    assert format_p(0.04567) == "0.046"
    assert format_p(None) == "n/a"
    assert format_p(float("nan")) == "n/a"


def test_format_number():
    assert format_number(1789.4) == "1,789"
    assert format_number(2.5, 2) == "2.50"
    assert format_number(float("inf")) == "infinite"
    assert format_number(None) == "n/a"


def test_explain_contains_all_parts():
    text = str(_r())
    for part in [
        "[!!] Demo test",
        "Checks:",
        "Numbers:",
        "Verdict:",
        "What it means:",
        "Next step:",
        "Longer guide:",
    ]:
        assert part in text
    assert all(len(line) <= 78 for line in text.splitlines())


def test_marks():
    assert _r(True).mark == "[!!]"
    assert _r(False).mark == "[ok]"
    assert _r(None).mark == "[??]"


def test_guide_links_can_be_hidden():
    try:
        pm.set_options(show_guide_links=False)
        assert "Longer guide" not in str(_r())
    finally:
        pm.set_options(show_guide_links=True)
    assert "Longer guide" in str(_r())


def test_to_dict_is_json_safe():
    d = _r().to_dict()
    json.dumps(d)
    assert d["p_value"] == 0.01
    assert d["problem"] is True


def test_report_summary_and_frame():
    rep = Report(title="T", results=[_r(True), _r(False), _r(None)], notes=["n1"])
    assert len(rep) == 3
    assert len(rep.problems) == 1
    assert len(rep.unclear) == 1
    s = rep.summary()
    assert "1 check points to a problem" in s
    assert "Note: n1" in s
    frame = rep.to_frame()
    assert list(frame.columns) == ["test", "statistic", "p_value", "problem", "verdict"]
    assert rep[0].problem is True


def test_report_no_problems_wording():
    rep = Report(title="T", results=[_r(False)])
    assert "No problems found" in rep.summary()


def test_alpha_validation(clean_model):
    with pytest.raises(ValueError):
        pm.breusch_pagan(clean_model, alpha=1.5)


def test_not_a_model():
    with pytest.raises(TypeError):
        pm.breusch_pagan([1, 2, 3])


def test_p_phrase():
    from plainmetrics._result import p_phrase

    assert p_phrase(0.0001) == "p < 0.001"
    assert p_phrase(0.2) == "p = 0.200"
    assert "p-value < 0.001" in _r(p=0.0001).numbers_line()
