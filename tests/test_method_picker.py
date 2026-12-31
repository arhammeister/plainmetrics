"""The research-question method picker, pm.which_method (0.4.0)."""

import ast
import builtins
import inspect
import itertools

import pytest
from test_readability import _fk_grade

import plainmetrics as pm
from plainmetrics import method_picker as mp


@pytest.fixture(autouse=True)
def _english():
    pm.set_options(language="en")
    yield
    pm.set_options(language="en")


# Every route the picker knows, so the tests below can check them all.
ROUTES = (
    [{"outcome": o, "predictors": p} for o, p in itertools.product(mp.OUTCOMES, (1, 3))]
    + [
        {"outcome": "number", "outcomes": 2},
        {"outcome": "number", "mediator": True},
        {"outcome": "number", "mediator": ["m1", "m2"]},
        {"outcome": "rating", "moderator": True},
        {"outcome": "number", "moderator": ["w", "z"]},
        {"outcome": "number", "mediator": True, "moderator": True},
        {"outcome": "number", "mediator": True, "latent": True},
        {"outcome": "yes_no", "mediator": True},
        {"outcome": "number", "latent": True},
        {"outcome": "number", "clustered": True},
        {"outcome": "yes_no", "clustered": True},
        {"outcome": "count", "clustered": True},
        {"outcome": "number", "data_type": "spatial"},
        {"goal": "forecast"},
        {"outcome": "number", "data_type": "time_series", "predictors": 2},
        {"goal": "efficiency"},
        {"goal": "efficiency", "outcomes": 2},
        {"goal": "efficiency", "n": 20},
        {"goal": "reliability"},
        {"goal": "sample_size"},
        {"goal": "sample_size", "predictors": 4},
        {"goal": "sample_size", "groups": 2},
        {"goal": "sample_size", "groups": 4},
        {"goal": "sample_size", "groups": 3, "outcome": "category"},
        {"outcome": "number", "groups": 3},
        {"outcome": "rating", "groups": 2, "repeated": True},
        {"outcome": "yes_no", "groups": 2},
        {"outcome": "time_to_event", "groups": 2, "predictors": 1},
        {"outcome": "number", "groups": 2, "outcomes": 2},
        {"outcome": "number", "groups": 2, "n": 40},
    ]
    + [{"outcome": o, "data_type": "panel"} for o in mp.OUTCOMES]
    + [{"outcome": "number", "design": d} for d in mp.DESIGNS]
)


def _calls(code: str):
    """Every pm.<name>(...) call in a piece of code, with its keyword names."""
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "pm"
        ):
            yield node.func.attr, len(node.args), [k.arg for k in node.keywords]


@pytest.mark.parametrize("kw", ROUTES, ids=lambda k: "-".join(f"{a}={b}" for a, b in k.items()))
def test_every_route_gives_runnable_advice(kw):
    d = pm.which_method(**kw)
    assert isinstance(d, pm.Decision)
    letters = [o.letter for o in d.options]
    assert letters == sorted(letters) and len(set(letters)) == len(letters)
    assert d.recommended is None or d.recommended in letters
    assert d.sources and all(s in mp.core.SOURCES for s in d.sources)
    # which_test's own options (group comparisons) are tested in test_choose.py.
    codes = (
        [o.code for o in d.options if o.code] + d.details.get("checks", [])
        if d.issue == "method_choice"
        else []
    )
    for code in codes:
        for name, n_args, keywords in _calls(code):  # the code parses and names real functions
            func = getattr(pm, name)
            sig = inspect.signature(func)
            if not any(p.kind is p.VAR_KEYWORD for p in sig.parameters.values()):
                assert set(keywords) <= set(sig.parameters), (name, keywords)
            sig.bind_partial(*range(n_args), **dict.fromkeys(keywords))
    for language in ("en", "id"):
        text = d.explain(language=language)
        assert "{" not in text.replace('{"', "").replace("{'", "")  # no unfilled templates
        assert d.to_markdown(language=language)
        assert d.to_dict(language)["options"]
    assert d._repr_html_()
    assert str(d) == d.explain()


def test_planned_methods_are_named_not_pointed_at():
    d = pm.which_method("number", design="cutoff")
    planned = [o for o in d.options if "planned" in o.label]
    assert planned and all(not o.code for o in planned)
    assert "0.5.0" in d.explain() and "direncanakan" in d.explain(language="id")


def test_sem_pls_and_multilevel_are_offered_with_code():
    latent = pm.which_method("number", latent=True)
    assert "pm.cfa(" in latent.option("B").code and "pm.pls_sem(" in latent.option("C").code
    assert "planned" not in latent.explain() and "direncanakan" not in latent.explain(language="id")
    assert any("pm.path_diagram(" in code for code in latent.details["checks"])
    mediated = pm.which_method("number", mediator=True, latent=True)
    assert any("pm.pls_sem(" in o.code for o in mediated.options)
    clustered = pm.which_method("number", clustered=True)
    assert clustered.option("C").code.startswith("fit = pm.multilevel(")
    assert pm.which_method("yes_no", clustered=True).option("C").code == ""
    assert "pm.cfa(" in pm.which_method(goal="reliability").option("C").code
    synth = pm.which_method("number", design="one_treated_unit")
    assert synth.recommended is None and "Synthetic control" in synth.explain()
    assert pm.which_method("number", design="cutoff").option("B").code == ""


def test_mediation_code_uses_the_students_names():
    d = pm.which_method("number", x="price", y="loyalty", mediator="trust")
    assert d.recommended == "A"
    assert d.option().code.startswith('report = pm.mediation(df, x="price", m="trust", y="loyalty")')
    d = pm.which_method("number", x="price", y="loyalty", mediator=["trust", "value"])
    assert d.recommended == "B" and 'm=["trust", "value"]' in d.option().code
    d = pm.which_method("number", x="price", y="loyalty", mediator="trust", moderator="age")
    assert 'w="age"' in d.option().code and 'stage="a"' in d.option().code
    assert pm.which_method("number", moderator=["w", "z"]).recommended == "B"
    note = pm.which_method("yes_no", mediator=True).explain()
    assert "not supported" in note


def test_recommendations_follow_the_textbook_rules():
    assert pm.which_method("number", x=["a", "b"]).option().code.startswith('model = smf.ols("y ~ a + b"')
    assert pm.which_method("rating").option().label == "Ordered logit"
    assert pm.which_method("count").option().label == "Poisson regression"
    assert pm.which_method("share").option().label == "Fractional logit"
    assert pm.which_method("time_to_event", x="age").recommended == "A"
    assert pm.which_method("time_to_event", groups=2, predictors=1).recommended == "B"
    assert pm.which_method("number", data_type="panel").option().label == "Fixed effects"
    assert pm.which_method(goal="forecast").recommended == "A"
    assert pm.which_method("number", data_type="time_series", predictors=1).recommended == "C"
    assert pm.which_method(goal="efficiency").recommended == "B"
    assert pm.which_method(goal="efficiency", outcomes=3).recommended == "A"
    assert pm.which_method("number", design="before_after").option().code.startswith("print(pm.did(")
    assert pm.which_method("number", design="staggered").option().code.startswith("print(pm.event_study(")
    assert pm.which_method("number", outcomes=2).option().label.startswith("Seemingly")
    assert pm.which_method("count", clustered=True).option().code.startswith("model = pm.gee(")
    assert pm.which_method("number", clustered=True).recommended == "A"
    assert pm.which_method("category", clustered=True).option().label == "Multinomial logit"
    sizes = [
        pm.which_method(goal="sample_size", **k).recommended
        for k in ({"groups": 2}, {"groups": 4}, {}, {"predictors": 2})
    ]
    assert sizes == ["A", "B", "C", "C"]
    assert pm.which_method(goal="sample_size", predictors=0).recommended == "D"
    assert pm.which_method(goal="forecast", predictors=2).recommended == "D"


def test_group_comparisons_reuse_which_test():
    d = pm.which_method("number", groups=3)
    assert d.issue == "group_comparison"
    assert d.recommended == pm.which_test(groups=3).recommended
    assert "pm.compare" in d.explain()
    exp = pm.which_method("number", design="experiment", groups=2)
    assert "pm.ancova" in exp.explain() and "maxwell2018" in exp.sources
    assert "pm.manova" in pm.which_method("number", groups=2, outcomes=2).explain()
    assert pm.which_method("number", groups=2, n=20).details["min_group_size"] == 10


def test_aliases_and_defaults():
    assert pm.which_method("angka").details["answers"]["outcome"] == "number"
    assert pm.which_method("Ya-Tidak").details["answers"]["outcome"] == "yes_no"
    assert pm.which_method("number", data_type="survey").details["answers"]["data_type"] == "one_time"
    assert pm.which_method("number", design="did").details["answers"]["goal"] == "effect"
    assert pm.which_method("number", design="did").details["answers"]["data_type"] == "panel"
    assert pm.which_method("number", design="iv").details["answers"]["data_type"] == "one_time"
    assert pm.which_method("number", goal="pengaruh").details["answers"]["goal"] == "relationship"
    assert pm.which_method("number", predictors=2).details["answers"]["x"] == ("x1", "x2")
    assert pm.which_method("number", predictors=0).details["answers"]["x"] == ("x",)


def test_context_fills_in_the_roles():
    ctx = pm.context(
        "marketing", outcome="loyalty", predictors=["price"], mediators=["trust"], data_type="survey"
    )
    d = pm.which_method("number", context=ctx)
    assert d.option().code.startswith('report = pm.mediation(df, x="price", m="trust", y="loyalty")')
    panel = pm.context(outcome="sales", data_type="panel")
    assert pm.which_method("number", context=panel).details["answers"]["data_type"] == "panel"
    exp = pm.context(data_type="experiment")
    assert pm.which_method("number", context=exp).issue == "group_comparison"
    with pytest.raises(TypeError, match="pm.context"):
        pm.which_method("number", context={"outcome": "y"})


@pytest.mark.parametrize(
    "kw, error, match",
    [
        ({}, ValueError, "ask=True"),
        ({"outcome": "colour"}, ValueError, "outcome must be one of"),
        ({"outcome": 3}, TypeError, "short text"),
        ({"outcome": "x" * 200}, TypeError, "short text"),
        ({"outcome": "number", "groups": 1}, ValueError, "between 2"),
        ({"outcome": "number", "groups": True}, TypeError, "whole number"),
        ({"outcome": "number", "predictors": 2.5}, TypeError, "whole number"),
        ({"outcome": "number", "repeated": "yes"}, TypeError, "True or False"),
        ({"outcome": "number", "y": "Total Sales"}, ValueError, "rename"),
        ({"outcome": "number", "x": "price; import os"}, ValueError, "plain column name"),
        ({"outcome": "number", "mediator": ["a", "b", "c", "d", "e"]}, ValueError, "at most 4"),
        ({"outcome": "number", "mediator": 5}, TypeError, "column name"),
        ({"outcome": "number", "mediator": []}, TypeError, "column name"),
        ({"outcome": "number", "design": "magic"}, ValueError, "design must be"),
        ({"goal": "effect", "design": "cutoff"}, ValueError, "kind of outcome"),
    ],
)
def test_bad_answers_get_helpful_errors(kw, error, match):
    with pytest.raises(error, match=match):
        pm.which_method(**kw)


def test_one_treated_unit_needs_no_outcome_type():
    assert pm.which_method(design="one_treated_unit").recommended is None


def test_bahasa_indonesia():
    pm.set_options(language="id")
    d = pm.which_method("number", mediator=True)
    text = " ".join(str(d).split())
    assert "Mediasi sederhana" in text and "Sebelum mempercayainya" in text
    assert "Saran untuk data Anda" in text


def test_plain_language():
    texts = []
    for kw in ROUTES:
        d = pm.which_method(**kw)
        if d.issue != "method_choice":
            continue
        texts.append(d.why)
        texts += [o.when for o in d.options] + [o.gains for o in d.options]
    assert sum(_fk_grade(t) for t in texts) / len(texts) <= 9.0


# -- the question-and-answer mode ------------------------------------------------------------------


def _run(answers):
    it = iter(answers)
    shown = []

    def read(prompt):
        shown.append(prompt)
        return next(it)

    return mp._interview(read, shown.append), shown


def test_interview_relationship_with_names():
    d, shown = _run(["1", "1", "1", "2", "y", "n", "n", "n", "loyalty", "price, quality", "trust"])
    assert d.option().code == 'report = pm.mediation(df, x="price", m="trust", y="loyalty"); print(report)'
    assert any("What do you want to find out?" in s for s in shown)


@pytest.mark.parametrize(
    "answers, issue, rec",
    [
        (["compare", "1", "1", "3", "n", "", ""], "group_comparison", "B"),
        (["3", "3", "2", "1", "", ""], "method_choice", "A"),
        (["3", "1", "1", "7", "2", "", ""], "group_comparison", "B"),
        (["4", "n"], "method_choice", "A"),
        (["4", "ya"], "method_choice", "D"),
        (["5", "2"], "method_choice", "A"),
        (["6"], "method_choice", "A"),
        (["7", "y", "2", "1"], "method_choice", "A"),
        (["7", "n", "3"], "method_choice", "C"),
        (["1", "4", "1", "2", "n", "y", "n", "y", "", "", "age"], "method_choice", "A"),
    ],
)
def test_interview_routes(answers, issue, rec):
    d, _ = _run(answers)
    assert d.issue == issue and d.recommended == rec


def test_interview_retries_then_gives_up():
    d, shown = _run(["9", "hello", "2", "1", "1", "2", "maybe", "n", "", ""])
    assert d.issue == "group_comparison"
    assert sum("did not understand" in s for s in shown) == 3
    with pytest.raises(ValueError, match="Three unclear answers"):
        _run(["0", "8", "abc"])
    with pytest.raises(ValueError, match="Three unclear answers"):
        _run(["1", "1", "1", "1", "n", "n", "n", "n", "Total Sales", "a b", "1x"])


def test_interview_in_indonesian_and_without_input():
    pm.set_options(language="id")
    d, shown = _run(["6"])
    assert any("Apa yang ingin Anda ketahui?" in s for s in shown)

    def closed(prompt):
        raise EOFError

    with pytest.raises(ValueError, match="kata kunci"):
        mp._interview(closed, lambda s: None)
    with pytest.raises(TypeError, match="text"):
        mp._interview(lambda p: 5, lambda s: None)


def test_ask_uses_input(monkeypatch, capsys):
    answers = iter(["6"])
    monkeypatch.setattr(builtins, "input", lambda prompt: next(answers))
    d = pm.which_method(ask=True)
    assert d.option().code.startswith("print(pm.reliability(")
    assert "1. How one or more things" in capsys.readouterr().out
