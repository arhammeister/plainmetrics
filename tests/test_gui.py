"""The no-code app (pm.gui) and its form registry, added in 0.5.0."""

from __future__ import annotations

import importlib
import warnings

import pandas as pd
import pytest
from _gui_data import VALUES, survey

import plainmetrics as pm
from plainmetrics import _gui_registry as registry
from plainmetrics._gui_registry import Field, Form, FormProblem, call_form, run_form, text

pytest.importorskip("ipywidgets")
gui_module = importlib.import_module("plainmetrics.gui")  # pm.gui is the function


@pytest.fixture(autouse=True)
def _english():
    pm.language("en")
    yield
    pm.language("en")


# ---------------------------------------------------------------------------------------------------
# Every form runs
# ---------------------------------------------------------------------------------------------------


def test_every_registered_form_has_test_values():
    keys = {f.key for f in registry.forms(["core", "management", "econometrics"])}
    assert keys - set(VALUES) == {"core.log_report"}


@pytest.mark.parametrize("key", sorted(VALUES))
def test_every_form_runs_and_shows_code(key):
    maker, values = VALUES[key]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = run_form(registry.form(key), maker() if maker else None, values)
        assert out.ok, (out.problems, out.error)
        assert str(out.result)
    assert out.code.startswith(("pm.", "print(pm.", "import statsmodels"))
    assert "eval(" not in out.code and "exec(" not in out.code


def test_forms_are_sorted_most_used_first_and_core_first():
    forms = registry.forms()
    assert forms[0].key == "core.analyze"
    modules = [f.module for f in forms]
    assert modules.index("management") > modules.index("core")
    assert all(len(f.title.en) > 3 and len(f.title.id) > 3 for f in forms)


# ---------------------------------------------------------------------------------------------------
# The registry
# ---------------------------------------------------------------------------------------------------


def test_modules_and_lookup_in_both_languages():
    keys = [m.key for m in registry.modules()]
    assert keys[0] == "core" and len(keys) == 16
    assert registry.module("Geologi").key == "geology"
    assert registry.module("project management").key == "project_management"
    with pytest.raises(FormProblem, match="no module"):
        registry.module("astrology")


def test_form_lookup_suggests_close_key():
    with pytest.raises(FormProblem, match="core.anova_oneway"):
        registry.form("core.anova_onway")
    assert registry.form("core.describe").field("columns").kind == "columns"
    with pytest.raises(FormProblem):
        registry.form("core.describe").field("nothing")


def test_search_finds_english_and_indonesian_words():
    assert any(f.key == "management.reliability" for f in registry.search("cronbach"))
    assert any(f.key == "core.paired_ttest" for f in registry.search("berpasangan"))
    assert registry.search("zzzz") == []


def test_text_picks_language():
    t = text("Groups", "Kelompok")
    assert t.pick("en") == "Groups" and t.pick("id") == "Kelompok"
    assert t.pick("both") == "Groups / Kelompok"
    assert text("PLS-SEM", "PLS-SEM").pick("both") == "PLS-SEM"
    pm.language("id")
    assert str(t) == "Kelompok"


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"name": "bad name", "kind": "text"}, "identifier"),
        ({"name": "a", "kind": "slider"}, "kind"),
        ({"name": "a", "kind": "choice"}, "choices"),
        ({"name": "a", "kind": "column", "send_as": "bytes"}, "send_as"),
        ({"name": "a", "kind": "column", "accepts": ("money",)}, "column kinds"),
    ],
)
def test_wrong_field_descriptions_are_refused(kwargs, message):
    with pytest.raises(FormProblem, match=message):
        Field(label=text("A", "A"), **kwargs)


def test_wrong_form_descriptions_are_refused():
    f = Field("a", "text", text("A", "A"))
    with pytest.raises(FormProblem, match="module"):
        registry.register(
            Form("nomodule.x", "nomodule", text("x", "x"), text("x", "x"), (f,), lambda d, v: 1, lambda v: "")
        )
    with pytest.raises(FormProblem, match="<module>"):
        Form("plain", "core", text("x", "x"), text("x", "x"), (f,), lambda d, v: 1, lambda v: "")
    with pytest.raises(FormProblem, match="same name"):
        Form("core.twice", "core", text("x", "x"), text("x", "x"), (f, f), lambda d, v: 1, lambda v: "")
    with pytest.raises(FormProblem, match="unique"):
        registry.register(
            Form("core.describe", "core", text("x", "x"), text("x", "x"), (f,), lambda d, v: 1, lambda v: "")
        )
    with pytest.raises(FormProblem, match="identifier"):
        registry.register_module(registry.Module("bad key", text("x", "x"), text("x", "x")))


def test_register_a_new_module_and_form(monkeypatch):
    # work on copies, so the test module and form do not leak into other tests
    monkeypatch.setattr(registry, "_MODULES", dict(registry._MODULES))
    monkeypatch.setattr(registry, "_FORMS", dict(registry._FORMS))
    registry.register_module(registry.Module("testing_only", text("Test", "Uji"), text("t", "t"), order=999))
    form = registry.register(
        call_form(
            key="testing_only.ttest",
            module="testing_only",
            function="independent_ttest",
            title=text("t", "t"),
            summary=text("t", "t"),
            fields=[
                Field("y", "column", text("y", "y"), accepts=("number",)),
                Field("group", "column", text("g", "g")),
            ],
        )
    )
    assert registry.register(form) is form  # registering the same form again is fine
    assert form in registry.forms(["testing_only"])
    out = run_form(form, survey(), {"y": "score", "group": "gender"})
    assert out.ok


def test_call_form_with_unknown_function_reports_it():
    form = call_form(
        key="core.nothing_here",
        module="core",
        function="no_such_function",
        title=text("x", "x"),
        summary=text("x", "x"),
        fields=[],
        data_arg=None,
    )
    with pytest.raises(FormProblem, match="no function"):
        form.run(None, {})


def test_call_form_fixed_arguments_go_into_code():
    form = call_form(
        key="core.fixed_test",
        module="core",
        function="independent_ttest",
        title=text("x", "x"),
        summary=text("x", "x"),
        fields=[Field("y", "column", text("y", "y")), Field("group", "column", text("g", "g"))],
        fixed={"equal_var": True},
    )
    out = run_form(form, survey(), {"y": "score", "group": "gender"})
    assert out.ok and "equal_var=True" in out.code


# ---------------------------------------------------------------------------------------------------
# Checking the boxes
# ---------------------------------------------------------------------------------------------------


def _form() -> Form:
    return call_form(
        key="core.check_test",
        module="core",
        function="describe",
        title=text("x", "x"),
        summary=text("x", "x"),
        fields=[
            Field("columns", "columns", text("Cols", "Kol"), accepts=("number",), required=False),
            Field("n", "integer", text("N", "N"), required=False, minimum=1, maximum=10),
            Field("z", "number", text("Z", "Z"), required=False, minimum=0),
            Field("c", "choice", text("C", "C"), choices=(("a", text("a", "a")),), required=False),
            Field("g", "column", text("G", "G"), accepts=("text",), required=False),
            Field("h", "column", text("H", "H"), required=False),
            Field("note", "text", text("Note", "Catatan"), required=False),
            Field("on", "flag", text("On", "On"), required=False),
        ],
    )


@pytest.mark.parametrize(
    "values, words",
    [
        ({"n": "abc"}, "must be a number"),
        ({"n": 2.5}, "whole number"),
        ({"n": 0}, "at least 1"),
        ({"n": 11}, "at most 10"),
        ({"z": float("inf")}, "finite"),
        ({"c": "zzz"}, "Pick one"),
        ({"g": "nope"}, "no column 'nope'"),
        ({"g": "score"}, "needs a column of text groups"),
        ({"columns": ["gender"]}, "needs a column of numbers"),
        ({"g": "branch", "h": "branch"}, "one role"),
    ],
)
def test_check_explains_each_problem(values, words):
    _clean, problems = registry.check(_form(), survey(), values)
    assert problems and words in problems[0].en
    assert problems[0].id


def test_check_keeps_good_values_and_types_them():
    clean, problems = registry.check(
        _form(), survey(), {"n": "3", "z": "1.5", "on": 1, "note": 5, "columns": []}
    )
    assert not problems
    assert clean == {"n": 3, "z": 1.5, "on": True, "note": "5"}


def test_required_box_and_missing_data():
    form = registry.form("core.independent_ttest")
    out = run_form(form, None, {})
    assert out.problems[0].en == "Load your data first."
    out = run_form(form, survey(), {"group": "gender"})
    assert "Fill in" in out.problems[0].en
    _clean, problems = registry.check(form, None, {"y": "score", "group": "gender"})
    assert problems[0].en == "Load your data first."


def test_run_form_turns_errors_into_plain_messages():
    out = run_form(registry.form("core.correlation"), survey(), {"columns": ["x"]})
    assert not out.ok and "at least two" in out.error
    assert out.code  # the code is still shown


def test_run_form_reports_a_missing_package(monkeypatch):
    def broken(data, values):
        raise ImportError("no", name="fancy_package")

    form = Form(
        "core.import_test",
        "core",
        text("x", "x"),
        text("x", "x"),
        (),
        broken,
        lambda v: "pm.x()",
        needs_data=False,
    )
    out = run_form(form, None, {})
    assert "fancy_package" in out.error and "plainmetrics[all]" in out.error


def test_column_choices_follow_kinds():
    f = Field("g", "column", text("G", "G"), accepts=("text",))
    assert "branch" in registry.column_choices(f, survey())
    assert "score" not in registry.column_choices(f, survey())
    assert registry.column_choices(f, None) == []


# ---------------------------------------------------------------------------------------------------
# The app on screen
# ---------------------------------------------------------------------------------------------------


def test_app_full_run_with_word_report(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    app = pm.gui(modules=["management"], language="en")
    assert app.modules == ["core", "management"]
    app.load_sample()
    assert app.form is not None and app.form.key == "core.analyze"
    assert "card_spending" in app.data_note
    app.fill(y="card_spending", x=["age", "income"])
    out = app.run()
    assert out.ok and "pm.analyze(" in app.result_html
    assert "data:image/png;base64," in app.result_html  # the check plots
    saved = app.word_report()
    assert saved is not None and saved.exists()
    assert 'download="plainmetrics_report.docx"' in app.report_html
    bundle = app._repr_mimebundle_()
    assert bundle


def test_app_problems_and_errors_are_shown_not_raised():
    app = pm.gui()
    with pytest.raises(gui_module.GuiProblem):
        app.run()
    with pytest.raises(gui_module.GuiProblem):
        app.fill(y="x")
    assert app.values() == {}
    assert app.word_report() is None
    app.load(survey())
    app.choose("core.independent_ttest")
    out = app.run()
    assert out.problems and "Fill in" in app.result_html
    app.choose("core.correlation")
    app.fill(columns=["x"])
    out = app.run()
    assert out.error and "at least two" in app.result_html


def test_app_catches_unexpected_errors(monkeypatch):
    app = pm.gui(data=survey())
    app.choose("core.describe")

    def boom(*args, **kwargs):
        raise AttributeError("unexpected")

    monkeypatch.setattr(registry, "run_form", boom)
    out = app.run()
    assert "AttributeError" in out.error


def test_app_language_and_modules_switch():
    app = pm.gui(data=survey())
    app.set_language("id")
    assert "Bahasa dan modul" in app.widget.children[1].value
    app.set_language("both")
    app.toggle_module("econometrics", True)
    assert "econometrics" in app.modules
    app.choose("econometrics.diagnose")
    app.toggle_module("econometrics", False)
    assert app.form is None and "econometrics" not in app.modules
    app.toggle_module("core", False)
    assert "core" in app.modules
    app.choose("management.kmeans")  # choosing a method switches its module on
    assert "management" in app.modules


def test_app_boxes_for_every_kind_read_back():
    app = pm.gui(data=survey(), modules=["management", "econometrics"])
    app.choose("management.reliability")
    app.fill(scales="trust: t1, t2, t3", reverse=["t3"], lowest=1, highest=5)
    values = app.values()
    assert values["reverse"] == ["t3"] and values["lowest"] == "1"
    assert app.run().ok
    app.choose("econometrics.diagnose")
    app.fill(y="y", x=["x", "m"], time_series=True)
    assert app.run().ok
    app.choose("core.anova_oneway")
    app.fill(y="score", group="branch", method="welch")
    assert app.run().ok
    app.choose("core.which_method")
    app.fill(outcome="yes_no", groups=None)
    assert app.run().ok


def test_app_reloads_keep_the_chosen_method():
    app = pm.gui(data=survey())
    app.choose("core.describe")
    app.load(survey(20))
    assert app.form is not None and app.form.key == "core.describe"


def test_upload_values_of_both_ipywidgets_versions():
    v7 = {"a.csv": {"metadata": {"name": "a.csv"}, "content": b"x\n1\n"}}
    v8 = ({"name": "a.csv", "content": memoryview(b"x\n1\n")},)
    assert gui_module._upload_items(v7) == [("a.csv", b"x\n1\n")]
    assert gui_module._upload_items(v8) == [("a.csv", b"x\n1\n")]
    assert gui_module._upload_items(()) == []


def test_uploaded_file_names_are_cleaned():
    assert gui_module._safe_name("../../etc/pass wd.csv") == "pass_wd.csv"
    assert gui_module._safe_name("C:\\Users\\me\\data.xlsx") == "data.xlsx"
    assert gui_module._safe_name("...") == "upload"


def test_upload_table_and_too_large_file(monkeypatch):
    app = pm.gui()
    app._uploaded({"data.csv": {"content": b"a,b,c\n1,2,x\n3,5,y\n4,4,x\n"}})
    assert app.data is not None and list(app.data.columns) == ["a", "b", "c"]
    app._uploaded(())
    monkeypatch.setattr(gui_module, "MAX_UPLOAD_MB", 0)
    app.load_bytes(b"a,b\n1,2\n", "big.csv")
    assert "larger than" in app.data_note


def test_upload_a_broken_table_shows_the_reason():
    app = pm.gui()
    app.file_kind = "table"
    app.load_bytes(b"", "empty.csv")
    assert "color:#b00020" in app.data_note


def test_upload_a_log_then_confirm_and_report(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from importlib import resources

    raw = resources.files("plainmetrics").joinpath("data/logs/packing_line_plc.csv").read_bytes()
    app = pm.gui()
    app.load_bytes(raw, "packing.csv")  # "find out for me": pm.load cannot read it, read_log can
    assert app.log is not None and app.data is None
    assert "What I read" in app.data_note
    app.confirm_log()
    assert app.form is not None and app.form.key == "core.log_report"
    out = app.run()
    assert out.ok, out.error
    assert "Downtime" in app.result_html and "pcs/min" in app.result_html
    saved = app.word_report("log.docx")
    assert saved is not None and saved.exists()
    app.log = None
    app.confirm_log()  # nothing to confirm: no change


def test_file_kind_log_reads_json(tmp_path):
    path = tmp_path / "s.json"
    path.write_text('[{"time": "2027-01-01 08:00", "v": 1}, {"time": "2027-01-01 08:01", "v": 2}]')
    app = pm.gui()
    app.load(path)
    assert app.log is not None


def test_feedback_links_only_open_google_forms(monkeypatch):
    html = gui_module.feedback_links("")
    assert "coming soon" in html and "github.com/arhammeister/plainmetrics" in html
    html = gui_module.feedback_links("https://forms.gle/abc123")
    assert "Kirim masukan / Send feedback" in html and "What did you like?" in html
    assert 'rel="noopener noreferrer"' in html
    assert "coming soon" in gui_module.feedback_links("javascript:alert(1)")
    assert "coming soon" in gui_module.feedback_links("https://evil.example/forms")
    pm.language("id")
    assert "Apa yang Anda sukai?" in gui_module.feedback_links("https://docs.google.com/forms/d/e/x/viewform")
    monkeypatch.setattr(gui_module, "FEEDBACK_FORM_URL", "https://forms.gle/xyz")
    assert "forms.gle/xyz" in gui_module.feedback_links()


def test_results_are_html_escaped():
    app = pm.gui()
    app.load(pd.DataFrame({"<script>": [1.0, 2.0, 3.0, 4.0]}))
    assert "<script>" not in app.data_note and "&lt;script&gt;" in app.data_note


def test_figure_html_and_failing_plots():
    assert gui_module._figure_html(None) == ""
    assert gui_module._default_plot(object()) is None

    class Odd:
        model = object()

    assert gui_module._default_plot(Odd()) is None

    def bad(result):
        raise ValueError("no plot here")

    assert "no plot here" in gui_module._safe_plot(bad, None)


def test_gui_modules_table():
    table = pm.gui_modules()
    assert list(table.columns) == ["key", "module", "covers", "methods", "install"]
    assert table.loc[table.key == "core", "methods"].item() >= 20


def test_missing_ipywidgets_is_explained(monkeypatch):
    import builtins

    real = builtins.__import__

    def fake(name, *args, **kwargs):
        if name == "ipywidgets":
            raise ImportError("no ipywidgets")
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake)
    with pytest.raises(gui_module.GuiProblem, match="plainmetrics\\[gui\\]"):
        pm.gui()


def test_scales_parser():
    from plainmetrics._gui_parts import formula, scales

    assert scales("a: x1, x2\n\nb: y1; y2") == {"a": ["x1", "x2"], "b": ["y1", "y2"]}
    with pytest.raises(ValueError, match="Line 1"):
        scales("no colon here")
    with pytest.raises(ValueError, match="at least one"):
        scales("   ")
    spec, frame = formula(
        pd.DataFrame({"Sales (USD)": [1.0], "Ad spend": [2.0]}), "Sales (USD)", ["Ad spend"]
    )
    assert spec == "sales_usd ~ ad_spend" and list(frame.columns) == ["sales_usd", "ad_spend"]
    spec, _ = formula(pd.DataFrame({"y": [1.0]}), "y", [])
    assert spec == "y ~ 1"
