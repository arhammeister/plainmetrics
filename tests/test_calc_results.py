"""CalcResult (plainmetrics._calc) and the activity-network helpers (plainmetrics._network), 0.5.0 part i.

The project tools test these through their results (tests/test_projects.py and
tests/test_project_control.py); this file covers the corners no project tool reaches.
"""

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest

import plainmetrics as pm  # noqa: E402
from plainmetrics import _network as nw  # noqa: E402
from plainmetrics import project_control as pc  # noqa: E402
from plainmetrics._calc import COLUMNS_ID, Figure, M, add_columns, calc, money, num, pct, unit_msgs  # noqa: E402
from plainmetrics.projects import cpm, crash  # noqa: E402

try:  # the "oldest" CI job runs without matplotlib; chart tests are skipped there
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: E402

    HAS_MPL = True
except ImportError:  # pragma: no cover - only without matplotlib
    HAS_MPL = False
needs_mpl = pytest.mark.skipif(not HAS_MPL, reason="needs matplotlib")


@pytest.fixture(autouse=True)
def _english():
    pm.set_options(language="en")
    yield
    pm.set_options(language="en")
    if HAS_MPL:
        plt.close("all")


def _result(**kwargs):
    base = {
        "name": M("Test tool", "Alat uji"),
        "key": "test_tool",
        "works_out": M("Something.", "Sesuatu."),
        "answer": M("The answer is {x}.", "Jawabannya {x}.", x=num(2.5)),
        "meaning": M("It means little.", "Artinya sedikit."),
        "next_step": M("Stop here.", "Berhenti di sini."),
    }
    return calc(**{**base, **kwargs})


def test_number_helpers():
    assert num(15.0) == "15" and num(0.4567) == "0.457" and num(1234.5) == "1,234" and num(None) == "n/a"
    assert num(2.50, 2) == "2.5" and num(float("nan")) == "n/a"
    assert money(1234.5) == "1,234" and money(12.5) == "12.50" and money(-12) == "-12.00"
    assert money(None) == "n/a" and money(float("nan")) == "n/a" and money(float("inf")) == "n/a"
    assert pct(0.4567) == "45.7%" and pct(0.5, 0) == "50%"
    assert pct(None) == "n/a" and pct(float("nan")) == "n/a"
    plural, single = unit_msgs("weeks")
    assert (plural.render("en"), single.render("en"), single.render("id")) == ("weeks", "week", "minggu")
    plural, single = unit_msgs("sprints")
    assert (plural.render("id"), single.render("en")) == ("sprints", "sprint")
    assert unit_msgs("s")[1].render("en") == "s"


@needs_mpl
def test_calc_result_without_figures_or_tables():
    r = _result(values={"label": "text first", "total": np.float64(3.0), "grid": pd.DataFrame({"a": [1]})})
    assert r.statistic == 3.0  # the first number in values
    assert r.mark == "[=]" and r.outcome == "answer"
    assert r.table is None and r.tables == {}
    line = r.numbers_line()
    assert isinstance(line, str)  # falls back to TestResult's own line
    d = r.to_dict()
    assert d["values"] == {"label": "text first", "total": 3.0, "grid": [{"a": 1}]}
    assert isinstance(d["values"]["total"], float) and d["figures"] == [] and "table" not in d
    with pytest.raises(ValueError, match="Test tool has no chart"):
        r.plot()
    assert (
        calc(
            name=M("x", "x"),
            key="x",
            works_out=M("", ""),
            answer=M("", ""),
            meaning=M("", ""),
            next_step=M("", ""),
        ).statistic
        is None
    )


@needs_mpl
def test_calc_result_tables_figures_and_marks():
    add_columns({"widgets": "widget_id"})
    assert COLUMNS_ID["widgets"] == "widget_id"
    tab = pd.DataFrame(
        {"widgets": [1, 20000], "ok": [True, np.bool_(False)], "share": [0.25, 0.5], "name": ["a", "b"]}
    )
    r = _result(
        figures=[
            Figure(M("share", "bagian"), 0.25, M("{p}", "{p}", p=pct(0.25))),
            Figure(M("count", "jumlah"), 2),
        ],
        tables={"main": tab, "empty": pd.DataFrame()},
        table_titles={"main": M("Main table", "Tabel utama")},
        values={"n": np.int64(2), "arr": np.array([1.0, 2.0]), "pair": (np.float64(1.5), "x")},
        warning=False,
    )
    assert r.mark == "[ok]" and r.table is tab
    assert r.numbers_line() == "share = 25.0%; count = 2"
    assert r.figures[1].to_dict() == {"label": "count", "value": 2, "shown": "2"}
    text = r.explain()
    assert "Main table:" in text and "20,000" in text and "yes" in text and "no" in text
    assert "empty" not in text  # empty tables are not shown
    assert "widget_id" in r.explain(language="id") and "Tabel utama" in r.explain(language="id")
    assert " ya " in r.explain(language="id") and "tidak" in r.explain(language="id")  # yes/no in Indonesian
    md = r.to_markdown()
    assert "*Main table*" in md and "empty" not in md
    html = r._repr_html_()
    assert "Main table" in html and "Good news" in html
    d = r.to_dict()
    assert d["values"]["arr"] == [1.0, 2.0] and d["values"]["pair"] == [1.5, "x"]
    assert d["tables"]["main"][1]["widgets"] == 20000
    warn = _result(warning=True, tables={"t": tab})
    assert warn.mark == "[!!]" and "#b45309" in warn._repr_html_()
    assert warn._title("t", "en") == "t"  # no title given: the name is used


def test_duplicate_predecessors_are_counted_once():
    df = pd.DataFrame({"activity": ["A", "B"], "predecessors": ["", "A, A"], "duration": [1, 2]})
    net = nw.build_network(df, "t")
    assert net.preds == [[], [0]] and net.succs == [[1], []]


def test_critical_paths_ignore_chains_that_do_not_reach_the_end():
    df = pd.DataFrame({"activity": ["A", "B"], "predecessors": ["", ""], "duration": [1, 2]})
    net = nw.build_network(df, "t")
    # Hand-made passes in which A looks critical but ends before the project does (cannot happen
    # with real passes; critical_paths must still list only chains that reach the end).
    fake = nw.Passes(
        es=np.array([0.0, 0.0]),
        ef=np.array([1.0, 2.0]),
        ls=np.array([0.0, 0.0]),
        lf=np.array([1.0, 2.0]),
        total_float=np.array([0.0, 0.0]),
        free_float=np.array([0.0, 0.0]),
        duration=2.0,
    )
    assert nw.critical_paths(net, fake) == [["B"]]


def test_vector_passes_match_the_single_pass():
    df = pd.DataFrame(
        {"activity": ["A", "B", "C", "D"], "predecessors": ["", "", "A", "B, C"], "duration": [2, 3, 4, 1]}
    )
    net = nw.build_network(df, "t")
    d = np.array([[2.0, 3.0, 4.0, 1.0], [2.0, 9.0, 4.0, 1.0]])
    ef = nw.vector_forward(net, d)
    assert ef[:, 3].tolist() == [7.0, 10.0]
    crit = nw.vector_critical(net, d, ef)
    assert crit.tolist() == [[True, False, True, True], [False, True, False, True]]
    single = nw.passes(net, d[1])
    assert single.critical().tolist() == crit[1].tolist()


@needs_mpl
def test_one_smoothing_sweep_and_plots_on_given_axes():
    crew = {
        "activity": ["A", "B", "C", "D"],
        "predecessors": ["", "", "", "A, B, C"],
        "duration": [4, 1, 1, 1],
    }
    df = pd.DataFrame({**crew, "workers": [1, 3, 3, 1]})
    net = nw.build_network(df, "t")
    d = np.array([4, 1, 1, 1])
    es, ls = np.array([0, 0, 0, 4]), np.array([0, 3, 3, 4])
    # One sweep that moves B (to day 1) and then stops because no more sweeps are allowed.
    assert pc._smooth(net, d, np.array([1.0, 3, 3, 1]), es, ls, sweeps=1).tolist() == [0, 1, 0, 4]
    _, ax = plt.subplots()
    assert pc.resource_plan(df, "workers").plot(ax=ax) is ax
    _, ax = plt.subplots()
    assert (
        pc.schedule_risk(
            {"activity": ["A"], "optimistic": [1], "most_likely": [2], "pessimistic": [3]}, n=100
        ).plot(ax=ax)
        is ax
    )
    _, ax = plt.subplots()
    assert pc.earned_value([1, 2], [1], [1]).plot(ax=ax) is ax
    _, ax = plt.subplots()
    risks = {"risk": ["a"], "probability": [2], "impact": [3]}
    assert pc.risk_register(risks).plot(ax=ax) is ax
    _, ax = plt.subplots()
    assert cpm(df).plot(ax=ax) is ax


def test_irr_double_root_and_crash_with_overhead_and_target():
    # -1 + 2v - v^2 = -(1 - v)^2: a double root at v = 1 (rate 0) where NPV touches 0 without crossing.
    assert pc.irr([-1, 2, -1]) == pytest.approx(0.0, abs=1e-6)
    plan = {
        "activity": ["A", "B"],
        "predecessors": ["", "A"],
        "duration": [4, 4],
        "crash_duration": [2, 2],
        "cost": [100, 100],
        "crash_cost": [300, 500],
    }
    r = crash(plan, 7, indirect_cost=50)
    assert r.values["target"] == 7 and r.values["best_length"] == 8  # cutting costs 100 a period, overhead 50
    assert r.values["extra_cost"] == pytest.approx(100)
