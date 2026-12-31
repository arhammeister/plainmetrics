"""Shared pieces for the 0.4.0 analyses: MethodReport, BiResult, advise()/explain() hooks, datasets."""

from __future__ import annotations

import pandas as pd
import pytest

import plainmetrics as pm
from plainmetrics._advice_core import Decision, Msg
from plainmetrics._methods_core import (
    ADVICE_KEYS,
    MethodReport,
    Section,
    bi_result,
    is_method,
    pick,
    register_advice,
)


def _check(problem=True):
    return bi_result(
        key="core_demo_check",
        outcome="problem" if problem else "ok",
        test=("Demo check", "Cek demo"),
        checks=("What it checks", "Yang dicek"),
        verdict=("A problem", "Ada masalah"),
        meaning=("Meaning", "Artinya begini"),
        next_step=("Do this", "Lakukan ini"),
        problem=problem,
        statistic=1.5,
        p_value=0.01,
        alpha=0.05,
        how_to_read=("Read it so", "Baca begini"),
    )


class _Fit:
    def __init__(self, problem=True):
        self.problem = problem

    def _pm_report(self, alpha: float = 0.05, checks: bool = True) -> MethodReport:
        table = pd.DataFrame({"loading": [0.81234, 0.6]}, index=["a1", "a2"])
        return MethodReport(
            title="Checks for the demo",
            title_id="Pemeriksaan demo",
            results=[_check(self.problem)] if checks else [],
            method=("Demo method", "Metode demo"),
            about=("What it is for", "Untuk apa"),
            sections=[
                Section(("Loadings", "Muatan"), [("One line", "Satu baris")], table, {"loading": "muatan"})
            ],
            tables={"loadings": table},
            fitted=self,
        )


def test_pick_and_bi_result_languages():
    assert pick(("en", "id"), "id") == "id"
    assert pick(("en", ""), "id") == "en"
    assert pick(Msg("x {a}", "y {a}", a=1), "id") == "y 1"
    assert pick("plain") == "plain"
    r = _check()
    assert r.name("id") == "Cek demo" and r.name("en") == "Demo check"
    assert r.text("verdict", "id") == "Ada masalah" and r.text("verdict", "en") == "A problem"
    student = r.explain(level="student", language="id")
    assert "Baca begini" in student and "Cara membacanya" in student
    assert "Read it so" in r.explain(level="student", language="en")
    assert "Read it so" not in r.explain(level="standard", language="en")


def test_method_report_renders_in_both_languages():
    rep = _Fit()._pm_report()
    en, id_ = rep.explain(language="en"), rep.explain(language="id")
    assert "Demo method" in en and "Checks for the demo" in en and "0.812" in en
    assert "Metode demo" in id_ and "Pemeriksaan demo" in id_ and "muatan" in id_
    assert rep.title == "Checks for the demo"  # restored after the Indonesian summary
    assert "**Loadings**" in rep.to_markdown(language="en")
    assert "<h4" in rep._repr_html_()
    assert str(rep).startswith("Demo method")
    assert rep.table("loadings").shape == (2, 1)
    with pytest.raises(KeyError, match="loadings"):
        rep.table("nope")
    bare = _Fit()._pm_report(checks=False)
    assert "Checks for the demo" not in bare.summary()


def test_explain_and_advise_hooks():
    fit = _Fit()
    assert is_method(fit) and not is_method(object())
    assert isinstance(pm.explain(fit), MethodReport)

    seen = {}

    def handler(results, ctx):
        seen["n"] = len(results)
        if not any(r.problem for r in results):
            return None
        return Decision(
            issue="core_demo",
            status="problem",
            results=results,
            options=[],
            recommended=None,
            situation_msg=Msg("s", "s"),
            why_msg=Msg("w", "w"),
            next_msg=Msg("n", "n"),
            sources=["not_a_registered_source"],
        )

    register_advice("core_demo", ["core_demo_check"], handler)
    assert ADVICE_KEYS["core_demo_check"] == "core_demo"
    report = pm.advise(fit)
    assert seen["n"] == 1 and report.decisions[0].issue == "core_demo"
    # Unregistered titles and sources fall back to their keys instead of failing.
    assert "not_a_registered_source" in report.explain()
    clear = pm.advise(_Fit(problem=False))
    assert "core_demo" in clear.clear
    assert "core_demo" in clear.summary()


def test_explain_reads_statsmodels_mixedlm():
    smf = pytest.importorskip("statsmodels.formula.api")
    df = pm.datasets.load("sleepstudy")
    fit = smf.mixedlm("Reaction ~ Days", df, groups=df["Subject"]).fit(reml=True)
    rep = pm.explain(fit)
    assert isinstance(rep, MethodReport)
    assert rep.results


def test_datasets_listing_and_errors():
    names = pm.datasets.available()
    for name in ("sleepstudy", "corp_rep", "bfi", "holzinger_swineford_1939", "political_democracy"):
        assert name in names
    assert names["sleepstudy"]
    assert pm.datasets.describe("sleepstudy")
    assert pm.datasets.load("usarrests").shape[0] == 50
    assert pm.datasets.load("holzinger_swineford_1939").equals(pm.datasets.holzinger())
    with pytest.raises(KeyError, match="Available datasets"):
        pm.datasets.load("no_such_data")
    for bad in ("../pyproject", "a/b", "", "x.csv"):
        with pytest.raises(ValueError, match="letters, digits and underscores"):
            pm.datasets.load(bad)
