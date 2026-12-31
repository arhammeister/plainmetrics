"""Plain-language check: explanations should read at about a grade 8 level.

Uses the Flesch-Kincaid grade formula with a simple syllable count. Numbers
in brackets are dropped first, since they are read as figures, not words.
The bar is on the average, so one longer sentence does not fail the build.
"""

import re

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

import plainmetrics as pm


def _syllables(word: str) -> int:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    w = re.sub(r"e$", "", w)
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


def test_new_explanations_read_at_grade_8(rng):
    n = 500
    d = pd.DataFrame({"x": rng.normal(size=n), "z": rng.normal(size=n)})
    d["y"] = (rng.random(n) < 1 / (1 + np.exp(-d.x))).astype(int)
    d["c"] = rng.poisson(np.exp(0.3 + 0.4 * d.x))
    d["v"] = d.x + rng.normal(size=n)
    reports = [
        pm.explain(smf.ols("v ~ x + z", d).fit()),
        pm.explain(smf.logit("y ~ x + z", d).fit(disp=0)),
        pm.explain(smf.poisson("c ~ x + z", d).fit(disp=0)),
        pm.normality_tests(d.v),
    ]
    texts = []
    for r in reports:
        for res in r.results:
            texts += [res.checks, res.verdict, res.meaning]
        texts += [c.sentence for c in getattr(r, "coefficients", [])]
    grades = [_fk_grade(t) for t in texts]
    assert np.mean(grades) <= 8.0, f"average grade {np.mean(grades):.1f}"


def test_decision_advice_reads_at_grade_8():
    import statsmodels.api as sm

    longley = sm.datasets.longley.load_pandas().data
    engel = sm.datasets.engel.load_pandas().data
    reports = [
        pm.advise(
            smf.ols("TOTEMP ~ GNPDEFL + GNP + UNEMP + ARMED + POP + YEAR", longley).fit(), time_series=True
        ),
        pm.advise(smf.ols("foodexp ~ income", engel).fit()),
    ]
    texts = []
    for rep in reports:
        for d in rep.decisions:
            texts += [d.situation, d.why]
            for o in d.options:
                texts += [o.when, o.gains, o.costs]
    # Citations such as "(Wooldridge, 2020, Ch. 8)" are dropped by _fk_grade with other brackets.
    grades = [_fk_grade(t) for t in texts]
    assert np.mean(grades) <= 8.0, f"average grade {np.mean(grades):.1f}"


def test_survival_design_spatial_texts_read_at_grade_8():
    """Explanations from the 0.4.0 estimators (survival, designs, spatial, PPML)."""
    from pathlib import Path

    data = Path(__file__).parent / "data"
    t = pd.read_csv(data / "survival_trial.csv")
    p = pd.read_csv(data / "did_panel.csv")
    lal = pd.read_csv(data / "lalonde.csv")
    col = pd.read_csv(data / "columbus.csv")
    w = np.loadtxt(data / "columbus_neighbours.csv", delimiter=",")
    g = pd.read_csv(data / "gravity.csv")
    reports = [
        pm.kaplan_meier(t, "time", "status", "arm"),
        pm.cox("age + sex + arm", t, "time", "status"),
        pm.survival_regression("age + sex", t, "time", "status"),
        pm.did(p, "y", "treated", "post", unit="unit", time="year"),
        pm.event_study(p, "y", "unit", "year", "start"),
        pm.match(lal, "treat", ["age", "educ", "re74"], outcome="re78"),
        pm.spatial_diagnostics(smf.ols("CRIME ~ INC", col).fit(), w),
        pm.spatial_regression("CRIME ~ INC + HOVAL", col, w),
        pm.ppml("trade ~ np.log(distance) + rta", g, fixed_effects=["exp_year", "imp_year"]),
    ]
    for r in reports:
        texts = []
        for res in r.results:
            texts += [res.checks, res.verdict, res.meaning]
        texts += [c.sentence for c in getattr(r, "coefficients", [])]
        grade = np.mean([_fk_grade(x) for x in texts if x])
        assert grade <= 8.0, f"{getattr(r, 'model', r.title)}: average grade {grade:.1f}"


def test_normality_and_collinearity_checks_read_at_grade_8(rng):
    """The tests added in 0.4.0, in all their outcomes."""
    import statsmodels.api as sm

    longley = sm.datasets.longley.load_pandas().data
    crime = sm.datasets.statecrime.load_pandas().data
    reports = [
        pm.normality_tests(rng.exponential(size=100), include="all"),
        pm.normality_tests(rng.normal(size=100), include="all"),
        pm.normality_tests(-rng.exponential(size=100), include="all"),
        pm.collinearity(smf.ols("TOTEMP ~ GNPDEFL + GNP + UNEMP + ARMED + POP + YEAR", longley).fit()),
        pm.collinearity(pd.DataFrame(rng.normal(size=(100, 3)))),
        pm.multivariate_normality(crime[["violent", "murder", "poverty"]]),
        pm.multivariate_normality(rng.normal(size=(100, 3))),
    ]
    texts = [getattr(res, f) for r in reports for res in r.results for f in ("checks", "verdict", "meaning")]
    grades = [_fk_grade(t) for t in texts]
    assert np.mean(grades) <= 8.0, f"average grade {np.mean(grades):.1f}"
