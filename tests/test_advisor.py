"""Decision advisor (added in 0.3.0).

Real-data checks use datasets that ship with statsmodels, so the tests need no
network. Reference values come from R where noted.
"""

import math

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
import statsmodels.formula.api as smf

import plainmetrics as pm
from plainmetrics._advice_core import CITE, SOURCES, Msg, and_list, join
from plainmetrics.advisor import _hac_lags, family_of


def R(key, problem, test=None, outcome=None, p=0.5, statistic=1.0, **details):
    """A minimal Result, for testing how the advisor weighs check outcomes."""
    return pm.Result(
        test=test or f"{key} test (x)",
        checks="",
        statistic=statistic,
        p_value=p,
        alpha=0.05,
        problem=problem,
        verdict="verdict",
        meaning="meaning",
        next_step="next",
        key=key,
        outcome=outcome or ("problem" if problem else "ok"),
        details=details,
    )


@pytest.fixture
def longley():
    d = sm.datasets.longley.load_pandas().data
    return smf.ols("TOTEMP ~ GNPDEFL + GNP + UNEMP + ARMED + POP + YEAR", d).fit()


@pytest.fixture
def engel():
    d = sm.datasets.engel.load_pandas().data
    return smf.ols("foodexp ~ income", d).fit()


# --------------------------------------------------------------------------- real data, checked against R


def test_longley_vif_matches_r_car_vif(longley):
    # R: car::vif(lm(Employed ~ ., data = longley))
    ref = {
        "GNPDEFL": 135.53244,
        "GNP": 1788.51348,
        "UNEMP": 33.61889,
        "ARMED": 3.58893,
        "POP": 399.15102,
        "YEAR": 758.98060,
    }
    got = pm.vif(longley).details["vif"]
    for k, v in ref.items():
        assert got[k] == pytest.approx(v, rel=1e-6)


def test_longley_multicollinearity_is_mixed_and_joint_f_matches_manual(longley):
    rep = pm.advise(longley, time_series=True)
    d = rep.decision("multicollinearity")
    assert d.status == "mixed" and d.mixed
    assert "ARMED" in d.details["fine"]
    assert set(d.details["high_vif"]) == {"GNP", "YEAR", "POP", "GNPDEFL", "UNEMP"}
    # Joint F by the textbook formula: ((SSR_r - SSR_u) / q) / (SSR_u / df_resid).
    restricted = smf.ols("TOTEMP ~ ARMED", longley.model.data.frame).fit()
    q = 5
    f_manual = ((restricted.ssr - longley.ssr) / q) / (longley.ssr / longley.df_resid)
    # Longley is famously ill-conditioned, so agreement is to about 8 digits.
    assert d.details["joint_f"]["F"] == pytest.approx(f_manual, rel=1e-7)
    assert d.details["joint_f"]["df"] == q
    assert d.recommended == "B"
    assert d.details["strongest_pair"]["correlation"] > 0.99
    assert "Wooldridge" in d.why or "Hair" in d.why


def test_longley_autocorrelation_follows_breusch_godfrey_over_durbin_watson(longley):
    d = pm.advise(longley, time_series=True).decision("autocorrelation")
    assert d.status == "mixed"
    assert d.recommended == "D"
    assert d.details["hac_lags"] == 2  # floor(4 * (16/100)^(2/9))
    assert "Breusch-Godfrey" in d.why


def test_engel_decisions_point_to_logs(engel):
    rep = pm.advise(engel)
    issues = [d.issue for d in rep.decisions]
    # The shape of the model comes first, because fixing it can change the rest.
    assert issues[0] == "functional_form"
    assert rep.decision("functional_form").recommended == "B"
    assert rep.decision("heteroskedasticity").recommended == "C"
    assert rep.decision("influence").recommended == "C"
    assert rep.decision("normality").recommended == "D"
    assert any("RESET" in m.render("en") for m in rep.decision("heteroskedasticity").links)
    assert "np.log(foodexp) ~ income" in rep.decision("functional_form").option("B").code


def test_grunfeld_panel_choice(rng):
    linearmodels = pytest.importorskip("linearmodels")
    g = sm.datasets.grunfeld.load_pandas().data
    g["year"] = g["year"].astype(int)
    g = g.set_index(["firm", "year"])
    fe = linearmodels.PanelOLS.from_formula("invest ~ 1 + value + capital + EntityEffects", g).fit()
    re = linearmodels.RandomEffects.from_formula("invest ~ 1 + value + capital", g).fit()
    rep = pm.advise([fe, re])
    d = rep.decision("panel")
    assert any(r.key == "hausman" for r in d.results)
    assert d.recommended == "C"  # Hausman keeps random effects for Grunfeld, as in Baltagi's textbook example
    assert not any("pm.hausman(fixed, random)" in n for n in rep.notes)


def test_weak_instruments_recommend_liml(rng):
    linearmodels = pytest.importorskip("linearmodels")
    n = 400
    z1, z2, u = rng.normal(size=n), rng.normal(size=n), rng.normal(size=n)
    x = 0.05 * z1 + 0.05 * z2 + 0.8 * u + rng.normal(size=n)
    d = pd.DataFrame({"y": 1 + 0.5 * x + u, "x": x, "z1": z1, "z2": z2})
    iv = linearmodels.IV2SLS.from_formula("y ~ 1 + [x ~ z1 + z2]", d).fit()
    dec = pm.advise(iv).decision("iv")
    assert dec.details["weak"] is True
    assert dec.recommended == "B"


def test_macro_series_wander_and_difference():
    mac = sm.datasets.macrodata.load_pandas().data
    rep = pm.advise(mac["realgdp"], time_series=True)
    d = rep.decision("stationarity")
    assert d.status == "problem" and d.recommended == "A"
    assert "realgdp" in d.title


def test_macro_frame_runs_stationarity_and_cointegration():
    mac = sm.datasets.macrodata.load_pandas().data
    rep = pm.advise(mac[["realgdp", "realcons"]], time_series=True)
    titles = [d.title for d in rep.decisions]
    assert any("realgdp" in t for t in titles) and any("realcons" in t for t in titles)
    assert "cointegration" in [d.issue for d in rep.decisions]


# --------------------------------------------------------------------------- how each family is weighed


def test_normality_mixed_with_strong_tests_fine_keeps_model():
    res = [
        R("shapiro_wilk", False, nobs=60),
        R("anderson_darling", False, nobs=60),
        R("shapiro_francia", False, nobs=60),
        R("lilliefors", True, nobs=60),
        R("jarque_bera", True, nobs=60, skew=0.4),
    ]
    d = pm.advise(res).decision("normality")
    assert d.status == "mixed" and d.details["lean"] is False
    assert d.recommended == "A"
    assert "5%" in d.situation


def test_normality_small_sample_paths(rng):
    # Small skewed positive outcome -> log; small symmetric -> bootstrap; large -> keep.
    n = 60
    x = rng.normal(size=n)
    y = np.exp(1 + 0.5 * x + rng.normal(scale=0.9, size=n))
    m = smf.ols("y ~ x", pd.DataFrame({"x": x, "y": y})).fit()
    flags = [R("shapiro_wilk", True, nobs=n), R("anderson_darling", True, nobs=n)]
    assert pm.advise(flags, model=m).decision("normality").recommended == "C"
    t = 1 + 0.5 * x + rng.standard_t(3, size=n)
    m2 = smf.ols("t ~ x", pd.DataFrame({"x": x, "t": t})).fit()
    assert pm.advise(flags, model=m2).decision("normality").recommended in ("B", "C")
    big = [R("shapiro_wilk", True, nobs=500), R("anderson_darling", True, nobs=500)]
    assert pm.advise(big).decision("normality").recommended == "A"


def test_normality_of_a_series(rng):
    rep = pm.advise(pd.Series(rng.exponential(size=40), name="wait"))
    d = rep.decision("normality")
    assert d.recommended == "C"
    assert "histogram" in d.next_step
    neg = pm.advise(pd.Series(rng.exponential(size=40) - 0.5, name="gap"))
    assert neg.decision("normality").recommended == "B"


def test_normality_with_influential_rows_looks_at_rows(engel):
    res = [
        R("shapiro_wilk", True, nobs=50),
        R("anderson_darling", True, nobs=50),
        R("influence", True, cutoff=1.0, above_4_over_n=2, statistic=1.5, top=[{"row": 3, "cooks_d": 1.5}]),
    ]
    rep = pm.advise(res, model=engel)
    assert rep.decision("normality").recommended == "D"
    assert rep.decision("influence").recommended == "C"


def test_heteroskedasticity_mixed_recommends_hc3_and_mentions_long_ervin(clean_model):
    res = [
        R("heteroskedasticity", False, test="Breusch-Pagan test (heteroskedasticity)"),
        R("heteroskedasticity", True, test="White test (heteroskedasticity)"),
    ]
    d = pm.advise(res, model=clean_model.model.fit()).decision("heteroskedasticity")
    assert d.status == "mixed" and d.recommended == "A"
    assert 'cov_type="HC3"' in d.option("A").code
    assert "Long and Ervin" not in d.why  # n = 400, above 250
    small = smf.ols("y ~ x1", clean_model.model.data.frame.iloc[:80]).fit()
    d2 = pm.advise(res, model=small).decision("heteroskedasticity")
    assert "Long and Ervin" in d2.why


def test_heteroskedasticity_with_autocorrelation_uses_hac(ar_model):
    res = [
        R("heteroskedasticity", True, test="Breusch-Pagan test (heteroskedasticity)"),
        R("breusch_godfrey", True, test="Breusch-Godfrey test (autocorrelation)"),
    ]
    d = pm.advise(res, model=ar_model, time_series=True).decision("heteroskedasticity")
    assert "HAC" in d.option("A").code
    assert any("Newey-West" in m.render("en") for m in d.links)


def test_autocorrelation_paths(ar_model):
    bg = R("breusch_godfrey", True, test="Breusch-Godfrey test (autocorrelation)")
    d = pm.advise([bg], model=ar_model).decision("autocorrelation")
    assert d.recommended == "A"
    assert f'"maxlags": {_hac_lags(300)}' in d.option("A").code
    with_reset = pm.advise([bg, R("reset", True, test="Ramsey RESET test (functional form)")], model=ar_model)
    assert with_reset.decision("autocorrelation").recommended == "B"


@pytest.mark.parametrize("n,expected", [(16, 2), (100, 4), (300, 5), (1000, 6), (None, 4)])
def test_hac_lags_follow_newey_west_1994(n, expected):
    if n:
        assert expected == math.floor(4 * (n / 100) ** (2 / 9))
    assert _hac_lags(n) == expected


def test_reset_alone_recommends_squared_term(clean_model):
    d = pm.advise([R("reset", True, test="Ramsey RESET test (functional form)")], model=clean_model).decision(
        "functional_form"
    )
    assert d.recommended == "A"
    assert "I(x1**2)" in d.option("A").code
    no_model = pm.advise([R("reset", True, test="Ramsey RESET test (functional form)")])
    assert no_model.decision("functional_form").recommended is None
    assert "No single pick" in str(no_model)


def test_influence_paths():
    top = [{"row": 7, "cooks_d": 0.6}, {"row": 9, "cooks_d": 0.3}]
    watch = R("influence", False, cutoff=1.0, above_4_over_n=3, statistic=0.6, top=top)
    d = pm.advise([watch]).decision("influence")
    assert d.recommended == "A" and d.status == "watch" and d.details["rows"] == [7]
    bad = R("influence", True, cutoff=1.0, above_4_over_n=1, statistic=2.0, top=[{"row": 7, "cooks_d": 2.0}])
    d = pm.advise([bad]).decision("influence")
    assert d.recommended == "B" and d.details["rows"] == [7]
    # Rows above 4/n alone are common in any data set, so they need no decision.
    small = R(
        "influence", False, cutoff=1.0, above_4_over_n=4, statistic=0.2, top=[{"row": 1, "cooks_d": 0.2}]
    )
    assert "influence" in pm.advise([small]).clear


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_multicollinearity_paths(rng):
    n = 300
    a = rng.normal(size=n)
    df = pd.DataFrame({"a": a, "b": a + 0.05 * rng.normal(size=n), "c": rng.normal(size=n)})
    df["y"] = 1 + df.a + df.b + df.c + rng.normal(size=n)
    m = smf.ols("y ~ a + b + c", df).fit()
    d = pm.advise(m).decision("multicollinearity")
    assert d.status == "mixed" and set(d.details["high_vif"]) == {"a", "b"}
    assert d.recommended in ("A", "B")
    assert pm.advise(m, goal="predict").decision("multicollinearity").recommended == "A"
    # Squares built from the same variable: centre them.
    x = rng.uniform(1, 10, size=n)
    sq = pd.DataFrame({"x": x, "y": 1 + x + 0.2 * x**2 + rng.normal(size=n)})
    m2 = smf.ols("y ~ x + I(x**2)", sq).fit()
    d2 = pm.advise(m2).decision("multicollinearity")
    assert d2.recommended == "D" and "x_c" in d2.option("D").code
    # An exact mix of other predictors: one must go.
    df["d"] = df.a + df.c
    m3 = smf.ols("y ~ a + c + d", df).fit()
    assert pm.advise(m3).decision("multicollinearity").recommended == "C"
    # Without the model, there is no pick.
    alone = pm.advise(pm.vif(df[["a", "b", "c"]]))
    assert alone.decision("multicollinearity").recommended is None


def test_multicollinearity_watch_and_not_significant(rng):
    watch = R("vif", False, vif={"a": 6.0, "b": 6.0, "c": 1.0}, warn_at=5.0, serious_at=10.0)
    d = pm.advise([watch]).decision("multicollinearity")
    assert d.status == "watch" and d.recommended == "A"
    n = 60
    a = rng.normal(size=n)
    df = pd.DataFrame({"a": a, "b": a + 0.02 * rng.normal(size=n), "c": rng.normal(size=n)})
    df["y"] = 1 + df.c + rng.normal(size=n)
    m = smf.ols("y ~ a + b + c", df).fit()
    d2 = pm.advise(m).decision("multicollinearity")
    assert d2.details["joint_f"]["p_value"] >= 0.05
    assert d2.recommended == "C"


def test_binary_paths():
    sep = pm.advise([R("separation", True), R("hosmer_lemeshow", False)]).decision("binary")
    assert sep.recommended == "D" and "logistf" in sep.option("D").code
    link = pm.advise([R("link_test", True), R("hosmer_lemeshow", False)]).decision("binary")
    assert link.recommended == "B" and link.status == "mixed"
    hl = pm.advise([R("hosmer_lemeshow", True), R("link_test", False)]).decision("binary")
    assert hl.recommended == "B"
    cls = [R("classification", True), R("hosmer_lemeshow", False), R("link_test", False)]
    assert pm.advise(cls).decision("binary").recommended == "A"
    assert pm.advise(cls, goal="predict").decision("binary").recommended == "C"


def test_binary_large_sample_hosmer_lemeshow(rng):
    n = 3000
    d = pd.DataFrame({"x": rng.normal(size=n)})
    d["y"] = (rng.random(n) < 1 / (1 + np.exp(-d.x))).astype(int)
    m = smf.logit("y ~ x", d).fit(disp=0)
    dec = pm.advise([R("hosmer_lemeshow", True), R("link_test", False)], model=m).decision("binary")
    assert dec.recommended == "A" and "Paul" in dec.why


def test_count_paths():
    both = pm.advise([R("overdispersion", True, outcome="over"), R("excess_zeros", True)]).decision("count")
    assert both.recommended == "B" and "zero" in both.why
    over = pm.advise([R("overdispersion", True, outcome="over"), R("excess_zeros", False)]).decision("count")
    assert over.recommended == "B" and over.status == "mixed"
    under = pm.advise([R("overdispersion", True, outcome="under")]).decision("count")
    assert under.recommended == "A"
    zeros = pm.advise([R("overdispersion", False), R("excess_zeros", True)]).decision("count")
    assert zeros.recommended == "C"


def test_real_overdispersed_counts(rng):
    n = 500
    x = rng.normal(size=n)
    mu = np.exp(0.5 + 0.5 * x)
    y = rng.negative_binomial(1, 1 / (1 + mu))
    m = smf.poisson("y ~ x", pd.DataFrame({"x": x, "y": y})).fit(disp=0)
    d = pm.advise(m).decision("count")
    assert d.recommended == "B"
    assert "negativebinomial('y ~ x'" in d.option("B").code


def test_panel_paths():
    conflict = pm.advise([R("hausman", True), R("poolability", False)]).decision("panel")
    assert conflict.status == "mixed" and conflict.recommended == "B"
    shaky = pm.advise([R("hausman", False, warnings=["not positive definite"])]).decision("panel")
    assert shaky.recommended == "D"
    assert pm.advise([R("poolability", True)]).decision("panel").recommended == "B"
    assert pm.advise([R("poolability", False)]).decision("panel").recommended == "A"
    assert pm.advise([R("hausman", False), R("poolability", False)]).decision("panel").recommended == "A"
    assert pm.advise([R("hausman", False)]).decision("panel").recommended == "C"
    assert pm.advise([R("hausman", True)]).decision("panel").recommended == "B"


def test_iv_paths():
    def iv(weak, invalid, endog_p):
        return [
            R("", weak, test="First-stage F test (weak instruments)", statistic=5.0 if weak else 40.0),
            R("", invalid, test="Sargan test (overidentification)"),
            R("", False, test="Wu-Hausman test (endogeneity)", p=endog_p),
        ]

    assert pm.advise(iv(False, True, 0.01)).decision("iv").recommended == "D"
    assert pm.advise(iv(False, False, 0.01)).decision("iv").recommended == "A"
    assert pm.advise(iv(False, False, 0.6)).decision("iv").recommended == "C"
    weak = pm.advise(iv(True, False, 0.6)).decision("iv")
    assert weak.recommended == "B" and "little power" in weak.situation


def test_stationarity_paths():
    def pair(adf_ok, kpss_ok, trend="c"):
        return [R("adf", not adf_ok, trend=trend), R("kpss", not kpss_ok, trend=trend)]

    assert pm.advise(pair(True, True)).clear == ["stationarity"]
    assert pm.advise(pair(True, False)).decision("stationarity").recommended == "B"
    assert pm.advise(pair(True, False, "ct")).decision("stationarity").recommended == "A"
    neither = pm.advise(pair(False, True)).decision("stationarity")
    assert neither.status == "mixed" and neither.recommended == "A"
    alone = pm.advise([R("adf", True)]).decision("stationarity")
    assert alone.status == "problem" and "pm.stationarity" in alone.situation
    assert pm.advise([R("kpss", False)]).clear == ["stationarity"]


def test_cointegration_paths():
    jo = "Johansen test (cointegration)"
    mixed = pm.advise([R("engle_granger", False), R("", True, test=jo, rank=0, columns=["a", "b", "c"])])
    d = mixed.decision("cointegration")
    assert d.status == "mixed" and d.recommended == "B" and "3" in d.why
    both = pm.advise([R("engle_granger", False), R("", False, test=jo, rank=1, columns=["a", "b"])])
    assert both.decision("cointegration").recommended == "A"
    none = pm.advise([R("engle_granger", True)]).decision("cointegration")
    assert none.recommended == "B"
    unclear = pm.advise([R("", None, test=jo, rank=2, columns=["a", "b"])]).decision("cointegration")
    assert unclear.status == "unclear" and unclear.recommended == "C"


def test_bayes_paths():
    assert pm.advise([R("divergences", True), R("rhat", False)]).decision("bayes_sampling").recommended == "B"
    assert pm.advise([R("energy", True)]).decision("bayes_sampling").recommended == "C"
    assert pm.advise([R("rhat", True), R("ess", True)]).decision("bayes_sampling").recommended == "A"
    assert pm.advise([R("ess", True), R("rhat", False)]).decision("bayes_sampling").recommended == "A"
    assert pm.advise([R("ppc", True), R("loo", False)]).decision("bayes_fit").recommended == "B"
    assert pm.advise([R("loo", True), R("ppc", False)]).decision("bayes_fit").recommended == "C"


def test_bayes_idata_runs_the_checks(rng):
    az = pytest.importorskip("arviz")
    x = rng.normal(size=(4, 500))
    x[0] += 3  # one chain somewhere else: R-hat should flag it
    groups = {"posterior": {"b": x}, "sample_stats": {"diverging": np.zeros((4, 500), dtype=bool)}}
    idata = az.from_dict(groups) if int(az.__version__.split(".")[0]) >= 1 else az.from_dict(**groups)
    d = pm.advise(idata).decision("bayes_sampling")
    assert d.status == "mixed" and d.recommended == "A"


# --------------------------------------------------------------------------- the objects and their output


def test_well_behaved_model_needs_no_decision_on_spread_or_overlap(clean_model):
    rep = pm.advise(clean_model)
    assert {"heteroskedasticity", "multicollinearity", "influence"} <= set(rep.clear)
    # With 400 rows, a mixed normality result keeps the model.
    if "normality" not in rep.clear:
        assert rep.decision("normality").recommended == "A"
    assert "Decision advisor" in rep.summary()
    assert "No decision needed" in rep.summary()


def test_report_and_result_inputs_and_dedup(engel):
    rep = pm.advise([pm.diagnose(engel), pm.normality_tests(engel)], model=engel)
    jb = [r for r in rep.results if r.key == "jarque_bera"]
    assert len(jb) == 1
    assert rep.decision("heteroskedasticity").recommended == "C"
    assert pm.advise(pm.breusch_pagan(engel)).decision("heteroskedasticity").recommended == "A"


def test_dataframe_without_time_order_checks_overlap(rng):
    a = rng.normal(size=200)
    df = pd.DataFrame({"a": a, "b": a + 0.01 * rng.normal(size=200), "c": rng.normal(size=200)})
    rep = pm.advise(df)
    assert rep.decision("multicollinearity").status == "mixed"


def test_indonesian_text_is_complete(longley, engel):
    reps = [pm.advise(longley, time_series=True), pm.advise(engel)]
    for rep in reps:
        text_id = rep.explain(language="id")
        assert "{" not in text_id.replace("{'", "").replace('{"', "")
        assert "Pilihan Anda" in text_id and "Saran untuk data Anda" in text_id
        for d in rep.decisions:
            assert d.text("situation", "id") != d.text("situation", "en")
            assert d.text("why", "id") != d.text("why", "en")
            for o in d.options:
                for part in ("label", "when", "gains", "costs"):
                    assert o.text(part, "id")
    pm.set_options(language="id")
    try:
        assert "Penasihat keputusan" in str(reps[0])
        assert reps[0].decisions[0].title.startswith("Prediktor")
    finally:
        pm.set_options(language="en")


def test_levels_markdown_html_dict_and_writeup(engel):
    rep = pm.advise(engel)
    d = rep.decision("heteroskedasticity")
    full = d.explain(level="standard")
    brief = d.explain(level="researcher")
    assert "Fits when" in full and "Fits when" not in brief and "Sources" not in brief
    md = rep.to_markdown()
    assert md.startswith("### Decision advisor") and "(suggested)" in md
    assert "(disarankan)" in rep.to_markdown(language="id")
    html = rep._repr_html_()
    assert "<strong>" in html and "Suggested for your data" in html
    data = rep.to_dict()
    assert data["decisions"][0]["issue"] == "functional_form"
    assert data["decisions"][0]["options"][0]["letter"] == "A"
    assert all(s in SOURCES.values() for s in data["decisions"][0]["sources"])
    up = rep.write_up()
    assert "Breusch-Pagan" in up and "estimated in logs" in up and "edit to match" in up
    # A remedy suggested by several families (logs, robust regression) is described once.
    assert up.count("log") - up.count("logs") <= 1 and up.count("robust (M-estimator)") == 1
    assert "diestimasi dalam bentuk log" in rep.write_up(language="id")
    assert "sesuaikan" in rep.write_up(language="id")
    assert pm.advise([]).write_up() == ""
    assert d.option().letter == d.recommended
    assert d.references and all(r in SOURCES.values() for r in d.references)
    assert d.to_markdown().startswith("####")
    assert "<div" in d._repr_html_()
    assert str(d) == d.explain()


def test_errors_and_lookups(engel):
    with pytest.raises(ValueError, match="goal"):
        pm.advise(engel, goal="guess")
    with pytest.raises(TypeError, match="advise"):
        pm.advise(object())
    with pytest.raises(TypeError, match="model="):
        pm.advise([], model="not a model")
    rep = pm.advise(engel)
    with pytest.raises(KeyError, match="No decision"):
        rep.decision("panel")
    with pytest.raises(KeyError, match="No option"):
        rep.decisions[0].option("Z")
    empty = pm.advise([])
    assert empty.decisions == [] and "No checks were found" in empty.notes[0]
    assert "no decisions" in empty.summary()


def test_msg_helpers():
    m = Msg("Hi {name}.", "Halo {name}.", name="Ana")
    assert m.render("en") == "Hi Ana." and m.render("id") == "Halo Ana."
    assert (m + Msg("Bye.", "Dah.")).render("id") == "Halo Ana. Dah."
    assert repr(m) == "Msg('Hi Ana.')"
    assert str(m) == "Hi Ana."
    with pytest.raises(ValueError, match="Missing values"):
        Msg("{x}", "{x}")
    assert and_list(["a", "b", "c"]).render("id") == "a, b dan c"
    assert and_list([]).render("en") == "" and join([]).render("en") == ""


def test_every_source_has_a_citation():
    assert set(SOURCES) == set(CITE)


def test_family_of_names_every_check():
    assert family_of(R("vif", False)) == "multicollinearity"
    assert family_of(R("", False, test="Johansen test (cointegration)")) == "cointegration"
    assert family_of(R("", False, test="Granger causality test")) is None


def test_old_api_unchanged(engel):
    # 0.1.0 and 0.2.0 entry points still work and return the same types.
    assert isinstance(pm.diagnose(engel), pm.Report)
    assert isinstance(pm.explain(engel), pm.ModelReport)
    assert isinstance(pm.advise(engel), pm.DecisionReport)
    assert isinstance(pm.advise(engel), pm.Report)


def test_new_indonesian_texts_for_influence_and_notes(engel):
    infl = pm.influence(engel)
    text = infl.explain(language="id")
    assert "baris 137" in text and "jarak Cook terbesar" in text
    calm = pm.influence(smf.ols("STACKLOSS ~ AIRFLOW", sm.datasets.stackloss.load_pandas().data).fit())
    assert "Jarak Cook terbesar" in calm.text("verdict", "id")
    norm = pm.normality_tests(engel).summary(language="id")
    assert "Secara keseluruhan: ke-6 uji sepakat" in norm and "Dengan 235 observasi" in norm
    assert "Pemeriksaan normalitas (235 residual)" in norm
    rng = np.random.default_rng(0)
    for x in (rng.normal(size=50), rng.exponential(size=300)):
        out = pm.normality_tests(x).summary(language="id")
        assert "Secara keseluruhan" in out
    assert "Pemeriksaan normalitas (50 nilai)" in pm.normality_tests(rng.normal(size=50)).summary(
        language="id"
    )
    robust = smf.ols("foodexp ~ income", sm.datasets.engel.load_pandas().data).fit(cov_type="HC3")
    assert "standard error robust" in pm.explain(robust).summary(language="id")


def test_suggest_points_to_advise(engel):
    assert "pm.advise(model)" in str(pm.suggest(engel))
