"""pm.explain(): reading whole models in plain English."""

import math

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
import statsmodels.formula.api as smf

import plainmetrics as pm
from plainmetrics import Coefficient, ModelReport


@pytest.fixture
def data(rng):
    n = 600
    df = pd.DataFrame({"x": rng.normal(size=n), "z": rng.normal(size=n), "g": rng.choice(["a", "b", "c"], n)})
    df["y"] = (rng.random(n) < 1 / (1 + np.exp(-(0.2 + 0.8 * df.x - 0.5 * df.z)))).astype(int)
    df["w"] = np.exp(1 + 0.3 * df.x + rng.normal(scale=0.3, size=n))
    df["c"] = rng.poisson(np.exp(0.5 + 0.4 * df.x))
    df["v"] = 2 + 1.5 * df.x - 0.7 * df.z + rng.normal(size=n)
    return df


def _check_names(report):
    return [r.test.split(" (")[0] for r in report.results]


def test_model_kind(data):
    assert pm.model_kind(smf.ols("v ~ x", data).fit()) == "ols"
    assert pm.model_kind(smf.wls("v ~ x", data, weights=np.ones(len(data))).fit()) == "wls"
    assert pm.model_kind(smf.logit("y ~ x", data).fit(disp=0)) == "logit"
    assert pm.model_kind(smf.probit("y ~ x", data).fit(disp=0)) == "probit"
    assert pm.model_kind(smf.poisson("c ~ x", data).fit(disp=0)) == "poisson"
    assert pm.model_kind(smf.negativebinomial("c ~ x", data).fit(disp=0)) == "negbin"
    assert pm.model_kind(smf.glm("c ~ x", data, family=sm.families.Poisson()).fit()) == "glm"
    assert pm.model_kind(smf.quantreg("v ~ x", data).fit(q=0.5)) == "quantile"
    assert pm.model_kind(smf.rlm("v ~ x", data).fit()) == "rlm"
    assert pm.model_kind(smf.ols("v ~ x", data).fit_regularized(alpha=0.1, L1_wt=1)) == "regularized"


def test_ols_reading_and_checks(data):
    m = smf.ols("v ~ x + z", data).fit()
    r = pm.explain(m)
    assert isinstance(r, ModelReport)
    assert r.model == "Linear regression (OLS)"
    cx = r.coefficient("x")
    assert isinstance(cx, Coefficient)
    assert cx.estimate == pytest.approx(m.params["x"])
    lo, hi = m.conf_int().loc["x"]
    assert (cx.low, cx.high) == (pytest.approx(lo), pytest.approx(hi))
    assert cx.p_value == pytest.approx(m.pvalues["x"])
    assert cx.clear is True
    assert "each one-unit increase goes with v" in cx.sentence
    assert "holding the other predictors fixed" in cx.sentence
    assert [c.name for c in r.coefficients] == ["x", "z"]  # constant left out
    names = _check_names(r)
    for t in ("Breusch-Pagan test", "White test", "Jarque-Bera test", "Ramsey RESET test", "Cook's distance"):
        assert t in names
    assert any("R-squared" in f for f in r.fit)
    # Same checks as diagnose(): nothing from 0.1.0 is lost.
    assert [x.test for x in pm.diagnose(m).results] == [
        x.test for x in r.results[: len(pm.diagnose(m).results)]
    ]


def test_log_outcome_reads_as_percent(data):
    m = smf.ols("np.log(w) ~ x + z", data).fit()
    c = pm.explain(m).coefficient("x")
    assert c.effect == pytest.approx(100 * (math.exp(m.params["x"]) - 1))
    assert c.effect_name == "percent change in y"
    assert "% higher" in c.sentence


def test_log_log_reads_as_elasticity(data):
    d = data.assign(xp=np.exp(data.x))
    m = smf.ols("np.log(w) ~ np.log(xp)", d).fit()
    c = pm.explain(m).coefficient("np.log(xp)")
    assert c.effect_name == "elasticity"
    assert "a 1% increase in xp" in c.sentence


def test_categorical_and_interaction_wording(data):
    m = smf.ols("v ~ x * z + C(g)", data).fit()
    r = pm.explain(m)
    assert "g = b" in r.coefficient("C(g)[T.b]").sentence
    assert "reference group" in r.coefficient("C(g)[T.b]").sentence
    assert "the effect of x changes with z" in r.coefficient("x:z").sentence


def test_logit_odds_ratios_and_marginal_effects(data):
    m = smf.logit("y ~ x + z", data).fit(disp=0)
    r = pm.explain(m)
    c = r.coefficient("x")
    assert c.effect == pytest.approx(math.exp(m.params["x"]))
    assert c.effect_name == "odds ratio"
    lo, hi = m.conf_int().loc["x"]
    assert c.low == pytest.approx(lo)  # stored on the coefficient scale
    assert f"{math.exp(lo):.3f}" in c.sentence and f"{math.exp(hi):.3f}" in c.sentence
    ame = m.get_margeff().margeff[list(m.model.exog_names).index("x") - 1]
    assert c.details["average_marginal_effect"] == pytest.approx(ame)
    assert "percentage points more likely" in c.sentence
    assert "percentage points less likely" in r.coefficient("z").sentence
    assert _check_names(r)[:4] == [
        "Separation check",
        "Hosmer-Lemeshow test",
        "Link test",
        "Classification and AUC",
    ]
    assert any("McFadden" in f for f in r.fit)


def test_probit_uses_marginal_effects(data):
    m = smf.probit("y ~ x + z", data).fit(disp=0)
    c = pm.explain(m).coefficient("x")
    me = m.get_margeff()
    assert c.effect == pytest.approx(me.margeff[0])
    assert c.effect_name == "average marginal effect"
    assert "has no direct reading" in c.sentence


def test_count_models_rate_ratios(data):
    for m in (
        smf.poisson("c ~ x + z", data).fit(disp=0),
        smf.glm("c ~ x + z", data, family=sm.families.Poisson()).fit(),
    ):
        r = pm.explain(m)
        c = r.coefficient("x")
        assert c.effect == pytest.approx(math.exp(m.params["x"]))
        assert "multiplies the expected c" in c.sentence
        assert "Cameron-Trivedi test" in _check_names(r)
        assert "Excess zeros test" in _check_names(r)
    nb = pm.explain(smf.negativebinomial("c ~ x + z", data).fit(disp=0))
    assert [c.name for c in nb.coefficients] == ["x", "z"]  # alpha is not a predictor
    assert any("alpha" in f for f in nb.fit)
    assert "Variance inflation factors" in _check_names(nb)


def test_quantile_regression(data):
    m = smf.quantreg("v ~ x + z", data).fit(q=0.9)
    r = pm.explain(m)
    assert r.model == "Quantile regression (quantile 0.9)"
    assert "at the 90th percentile of v" in r.coefficient("x").sentence
    med = pm.explain(smf.quantreg("v ~ x", data).fit(q=0.5))
    assert "at the median of v" in med.coefficient("x").sentence


def test_rlm_and_wls(data):
    r = pm.explain(smf.rlm("v ~ x + z", data).fit())
    assert any("less weight" in f for f in r.fit)
    w = pm.explain(smf.wls("v ~ x + z", data, weights=1 + data.x**2).fit())
    assert "Breusch-Pagan test" not in _check_names(w)
    assert any("WLS" in n for n in w.notes)


def test_regularized(data):
    m = smf.ols("v ~ x + z", data.assign(noise=0)).fit_regularized(alpha=0.5, L1_wt=1)
    r = pm.explain(m)
    assert r.results == []
    for c in r.coefficients:
        assert c.p_value is None and c.clear is None
    m2 = smf.ols("v ~ x + z", data).fit_regularized(alpha=1.0, L1_wt=1)
    dropped = [c for c in pm.explain(m2).coefficients if c.estimate == 0]
    for c in dropped:
        assert "dropped" in c.sentence
    assert "No checks were run" in r.summary() or "No significance checks" in r.summary()


def test_robust_errors_note(data):
    r = pm.explain(smf.ols("v ~ x + z", data).fit(cov_type="HC3"))
    assert "HC3" in r.notes[0]


def test_checks_false_and_alpha(data):
    m = smf.ols("v ~ x + z", data).fit()
    r = pm.explain(m, checks=False)
    assert r.results == [] and r.notes == []
    assert "Checks" not in r.summary()
    r90 = pm.explain(m, alpha=0.1)
    lo, hi = m.conf_int(alpha=0.1).loc["x"]
    assert r90.coefficient("x").low == pytest.approx(lo)
    assert "90% confidence interval" in r90.coefficient("x").sentence


def test_report_outputs(data):
    r = pm.explain(smf.logit("y ~ x + z", data).fit(disp=0))
    text = str(r)
    assert "What the coefficients say" in text and "How well it fits" in text
    assert "Hosmer-Lemeshow" in text
    md = r.to_markdown()
    assert md.startswith("### Logistic regression")
    assert "<h4" in r._repr_html_()
    d = r.to_dict()
    assert {"model", "coefficients", "checks", "fit"} <= set(d)
    frame = r.coefficients_frame()
    assert list(frame.name) == ["x", "z"]
    assert r.to_frame().shape[0] == len(r.results)  # Report API still works
    assert "plainmetrics" in r.write_up()
    with pytest.raises(KeyError, match="has: x, z"):
        r.coefficient("nope")


def test_unfitted_model_message(data):
    with pytest.raises(TypeError, match="before calling .fit"):
        pm.explain(smf.ols("v ~ x", data))


def test_panel_and_iv():
    pytest.importorskip("linearmodels")
    from linearmodels import IV2SLS, PanelOLS, RandomEffects
    from linearmodels.datasets import mroz, wage_panel

    p = wage_panel.load().set_index(["nr", "year"])
    fe = pm.explain(PanelOLS.from_formula("lwage ~ expersq + union + EntityEffects", p).fit())
    assert fe.model == "Fixed effects panel regression"
    assert "within the same entity over time" in fe.coefficient("union").sentence
    assert _check_names(fe) == ["F test for fixed effects"]
    re = pm.explain(RandomEffects.from_formula("lwage ~ 1 + expersq + union", p).fit())
    assert re.model == "Random effects panel regression"
    assert any("hausman" in n for n in re.notes)
    m = mroz.load().dropna(subset=["wage"])
    m["lwage"] = np.log(m.wage)
    iv = pm.explain(IV2SLS.from_formula("lwage ~ 1 + exper + [educ ~ fatheduc + motheduc]", m).fit())
    assert iv.model.startswith("Instrumental variables")
    assert "First-stage F test" in _check_names(iv)
    assert "goes with lwage" in iv.coefficient("educ").sentence


def test_suggest_mentions_explain(clean_model):
    assert "pm.explain(model)" in str(pm.suggest(clean_model))


def test_glm_links_and_gls(data):
    gamma = pm.explain(smf.glm("w ~ x + z", data, family=sm.families.Gamma()).fit())
    assert "link scale" in gamma.coefficient("x").sentence
    gauss = pm.explain(smf.glm("v ~ x + z", data, family=sm.families.Gaussian()).fit())
    assert "each one-unit increase goes with v" in gauss.coefficient("x").sentence
    glog = pm.explain(smf.glm("w ~ x", data, family=sm.families.Gamma(sm.families.links.Log())).fit())
    assert "multiplies the average w" in glog.coefficient("x").sentence
    assert "10% higher average" in glog.reading
    gls = pm.explain(smf.gls("v ~ x + z", data).fit())
    assert gls.model.startswith("Generalized least squares")


def test_table_of_coefficients_is_refused(data):
    # Since 0.4.0 a multinomial logit is read (see test_categorical.py); other models whose
    # coefficients form a table are still refused with a clear message.
    d = data.assign(k=np.random.default_rng(0).integers(0, 3, len(data)))
    m = smf.mnlogit("k ~ x", d).fit(disp=0)
    assert pm.explain(m).kind == "multinomial"

    class Inner:
        exog_names = ["const", "x"]

    class TableModel:
        model = Inner()
        params = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})

    with pytest.raises(TypeError, match="table of coefficients"):
        pm.explain(TableModel())


def test_indonesian_text_for_new_checks(data):
    from plainmetrics import set_options

    m = smf.logit("y ~ x + z", data).fit(disp=0)
    try:
        set_options(language="id")
        hl = pm.hosmer_lemeshow(m)
        assert hl.name() == "Uji Hosmer-Lemeshow (kalibrasi)"
        assert "peluang prediksi" in hl.text("verdict")
        lt = pm.link_test(m)
        assert "bentuk model" in lt.text("verdict").lower()
        c = smf.poisson("c ~ x", data).fit(disp=0)
        assert "varians" in pm.overdispersion(c).text("verdict")
    finally:
        set_options(language="en")


def test_write_up_covers_new_checks(data):
    text = pm.explain(smf.poisson("c ~ x + z", data).fit(disp=0)).write_up()
    assert "Cameron-Trivedi" in text and "score test" in text
    text = pm.normality_tests(data.v).results
    assert text
