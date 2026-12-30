import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.diagnostic import acorr_breusch_godfrey, het_breuschpagan, het_white, linear_reset
from statsmodels.stats.stattools import durbin_watson, jarque_bera

import plainmetrics as pm
from plainmetrics._compat import call_tuple


# --- numbers match statsmodels exactly -------------------------------------

def test_breusch_pagan_matches_statsmodels(het_model):
    lm, p, _, _ = het_breuschpagan(het_model.resid, het_model.model.exog)
    r = pm.breusch_pagan(het_model)
    assert r.statistic == pytest.approx(lm)
    assert r.p_value == pytest.approx(p)


def test_white_matches_statsmodels(het_model):
    lm, p, _, _ = het_white(het_model.resid, het_model.model.exog)
    r = pm.white(het_model)
    assert r.statistic == pytest.approx(lm)
    assert r.p_value == pytest.approx(p)


def test_breusch_godfrey_matches_statsmodels(ar_model):
    out = call_tuple(acorr_breusch_godfrey, ar_model, nlags=4)
    r = pm.breusch_godfrey(ar_model, nlags=4)
    assert r.statistic == pytest.approx(out[0])
    assert r.p_value == pytest.approx(out[1])
    assert r.details["nlags"] == 4


def test_durbin_watson_matches_statsmodels(ar_model):
    assert pm.durbin_watson(ar_model).statistic == pytest.approx(durbin_watson(ar_model.resid))


def test_jarque_bera_matches_statsmodels(clean_model):
    jb, p, _, _ = jarque_bera(clean_model.resid)
    r = pm.jarque_bera(clean_model)
    assert r.statistic == pytest.approx(jb)
    assert r.p_value == pytest.approx(p)


def test_reset_matches_statsmodels(clean_model):
    out = linear_reset(clean_model, power=3, use_f=True)
    r = pm.reset(clean_model)
    assert r.statistic == pytest.approx(float(out.statistic))
    assert r.p_value == pytest.approx(float(out.pvalue))


# --- verdicts on data with known answers -----------------------------------

def test_heteroskedasticity_found(het_model):
    assert pm.breusch_pagan(het_model).problem is True
    assert pm.white(het_model).problem is True
    assert "HC3" in pm.breusch_pagan(het_model).next_step


def test_heteroskedasticity_not_found(clean_model):
    assert pm.breusch_pagan(clean_model).problem is False


def test_breusch_pagan_without_constant(rng):
    x = rng.uniform(1, 10, size=300)
    y = 2 * x + rng.normal(scale=x)
    m = sm.OLS(y, x).fit()
    assert pm.breusch_pagan(m).problem is True


def test_white_needs_enough_rows(rng):
    X = sm.add_constant(rng.normal(size=(12, 5)))
    m = sm.OLS(rng.normal(size=12), X).fit()
    with pytest.raises(ValueError, match="more observations"):
        pm.white(m)


def test_autocorrelation_found(ar_model):
    assert pm.durbin_watson(ar_model).problem is True
    r = pm.breusch_godfrey(ar_model)
    assert r.problem is True
    assert "HAC" in r.next_step


def test_autocorrelation_not_found(clean_model):
    assert pm.durbin_watson(clean_model).problem is False
    assert pm.breusch_godfrey(clean_model, nlags=2).problem is False


def test_breusch_godfrey_bad_lags(clean_model):
    with pytest.raises(ValueError):
        pm.breusch_godfrey(clean_model, nlags=0)


def test_normality(rng):
    n = 500
    x = rng.normal(size=n)
    y = 1 + x + rng.exponential(size=n)
    skewed = smf.ols("y ~ x", data=pd.DataFrame({"x": x, "y": y})).fit()
    assert pm.jarque_bera(skewed).problem is True
    assert pm.jarque_bera(rng.normal(size=n)).problem is False


def test_normality_small_sample_message(rng):
    x = rng.normal(size=40)
    df = pd.DataFrame({"x": x, "y": x + rng.exponential(size=40) ** 2})
    r = pm.jarque_bera(smf.ols("y ~ x", data=df).fit())
    assert r.problem is True
    assert "only 40 observations" in r.meaning


def test_reset_detects_curve(rng):
    x = rng.uniform(-3, 3, size=300)
    y = 1 + x + 1.5 * x**2 + rng.normal(size=300)
    m = smf.ols("y ~ x", data=pd.DataFrame({"x": x, "y": y})).fit()
    assert pm.reset(m).problem is True
    m2 = smf.ols("y ~ x + I(x**2)", data=pd.DataFrame({"x": x, "y": y})).fit()
    assert pm.reset(m2).problem is False


def test_vif_values_and_verdicts(rng):
    n = 300
    a = rng.normal(size=n)
    df = pd.DataFrame({"a": a, "b": a + 0.05 * rng.normal(size=n), "c": rng.normal(size=n)})
    df["y"] = df.a + df.c + rng.normal(size=n)
    m = smf.ols("y ~ a + b + c", data=df).fit()
    r = pm.vif(m)
    assert r.problem is True
    assert set(r.details["vif"]) == {"a", "b", "c"}
    assert r.details["vif"]["a"] > 10 and r.details["vif"]["c"] < 2
    # Same answer from a DataFrame of predictors.
    r2 = pm.vif(df[["a", "b", "c"]])
    assert r2.details["vif"]["a"] == pytest.approx(r.details["vif"]["a"])


def test_vif_clean(clean_model):
    r = pm.vif(clean_model)
    assert r.problem is False
    assert r.statistic < 2


def test_vif_needs_two_predictors(het_model):
    with pytest.raises(ValueError):
        pm.vif(het_model)


# --- diagnose ---------------------------------------------------------------

def test_diagnose_cross_section(het_model):
    rep = pm.diagnose(het_model)
    names = [r.test for r in rep]
    assert any("Breusch-Pagan" in n for n in names)
    assert not any("Durbin" in n for n in names)
    assert any("VIF was skipped" in n for n in rep.notes)
    assert any("time_series=True" in n for n in rep.notes)
    assert any(r.problem for r in rep.problems)


def test_diagnose_time_series(ar_model):
    rep = pm.diagnose(ar_model, time_series=True, nlags=3)
    names = [r.test for r in rep]
    assert any("Durbin-Watson" in n for n in names)
    assert any("Breusch-Godfrey" in n for n in names)
    text = str(rep)
    assert "Regression check (n = 300, 1 predictor)" in text


def test_diagnose_skips_white_on_small_samples(rng):
    X = sm.add_constant(rng.normal(size=(15, 4)))
    m = sm.OLS(rng.normal(size=15), X).fit()
    rep = pm.diagnose(m)
    assert any("White was skipped" in n for n in rep.notes)
    assert any("Breusch-Pagan" in r.test for r in rep)


def test_reset_is_stable_on_ill_conditioned_data():
    # Longley: y is in the tens of thousands, so cubes of the fitted values
    # are huge. A direct computation with well-scaled columns gives p = 0.1735.
    data = sm.datasets.longley.load_pandas().data
    m = smf.ols("TOTEMP ~ GNPDEFL + GNP + UNEMP + ARMED + POP + YEAR", data=data).fit()
    r = pm.reset(m)
    assert r.statistic == pytest.approx(2.2727, abs=1e-3)
    assert r.p_value == pytest.approx(0.17354, abs=1e-4)


def test_normality_wording_for_a_plain_series(rng):
    r = pm.jarque_bera(rng.exponential(size=200))
    assert "residuals" not in r.next_step
    assert "Coefficients" not in r.meaning
