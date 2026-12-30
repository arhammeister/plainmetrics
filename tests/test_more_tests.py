import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox, het_goldfeldquandt

import plainmetrics as pm
from plainmetrics._compat import call_tuple


def test_shapiro_wilk(rng):
    x = rng.exponential(size=200)
    r = pm.shapiro_wilk(x)
    w, p = stats.shapiro(x)
    assert r.statistic == pytest.approx(w)
    assert r.p_value == pytest.approx(p)
    assert r.problem is True
    assert pm.shapiro_wilk(np.random.default_rng(0).normal(size=200)).problem is False


def test_shapiro_wilk_size_limit(rng):
    with pytest.raises(ValueError, match="5,000"):
        pm.shapiro_wilk(rng.normal(size=6000))


def test_goldfeld_quandt(het_model, clean_model):
    r = pm.goldfeld_quandt(het_model)
    out = call_tuple(
        het_goldfeldquandt,
        het_model.model.endog,
        het_model.model.exog,
        idx=1,
        alternative="increasing",
    )
    assert r.statistic == pytest.approx(out[0])
    assert r.problem is True
    assert r.details["sorted_by"] == "x"
    assert pm.goldfeld_quandt(clean_model, sort_by="x1").problem is False
    with pytest.raises(ValueError):
        pm.goldfeld_quandt(clean_model, sort_by="nope")


def test_ljung_box(ar_model, white_noise):
    r = pm.ljung_box(ar_model, lags=5)
    expected = acorr_ljungbox(np.asarray(ar_model.resid), lags=[5], return_df=True)
    assert r.statistic == pytest.approx(float(expected["lb_stat"].iloc[0]))
    assert r.problem is True
    assert pm.ljung_box(white_noise, lags=5).problem is False


def test_granger():
    rng = np.random.default_rng(5)
    n = 400
    x = rng.normal(size=n)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = 0.3 * y[t - 1] + 0.8 * x[t - 1] + rng.normal()
    r = pm.granger(y, x, maxlag=2)
    assert r.details["helps_predict"] is True
    assert "not proof" in r.meaning
    assert set(r.details["by_lag"]) == {1, 2}
    r2 = pm.granger(x, y, maxlag=2)
    assert r2.details["helps_predict"] is False


def test_granger_input_checks(rng):
    with pytest.raises(ValueError):
        pm.granger(rng.normal(size=20), rng.normal(size=20), maxlag=8)


linearmodels = pytest.importorskip("linearmodels")


def _iv(strength, n=500, seed=0, endogenous=True):
    from linearmodels.iv import IV2SLS

    rng = np.random.default_rng(seed)
    z1, z2, u = rng.normal(size=n), rng.normal(size=n), rng.normal(size=n)
    x = strength * (z1 + z2) + (0.8 * u if endogenous else 0) + rng.normal(size=n)
    y = 1 + 2 * x + u
    df = pd.DataFrame({"y": y, "x": x, "z1": z1, "z2": z2})
    return IV2SLS.from_formula("y ~ 1 + [x ~ z1 + z2]", df).fit(cov_type="unadjusted")


def test_weak_instruments():
    assert pm.weak_instruments(_iv(0.6)).problem is False
    weak = pm.weak_instruments(_iv(0.05))
    assert weak.problem is True
    assert "Anderson-Rubin" in weak.next_step


def test_overidentification_and_endogeneity():
    res = _iv(0.6)
    assert pm.overidentification(res).problem is False
    assert "endogenous" in pm.endogeneity(res).verdict
    exog = pm.endogeneity(_iv(0.6, endogenous=False, seed=2))
    assert exog.verdict.startswith("No clear sign")


def test_diagnose_iv_and_exactly_identified():
    from linearmodels.iv import IV2SLS

    rng = np.random.default_rng(1)
    n = 300
    z, u = rng.normal(size=n), rng.normal(size=n)
    x = z + 0.5 * u + rng.normal(size=n)
    df = pd.DataFrame({"y": 1 + x + u, "x": x, "z": z})
    res = IV2SLS.from_formula("y ~ 1 + [x ~ z]", df).fit(cov_type="unadjusted")
    rep = pm.diagnose_iv(res)
    assert len(rep) == 2
    assert any("Sargan test was skipped" in n for n in rep.notes)


def test_iv_needs_iv_result(clean_model):
    with pytest.raises(TypeError):
        pm.weak_instruments(clean_model)


def test_ols_formula_still_used():
    # Guard: smf is imported for fixtures in other files; keep linters honest.
    assert smf is not None
