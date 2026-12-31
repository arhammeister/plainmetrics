"""SUR, 3SLS, LIML and first-difference panels (0.4.0).

Reference numbers come from R (systemfit 1.1-30, plm 2.6-3 and a hand-written
k-class LIML in base R); the script is tests/reference/systems.R.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd
import pytest

import plainmetrics as pm

pytest.importorskip("linearmodels")

DATA = Path(__file__).parent / "data"


def _fit(model, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.fit(**kwargs)


@pytest.fixture(scope="module")
def kmenta():
    return pd.read_csv(DATA / "kmenta.csv")


@pytest.fixture(scope="module")
def sur(kmenta):
    from linearmodels.system import SUR

    eqs = {"demand": "consump ~ 1 + price + income", "supply": "consump ~ 1 + price + farmPrice + trend"}
    return _fit(SUR.from_formula(eqs, kmenta), cov_type="unadjusted")


@pytest.fixture(scope="module")
def three_sls(kmenta):
    from linearmodels.system import IV3SLS

    eqs = {
        "demand": "consump ~ 1 + income + [price ~ farmPrice + trend]",
        "supply": "consump ~ 1 + farmPrice + trend + [price ~ income]",
    }
    return _fit(IV3SLS.from_formula(eqs, kmenta), cov_type="unadjusted")


@pytest.fixture(scope="module")
def fd():
    from linearmodels.panel import FirstDifferenceOLS

    g = pd.read_csv(DATA / "grunfeld.csv").set_index(["firm", "year"])
    return _fit(FirstDifferenceOLS.from_formula("inv ~ value + capital", g), cov_type="unadjusted")


def test_sur_matches_systemfit(sur):
    # R: systemfit(..., "SUR", methodResidCov = "noDfCor"): demand_price -0.2713332795 (se 0.08160133521),
    # supply_trend 0.3322116808 (se 0.06074168982).
    assert sur.params["demand_price"] == pytest.approx(-0.2713332795, abs=1e-8)
    assert sur.std_errors["demand_price"] == pytest.approx(0.08160133521, abs=1e-8)
    assert sur.params["supply_trend"] == pytest.approx(0.3322116808, abs=1e-8)
    assert sur.std_errors["supply_trend"] == pytest.approx(0.06074168982, abs=1e-8)


def test_three_sls_matches_systemfit(three_sls):
    # R: systemfit(..., "3SLS", inst = ~ income + farmPrice + trend, methodResidCov = "noDfCor").
    assert three_sls.params["demand_price"] == pytest.approx(-0.2435565378, abs=1e-8)
    assert three_sls.std_errors["demand_price"] == pytest.approx(0.08895412124, abs=1e-8)
    assert three_sls.params["supply_price"] == pytest.approx(0.2289321693, abs=1e-8)


def test_equation_independence_matches_r(sur):
    # R: T * cor(OLS residuals)^2 = 15.88400169 (Breusch and Pagan, 1980), chi-squared with 1 df.
    r = pm.equation_independence(sur)
    assert r.statistic == pytest.approx(15.88400169, rel=1e-8)
    assert r.details["df"] == 1
    assert r.details["correlations"]["demand-supply"] == pytest.approx(0.8911790417, rel=1e-8)
    assert r.problem is False and "smaller standard errors" in r.meaning
    assert "terkait" in r.text("verdict", "id")
    with pytest.raises(TypeError):
        pm.equation_independence(object())


def test_equation_independence_unrelated_errors():
    import numpy as np
    from linearmodels.system import SUR

    rng = np.random.default_rng(7)
    n = 200
    d = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
    d["y1"] = d.x1 + rng.normal(size=n)
    d["y2"] = d.x2 + rng.normal(size=n)
    res = _fit(SUR.from_formula({"a": "y1 ~ 1 + x1", "b": "y2 ~ 1 + x2"}, d), cov_type="unadjusted")
    r = pm.equation_independence(res)
    assert r.problem is True and "Equation-by-equation" in r.next_step


def test_explain_sur_and_three_sls(sur, three_sls):
    rep = pm.explain(sur)
    assert pm.model_kind(sur) == "sur"
    assert rep.model == "Seemingly unrelated regressions (SUR), 2 equations"
    c = rep.coefficient("demand: price")
    assert c.estimate == pytest.approx(-0.2713332795, abs=1e-8)
    assert "consump 0.271 lower" in c.sentence
    assert [r.key for r in rep.results] == ["equation_independence"]
    rep3 = pm.explain(three_sls)
    assert pm.model_kind(three_sls) == "3sls"
    assert "instrumented" in rep3.coefficient("demand: price").sentence
    assert "instrumented" not in rep3.coefficient("demand: income").sentence
    assert "Persamaan demand" in rep3.summary(language="id")


def test_liml_matches_r_and_reads_kappa(kmenta):
    from linearmodels.iv import IVLIML

    res = _fit(
        IVLIML.from_formula("consump ~ 1 + income + [price ~ farmPrice + trend]", kmenta),
        cov_type="unadjusted",
    )
    # R (k-class by hand): kappa = 1.173867141, price = -0.2295380903 (se 0.09035373006).
    assert res.kappa == pytest.approx(1.173867141, rel=1e-8)
    assert res.params["price"] == pytest.approx(-0.2295380903, abs=1e-8)
    assert res.std_errors["price"] == pytest.approx(0.09035373006, abs=1e-8)
    rep = pm.explain(res)
    assert any("kappa = 1.174" in f and "weak" in f for f in rep.fit)


def test_first_difference_matches_plm(fd):
    # R: plm(inv ~ value + capital - 1, model = "fd"): value 0.08906282882 (se 0.008234107021).
    assert fd.params["value"] == pytest.approx(0.08906282882, abs=1e-9)
    assert fd.std_errors["value"] == pytest.approx(0.008234107021, abs=1e-9)
    # R: pwfdtest(fd): F = 13.791048, df = (1, 178), p = 0.0002731831; h0 = "fe": F = 282.63014.
    r = pm.fd_serial_correlation(fd)
    assert r.statistic == pytest.approx(13.791048, rel=1e-6)
    assert r.p_value == pytest.approx(0.0002731831, rel=1e-5)
    assert r.details["df"] == (1, 178)
    assert r.details["f_fe"] == pytest.approx(282.63014, rel=1e-6)
    assert r.problem is True and "clustered" in r.next_step
    with pytest.raises(TypeError):
        pm.fd_serial_correlation(object())


def test_explain_first_difference(fd):
    rep = pm.explain(fd)
    # model_kind keeps the name it had before 0.4.0, so existing code is not broken.
    assert pm.model_kind(fd) == "panel_other"
    assert rep.model == "First-difference panel regression"
    assert "inv changes by 0.089 more" in rep.coefficient("value").sentence
    assert [r.key for r in rep.results] == ["fd_serial"]
    assert "Regresi panel first-difference" in rep.summary(language="id")
