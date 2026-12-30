"""The normality family added in 0.2.0: each test against its reference."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.diagnostic import lilliefors as sm_lilliefors
from statsmodels.stats.diagnostic import normal_ad

import plainmetrics as pm


@pytest.fixture
def normal(rng):
    return rng.normal(size=300)


@pytest.fixture
def heavy(rng):
    return rng.standard_t(3, size=300)


def test_anderson_darling_matches_statsmodels(normal, heavy):
    r = pm.anderson_darling(normal)
    a2, p = normal_ad(normal)
    assert (r.statistic, r.p_value) == (pytest.approx(a2), pytest.approx(p))
    assert r.problem is False
    assert pm.anderson_darling(heavy).problem is True


def test_lilliefors_matches_statsmodels(normal, heavy):
    r = pm.lilliefors(normal)
    d, p = sm_lilliefors(normal, dist="norm", pvalmethod="table")
    assert (r.statistic, r.p_value) == (pytest.approx(d), pytest.approx(p))
    assert pm.lilliefors(heavy).problem is True


def test_dagostino_matches_scipy(normal, heavy):
    r = pm.dagostino(normal)
    ref = stats.normaltest(normal)
    assert (r.statistic, r.p_value) == (pytest.approx(ref.statistic), pytest.approx(ref.pvalue))
    assert pm.dagostino(heavy).problem is True
    with pytest.raises(ValueError, match="20 values"):
        pm.dagostino(normal[:10])


def test_shapiro_francia_formula(normal):
    """W' and Royston's p-value, written out independently of the package code."""
    r = pm.shapiro_francia(normal)
    x = np.sort(normal)
    n = x.size
    m = stats.norm.ppf((np.arange(1, n + 1) - 3 / 8) / (n + 1 - 2 * 3 / 8))  # R: ppoints(n, a = 3/8)
    w = np.corrcoef(x, m)[0, 1] ** 2
    u, v = np.log(n), np.log(np.log(n))
    z = (np.log(1 - w) - (-1.2725 + 1.0521 * (v - u))) / (1.0308 - 0.26758 * (v + 2 / u))
    assert r.statistic == pytest.approx(w, rel=1e-12)
    assert r.p_value == pytest.approx(stats.norm.sf(z), rel=1e-12)


def test_shapiro_francia_close_to_shapiro_wilk(normal, heavy):
    # For moderate n, W' and W are close (Royston, 1993).
    assert pm.shapiro_francia(normal).statistic == pytest.approx(stats.shapiro(normal).statistic, abs=0.005)
    assert pm.shapiro_francia(heavy).problem is True


def test_shapiro_francia_holds_its_size(rng):
    rejections = np.mean([pm.shapiro_francia(rng.normal(size=80)).p_value < 0.05 for _ in range(400)])
    assert 0.02 < rejections < 0.09


def test_normality_tests_variable(heavy):
    rep = pm.normality_tests(heavy)
    assert len(rep.results) == 6
    assert all(r.problem for r in rep.results)
    assert rep.notes[0].startswith("Overall: all 6 tests agree")


def test_normality_tests_on_models(rng):
    d = pd.DataFrame({"x": rng.normal(size=200)})
    d["y"] = 1 + d.x + rng.normal(size=200)
    rep = pm.normality_tests(smf.ols("y ~ x", data=d).fit())
    assert rep.title == "Normality checks (200 residuals)"
    assert "residuals" in rep.results[0].verdict
    d["b"] = (d.y > 1).astype(int)
    logit = pm.normality_tests(smf.logit("b ~ x", data=d).fit(disp=0))
    assert logit.results == []
    assert "hosmer_lemeshow" in logit.notes[0]
    assert "No checks were run" in logit.summary()
    with pytest.raises(ValueError, match="not an assumption"):
        pm.anderson_darling(smf.logit("b ~ x", data=d).fit(disp=0))


def test_normality_tests_on_panel_residuals():
    pytest.importorskip("linearmodels")
    from linearmodels import PanelOLS
    from linearmodels.datasets import wage_panel

    p = wage_panel.load().set_index(["nr", "year"])
    fe = PanelOLS.from_formula("lwage ~ expersq + union + EntityEffects", p).fit()
    rep = pm.normality_tests(fe)
    assert len(rep.results) == 6
    assert rep.results[0].details["nobs"] == fe.resids.size
    assert "errors (residuals)" in rep.results[0].verdict


def test_old_tests_unchanged(normal):
    """jarque_bera and shapiro_wilk keep their 0.1.0 behaviour."""
    from statsmodels.stats.stattools import jarque_bera

    r = pm.jarque_bera(normal)
    assert r.statistic == pytest.approx(jarque_bera(normal)[0])
    assert pm.shapiro_wilk(normal).statistic == pytest.approx(stats.shapiro(normal).statistic)
