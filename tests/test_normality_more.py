"""The normality tests added in 0.4.0, each checked against R.

Reference numbers come from tests/reference/normality_more.R (R 4.3.3 with
nortest, fBasics and psych). The data it used are in normality_data.csv.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf

import plainmetrics as pm

DATA = pd.read_csv(Path(__file__).parent / "reference" / "normality_data.csv")

# fmt: off
R = {
    "norm60": {"ks_d": 0.0931391333897566, "ks_p": 0.641083375830308, "lillie_d": 0.0743106326168241, "cvm_w": 0.0547191800129268, "cvm_p": 0.438031154681527, "pearson": 12.6, "pearson_p": 0.126373576602741, "pearson_p0": 0.24690373300545,
        "skew_z": 0.746937674879701, "skew_p": 0.455101182947722, "kurt_z": 1.3653213705131, "kurt_p": 0.172152065068229, "bonett_z": 1.49854055287281, "bonett_p": 0.13399286467723, "bonett_omega": 3.67371453547543, "rj": 0.988863792755669},
    "exp80": {"ks_d": 0.998872816580576, "ks_p": 0, "lillie_d": 0.150086862341926, "cvm_w": 0.464698632840562, "cvm_p": 5.58787107585713e-06, "pearson": 27.7, "pearson_p": 0.00107038719168626, "pearson_p0": 0.00359787249760473,
        "skew_z": 4.03177572572909, "skew_p": 5.53570010239923e-05, "kurt_z": 1.95027698152569, "kurt_p": 0.0511431146923376, "bonett_z": 0.244854841444184, "bonett_p": 0.806568828731266, "bonett_omega": 3.09572051607854, "rj": 0.937051945076259},
    "t200": {"ks_d": 0.991634333307071, "ks_p": 2.99760216648792e-15, "lillie_d": 0.108357139108472, "cvm_w": 0.691780567122931, "cvm_p": 7.0719761451998e-08, "pearson": 34.43, "pearson_p": 0.00178390345506158, "pearson_p0": 0.00475241776540796,
        "skew_z": 1.84593914360476, "skew_p": 0.0649010422220715, "kurt_z": 5.03721720491791, "kurt_p": 4.72348676394674e-07, "bonett_z": 8.23888485534391, "bonett_p": 1.73823125166332e-16, "bonett_omega": 5.05208814105959, "rj": 0.957529481913621},
    "unif40": {"ks_d": 0.999997098254665, "ks_p": 0, "lillie_d": 0.149020270377965, "cvm_w": 0.178177355288047, "cvm_p": 0.00957322124010418, "pearson": 9.95, "pearson_p": 0.126773481451159, "pearson_p0": 0.268552823757791,
        "skew_z": -0.074657821865237, "skew_p": 0.940486967246991, "kurt_z": -3.85432008921191, "kurt_p": 0.000116051684622587, "bonett_z": -2.84071012521207, "bonett_p": 0.00450132076428535, "bonett_omega": 1.44830794638625, "rj": 0.969679339487383},
    "mpg": {"ks_d": 0.89047239260891, "ks_p": 0, "lillie_d": 0.126302441837591, "cvm_w": 0.0882042524355173, "cvm_p": 0.155805273975959, "pearson": 7.5, "pearson_p": 0.186029833602867, "pearson_p0": 0.378736906048213,
        "skew_z": 1.63509648283559, "skew_p": 0.10202882337216, "kurt_z": 0.201480947378808, "kurt_p": 0.840322525750217, "bonett_z": 0.087559794988611, "bonett_p": 0.930226558347492, "bonett_omega": 3.05315798858394, "rj": 0.975943563277644},
    "eruptions": {"ks_d": 0.992857189264729, "ks_p": 1.66533453693773e-15, "lillie_d": 0.181348542267952, "cvm_w": 2.94443275807987, "cvm_p": 7.37e-10, "pearson": 328.036764705882, "pearson_p": 3.8757797769037e-60, "pearson_p0": 7.99681801692503e-59,
        "skew_z": -2.768658244212, "skew_p": 0.00562876438020621, "kurt_z": 60.9553178615949, "kurt_p": 0, "bonett_z": -8.49689456254342, "bonett_p": 1.94730167934498e-17, "bonett_omega": 1.18286074760495, "rj": 0.921880302023189},
}
# fmt: on

NAMES = list(R)


def values(name):
    return DATA.loc[DATA.name == name, "value"].to_numpy()


def close(a, b):
    return a == pytest.approx(b, rel=1e-9, abs=1e-14)


@pytest.mark.parametrize("name", NAMES)
def test_kolmogorov_smirnov_matches_r(name):
    x, r = values(name), R[name]
    known = pm.kolmogorov_smirnov(x, mean=10, sd=2)  # R: ks.test(x, "pnorm", 10, 2, exact = TRUE)
    assert close(known.statistic, r["ks_d"])
    if name not in ("mpg", "eruptions"):  # R warns about ties there and drops exactness
        assert close(known.p_value, r["ks_p"])
    est = pm.kolmogorov_smirnov(x)  # R: nortest::lillie.test statistic
    assert close(est.statistic, r["lillie_d"])
    assert est.details["estimated"] is True
    assert est.p_value == pytest.approx(pm.lilliefors(x).p_value)


@pytest.mark.parametrize("name", NAMES)
def test_cramer_von_mises_matches_r(name):
    res = pm.cramer_von_mises(values(name))
    assert close(res.statistic, R[name]["cvm_w"])
    assert close(res.p_value, R[name]["cvm_p"])


@pytest.mark.parametrize("name", NAMES)
def test_pearson_chi_square_matches_r(name):
    x = values(name)
    res = pm.pearson_chi_square(x)
    assert close(res.statistic, R[name]["pearson"])
    assert close(res.p_value, R[name]["pearson_p"])
    assert close(pm.pearson_chi_square(x, adjust=False).p_value, R[name]["pearson_p0"])
    assert sum(res.details["counts"]) == x.size


@pytest.mark.parametrize("name", NAMES)
def test_skewness_and_kurtosis_tests_match_fbasics(name):
    x, r = values(name), R[name]
    s, k = pm.skewness_test(x), pm.kurtosis_test(x)
    assert close(s.statistic, r["skew_z"]) and close(s.p_value, r["skew_p"])
    assert close(k.statistic, r["kurt_z"]) and close(k.p_value, r["kurt_p"])


@pytest.mark.parametrize("name", NAMES)
def test_bonett_seier_matches_formula(name):
    res = pm.bonett_seier(values(name))
    r = R[name]
    assert close(res.statistic, r["bonett_z"]) and close(res.p_value, r["bonett_p"])
    assert close(res.details["omega"], r["bonett_omega"])
    assert 0 < res.details["geary"] < 1


@pytest.mark.parametrize("name", NAMES)
def test_ryan_joiner_matches_blom_correlation(name):
    res = pm.ryan_joiner(values(name))
    assert close(res.statistic, R[name]["rj"])
    assert res.p_value is None


def test_ryan_joiner_critical_values_and_ranges():
    """Critical values from Ryan and Joiner (1976), as printed by the normtest package."""
    from plainmetrics.normality_more import _rj_cv

    n = 30
    assert _rj_cv(n, 0.05) == pytest.approx(1.0063 - 0.1288 / np.sqrt(n) - 0.6118 / n + 1.3505 / n**2)
    assert _rj_cv(n, 0.01) < _rj_cv(n, 0.05) < _rj_cv(n, 0.10)
    ok = pm.ryan_joiner(values("norm60"), alpha=0.10)
    assert ok.problem is False and ok.details["p_range"] == "p > 0.10"
    bad = pm.ryan_joiner(values("eruptions"), alpha=0.01)
    assert bad.problem is True and bad.details["p_range"] == "p < 0.01"
    ranges = {pm.ryan_joiner(values(v)).details["p_range"] for v in NAMES}
    assert len(ranges) >= 2
    with pytest.raises(ValueError, match="0.10, 0.05 or 0.01"):
        pm.ryan_joiner(values("mpg"), alpha=0.2)
    with pytest.raises(ValueError, match="5,000"):
        pm.ryan_joiner(np.random.default_rng(0).normal(size=5001))


def test_direction_comes_from_the_shape_value():
    """Two-humped data: Anscombe-Glynn's z is positive, but the tails are light."""
    res = pm.kurtosis_test(values("eruptions"))
    assert res.statistic > 0 and res.details["kurtosis"] < 3
    assert "lighter tails" in res.verdict
    assert "Light tails" in res.next_step
    assert "punya ekor lebih tipis" in res.text("verdict", "id")
    right = pm.skewness_test(values("exp80"))
    assert "lean to the right" in right.verdict
    assert "condong ke kanan" in right.text("verdict", "id")
    left = pm.skewness_test(-values("exp80"))
    assert "lean to the left" in left.verdict and "ceiling" in left.next_step
    assert "condong ke kiri" in left.text("verdict", "id")
    heavy = pm.bonett_seier(values("t200"))
    assert heavy.problem is True and "heavier tails" in heavy.verdict
    calm = pm.skewness_test(values("norm60"))
    assert calm.problem is False and calm.next_step.startswith("No change")
    assert calm.text("verdict", "id").startswith("Tidak ada tanda jelas")


def test_bad_inputs_get_clear_messages():
    x = values("norm60")
    with pytest.raises(ValueError, match="both mean and sd"):
        pm.kolmogorov_smirnov(x, mean=10)
    with pytest.raises(ValueError, match="above 0"):
        pm.kolmogorov_smirnov(x, mean=10, sd=0)
    with pytest.raises(ValueError, match="above 0"):
        pm.kolmogorov_smirnov(x, mean=float("nan"), sd=1)
    with pytest.raises(ValueError, match="at least 10"):
        pm.cramer_von_mises(x[:5])
    with pytest.raises(ValueError, match="not all the same"):
        pm.cramer_von_mises(np.ones(20))
    with pytest.raises(ValueError, match="at least 20"):
        pm.kurtosis_test(x[:15])
    with pytest.raises(ValueError, match="n_classes"):
        pm.pearson_chi_square(x, n_classes=2)
    with pytest.raises(ValueError, match="alpha"):
        pm.skewness_test(x, alpha=2)


def test_cramer_von_mises_p_value_bands():
    """Each of the four bands of Stephens' p-value formula is used, and the floor."""
    rng = np.random.default_rng(7)
    bands = (0.0275, 0.051, 0.092, 1.1)
    seen = set()
    for scale in (0.0, 0.3, 0.6, 1.0, 2.0, 4.0):
        for _ in range(20):
            x = rng.normal(size=60) + scale * rng.exponential(size=60)
            ww = pm.cramer_von_mises(x).details["modified_statistic"]
            seen.add(next(i for i, b in enumerate(bands) if ww < b))
    assert seen == {0, 1, 2, 3}
    tiny = pm.cramer_von_mises(np.r_[np.zeros(50), np.ones(50)] + rng.normal(scale=1e-3, size=100))
    assert tiny.p_value == pytest.approx(7.37e-10)


def test_new_tests_take_a_fitted_model():
    rng = np.random.default_rng(11)
    d = pd.DataFrame({"x": rng.normal(size=120)})
    d["y"] = 1 + d.x + rng.exponential(size=120)
    m = smf.ols("y ~ x", d).fit()
    for fn in (
        pm.cramer_von_mises,
        pm.pearson_chi_square,
        pm.skewness_test,
        pm.kurtosis_test,
        pm.bonett_seier,
    ):
        res = fn(m)
        assert "errors (residuals)" in res.verdict
        assert res.text("verdict", "id").startswith(("Galat", "Tidak ada tanda jelas bahwa galat"))
    res = pm.ryan_joiner(m)
    assert "errors (residuals)" in res.verdict
    assert "Galat (residual)" in res.text("verdict", "id") or "galat (residual)" in res.text("verdict", "id")
    ks = pm.kolmogorov_smirnov(m, mean=0, sd=float(np.std(m.resid, ddof=1)))
    assert ks.details["estimated"] is False


def test_normality_tests_all_adds_the_new_tests():
    x = values("t200")
    main = pm.normality_tests(x)
    full = pm.normality_tests(x, include="all")
    assert len(main.results) == 6
    assert len(full.results) == 12
    assert {r.key for r in full.results} >= {"cramer_von_mises", "ryan_joiner", "bonett_seier"}
    assert "12" in full.notes[0]
    odd = pm.normality_tests(x, alpha=0.2, include="all")
    assert any(n.startswith("Ryan-Joiner was skipped") for n in odd.notes)
    with pytest.raises(ValueError, match="include"):
        pm.normality_tests(x, include="everything")
    assert "Uji Ryan-Joiner (normalitas)" in full.summary(language="id")
