"""Tests for counts and categories (0.4.0). Reference numbers from R 4.3
(stats, coin 1.4, rstatix 0.7, effectsize 0.8)."""

import numpy as np
import pandas as pd
import pytest

import plainmetrics as pm

PARTY = np.array([[762, 327, 468], [484, 239, 477]])  # Agresti (2007), party ID by gender
T2 = np.array([[12, 3], [5, 10]])


def test_chi_square_matches_r():
    r = pm.chi_square(PARTY)
    # chisq.test(tab): X-squared = 30.07, df = 2, p = 2.954e-07
    assert r.statistic == pytest.approx(30.070149, rel=1e-6)
    assert r.p_value == pytest.approx(2.954e-07, rel=1e-3)
    # effectsize::cramers_v(adjust = FALSE, alternative = "two.sided"): 0.1044358 [0.0649074, 0.1402639]
    assert r.effect.value == pytest.approx(0.1044358, rel=1e-6)
    assert r.effect.ci == pytest.approx((0.06490742, 0.1402639), rel=1e-5)
    # chisq.test(tab)$stdres
    assert r.table["adj_residual"].to_numpy()[:3] == pytest.approx([4.502054, 0.6994517, -5.315946], rel=1e-6)
    assert "linked" in r.verdict


def test_chi_square_2x2_yates_and_phi():
    # chisq.test(t2)$p.value with and without correction; phi(t2, adjust = FALSE): 0.470871 [0.1107484, 0.8287098]
    assert pm.chi_square(T2).p_value == pytest.approx(0.02706158, rel=1e-6)
    assert pm.chi_square(T2, correction=False).p_value == pytest.approx(0.009906773, rel=1e-6)
    e = pm.chi_square(T2).effect
    assert e.name == "phi" and e.value == pytest.approx(0.470871, rel=1e-5)
    assert e.ci == pytest.approx((0.1107484, 0.8287098), rel=1e-5)
    assert "Caution" not in pm.chi_square(T2).verdict
    g = pm.chi_square(PARTY, method="likelihood-ratio")
    assert g.statistic_name == "G"


def test_chi_square_from_dataframe_and_small_counts():
    df = pd.DataFrame({"a": list("xxxyyyyzz"), "b": list("ppqpqqpqp")})
    r = pm.chi_square(data=df, x="a", y="b")
    assert "Caution" in r.verdict and "fisher" in r.verdict
    with pytest.raises(ValueError, match="counts"):
        pm.chi_square([[1.5, 2], [3, 4]])
    with pytest.raises(ValueError, match="name the two columns"):
        pm.chi_square(data=df, x="a")


def test_goodness_of_fit_matches_r():
    # chisq.test(c(20, 30, 50), p = c(.3, .3, .4)): X-squared = 5.8333, p = 0.05411
    r = pm.chi_square_gof([20, 30, 50], probs=[0.3, 0.3, 0.4])
    assert r.statistic == pytest.approx(5.8333, abs=1e-4)
    assert r.p_value == pytest.approx(0.05411377, rel=1e-6)
    assert pm.chi_square_gof(pd.Series([10, 10, 10], index=list("abc"))).p_value == pytest.approx(1.0)
    with pytest.raises(ValueError, match="probs"):
        pm.chi_square_gof([1, 2], probs=[0.5, 0.6])


def test_fisher_exact_matches_r():
    r = pm.fisher_exact(T2)
    # fisher.test(t2): p = 0.02533, conditional MLE 7.375228, CI 1.219629 to 60.990172.
    # R finds the CI with uniroot (tolerance about 1e-4); the exact roots are 1.2196296 and 60.95175.
    assert r.p_value == pytest.approx(0.02532769, rel=1e-5)
    assert r.effect.value == pytest.approx(7.375228, rel=1e-4)
    assert r.effect.ci[0] == pytest.approx(1.219629, rel=1e-5)
    assert r.effect.ci[1] == pytest.approx(60.99, rel=1e-3)
    assert pm.fisher_exact(T2, alternative="greater").p_value == pytest.approx(0.01266384, rel=1e-6)


def test_fisher_exact_rxc_matches_r():
    # fisher.test on 3 x 3 and 2 x 4 tables
    assert pm.fisher_exact(np.array([[3, 2, 0], [1, 6, 5], [4, 1, 2]])).p_value == pytest.approx(
        0.07439424, rel=1e-6
    )
    assert pm.fisher_exact(np.array([[3, 2, 0, 4], [1, 6, 5, 2]])).p_value == pytest.approx(
        0.05428358, rel=1e-6
    )
    big = pm.fisher_exact(np.array([[10, 12, 8, 9], [11, 7, 13, 10], [9, 10, 10, 12]]))
    # fisher.test(..., workspace = 2e8): 0.8044092; ours falls back to a seeded Monte Carlo estimate
    assert big.details["p_method"].startswith("Monte Carlo")
    assert big.p_value == pytest.approx(0.8044, abs=0.01)
    with pytest.raises(ValueError, match="2 x 2"):
        pm.fisher_exact(np.array([[3, 2, 0], [1, 6, 5]]), alternative="less")


def test_mcnemar_matches_r():
    mc = np.array([[794, 150], [86, 570]])
    r = pm.mcnemar(mc)
    # mcnemar.test: 16.818, p = 4.115e-05
    assert r.statistic == pytest.approx(16.8178, abs=1e-4)
    assert r.p_value == pytest.approx(4.114562e-05, rel=1e-5)
    small = np.array([[10, 12], [5, 20]])
    # binom.test(12, 17): 0.1434631 (exact) and mcnemar.test: 0.1456 (chi-square)
    assert pm.mcnemar(small).p_value == pytest.approx(0.1434631, rel=1e-6)
    assert pm.mcnemar(small, exact=False).p_value == pytest.approx(0.1456101, rel=1e-6)
    with pytest.raises(ValueError, match="No case changed"):
        pm.mcnemar(np.array([[5, 0], [0, 5]]))


def test_bowker_and_stuart_maxwell_match_r():
    b3 = np.array([[20, 5, 3], [8, 30, 4], [2, 6, 25]])
    # mcnemar.test(b3): 1.2923, df = 3, p = 0.731; coin::mh_test: 0.23673, p = 0.8884
    r = pm.bowker(b3)
    assert r.statistic == pytest.approx(1.2923, abs=1e-4) and r.details["df"] == 3
    assert r.p_value == pytest.approx(0.7309605, rel=1e-6)
    s = pm.stuart_maxwell(b3)
    assert s.statistic == pytest.approx(0.2367347, rel=1e-6)
    assert s.p_value == pytest.approx(0.8883697, rel=1e-6)


def test_cochran_q_matches_rstatix():
    y = [
        1,
        1,
        0,
        1,
        1,
        1,
        0,
        1,
        1,
        0,
        1,
        1,
        0,
        1,
        0,
        0,
        1,
        0,
        0,
        0,
        1,
        0,
        0,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        0,
        1,
        1,
        1,
        1,
        1,
    ]
    d = pd.DataFrame({"A": y[:12], "B": y[12:24], "C": y[24:]})
    r = pm.cochran_q(d)
    # rstatix::cochran_qtest: 11.1, df 2, p = 0.00381
    assert r.statistic == pytest.approx(11.142857, rel=1e-6)
    assert r.p_value == pytest.approx(0.003805041, rel=1e-6)
    with pytest.raises(ValueError, match="0/1"):
        pm.cochran_q(d * 2)


def test_trend_tests_match_r():
    # prop.trend.test(c(15, 10, 8, 4), rep(30, 4)): X-squared = 9.5734, p = 0.001974
    r = pm.cochran_armitage(np.array([[15, 10, 8, 4], [15, 20, 22, 26]]))
    assert r.statistic == pytest.approx(9.573429, rel=1e-6)
    assert r.p_value == pytest.approx(0.001974137, rel=1e-6)
    assert "falls" in r.verdict
    # coin::lbl_test(as.table(...)): Z = 4.3706, p = 1.239e-05
    lbl = pm.linear_by_linear(np.array([[20, 10, 5], [10, 15, 10], [5, 10, 20]]))
    assert np.sqrt(lbl.statistic) == pytest.approx(4.370588, rel=1e-6)
    assert lbl.p_value == pytest.approx(1.239123e-05, rel=1e-5)


def test_cmh_matches_r():
    ucb = [
        [[512, 89], [313, 19]],
        [[353, 17], [207, 8]],
        [[120, 202], [205, 391]],
        [[138, 131], [279, 244]],
        [[53, 94], [138, 299]],
        [[22, 24], [351, 317]],
    ]
    r = pm.cochran_mantel_haenszel(ucb)
    # mantelhaen.test(UCBAdmissions): 1.4269462, p = 0.2322635, OR 0.9046968 (0.7719074, 1.0603298)
    assert r.statistic == pytest.approx(1.4269462, rel=1e-6)
    assert r.p_value == pytest.approx(0.2322635, rel=1e-6)
    assert r.effect.value == pytest.approx(0.9046968, rel=1e-6)
    assert r.effect.ci == pytest.approx((0.7719074, 1.0603298), rel=1e-6)
    with pytest.raises(ValueError, match="2 x 2"):
        pm.cochran_mantel_haenszel([[1, 2, 3]])


def test_binomial_test_matches_r():
    r = pm.binomial_test(7, 20)
    # binom.test(7, 20): p = 0.2632, CI 0.1539092 to 0.5921885
    assert r.p_value == pytest.approx(0.2631760, rel=1e-6)
    assert r.details["ci"] == pytest.approx((0.1539092, 0.5921885), rel=1e-6)
    with pytest.raises(ValueError):
        pm.binomial_test(5, 3)
