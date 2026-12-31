"""Nonparametric tests (0.4.0). Reference numbers from R 4.3 (stats, coin 1.4,
effectsize 0.8, kSamples 1.2, tseries 0.10, goftest 1.2, rstatix 0.7) unless
another source is named."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import plainmetrics as pm
from plainmetrics import nonparametric as npt

DATA = Path(__file__).parent / "data"
X = [1.83, 0.50, 1.62, 2.48, 1.68, 1.88, 1.55, 3.06, 1.30]  # R's ?wilcox.test example
Y = [0.878, 0.647, 0.598, 2.05, 1.06, 1.29, 1.06, 3.14, 1.29]
A = [0.80, 0.83, 1.89, 1.04, 1.45, 1.38, 1.91, 1.64, 0.73, 1.46]
B = [1.15, 0.88, 0.90, 0.74, 1.21]
C = [2.1, 1.9, 2.5, 1.7, 2.2]


def test_wilcoxon_signed_rank_exact_matches_r():
    r = pm.wilcoxon_signed_rank(X, Y)
    # wilcox.test(x, y, paired = TRUE, conf.int = TRUE): V = 40, p = 0.0390625, est 0.46, CI 0.01 to 0.786
    assert r.statistic == 40
    assert r.p_value == pytest.approx(0.0390625)
    assert r.details["hl_estimate"] == pytest.approx(0.46)
    assert r.details["hl_ci"] == pytest.approx((0.01, 0.786))
    # effectsize::rank_biserial(x, y, paired = TRUE): 0.7777778 [0.2953631, 0.9441559]
    assert r.effect.value == pytest.approx(0.7777778, rel=1e-6)
    assert r.effect.ci == pytest.approx((0.2953631, 0.9441559), rel=1e-6)
    g = pm.wilcoxon_signed_rank(X, Y, alternative="greater")
    assert g.p_value == pytest.approx(0.01953125)
    assert g.details["hl_ci"][0] == pytest.approx(0.175)


def test_wilcoxon_signed_rank_with_ties_matches_r_p_value():
    xt = [1.5, 2, 2, 3.5, 1, 4, 4, 2.5, 3, 0.5, 6]
    r = pm.wilcoxon_signed_rank(xt, mu=2)
    # wilcox.test(xt, mu = 2): V = 34.5, p = 0.1715601 (normal approximation, ties and zeros)
    assert r.statistic == 34.5
    assert r.p_value == pytest.approx(0.1715601, rel=1e-6)
    assert r.details["hl_method"] == "asymptotic"
    # Lower CI end as R (1.4999); R's uniroot can stop inside a flat step for the upper end.
    assert r.details["hl_ci"][0] == pytest.approx(1.5, abs=1e-3)
    p = pm.wilcoxon_signed_rank(xt, mu=2, zero_method="pratt")
    assert 0 < p.p_value < 1


def test_mann_whitney_matches_r():
    r = pm.mann_whitney(A, B)
    # wilcox.test(a, b, conf.int = TRUE): W = 35, p = 0.2544123, est 0.305, CI -0.15 to 0.76
    assert r.statistic == 35
    assert r.p_value == pytest.approx(0.2544123, rel=1e-6)
    assert r.details["hl_estimate"] == pytest.approx(0.305)
    assert r.details["hl_ci"] == pytest.approx((-0.15, 0.76))
    # effectsize::rank_biserial(a, b): 0.4 [-0.2131535, 0.7871027]
    assert r.effect.value == pytest.approx(0.4)
    assert r.effect.ci == pytest.approx((-0.2131535, 0.7871027), rel=1e-6)
    a2, b2 = [3, 4, 4, 5, 6, 6, 7, 8, 9, 12], [1, 2, 2, 3, 4, 5, 5, 6, 7]
    t = pm.mann_whitney(a2, b2)
    # wilcox.test (ties): W = 69, p = 0.05341922, est 2.000036, CI -3.6e-05 to 4.99995 (uniroot tolerance)
    assert t.p_value == pytest.approx(0.05341922, rel=1e-6)
    assert t.details["hl_ci"] == pytest.approx((0.0, 5.0), abs=1e-3)
    assert pm.mann_whitney(a2, b2, alternative="less").p_value == pytest.approx(0.97798, rel=1e-4)


def test_sign_test_matches_r():
    # binom.test(sum(d > 0), sum(d != 0)) for d = x - y
    assert pm.sign_test(X, Y).p_value == pytest.approx(0.1796875)
    r = pm.sign_test(A + B, mu=1.1)
    assert r.p_value == pytest.approx(1.0)
    assert r.details["median_ci"] == pytest.approx((0.83, 1.46))


def test_k_sample_rank_tests_match_r():
    r = pm.kruskal_wallis(A, B, C)
    # kruskal.test: p = 0.006391047; rank_epsilon_squared 0.5318797; rstatix::kruskal_effsize 0.4768067
    assert r.p_value == pytest.approx(0.006391047, rel=1e-6)
    assert r.effect.value == pytest.approx(0.5318797, rel=1e-6)
    assert r.effects[0].value == pytest.approx(0.4768067, rel=1e-6)
    lo, hi = r.effect.ci
    assert lo < r.effect.value < hi
    # coin::normal_test, savage_test, klotz_test, conover_test (asymptotic)
    assert pm.van_der_waerden(A, B, C).statistic == pytest.approx(9.716399, rel=1e-6)
    assert pm.van_der_waerden(A, B, C).p_value == pytest.approx(0.007764452, rel=1e-6)
    assert pm.savage_test(A, B, C).statistic == pytest.approx(11.46789, rel=1e-6)
    assert pm.klotz_test(A, B, C).statistic == pytest.approx(2.299906, rel=1e-6)
    assert pm.conover_squared_ranks(A, B, C).statistic == pytest.approx(4.647851, rel=1e-6)
    assert pm.conover_squared_ranks(A, B, C).p_value == pytest.approx(0.09788855, rel=1e-6)


def test_scale_tests_match_r():
    assert pm.fligner_killeen(A, B, C).p_value == pytest.approx(0.140097, rel=1e-5)  # fligner.test
    ab = pm.ansari_bradley(A, B)  # ansari.test: AB = 36, p = 0.1371961
    assert ab.statistic == 36 and ab.p_value == pytest.approx(0.1371961, rel=1e-6)
    mo = pm.mood_scale(A, B)  # mood.test: Z = 1.382666, p = 0.1667674
    assert mo.statistic == pytest.approx(1.382666, rel=1e-6) and mo.p_value == pytest.approx(
        0.1667674, rel=1e-6
    )
    # Siegel-Tukey: an independent R implementation (wilcox.test on Siegel-Tukey ranks): W = 15, p = 0.2206714
    st = pm.siegel_tukey(A, B)
    assert st.statistic == 15 and st.p_value == pytest.approx(0.2206714, rel=1e-6)


def test_median_and_distribution_tests_match_r():
    # chisq.test on the above/at-or-below table: p = 0.006737947
    assert pm.moods_median(A, B, C).p_value == pytest.approx(0.006737947, rel=1e-6)
    # ks.test(a, "pnorm", 1, 0.5); ks.test(a, b); goftest::cvm.test(a, "pnorm", 1, 0.5)
    k1 = pm.ks_test(A, dist="norm", params=(1, 0.5))
    assert k1.statistic == pytest.approx(0.3763727, rel=1e-6) and k1.p_value == pytest.approx(
        0.08821132, rel=1e-6
    )
    k2 = pm.ks_test(A, B)
    assert k2.statistic == pytest.approx(0.6) and k2.p_value == pytest.approx(0.1658342, rel=1e-6)
    cv = pm.cramer_von_mises(A, dist="norm", params=(1, 0.5))
    assert cv.statistic == pytest.approx(0.3946428, rel=1e-6) and cv.p_value == pytest.approx(
        0.0728331, rel=1e-5
    )
    # kSamples::ad.test version 2: T.AD = 4.5060, asympt. p = 0.0031608 (scipy interpolation: 0.00312)
    ad = pm.anderson_ksamp(A, B, C)
    assert ad.statistic == pytest.approx(4.5060, abs=1e-4)
    assert ad.p_value == pytest.approx(0.0031608, abs=1e-4)
    c2 = pm.cramer_von_mises(A, B)
    assert 0 < c2.p_value < 1
    with pytest.raises(ValueError, match="Unknown distribution"):
        pm.ks_test(A, dist="nope")


def test_blocked_tests_match_r():
    rt = pd.read_csv(DATA / "rt.csv")  # R's ?friedman.test RoundingTimes
    f = pm.friedman(rt)
    # friedman.test: 11.143, df 2, p = 0.003805; rstatix::friedman_effsize W = 0.2532468
    assert f.statistic == pytest.approx(11.142857, rel=1e-6)
    assert f.p_value == pytest.approx(0.003805041, rel=1e-6)
    assert f.effect.value == pytest.approx(0.2532468, rel=1e-6)
    q = pm.quade(rt)  # quade.test: F = 7.0423, df 2 and 42, p = 0.002304
    assert q.statistic == pytest.approx(7.042265, rel=1e-6) and q.p_value == pytest.approx(
        0.002304254, rel=1e-6
    )
    w = pm.kendalls_w(rt)
    assert w.statistic == pytest.approx(0.2532468, rel=1e-6)
    pg = pm.page_trend(rt)
    assert 0 < pg.p_value <= 1
    long = rt.reset_index().melt(id_vars="index")
    assert pm.friedman(long, y="value", within="variable", subject="index").statistic == pytest.approx(
        f.statistic
    )


def test_trend_and_randomness_tests_match_r():
    jt = pm.jonckheere_terpstra(A, B, C, alternative="greater", method="asymptotic")
    # kSamples::jt.test: JT = 87, asympt. p = 0.040797
    assert jt.statistic == 87 and jt.p_value == pytest.approx(0.040797, abs=1e-6)
    ex = pm.jonckheere_terpstra([1, 2, 3], [2.5, 4, 5], [4.5, 6, 7], alternative="greater")
    assert ex.details["p_method"] == "exact"
    z = [2.1, 3.4, 1.9, 5.6, 4.4, 3.3, 6.1, 2.2, 4.9, 5.8, 3.1, 6.6, 1.2, 4.0, 5.1]
    r = pm.runs_test(z)  # tseries::runs.test: 1.1127, p = 0.2658
    assert r.statistic == pytest.approx(1.112697, rel=1e-6) and r.p_value == pytest.approx(
        0.2658385, rel=1e-6
    )
    ww = pm.wald_wolfowitz([1.1, 2.3, 0.4, 3.3, 2.9, 1.7], [5.2, 4.1, 6.3, 3.8, 7.7])
    assert ww.statistic == pytest.approx(-2.857738, rel=1e-6) and ww.p_value == pytest.approx(
        0.002133362, rel=1e-6
    )
    ts = [5, 7, 6, 9, 8, 10, 12, 11, 13, 15, 14, 17]
    # cor.test(ts, seq_along(ts), method = "kendall", exact = FALSE, continuity = TRUE)
    assert pm.mann_kendall(ts).p_value == pytest.approx(9.281898e-05, rel=1e-6)
    # binom.test on the Cox-Stuart signs
    assert pm.cox_stuart([5, 7, 6, 9, 8, 10, 12, 11, 13, 15, 14, 17, 16, 18]).p_value == pytest.approx(
        0.015625
    )


def test_rank_correlations_match_r():
    u, v = [1, 3, 2, 5, 4, 7, 6, 8], [2, 1, 4, 3, 6, 5, 8, 7]
    a2, b2 = [3, 4, 4, 5, 6, 6, 7, 8, 9], [1, 2, 2, 3, 4, 5, 5, 6, 7]
    # cor.test(method = "spearman"): exact 0.6904762, p = 0.06939484; with ties 0.9872881, p = 7.531645e-07
    s = pm.spearman(u, v)
    assert s.statistic == pytest.approx(0.6904762, rel=1e-6) and s.p_value == pytest.approx(
        0.06939484, rel=1e-6
    )
    t = pm.spearman(a2, b2)
    assert t.statistic == pytest.approx(0.9872881, rel=1e-6) and t.p_value == pytest.approx(
        7.531645e-07, rel=1e-6
    )
    # cor.test(method = "kendall"): exact 0.5, p = 0.1086806; with ties 0.9705882, p = 0.0004387729
    k = pm.kendall(u, v)
    assert k.statistic == pytest.approx(0.5) and k.p_value == pytest.approx(0.1086806, rel=1e-6)
    k2 = pm.kendall(a2, b2)
    assert k2.statistic == pytest.approx(0.9705882, rel=1e-6) and k2.p_value == pytest.approx(
        0.0004387729, rel=1e-6
    )
    # Bonett-Wright and Fieller intervals on the Fisher z scale
    lo, hi = s.effect.ci
    se = np.sqrt((1 + s.statistic**2 / 2) / 5)
    assert lo == pytest.approx(np.tanh(np.arctanh(s.statistic) - 1.959964 * se), rel=1e-5)
    assert pm.kendall(u, v, variant="c").statistic == pytest.approx(0.5)
    df = pd.DataFrame({"u": u, "v": v})
    assert pm.spearman("u", "v", data=df).statistic == pytest.approx(s.statistic)


def test_gamma_equals_yules_q_for_2x2():
    # For a 2 x 2 table, gamma is Yule's Q = (ad - bc) / (ad + bc), with ASE1 = (1 - Q^2) / 2 * sqrt(sum(1 / n))
    x = [0] * 30 + [1] * 30
    y = [0] * 20 + [1] * 10 + [0] * 8 + [1] * 22
    r = pm.goodman_kruskal_gamma(x, y)
    a, b, c, d = 20, 10, 8, 22
    q = (a * d - b * c) / (a * d + b * c)
    assert r.statistic == pytest.approx(q)
    assert r.details["ase1"] == pytest.approx((1 - q**2) / 2 * np.sqrt(1 / a + 1 / b + 1 / c + 1 / d))
    sd = pm.somers_d(x, y)
    assert -1 <= sd.statistic <= 1


def test_resampling_matches_r():
    # coin::oneway_test(distribution = "exact"): p = 0.02164502
    p = pm.permutation_test([12, 15, 11, 18, 14], [9, 10, 13, 8, 11, 7])
    assert p.p_value == pytest.approx(0.02164502, rel=1e-6) and p.details["exact"]
    # Exact sign-flip test by full enumeration in R: 0.125
    q = pm.permutation_test([0.5, -1.2, 2.3, 1.1, 0.8, -0.3, 1.9, 0.7], [0] * 8, paired=True)
    assert q.p_value == pytest.approx(0.125)
    med = pm.permutation_test(
        [12, 15, 11, 18, 14], [9, 10, 13, 8, 11, 7], statistic="median", alternative="greater"
    )
    assert 0 < med.p_value < 1
    rng = np.random.default_rng(3)
    a, b = rng.normal(0, 1, 60), rng.normal(0.5, 2, 70)
    bt = pm.bootstrap_test(a, b, n_resamples=4000)
    welch = pm.ttest(a, b)
    assert bt.p_value == pytest.approx(welch.p_value, abs=0.02)  # Efron-Tibshirani 16.2 agrees with Welch
    ci = pm.bootstrap_ci(a, b, n_resamples=2000)
    assert ci.details["ci"][0] < np.mean(a) - np.mean(b) < ci.details["ci"][1]
    assert pm.bootstrap_ci(a, statistic="median", method="percentile", n_resamples=999).significant is None
    with pytest.raises(ValueError, match="statistic"):
        pm.permutation_test(a, b, statistic="mode")


def test_theil_sen_and_effect_sizes_match_r():
    ts = pm.theil_sen(list(range(1, 11)), [2.1, 3.9, 6.2, 8.1, 9.8, 30, 14.2, 15.8, 18.1, 20.2])
    assert ts.statistic == pytest.approx(2.0)  # median(outer slopes) in R
    cd = pm.cliffs_delta(A, B)
    assert cd.value == pytest.approx(0.4)
    assert pm.vargha_delaney_a(A, B).value == pytest.approx(0.7)
    hl = pm.hodges_lehmann(X, Y, paired=True)
    assert hl.value == pytest.approx(0.46) and hl.ci == pytest.approx((0.01, 0.786))
    assert pm.hodges_lehmann(A, B).ci == pytest.approx((-0.15, 0.76))
    assert pm.hodges_lehmann(X).value == pytest.approx(
        np.median([(X[i] + X[j]) / 2 for i in range(9) for j in range(i, 9)])
    )
    bm = pm.brunner_munzel(A, B)  # scipy.stats.brunnermunzel
    assert 0 < bm.p_value < 1 and 0 <= bm.effect.value <= 1


def test_exact_distributions_match_r():
    # psignrank(10, 9) and pwilcox(12, 6, 5)
    assert npt._signrank_cdf(9)[10] == pytest.approx(0.08203125, rel=1e-6)
    assert npt._ranksum_cdf(6, 5)[12] == pytest.approx(0.3311688, rel=1e-6)


def test_text_and_errors():
    r = pm.kruskal_wallis(A, B, C)
    assert r.mark == "[sig]" and "post-hoc" in r.next_step
    assert "kelompok" in r.explain(language="id").lower()
    with pytest.raises(ValueError, match="exactly 2 groups"):
        pm.mann_whitney(A, B, C)
    with pytest.raises(ValueError, match="method"):
        pm.wilcoxon_signed_rank(X, Y, method="fast")
    with pytest.raises(ValueError, match="identical"):
        pm.kruskal_wallis([1, 1], [1, 1])
    with pytest.raises(ValueError, match="zero"):
        pm.wilcoxon_signed_rank([1, 2], [1, 2])
