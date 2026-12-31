"""Multilevel (linear mixed) models: pm.multilevel, compare_multilevel, icc (added in 0.4.0).

Reference numbers come from R 4.3.3 with lme4 1.1-35.1, lmerTest 3.1-3, performance 0.10.8 and
nlme 3.1-164, run on the datasets shipped with plainmetrics (exported from lme4 and nlme). The R code
for each number is given next to it. Tolerances: fixed effects 1e-6 relative; variances and anything
built on them 1e-4 relative (statsmodels and lme4 stop their optimisers at slightly different points);
Satterthwaite df 1e-3 absolute unless noted.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf
from scipy import stats

import plainmetrics as pm
from plainmetrics import _multilevel_stats as S
from plainmetrics._advice_core import CITE, ISSUES, SOURCES, Decision
from plainmetrics._methods_core import ADVICE_HANDLERS, ADVICE_KEYS, bi_result
from plainmetrics.multilevel import (
    ICCResult,
    MultilevelComparison,
    MultilevelResult,
    _advice,
    compare_multilevel,
    from_statsmodels,
    group_center,
    icc,
    multilevel,
)

warnings.filterwarnings("ignore", module="statsmodels")


def rel(a: float, b: float) -> float:
    return abs(a - b) / max(abs(b), 1e-12)


# ---------------------------------------------------------------------------------------------------
# Fixtures (module scope: each fit is reused)
# ---------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def sleep() -> pd.DataFrame:
    return pm.datasets.load("sleepstudy")


@pytest.fixture(scope="module")
def m1(sleep: pd.DataFrame) -> MultilevelResult:
    # R: m1 <- lmer(Reaction ~ Days + (Days | Subject), sleepstudy)
    return multilevel("Reaction ~ Days", sleep, groups="Subject", re_formula="~ Days")


@pytest.fixture(scope="module")
def m0(sleep: pd.DataFrame) -> MultilevelResult:
    # R: m0 <- lmer(Reaction ~ Days + (1 | Subject), sleepstudy)
    return multilevel("Reaction ~ Days", sleep, groups="Subject")


@pytest.fixture(scope="module")
def hsb() -> pd.DataFrame:
    return group_center(pm.datasets.load("hsb"), "ses", groups="school")


@pytest.fixture(scope="module")
def h1(hsb: pd.DataFrame) -> MultilevelResult:
    # R: h$ses_mean <- ave(h$ses, h$school); h$ses_within <- h$ses - h$ses_mean
    #    h1 <- lmer(mathach ~ ses_within + ses_mean + catholic + (ses_within | school), h)
    return multilevel(
        "mathach ~ ses_within + ses_mean + catholic", hsb, groups="school", re_formula="~ ses_within"
    )


@pytest.fixture(scope="module")
def h2(hsb: pd.DataFrame) -> MultilevelResult:
    # R: h2 <- lmer(mathach ~ ses_within + ses_mean + catholic + (1 | school), h)
    return multilevel("mathach ~ ses_within + ses_mean + catholic", hsb, groups="school")


# ---------------------------------------------------------------------------------------------------
# Reference checks: sleepstudy
# ---------------------------------------------------------------------------------------------------


def test_sleepstudy_fixed_effects_match_lmertest(m1: MultilevelResult) -> None:
    # R: summary(m1)$coefficients (lmerTest, Satterthwaite)
    #    (Intercept) 251.40510485 6.824596695 16.99972629 36.838089646 1.171558111e-17
    #    Days         10.46728596 1.545789644 16.99998373  6.771481489 3.263824470e-06
    f = m1.fixed
    assert rel(f.loc["(Intercept)", "estimate"], 251.40510485) < 1e-8
    assert rel(f.loc["Days", "estimate"], 10.46728596) < 1e-8
    assert rel(f.loc["(Intercept)", "se"], 6.824596695) < 1e-5
    assert rel(f.loc["Days", "se"], 1.545789644) < 1e-5
    assert abs(f.loc["(Intercept)", "df"] - 16.99972629) < 1e-3
    assert abs(f.loc["Days", "df"] - 16.99998373) < 1e-3
    assert rel(f.loc["Days", "statistic"], 6.771481489) < 1e-5
    assert rel(f.loc["Days", "p_value"], 3.263824470e-06) < 1e-4
    assert rel(f.loc["(Intercept)", "p_value"], 1.171558111e-17) < 1e-4
    assert m1.df_method == "Satterthwaite"
    # CI with Satterthwaite df, as lmerTest::contest(m1, c(0, 1), joint = FALSE, confint = TRUE):
    # R: 10.46728596 + c(-1, 1) * qt(0.975, 16.99998373) * 1.545789644 = 7.205959, 13.728613
    assert abs(f.loc["Days", "ci_low"] - 7.205959) < 1e-4
    assert abs(f.loc["Days", "ci_high"] - 13.728613) < 1e-4


def test_sleepstudy_random_part_matches_lme4(m1: MultilevelResult) -> None:
    # R: as.data.frame(VarCorr(m1)): 612.100158 / 35.071714 / cov 9.604409 (cor 0.06555124) / 654.940008
    r = m1.random.set_index("term")
    assert rel(r.loc["(Intercept)", "variance"], 612.100158025) < 1e-4
    assert rel(r.loc["Days", "variance"], 35.071714451) < 1e-4
    assert rel(m1.residual_variance, 654.940008260) < 1e-5
    assert rel(m1.correlations.loc[0, "correlation"], 0.06555123824) < 1e-3
    # R: logLik(m1) = -871.814136 (REML); AIC(m1) = 1755.628272; BIC(m1) = 1774.786013
    assert abs(m1.loglik - (-871.814136)) < 1e-5
    assert abs(m1.aic - 1755.628272) < 1e-4
    assert abs(m1.bic - 1774.786013) < 1e-4
    assert m1.n_params == 6 and not m1.singular and m1.converged


def test_sleepstudy_variance_cis_match_lmertest_delta_method(m1: MultilevelResult) -> None:
    # R (lmerTest + numDeriv): A <- m1@vcov_varpar (asymptotic covariance of theta and sigma);
    #   delta method to log(sd), atanh(cor), log(sigma); 95% Wald intervals back-transformed:
    #   sd(Intercept) 15.58163917 39.28342528; sd(Days) 3.918281150 8.950790693;
    #   cor -0.51839389327 0.60780415169; sigma 22.80044132 28.72488295
    r = m1.random.set_index("term")
    assert abs(r.loc["(Intercept)", "sd_ci_low"] - 15.58163917) < 1e-3
    assert abs(r.loc["(Intercept)", "sd_ci_high"] - 39.28342528) < 1e-3
    assert abs(r.loc["Days", "sd_ci_low"] - 3.918281150) < 1e-4
    assert abs(r.loc["Days", "sd_ci_high"] - 8.950790693) < 1e-4
    assert abs(m1.correlations.loc[0, "ci_low"] - (-0.51839389327)) < 1e-4
    assert abs(m1.correlations.loc[0, "ci_high"] - 0.60780415169) < 1e-4
    assert abs(r.loc["", "sd_ci_low"] - 22.80044132) < 1e-4
    assert abs(r.loc["", "sd_ci_high"] - 28.72488295) < 1e-4


def test_random_intercept_cis_match_nlme_intervals(m0: MultilevelResult) -> None:
    # R: intervals(lme(Reaction ~ Days, random = ~ 1 | Subject, data = sleepstudy), which = "var-cov")
    #   sd((Intercept)) 25.90981559 37.12382669 53.19136693; sigma 27.78454194 30.99123390 34.56801919
    r = m0.random.set_index("term")
    assert abs(r.loc["(Intercept)", "sd_ci_low"] - 25.90981559) < 1e-3
    assert abs(r.loc["(Intercept)", "sd_ci_high"] - 53.19136693) < 1e-3
    assert abs(r.loc["", "sd_ci_low"] - 27.78454194) < 1e-3
    assert abs(r.loc["", "sd_ci_high"] - 34.56801919) < 1e-3


def test_random_intercept_model_matches_lmertest(m0: MultilevelResult) -> None:
    # R: summary(m0)$coefficients: SE 9.7467162692 / 0.8042214289, df 22.81019896 / 161.00000005
    # R: VarCorr(m0): 1378.1785138 / 960.4565786; logLik(m0) -893.2325427
    f = m0.fixed
    assert rel(f.loc["(Intercept)", "se"], 9.7467162692) < 1e-5
    assert rel(f.loc["Days", "se"], 0.8042214289) < 1e-5
    assert abs(f.loc["(Intercept)", "df"] - 22.81019896) < 1e-3
    assert abs(f.loc["Days", "df"] - 161.00000005) < 1e-3
    assert rel(m0.random.loc[0, "variance"], 1378.1785138) < 1e-5
    assert rel(m0.residual_variance, 960.4565786) < 1e-5
    assert abs(m0.loglik - (-893.2325427)) < 1e-5


def test_ml_fit_matches_lmertest(sleep: pd.DataFrame) -> None:
    # R: lmer(Reaction ~ Days + (Days | Subject), sleepstudy, REML = FALSE)
    #   SE 6.632122742 / 1.502230214; df 18.00113477 / 18.00017693; logLik -875.9696722;
    #   AIC 1763.939344; BIC 1783.097086
    f = multilevel(
        "Reaction ~ Days", sleep, groups="Subject", re_formula="~ Days", reml=False, slope_checks=False
    )
    assert not f.reml
    assert rel(f.fixed.loc["(Intercept)", "se"], 6.632122742) < 1e-4
    assert rel(f.fixed.loc["Days", "se"], 1.502230214) < 1e-4
    assert abs(f.fixed.loc["(Intercept)", "df"] - 18.00113477) < 2e-3
    assert abs(f.fixed.loc["Days", "df"] - 18.00017693) < 1e-3
    assert abs(f.loglik - (-875.9696722)) < 1e-5
    assert abs(f.aic - 1763.939344) < 1e-4
    assert abs(f.bic - 1783.097086) < 1e-4
    # ML variance CIs, R (as in test_sleepstudy_variance_cis_match_lmertest_delta_method, REML = FALSE):
    #   sd(Intercept) 15.01664822 37.65666998; sd(Days) 3.805445394 8.588162978
    r = f.random.set_index("term")
    assert abs(r.loc["(Intercept)", "sd_ci_low"] - 15.01664822) < 1e-3
    assert abs(r.loc["Days", "sd_ci_high"] - 8.588162978) < 1e-3
    assert "ML (maximum likelihood)" in f.explain()


def test_icc_and_r2_match_performance(m1: MultilevelResult, m0: MultilevelResult) -> None:
    # R: performance::icc(m1); r2_nakagawa(m1):
    #   ICC_adjusted 0.7216602596, ICC_unadjusted 0.5205688646, R2c 0.7992199228, R2m 0.2786510582
    assert rel(m1.icc_adjusted, 0.7216602596) < 1e-4
    assert rel(m1.icc_unadjusted, 0.5205688646) < 1e-4
    assert rel(m1.r2_conditional, 0.7992199228) < 1e-4
    assert rel(m1.r2_marginal, 0.2786510582) < 1e-4
    # R: insight::get_variance(m1): var.fixed 908.9533626, var.random 1698.0837, var.residual 654.9400083
    assert rel(m1.var_fixed, 908.9533626) < 1e-8
    assert rel(m1.var_random, 1698.0837) < 1e-4
    # R: icc(m0), r2_nakagawa(m0): 0.5893089171 0.4243698156 0.7042554524 0.2798856367
    assert rel(m0.icc_adjusted, 0.5893089171) < 1e-5
    assert rel(m0.icc_unadjusted, 0.4243698156) < 1e-5
    assert rel(m0.r2_conditional, 0.7042554524) < 1e-5
    assert rel(m0.r2_marginal, 0.2798856367) < 1e-5


def test_empty_model_icc_and_lrt_match_r(m1: MultilevelResult, sleep: pd.DataFrame) -> None:
    # R: mn <- lmer(Reaction ~ 1 + (1 | Subject), sleepstudy); icc(mn) = 0.3948895953
    #    VarCorr(mn): 1278.337756 / 1958.865177; ranova(mn): LRT 52.017892, df 1
    ic = m1.icc_null
    assert ic is not None
    assert rel(ic.icc, 0.3948895953) < 1e-5
    assert rel(ic.between_variance, 1278.337756) < 1e-4
    assert rel(ic.within_variance, 1958.865177) < 1e-5
    assert abs(ic.lrt_statistic - 52.017892) < 1e-4
    # boundary: half of chi2(1) (Self & Liang, 1987); R: 0.5 * pchisq(52.017892, 1, lower = FALSE)
    assert rel(ic.lrt_p_value, 0.5 * stats.chi2.sf(52.017892, 1)) < 1e-4
    assert abs(ic.design_effect - (1 + 9 * ic.icc)) < 1e-12
    same = icc(sleep, "Reaction", "Subject")
    assert rel(same.icc, ic.icc) < 1e-8
    assert same.outcome == "Reaction"


def test_uncorrelated_slope_matches_lmertest(sleep: pd.DataFrame) -> None:
    # R: mu <- lmer(Reaction ~ Days + (Days || Subject), sleepstudy)
    #   SE 6.885380817 / 1.559569098; df 18.15619605 / 18.15609129; VarCorr 627.56905 / 35.85838 / 653.58350;
    #   logLik -871.8346468
    f = multilevel(
        "Reaction ~ Days", sleep, groups="Subject", re_formula="1", vc_formula={"Days": "0 + Days"}
    )
    assert rel(f.fixed.loc["(Intercept)", "se"], 6.885380817) < 1e-5
    assert abs(f.fixed.loc["Days", "df"] - 18.15609129) < 1e-3
    assert abs(f.fixed.loc["(Intercept)", "df"] - 18.15619605) < 1e-3
    r = f.random.set_index("term")
    assert rel(r.loc["(Intercept)", "variance"], 627.56905084) < 1e-4
    assert rel(r.loc["Days", "variance"], 35.85837964) < 1e-4
    assert abs(f.loglik - (-871.8346468)) < 1e-5
    assert f.formula == "Reaction ~ Days + (1 | Subject) + (0 + Days | Subject)"
    # performance 0.10.8 leaves the uncorrelated slope variance out of var.random (627.569 only); we follow
    # Johnson (2014) and count it, as performance does for the correlated model:
    assert rel(f.var_random, 627.56905084 + 35.85837964 * float(np.mean(sleep["Days"] ** 2))) < 1e-4
    assert f.slope_tests.empty  # slope tests are skipped with variance components


def test_nested_variance_components_match_lme4() -> None:
    # R: p <- lmer(strength ~ 1 + (1 | batch/cask), Pastes)
    #   fixed 60.05333333, SE 0.6768702151, df 8.999997545; VarCorr: cask:batch 8.4336659313,
    #   batch 1.6573109118, residual 0.6779999497; logLik -123.4953729; icc(p) 0.937041377
    p = pm.datasets.load("pastes")
    f = multilevel("strength ~ 1", p, groups="batch", vc_formula={"cask": "0 + C(cask)"})
    assert f.formula == "strength ~ 1 + (1 | batch) + (1 | batch:cask)"
    assert rel(f.fixed.loc["(Intercept)", "estimate"], 60.05333333) < 1e-8
    assert rel(f.fixed.loc["(Intercept)", "se"], 0.6768702151) < 1e-4
    assert abs(f.fixed.loc["(Intercept)", "df"] - 8.999997545) < 1e-3
    r = f.random.set_index("term")
    assert rel(r.loc["cask", "variance"], 8.4336659313) < 1e-4
    assert rel(r.loc["(Intercept)", "variance"], 1.6573109118) < 1e-3
    assert rel(f.residual_variance, 0.6779999497) < 1e-4
    assert abs(f.loglik - (-123.4953729)) < 1e-5
    assert rel(f.icc_adjusted, 0.937041377) < 1e-4
    assert "vc_1" in f.blups.columns
    # R: anova(lmer(strength ~ 1 + (1 | batch), Pastes), p, refit = FALSE): Chisq 54.60466, Df 1
    f1 = multilevel("strength ~ 1", p, groups="batch")
    c = compare_multilevel(f1, f)
    assert abs(c.table.loc[1, "lr"] - 54.60466) < 1e-4
    assert c.table.loc[1, "df"] == 1
    assert rel(c.table.loc[1, "p_boundary"], 0.5 * stats.chi2.sf(54.60466464, 1)) < 1e-4


# ---------------------------------------------------------------------------------------------------
# Reference checks: High School and Beyond
# ---------------------------------------------------------------------------------------------------


def test_hsb_empty_model_matches_raudenbush_bryk(hsb: pd.DataFrame) -> None:
    # Raudenbush & Bryk (2002): tau00 = 8.614, sigma2 = 39.148, ICC = 0.18.
    # R: h0 <- lmer(mathach ~ 1 + (1 | school), h): 8.614024837 / 39.148321891; icc 0.1803517923;
    #    ranova(h0): LRT 986.12378
    ic = icc(hsb, "mathach", "school")
    assert isinstance(ic, ICCResult)
    assert rel(ic.between_variance, 8.614024837) < 1e-4
    assert rel(ic.within_variance, 39.148321891) < 1e-5
    assert rel(ic.icc, 0.1803517923) < 1e-4
    assert abs(ic.lrt_statistic - 986.12378) < 1e-3
    assert ic.n_groups == 160 and ic.n_obs == 7185
    assert ic.design_effect > 2


def test_hsb_random_slope_matches_lmertest(h1: MultilevelResult) -> None:
    # R: summary(h1)$coefficients (Satterthwaite):
    #   (Intercept) 12.063428009 0.1991472776 160.3337207; ses_within 2.194978529 0.1284115410 154.8936103
    #   ses_mean 5.246310685 0.3683294182 151.3282889; catholic 1.372151202 0.3055210744 149.8771282
    f = h1.fixed
    for term, est, se, df in [
        ("(Intercept)", 12.063428009, 0.1991472776, 160.3337207),
        ("ses_within", 2.194978529, 0.1284115410, 154.8936103),
        ("ses_mean", 5.246310685, 0.3683294182, 151.3282889),
        ("catholic", 1.372151202, 0.3055210744, 149.8771282),
    ]:
        assert rel(f.loc[term, "estimate"], est) < 5e-4  # depends on the variances: flat likelihood here
        assert rel(f.loc[term, "se"], se) < 5e-4
        assert abs(f.loc[term, "df"] - df) < 0.05  # 3e-4 relative
    # R: VarCorr(h1): 2.3851448648 / 0.7003888612 / cov 0.2322014427 (cor 0.1796544246) / 36.7098420490
    r = h1.random.set_index("term")
    assert rel(r.loc["(Intercept)", "variance"], 2.3851448648) < 1e-3
    assert rel(r.loc["ses_within", "variance"], 0.7003888612) < 1e-3
    assert rel(h1.residual_variance, 36.7098420490) < 1e-5
    assert abs(h1.correlations.loc[0, "correlation"] - 0.1796544246) < 1e-3
    # R: logLik(h1) -23271.66783; icc(h1) 0.06829178086 0.05635733219; r2 0.2311140675 0.1747567354
    assert abs(h1.loglik - (-23271.66783)) < 1e-4
    assert rel(h1.icc_adjusted, 0.06829178086) < 1e-3
    assert rel(h1.icc_unadjusted, 0.05635733219) < 1e-3
    assert rel(h1.r2_conditional, 0.2311140675) < 1e-4
    assert rel(h1.r2_marginal, 0.1747567354) < 1e-4


def test_hsb_random_intercept_and_explained_variance(h2: MultilevelResult) -> None:
    # R: summary(h2)$coefficients: ses_within 2.191171965 0.1086730173 df 7020.2865847
    # R: VarCorr(h2): 2.368722414 / 37.022965117; icc 0.06013254476 0.04966189949; r2 0.2237879957 0.1741260962
    assert rel(h2.fixed.loc["ses_within", "se"], 0.1086730173) < 1e-4
    assert abs(h2.fixed.loc["ses_within", "df"] - 7020.2865847) < 1.0  # 1e-4 relative
    assert rel(h2.random.loc[0, "variance"], 2.368722414) < 5e-4
    assert rel(h2.icc_adjusted, 0.06013254476) < 5e-4
    assert rel(h2.r2_conditional, 0.2237879957) < 1e-4
    assert rel(h2.r2_marginal, 0.1741260962) < 1e-4
    # Snijders & Bosker (2012) and Raudenbush & Bryk (2002) by hand in R from VarCorr(h0), VarCorr(h2)
    # with nh <- 1/mean(1/table(h$school)) = 41.05874072:
    #   R2_1 0.1752564472, R2_2 0.6581728684, PRV level 1 0.05428985641, PRV level 2 0.7250156044
    ex = h2.explained["value"]
    assert abs(ex["r2_level1"] - 0.1752564472) < 1e-4
    assert abs(ex["r2_level2"] - 0.6581728684) < 2e-4
    assert abs(ex["prv_level1"] - 0.05428985641) < 1e-4
    assert abs(ex["prv_level2"] - 0.7250156044) < 2e-4
    assert abs(h2.explained.attrs["harmonic_group_size"] - 41.05874072) < 1e-6
    assert (h2.explained["from"] == "this model").all()
    assert "rows with catholic = 1 have a 1.225 higher mathach" in h2.explain()
    assert "baris dengan catholic = 1 memiliki mathach 1.225 lebih tinggi" in h2.explain(language="id")


def test_compare_random_part_uses_reml(h1: MultilevelResult, h2: MultilevelResult) -> None:
    # R: anova(h2, h1, refit = FALSE): AIC 46565.832 / 46559.336, Chisq 10.49664, Df 2, p 0.0052564
    c = compare_multilevel(h1, h2)  # order does not matter: sorted by size
    assert isinstance(c, MultilevelComparison) and c.method == "REML"
    t = c.table
    assert abs(t.loc[0, "aic"] - 46565.832) < 1e-3
    assert abs(t.loc[1, "aic"] - 46559.336) < 1e-3
    assert abs(t.loc[1, "lr"] - 10.49664) < 1e-4
    assert abs(t.loc[1, "p_value"] - 0.0052564) < 1e-6
    # 50:50 mixture of chi2(1) and chi2(2) (Stram & Lee, 1994)
    assert (
        rel(t.loc[1, "p_boundary"], 0.5 * stats.chi2.sf(10.49664, 1) + 0.5 * stats.chi2.sf(10.49664, 2))
        < 1e-4
    )


def test_compare_fixed_part_refits_by_ml(hsb: pd.DataFrame, h2: MultilevelResult) -> None:
    # R: anova(h0, h2) (refit with ML): AIC 47121.810 / 46560.319, logLik -23557.905 / -23274.160, Chisq 567.49083
    h0 = multilevel("mathach ~ 1", hsb, groups="school", slope_checks=False)
    c = compare_multilevel(h0, h2)
    assert c.method == "ML"
    assert abs(c.table.loc[0, "loglik"] - (-23557.905)) < 1e-3
    assert abs(c.table.loc[1, "loglik"] - (-23274.160)) < 1e-3
    assert abs(c.table.loc[1, "lr"] - 567.49083) < 1e-3
    assert np.isnan(c.table.loc[1, "p_boundary"])  # fixed effects differ: no boundary issue
    assert "refitted by ML" in c.explain()
    assert "diestimasi ulang dengan ML" in c.explain(language="id")


def test_compare_sleepstudy_both_ways(m0: MultilevelResult, m1: MultilevelResult) -> None:
    # R: anova(m0, m1, refit = FALSE): AIC 1794.4651 / 1755.6283, Chisq 42.83681, p 4.99e-10
    c = compare_multilevel(m0, m1)
    assert c.method == "REML"
    assert abs(c.table.loc[1, "lr"] - 42.83681) < 1e-4
    assert rel(c.table.loc[1, "p_value"], 4.99e-10) < 1e-3
    # R: anova(m0, m1) (default refit = TRUE): AIC 1802.0786 / 1763.9393, logLik -897.03932 / -875.96967,
    #   Chisq 42.1393, p 7.0724e-10
    c2 = compare_multilevel(m0, m1, refit=True)
    assert c2.method == "ML"
    assert abs(c2.table.loc[0, "aic"] - 1802.0786) < 1e-3
    assert abs(c2.table.loc[1, "loglik"] - (-875.96967)) < 1e-4
    assert abs(c2.table.loc[1, "lr"] - 42.1393) < 1e-3
    assert rel(c2.table.loc[1, "p_value"], 7.0724e-10) < 1e-3
    # also accepts statsmodels fits
    c3 = compare_multilevel(m0.result, m1.result, refit=False)
    assert abs(c3.table.loc[1, "lr"] - 42.83681) < 1e-4
    text = c.explain()
    assert "Model 2 fits clearly better" in text and "boundary" in text
    assert "jelas lebih cocok" in c.explain(language="id")


def test_slope_tests_match_ranova(m0: MultilevelResult, m1: MultilevelResult) -> None:
    # R: ranova(m1): "Days in (Days | Subject)" LRT 42.836813, Df 2, p 4.99e-10 (plain chi2)
    row = m1.slope_tests.set_index("term").loc["Days"]
    assert row["action"] == "drop"
    assert abs(row["lr"] - 42.836813) < 1e-4
    assert rel(row["p_naive"], 4.99e-10) < 1e-3
    assert rel(row["p_value"], 0.5 * stats.chi2.sf(42.836813, 1) + 0.5 * stats.chi2.sf(42.836813, 2)) < 1e-4
    add = m0.slope_tests.set_index("term").loc["Days"]
    assert add["action"] == "add" and abs(add["lr"] - 42.836813) < 1e-4


def test_blups_match_lme4_ranef(m1: MultilevelResult, m0: MultilevelResult) -> None:
    # R: ranef(m1)$Subject[1:3, ]: 308: 2.25855095 9.198975766; 309: -40.39873808 -8.619680615;
    #    310: -38.96040896 -5.448856470. condVar: sqrt(postVar) 12.07085695 (intercept), 2.304839021 (Days)
    b = m1.blups
    assert abs(b.loc[308, "(Intercept)"] - 2.25855095) < 1e-3
    assert abs(b.loc[309, "Days"] - (-8.619680615)) < 1e-4
    assert abs(b.loc[310, "(Intercept)"] - (-38.96040896)) < 1e-3
    assert abs(b.loc[308, "(Intercept)_sd"] - 12.07085695) < 1e-3
    assert abs(b.loc[308, "Days_sd"] - 2.304839021) < 1e-4
    # R: ranef(m0, condVar = TRUE): 40.78370984 -77.84955382 -63.10856741, condsd 9.475668119
    assert abs(m0.blups.loc[308, "(Intercept)"] - 40.78370984) < 1e-3
    assert abs(m0.blups.loc[309, "(Intercept)"] - (-77.84955382)) < 1e-3
    assert abs(m0.blups.loc[308, "(Intercept)_sd"] - 9.475668119) < 1e-4
    assert list(m1.group_effects().columns) == ["n", "(Intercept)", "(Intercept)_sd", "Days", "Days_sd"]


def test_wald_ci_equals_lme4_wald(m1: MultilevelResult) -> None:
    # Wald z CI (used when Satterthwaite is not available) equals R: confint(m1, method = "Wald"):
    #   (Intercept) 238.02914112 264.78106858; Days 7.43759393 13.49697799
    z = stats.norm.ppf(0.975)
    f = m1.fixed
    assert abs(f.loc["Days", "estimate"] - z * f.loc["Days", "se"] - 7.43759393) < 1e-4
    assert abs(f.loc["(Intercept)", "estimate"] + z * f.loc["(Intercept)", "se"] - 264.78106858) < 1e-3


# ---------------------------------------------------------------------------------------------------
# Internals of the statistics module
# ---------------------------------------------------------------------------------------------------


def test_hessian_matches_finite_differences(m1: MultilevelResult) -> None:
    res = m1.result
    model = res.model

    def deviance(psi: np.ndarray) -> float:
        tot, xwx, xwy, parts = 0.0, 0.0, 0.0, []
        for g in range(model.n_groups):
            v = sum(p * m for p, m in zip(psi, S._group_mats(model, g), strict=True))
            w = np.linalg.inv(v)
            x, y = model.exog_li[g], model.endog_li[g]
            tot += np.linalg.slogdet(v)[1]
            xwx = xwx + x.T @ w @ x
            xwy = xwy + x.T @ w @ y
            parts.append((w, x, y))
        b = np.linalg.solve(xwx, xwy)
        q = sum((y - x @ b) @ w @ (y - x @ b) for w, x, y in parts)
        return float(tot + np.linalg.slogdet(xwx)[1] + q)

    _, psi = S.var_par_values(res)
    k = len(psi)
    h = 1e-3 * np.abs(psi) + 1e-4
    hess = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            ei, ej = np.eye(k)[i] * h[i], np.eye(k)[j] * h[j]
            hess[i, j] = (
                deviance(psi + ei + ej)
                - deviance(psi + ei - ej)
                - deviance(psi - ei + ej)
                + deviance(psi - ei - ej)
            ) / (4 * h[i] * h[j])
    vp = S.var_par(res)
    assert vp.acov is not None
    assert np.allclose(vp.acov, 2 * np.linalg.inv(hess), rtol=1e-4)


def test_mixture_p_and_helpers() -> None:
    assert S.mixture_p(0.0, 1) == 1.0
    assert S.mixture_p(-1.0, 1) == 1.0
    assert abs(S.mixture_p(3.84, 1) - 0.5 * stats.chi2.sf(3.84, 1)) < 1e-12
    assert abs(S.mixture_p(5.0, 2) - 0.5 * (stats.chi2.sf(5.0, 1) + stats.chi2.sf(5.0, 2))) < 1e-12
    share, means = S.between_share(np.array([1.0, 1.0, 1.0]), np.array([1, 1, 2]))
    assert share == 0.0 and np.allclose(means, 1.0)
    # R: logLik(lm(Reaction ~ 1, sleepstudy), REML = TRUE) = -978.17220 (from ranova(mn))
    d = pm.datasets.load("sleepstudy")
    y = d["Reaction"].to_numpy(float)
    assert abs(S.ols_reml_llf(y, np.ones((y.size, 1))) - (-978.17220)) < 1e-4


def test_satterthwaite_unavailable_falls_back_to_wald(m1: MultilevelResult) -> None:
    vp = replace(S.var_par(m1.result), acov=None)
    assert S.satterthwaite_df(vp) is None
    assert S.variance_cis(vp, 0.95) == {}


# ---------------------------------------------------------------------------------------------------
# Reading, checks and text in both languages
# ---------------------------------------------------------------------------------------------------


def test_print_reads_like_an_explanation(m1: MultilevelResult) -> None:
    text = str(m1)
    for part in [
        "Multilevel model (linear mixed model): Reaction ~ Days + (Days | Subject)",
        "Fixed effects: the average relationships",
        "Satterthwaite",
        "random intercept",
        "random slope",
        "ICC",
        "design effect",
        "Marginal R-squared = 0.279",
        "BLUPs",
        "Snijders and Bosker",
        "18 groups",
        "10 rows in each",
    ]:
        assert part in text, part
    assert "Checks for this multilevel model" in text


def test_indonesian_text(m1: MultilevelResult) -> None:
    text = m1.explain(language="id")
    for part in [
        "Model multilevel (linear mixed model)",
        "Efek tetap (fixed effects): hubungan rata-rata",
        "random intercept",
        "Korelasi intrakelas",
        "R-kuadrat marginal",
        "Pemeriksaan model multilevel ini",
        "Jumlah kelompok",
        "masing-masing 10 baris",
    ]:
        assert part in text, part
    assert "39.5%" in text  # same decimal point as the other numbers
    summ = m1.summary(language="id")
    assert "Pemeriksaan" in summ
    md = m1.to_markdown(language="id")
    assert md.startswith("### Model multilevel")


def test_html_markdown_and_tables(m1: MultilevelResult) -> None:
    assert "<h4" in m1._repr_html_()
    assert m1.to_markdown().startswith("### Multilevel model")
    assert set(m1.tables) == {
        "fixed",
        "random",
        "correlations",
        "blups",
        "explained",
        "slope_tests",
        "anova",
        "fit",
    }
    ft = m1.fit_table()
    assert ft.loc[0, "method"] == "REML" and ft.loc[0, "n_groups"] == 18
    assert m1.fixed_effects() is not m1.fixed
    assert m1.random_effects().shape[0] == 3
    assert "prv_level1" in m1.variance_explained().index
    rep = m1.report(checks=False)
    assert rep.results == [] and rep.table("fixed").shape[0] == 2
    assert "random" in rep.tables


def test_explain_and_advise_wiring(m1: MultilevelResult) -> None:
    rep = pm.explain(m1)
    assert isinstance(rep, pm.MethodReport)
    keys = {r.key for r in rep.results}
    assert {
        "mlm_convergence",
        "mlm_singular",
        "mlm_groups",
        "mlm_icc",
        "mlm_slope",
        "mlm_resid_normal",
    } <= keys
    adv = pm.advise(m1)
    assert isinstance(adv, pm.DecisionReport)
    assert any(d.issue == "multilevel" for d in adv.decisions)
    assert "multilevel" in ADVICE_HANDLERS
    assert ADVICE_KEYS["mlm_icc"] == "multilevel"
    assert "snijders_bosker" in SOURCES and "snijders_bosker" in CITE and "multilevel" in ISSUES
    out = adv.explain()
    assert "Multilevel model" in out
    assert "Model multilevel" in adv.explain(language="id")


def test_checks_on_sleepstudy(m1: MultilevelResult) -> None:
    by = {r.key: r for r in m1.checks()}
    assert by["mlm_convergence"].problem is False
    assert by["mlm_singular"].problem is False
    assert by["mlm_groups"].problem is None and by["mlm_groups"].outcome == "few"
    assert by["mlm_icc"].problem is False
    assert by["mlm_slope"].outcome == "drop_yes" and by["mlm_slope"].problem is False
    assert by["mlm_resid_normal"].problem is True
    assert by["mlm_centering"].problem is False
    re = [r for r in m1.checks() if r.key == "mlm_re_normal"]
    assert len(re) == 2
    with pytest.raises(ValueError, match="alpha"):
        m1.checks(alpha=2)
    with pytest.raises(ValueError, match="alpha"):
        m1.checks(alpha="x")  # type: ignore[arg-type]
    # student level shows how to read the groups check
    assert "How to read it" in by["mlm_groups"].explain(level="student")
    assert "Cara membacanya" in by["mlm_groups"].explain(level="student", language="id") or "membaca" in by[
        "mlm_groups"
    ].explain(level="student", language="id")


def test_centering_check_flags_raw_level1_predictor(hsb: pd.DataFrame) -> None:
    f = multilevel("mathach ~ ses", hsb, groups="school", slope_checks=False)
    cen = next(r for r in f.checks() if r.key == "mlm_centering")
    assert cen.problem is None and cen.outcome == "mixed"
    assert "pm.group_center" in cen.next_step
    assert "group_center" in cen.text("next_step", "id")
    # with the group mean in the model, it is fine
    g = multilevel("mathach ~ ses + ses_mean", hsb, groups="school", slope_checks=False)
    cen2 = next(r for r in g.checks() if r.key == "mlm_centering")
    assert cen2.problem is False
    # within-centred predictor: recognised
    w = multilevel("mathach ~ ses_within", hsb, groups="school", slope_checks=False)
    assert next(r for r in w.checks() if r.key == "mlm_centering").problem is False
    adv = pm.advise(f)
    d = next(d for d in adv.decisions if d.issue == "multilevel")
    # the residual spread is flagged too, so that leads and centring is a note
    assert "centring" in d.text("links").lower() or "centre" in d.text("title").lower()
    assert "memusatkan" in d.text("links", "id") or "memusatkan" in d.text("title", "id")
    only = _advice([cen], None)
    assert isinstance(only, Decision) and only.recommended is None and "centre" in only.text("title").lower()


def test_slope_add_check_and_advice(h2: MultilevelResult) -> None:
    # In HSB the SES slope varies between schools: R anova(h2, h1, refit = FALSE) gives Chisq 10.50, p 0.005
    f = h2
    s = next(r for r in f.checks() if r.key == "mlm_slope")
    assert s.problem is True and s.outcome == "add_yes"
    assert "re_formula='~ ses_within'" in s.next_step
    assert abs(s.statistic - 10.49664) < 1e-3
    d = _advice(list(f.checks()), None)
    assert isinstance(d, Decision) and d.recommended == "A"
    assert "random slope" in d.text("title").lower()


def test_small_icc_and_advice() -> None:
    rng = np.random.default_rng(1)
    g = np.repeat(np.arange(40), 5)
    x = rng.normal(size=g.size)
    y = 1 + 0.5 * x + rng.normal(scale=0.1, size=40)[g] + rng.normal(size=g.size)
    df = pd.DataFrame({"y": y, "x": x, "g": g})
    f = multilevel("y ~ x", df, groups="g", slope_checks=False)
    assert f.icc_null is not None and f.icc_null.design_effect < 2
    ic = next(r for r in f.checks() if r.key == "mlm_icc")
    assert ic.problem is None and ic.outcome.startswith("small")
    d = _advice([ic], None)
    assert isinstance(d, Decision) and d.recommended in ("A", "B")
    text = d.explain()
    assert "cluster-robust" in text
    assert "cluster-robust" in d.explain(language="id")
    # the random intercept variance is 0 here: the advice says to drop it (OLS with cluster-robust SEs)
    whole = _advice(f.checks(), None)
    assert isinstance(whole, Decision) and "OLS" in whole.option().text("label")
    assert "cluster" in whole.option().code
    # a predictor that differs between groups only by chance is not flagged for centring
    assert next(r for r in f.checks() if r.key == "mlm_centering").problem is False
    # the ICC result itself explains in both languages
    s = str(f.icc_null)
    assert "Intraclass correlation" in s and "Design effect" in s
    assert "Korelasi intrakelas" in f.icc_null.explain(language="id")
    assert f.icc_null.check().key == "mlm_icc"
    # explain() and advise() take the ICC result and a comparison too
    assert isinstance(pm.explain(f.icc_null), pm.MethodReport)
    assert any(d.issue == "multilevel" for d in pm.advise(f.icc_null).decisions)
    assert f.icc_null.to_markdown().startswith("###") and "<h4" in f.icc_null._repr_html_()
    assert f.icc_null.report(checks=False).results == []


def test_very_few_groups(sleep: pd.DataFrame) -> None:
    sub = sleep[sleep["Subject"].isin([308, 309, 310, 330])]
    f = multilevel("Reaction ~ Days", sub, groups="Subject")
    gr = next(r for r in f.checks() if r.key == "mlm_groups")
    assert gr.problem is True and gr.outcome == "very_few"
    re = [r for r in f.checks() if r.key == "mlm_re_normal"]
    assert re and re[0].problem is None and re[0].outcome == "too_few"
    d = _advice([gr], None)
    assert isinstance(d, Decision) and d.recommended == "B"
    assert "dummies" in d.explain().lower()


def test_singular_fit_detected_and_advised() -> None:
    rng = np.random.default_rng(7)
    g = np.repeat(np.arange(30), 6)
    x = rng.normal(size=g.size)
    y = 2 + x + rng.normal(size=g.size)  # no group differences at all
    df = pd.DataFrame({"y": y, "x": x, "g": g})
    f = multilevel("y ~ x", df, groups="g", re_formula="~ x", slope_checks=False)
    sing = next(r for r in f.checks() if r.key == "mlm_singular")
    assert f.singular and sing.problem is True
    clean = [r for r in f.checks() if r.key != "mlm_convergence"]
    d = _advice(clean, None)
    assert isinstance(d, Decision) and d.recommended == "A"
    assert "singular" in d.text("title").lower()
    assert "singular" in d.text("title", "id").lower()


def test_convergence_warning_branch(m1: MultilevelResult) -> None:
    bad = replace(m1, converged=False, fit_warnings=["The optimiser did not converge (test)."])
    c = next(r for r in bad.checks() if r.key == "mlm_convergence")
    assert c.problem is True and "did not converge" in c.verdict
    d = _advice(bad.checks(), None)
    assert isinstance(d, Decision) and d.recommended == "A" and "converge" in d.text("title")


def test_advice_branches_from_constructed_results() -> None:
    def res(key: str, problem: bool | None, outcome: str = "x", **details: object) -> pm.Result:
        details.setdefault("n_groups", 12)
        return bi_result(
            key=key,
            outcome=outcome,
            test=("t", "t"),
            checks=("c", "c"),
            verdict=("v", "v"),
            meaning=("m", "m"),
            next_step=("n", "n"),
            problem=problem,
            details=dict(details),
            statistic=12.0,
            p_value=0.5,
            alpha=0.05,
        )

    assert _advice([res("mlm_convergence", False), res("mlm_groups", False)], None) is None
    # drop slope: depends on the study
    d = _advice([res("mlm_slope", None, "drop_no", action="drop", term="x")], None)
    assert isinstance(d, Decision) and d.recommended is None
    # few groups (not very few): keep REML + Satterthwaite
    d = _advice([res("mlm_groups", None, "few")], None)
    assert isinstance(d, Decision) and d.recommended == "A"
    # slope add with few groups: uncorrelated slope
    d = _advice(
        [res("mlm_groups", None, "few"), res("mlm_slope", True, "add_yes", action="add", term="x")], None
    )
    assert isinstance(d, Decision) and d.recommended == "C"
    # residual assumptions
    d = _advice([res("mlm_resid_normal", True), res("mlm_hetero", False)], None)
    assert isinstance(d, Decision) and d.recommended == "A"
    # every other open issue becomes a note under "Also note"
    d = _advice(
        [
            res("mlm_resid_normal", True),
            res("mlm_slope", None, "drop_no", action="drop", term="ses"),
            res("mlm_slope", True, "add_yes", action="add", term="x"),
            res("mlm_singular", True),
            res("mlm_icc", None, "small"),
            res("mlm_re_normal", True),
            res("mlm_hetero", True),
            res("mlm_centering", None, "mixed"),
            res("mlm_groups", None, "few"),
        ],
        None,
    )
    assert isinstance(d, Decision) and "singular" in d.text("title").lower()
    notes = d.text("links")
    for part in [
        "not clearly needed",
        "worth adding for x",
        "design effect",
        "caterpillar",
        "spread",
        "centring",
        "few groups",
    ]:
        assert part in notes, part
    assert "Random slope untuk ses tidak jelas diperlukan" in d.text("links", "id")
    d = _advice([res("mlm_convergence", True), res("mlm_singular", True)], None)
    assert isinstance(d, Decision) and "also singular" in d.text("links")
    d = _advice([res("mlm_hetero", True)], None)
    assert isinstance(d, Decision) and d.recommended == "C"
    # comparisons
    d = _advice([res("mlm_compare", None, "bigger", index=2)], None)
    assert isinstance(d, Decision) and d.recommended == "A"
    d = _advice([res("mlm_compare", None, "smaller", index=2)], None)
    assert isinstance(d, Decision) and d.recommended == "B"
    # singular because a slope variance is 0: drop the slope
    d = _advice([res("mlm_singular", True, "singular", zero_variances=["x"], extreme_correlations=[])], None)
    assert isinstance(d, Decision) and "re_formula=None" in d.option().code
    # anything else unclear
    d = _advice([res("mlm_re_normal", None, "too_few")], None)
    assert isinstance(d, Decision) and d.recommended == "A"
    for dec in [d]:
        assert dec.to_dict()["issue"] == "multilevel"
        assert dec.to_markdown().startswith("####")
        assert "<div" in dec._repr_html_()


def test_compare_advice_via_advise(m0: MultilevelResult, m1: MultilevelResult) -> None:
    adv = pm.advise(compare_multilevel(m0, m1))
    d = next(d for d in adv.decisions if d.issue == "multilevel")
    assert d.recommended == "A"


def test_compare_not_nested_and_smaller(sleep: pd.DataFrame, m0: MultilevelResult) -> None:
    sleep2 = sleep.assign(day2=sleep["Days"] ** 2)
    a = multilevel("Reaction ~ Days", sleep2, groups="Subject", slope_checks=False)
    b = multilevel("Reaction ~ day2", sleep2, groups="Subject", re_formula="~ day2", slope_checks=False)
    c = compare_multilevel(a, b)
    assert np.isnan(c.table.loc[1, "p_value"])
    chk = c._pm_report().results[0]
    assert chk.outcome == "not_nested" and "AIC" in chk.verdict
    assert "AIC" in chk.text("verdict", "id")
    # a step that does not help: add a useless predictor (ML refit)
    rng = np.random.default_rng(3)
    sleep3 = sleep.assign(noise=rng.normal(size=len(sleep)))
    big = multilevel("Reaction ~ Days + noise", sleep3, groups="Subject", slope_checks=False)
    small = multilevel("Reaction ~ Days", sleep3, groups="Subject", slope_checks=False)
    c2 = compare_multilevel(small, big)
    chk2 = c2._pm_report().results[0]
    if chk2.p_value is not None and chk2.p_value >= 0.05:
        assert chk2.outcome == "smaller" and "Prefer the simpler" in chk2.next_step
    assert c2._pm_report(checks=False).results == []


def test_compare_errors(m0: MultilevelResult, sleep: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="at least two"):
        compare_multilevel(m0)
    with pytest.raises(TypeError, match="pm.multilevel"):
        compare_multilevel(m0, "x")
    other = multilevel("Reaction ~ Days", sleep.iloc[:150], groups="Subject", slope_checks=False)
    with pytest.raises(ValueError, match="different rows"):
        compare_multilevel(m0, other)


def test_from_statsmodels(sleep: pd.DataFrame, m1: MultilevelResult) -> None:
    res = smf.mixedlm("Reaction ~ Days", sleep, groups=sleep["Subject"], re_formula="~Days").fit()
    f = from_statsmodels(res)
    assert f.groups == "Subject"
    assert rel(f.fixed.loc["Days", "df"], m1.fixed.loc["Days", "df"]) < 1e-3
    g = multilevel(res)  # same through the main entry point
    assert isinstance(g, MultilevelResult)
    res2 = smf.mixedlm("Reaction ~ Days", sleep, groups="Subject").fit()
    assert from_statsmodels(res2, groups_name="person").groups == "person"
    with pytest.raises(TypeError, match="MixedLM"):
        from_statsmodels(smf.ols("Reaction ~ Days", sleep).fit())
    ic = icc(res2)
    assert isinstance(ic, ICCResult) and rel(ic.icc, 0.3948895953) < 1e-5
    assert icc(m1) is m1.icc_null
    # array interface (no formula): model built from arrays
    from statsmodels.regression.mixed_linear_model import MixedLM

    arr = MixedLM(
        sleep["Reaction"].to_numpy(), np.column_stack([np.ones(180), sleep["Days"]]), sleep["Subject"]
    )
    h = from_statsmodels(arr.fit())
    assert h.groups == "group" and "y ~" in h.formula or "~" in h.formula


def test_group_center(hsb: pd.DataFrame) -> None:
    out = group_center(pm.datasets.load("hsb"), ["ses"], groups="school")
    assert {"ses_mean", "ses_within"} <= set(out.columns)
    assert abs(out.groupby("school")["ses_within"].mean()).max() < 1e-12
    with pytest.raises(ValueError, match="not in the data"):
        group_center(hsb, "nope", groups="school")
    with pytest.raises(TypeError):
        group_center("x", "ses", groups="school")  # type: ignore[arg-type]


def test_helpful_errors(sleep: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="not a column"):
        multilevel("Reaction ~ Dayz", sleep, groups="Subject")
    with pytest.raises(ValueError, match="Subject, Days|Days, Reaction|columns"):
        multilevel("Reaction ~ Days", sleep, groups="Subjekt")
    with pytest.raises(ValueError, match="groups is missing"):
        multilevel("Reaction ~ Days", sleep)
    with pytest.raises(TypeError, match="DataFrame"):
        multilevel("Reaction ~ Days", [1, 2, 3], groups="Subject")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="text formula"):
        multilevel("Reaction Days", sleep, groups="Subject")
    with pytest.raises(ValueError, match="no outcome"):
        multilevel(" ~ Days", sleep, groups="Subject")
    with pytest.raises(ValueError, match="ci must be between"):
        multilevel("Reaction ~ Days", sleep, groups="Subject", ci=95)
    with pytest.raises(ValueError, match="ci must be a number"):
        multilevel("Reaction ~ Days", sleep, groups="Subject", ci="high")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="one label per row"):
        multilevel("Reaction ~ Days", sleep, groups=[1, 2, 3])
    with pytest.raises(ValueError, match="at least 2 groups"):
        multilevel("Reaction ~ Days", sleep.assign(one=1), groups="one")
    with pytest.raises(ValueError, match="No rows"):
        multilevel("Reaction ~ Days", sleep.assign(Reaction=np.nan), groups="Subject")
    with pytest.raises(ValueError, match="could not read"):
        multilevel("Reaction ~ Days +", sleep, groups="Subject")
    with pytest.raises(ValueError, match="'~ Dayz' uses 'Dayz'"):
        multilevel("Reaction ~ Days", sleep, groups="Subject", re_formula="~ Dayz")
    with pytest.raises(TypeError, match="DataFrame"):
        icc([1, 2], "y", "g")
    with pytest.raises(ValueError, match="outcome="):
        icc(sleep, None, "Subject")
    with pytest.raises(ValueError, match="outcome column"):
        icc(sleep, "nope", "Subject")


def test_groups_as_array_and_missing_rows(sleep: pd.DataFrame) -> None:
    d = sleep.copy()
    d.loc[0, "Reaction"] = np.nan
    f = multilevel("Reaction ~ Days", d, groups=d["Subject"].to_numpy(), slope_checks=False)
    assert f.n_obs == 179 and f.n_dropped == 1 and f.groups == "group"
    assert "1 row with a missing value" in f.explain()
    assert "1 baris yang punya nilai kosong" in f.explain(language="id")
    d2 = sleep.copy()
    d2.loc[[0, 1], "Days"] = np.nan
    assert (
        "2 rows with missing values"
        in multilevel("Reaction ~ Days", d2, groups="Subject", slope_checks=False).explain()
    )
    g = multilevel("Reaction ~ Days", sleep, groups=sleep["Subject"], slope_checks=False)
    assert g.groups == "_pm_group"  # the Series' name is already a column
    h = multilevel("Reaction ~ Q('Days')", sleep, groups="Subject", slope_checks=False)
    assert h.n_obs == 180


def test_categorical_predictor_text(hsb: pd.DataFrame) -> None:
    d = hsb.assign(sector=np.where(hsb["catholic"] == 1, "Catholic", "Public"))
    f = multilevel("mathach ~ ses_within + C(sector)", d, groups="school", slope_checks=False)
    text = f.explain()
    assert "reference category" in text
    assert "kategori pembanding" in f.explain(language="id")
    assert "7185 rows in 160 groups" in text


def test_write_up(m1: MultilevelResult) -> None:
    en = m1.write_up()
    assert "Satterthwaite" in en and "random slopes for Days" in en and "REML" in en
    idt = m1.write_up(language="id")
    assert "Model campuran linear" in idt and "random slope untuk Days" in idt


def test_wald_branch_text(m1: MultilevelResult) -> None:
    w = replace(m1, df_method="Wald z")
    text = w.explain()
    assert "Wald z" in text and "z =" in text
    assert "uji Wald z" in w.write_up(language="id")


def test_plots(m1: MultilevelResult) -> None:
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for kind in ("caterpillar", "residuals", "qq", "spaghetti"):
        fig = m1.plot(kind)
        assert fig is not None
        plt.close(fig)
    fig, ax = plt.subplots()
    assert m1.plot("spaghetti", x="Days", ax=ax) is fig
    plt.close(fig)
    with pytest.raises(ValueError, match="kind must be"):
        m1.plot("pie")
    with pytest.raises(ValueError, match="not a predictor"):
        m1.plot("spaghetti", x="nope")
    plt.close("all")


def test_plot_errors_for_empty_models(sleep: pd.DataFrame) -> None:
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    f = multilevel("Reaction ~ 1", sleep, groups="Subject", slope_checks=False)
    with pytest.raises(ValueError, match="needs a predictor"):
        f.plot("spaghetti")
    p = pm.datasets.load("pastes")
    g = multilevel("strength ~ 1", p, groups="batch", re_formula="0", vc_formula={"cask": "0 + C(cask)"})
    with pytest.raises(ValueError, match="no random effects"):
        g.plot("caterpillar")
    plt.close("all")


def test_datasets_shipped() -> None:
    names = pm.datasets.available()
    for n in ("sleepstudy", "hsb", "pastes"):
        assert n in names and names[n]
        assert "Source:" in pm.datasets.describe(n)
    assert pm.datasets.load("hsb").shape == (7185, 8)
    assert pm.datasets.load("sleepstudy").shape == (180, 3)
    assert pm.datasets.load("pastes").shape == (60, 4)


def test_level_researcher_and_student(m1: MultilevelResult) -> None:
    assert "Checks:" not in m1.explain(level="researcher").split("-" * 78)[-1]
    assert m1.explain(level="student")
    assert math.isfinite(m1.aic)


def test_profile_cis_match_lme4(m1: MultilevelResult) -> None:
    # R: confint(m1, method = "profile", oldNames = FALSE) (lme4 profiles the ML deviance):
    #   sd_(Intercept)|Subject 14.3814181608 37.7159953183; cor_Days.(Intercept)|Subject -0.4815007583 0.6849862733
    #   sd_Days|Subject 3.8011640533 8.7533807531; sigma 22.8982668821 28.8579965114
    #   (Intercept) 237.6806955052 265.1295146802; Days 7.3586532751 13.5759187517
    pr = m1.profile_ci().set_index("parameter")
    ref = {
        "sd (Intercept) | Subject": (14.3814181608, 37.7159953183),
        "cor (Intercept), Days | Subject": (-0.4815007583, 0.6849862733),
        "sd Days | Subject": (3.8011640533, 8.7533807531),
        "sigma (residual SD)": (22.8982668821, 28.8579965114),
        "(Intercept)": (237.6806955052, 265.1295146802),
        "Days": (7.3586532751, 13.5759187517),
    }
    for name, (lo, hi) in ref.items():
        assert abs(pr.loc[name, "ci_low"] - lo) < 1e-4 * max(1.0, abs(lo)), name
        assert abs(pr.loc[name, "ci_high"] - hi) < 1e-4 * max(1.0, abs(hi)), name
    assert set(pr["kind"]) == {"sd", "cor", "sigma", "fixed"}
    assert m1.profile_ci() is not m1._profile[0.95]  # cached, returned as a copy
    with pytest.raises(ValueError, match="ci must be between"):
        m1.profile_ci(level=1.5)


def test_profile_ci_lower_limit_zero_for_nested() -> None:
    # R: confint(lmer(strength ~ 1 + (1 | batch/cask), Pastes), method = "profile", oldNames = FALSE):
    #   sd_(Intercept)|cask:batch 2.1579337082 4.053588944; sd_(Intercept)|batch 0 2.946591097;
    #   sigma 0.6520233593 1.085448104; (Intercept) 58.6636503787 61.443016368
    p = pm.datasets.load("pastes")
    f = multilevel("strength ~ 1", p, groups="batch", vc_formula={"cask": "0 + C(cask)"}, slope_checks=False)
    pr = f.profile_ci().set_index("parameter")
    assert pr.loc["sd (Intercept) | batch", "ci_low"] == 0.0
    assert abs(pr.loc["sd (Intercept) | batch", "ci_high"] - 2.946591097) < 5e-4
    assert abs(pr.loc["sd cask | batch", "ci_low"] - 2.1579337082) < 5e-4
    assert abs(pr.loc["sd cask | batch", "ci_high"] - 4.053588944) < 1e-3  # lme4 interpolates its profile
    assert abs(pr.loc["sigma (residual SD)", "ci_low"] - 0.6520233593) < 1e-4
    assert abs(pr.loc["(Intercept)", "ci_high"] - 61.443016368) < 1e-4


def test_anova_matches_lmertest(sleep: pd.DataFrame, hsb: pd.DataFrame, m1: MultilevelResult) -> None:
    # R: anova(lmer(Reaction ~ factor(Days) + (1 | Subject), sleepstudy)): F 18.7027, NumDF 9, DenDF 153
    a = multilevel("Reaction ~ C(Days)", sleep, groups="Subject", slope_checks=False)
    t = a.anova()
    assert t.loc["C(Days)", "num_df"] == 9
    assert abs(t.loc["C(Days)", "den_df"] - 153) < 1e-3
    assert abs(t.loc["C(Days)", "F"] - 18.7027) < 1e-4
    text = a.explain()
    assert "Tests of whole predictors" in text and "taken together" in text
    assert "Uji prediktor secara utuh" in a.explain(language="id")
    # R: h$sesgrp <- cut(h$ses, c(-Inf, -0.5, 0.5, Inf), labels = c("low", "mid", "high"))
    #    anova(lmer(mathach ~ sesgrp + catholic + (1 | school), h)):
    #    sesgrp F 193.40156, NumDF 2, DenDF 7096.4143; catholic F 39.88117, DenDF 147.9456
    h = hsb.assign(
        sesgrp=pd.cut(hsb["ses"], [-np.inf, -0.5, 0.5, np.inf], labels=["low", "mid", "high"]).astype(str)
    )
    b = multilevel("mathach ~ C(sesgrp, Treatment('low')) + catholic", h, groups="school", slope_checks=False)
    tb = b.anova()
    row = tb.loc["C(sesgrp, Treatment('low'))"]
    assert row["num_df"] == 2 and abs(row["F"] - 193.40156) < 1e-3 and abs(row["den_df"] - 7096.4143) < 0.05
    assert abs(tb.loc["catholic", "F"] - 39.88117) < 1e-4
    assert abs(tb.loc["catholic", "den_df"] - 147.9456) < 1e-3
    # one-column terms equal the squared t test (R: anova(m1): Days F 45.85296, DenDF 16.999984)
    assert abs(m1.anova().loc["Days", "F"] - 45.85296) < 1e-4
    # Wald version when Satterthwaite is not available
    w = replace(m1, df_method="Wald z").anova()
    assert np.isinf(w.loc["Days", "den_df"]) and w.loc["Days", "p_value"] < 1e-6
    vp = replace(S.var_par(m1.result), acov=None)
    assert np.isinf(S.satterthwaite_f(vp, np.asarray(m1.result.fe_params), [0, 1])[2])
