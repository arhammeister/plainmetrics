"""Tests for plainmetrics.sem (covariance-based SEM and CFA).

Every number is checked against R 4.3.3 with lavaan 0.6-17, semTools 0.5-6 and psych 2.4.1.
The reference values in REF (bottom of this file) were produced by this R code:

    library(lavaan); library(semTools); library(psych)
    HS <- HolzingerSwineford1939; PD <- PoliticalDemocracy
    HS.model <- 'visual =~ x1 + x2 + x3; textual =~ x4 + x5 + x6; speed =~ x7 + x8 + x9'
    hs        <- cfa(HS.model, data = HS)
    hs_stdlv  <- cfa(HS.model, data = HS, std.lv = TRUE)
    hs_orth   <- cfa(HS.model, data = HS, orthogonal = TRUE)
    hs_second <- cfa(paste(HS.model, '; g =~ visual + textual + speed'), data = HS)
    pd        <- sem(PD.model, data = PD)     # lavaan tutorial model, with residual covariances
    pd_med    <- sem(PD.model with labels a, b, c and ind := a*b; total := c + a*b, data = PD)
    hs_cov    <- sem('visual =~ x1+x2+x3; textual =~ x4+x5+x6; visual + textual ~ ageyr + grade', data = HS)
    hs_eq     <- cfa('visual =~ x1 + a*x2 + a*x3; textual =~ x4+x5+x6; speed =~ x7+x8+x9; x7 ~~ x8', data = HS)
    # per fit: parameterEstimates(), standardizedSolution(), standardizedSolution(type = "std.lv"),
    # fitMeasures(), modindices(), lavInspect(fit, "r2"), residuals(fit, type = "cor")$cov,
    # head(lavPredict(fit)), compRelSEM(fit), AVE(fit),
    # htmt(HS.model, data = HS, htmt2 = FALSE), htmt(HS.model, data = HS, htmt2 = TRUE),
    # mardia(HS[, paste0("x", 1:9)], plot = FALSE)

Tolerances: estimates and standard errors 1e-4 (lavaan itself stops at about 1e-6 from the optimum),
z 1e-3, p-values 1e-4, fit measures 1e-4 (1e-3 for chi-square-sized numbers such as AIC),
modification indices 1e-3.
"""

from __future__ import annotations

import importlib

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import plainmetrics as pm
from plainmetrics._sem_syntax import ModelSyntaxError, parse

# The module, not the function: once plainmetrics exports pm.sem (the function), the attribute
# plainmetrics.sem is that function, so the module is taken from the import system.
S = importlib.import_module("plainmetrics.sem")

HS_MODEL = """
visual  =~ x1 + x2 + x3   # visual ability
textual =~ x4 + x5 + x6
speed   =~ x7 + x8 + x9
"""
PD_MODEL = """
  ind60 =~ x1 + x2 + x3
  dem60 =~ y1 + y2 + y3 + y4
  dem65 =~ y5 + y6 + y7 + y8
  dem60 ~ ind60
  dem65 ~ ind60 + dem60
  y1 ~~ y5
  y2 ~~ y4 + y6
  y3 ~~ y7
  y4 ~~ y8
  y6 ~~ y8
"""
MED_MODEL = (
    PD_MODEL.replace("dem60 ~ ind60", "dem60 ~ a*ind60").replace(
        "dem65 ~ ind60 + dem60", "dem65 ~ c*ind60 + b*dem60"
    )
    + "\n ind := a*b\n total := c + a*b"
)
COV_MODEL = "visual =~ x1 + x2 + x3; textual =~ x4 + x5 + x6\n visual + textual ~ ageyr + grade"
EQ_MODEL = "visual =~ x1 + a*x2 + a*x3\n textual =~ x4 + x5 + x6\n speed =~ x7 + x8 + x9\n x7 ~~ x8"


@pytest.fixture(scope="module")
def hs() -> pd.DataFrame:
    return pm.datasets.load("holzinger_swineford_1939")


@pytest.fixture(scope="module")
def pdem() -> pd.DataFrame:
    return pm.datasets.load("political_democracy")


@pytest.fixture(scope="module")
def fits(hs: pd.DataFrame, pdem: pd.DataFrame) -> dict[str, S.SEMResult]:
    return {
        "hs": S.cfa(HS_MODEL, hs),
        "hs_stdlv": S.cfa(HS_MODEL, hs, std_lv=True),
        "hs_orth": S.cfa(HS_MODEL, hs, orthogonal=True),
        "hs_second": S.cfa(HS_MODEL + "\n g =~ visual + textual + speed", hs),
        "pd": S.sem(PD_MODEL, pdem),
        "pd_med": S.sem(MED_MODEL, pdem),
        "hs_cov": S.sem(COV_MODEL, hs),
        "hs_eq": S.cfa(EQ_MODEL, hs),
    }


NAMES = ["hs", "hs_stdlv", "hs_orth", "hs_second", "pd", "pd_med", "hs_cov", "hs_eq"]


def _row(tab: pd.DataFrame, lhs: str, op: str, rhs: str) -> pd.Series:
    sel = (tab["lhs"] == lhs) & (tab["op"] == op) & (tab["rhs"] == rhs)
    if op == "~~" and not sel.any():
        sel = (tab["lhs"] == rhs) & (tab["op"] == op) & (tab["rhs"] == lhs)
    assert sel.sum() == 1, (lhs, op, rhs)
    return tab[sel].iloc[0]


def _close(a: float, b: float | None, tol: float) -> None:
    if b is None:
        assert a is None or not np.isfinite(a) or a == 0
    else:
        assert a == pytest.approx(b, abs=tol)


# ---------------------------------------------------------------------------------------------------
# Published numbers
# ---------------------------------------------------------------------------------------------------


def test_published_holzinger_swineford_1939(fits: dict[str, S.SEMResult]) -> None:
    # lavaan tutorial / Rosseel (2012): cfa(HS.model, data = HolzingerSwineford1939)
    fm = fits["hs"].fit_measures
    assert fm["chisq"] == pytest.approx(85.306, abs=5e-4)
    assert fm["df"] == 24
    assert fm["cfi"] == pytest.approx(0.931, abs=5e-4)
    assert fm["tli"] == pytest.approx(0.896, abs=5e-4)
    assert fm["rmsea"] == pytest.approx(0.092, abs=5e-4)
    assert fm["rmsea.ci.lower"] == pytest.approx(0.071, abs=5e-4)
    assert fm["rmsea.ci.upper"] == pytest.approx(0.114, abs=5e-4)
    assert fm["srmr"] == pytest.approx(0.065, abs=5e-4)
    assert fits["hs"].nobs == 301


def test_published_political_democracy(fits: dict[str, S.SEMResult]) -> None:
    # lavaan tutorial: sem(model, data = PoliticalDemocracy): chi-square 38.125, df 35, p = 0.329
    fm = fits["pd"].fit_measures
    assert fm["chisq"] == pytest.approx(38.125, abs=5e-4)
    assert fm["df"] == 35
    assert fm["pvalue"] == pytest.approx(0.329, abs=5e-4)
    reg = fits["pd"].regressions()
    assert _row(reg, "dem65", "~", "dem60")["est"] == pytest.approx(0.837, abs=5e-4)


# ---------------------------------------------------------------------------------------------------
# Every number against lavaan / semTools / psych
# ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", NAMES)
def test_parameter_estimates_match_lavaan(fits: dict[str, S.SEMResult], name: str) -> None:
    fit, ref = fits[name], REF[name]
    assert fit.nobs == ref["nobs"]
    for row in ref["pe"]:
        lhs, op, rhs, est, se = row[:5]
        got = fit.defined.set_index("name").loc[lhs] if op == ":=" else _row(fit.estimates, lhs, op, rhs)
        _close(got["est"], est, 1e-4)
        _close(got["se"], se, 1e-4)
        if len(row) > 5:
            z, p, lo, hi = row[5:]
            if z is not None:
                _close(got["z"], z, 1e-3)
                _close(got["pvalue"], p, 1e-4)
            _close(got["ci.lower"], lo, 1e-4)
            _close(got["ci.upper"], hi, 1e-4)


@pytest.mark.parametrize("name", NAMES)
def test_standardized_solution_matches_lavaan(fits: dict[str, S.SEMResult], name: str) -> None:
    fit, ref = fits[name], REF[name]
    for kind, key in (("std.all", "ss"), ("std.lv", "sl")):
        tab = fit.standardized_solution(kind)
        for lhs, op, rhs, est, se in ref[key]:
            got = _row(tab, lhs, op, rhs.replace(" ", ""))
            _close(got["est.std"], est, 1e-4)
            _close(got["se"], se, 1e-4)
    # the std.all and std.lv columns of the estimates agree with the standardized solutions
    est = fit.estimates
    assert np.allclose(est["std.all"], fit.standardized["est.std"].iloc[: len(est)], equal_nan=True)


@pytest.mark.parametrize("name", NAMES)
def test_fit_measures_match_lavaan(fits: dict[str, S.SEMResult], name: str) -> None:
    fm = fits[name].fit_measures
    for key, val in REF[name]["fm"].items():
        tol = 1e-3 if abs(val) > 50 else 1e-4
        assert fm[key] == pytest.approx(val, abs=tol), key


@pytest.mark.parametrize("name", [n for n in NAMES if n != "hs_eq"])
def test_modification_indices_match_lavaan(fits: dict[str, S.SEMResult], name: str) -> None:
    mi = fits[name].modification_indices
    assert len(mi) == REF[name]["n_mi"]
    for lhs, op, rhs, val, epc, sepc_lv, sepc_all in REF[name]["mi"]:
        got = _row(mi, lhs, op, rhs)
        assert got["mi"] == pytest.approx(val, abs=1e-3)
        assert got["epc"] == pytest.approx(epc, abs=1e-4)
        assert got["sepc.lv"] == pytest.approx(sepc_lv, abs=1e-4)
        assert got["sepc.all"] == pytest.approx(sepc_all, abs=1e-4)


@pytest.mark.parametrize("name", NAMES)
def test_r2_residuals_and_scores_match_lavaan(fits: dict[str, S.SEMResult], name: str) -> None:
    fit, ref = fits[name], REF[name]
    for var, val in ref["r2"].items():
        assert fit.r2[var] == pytest.approx(val, abs=1e-5)
    if "rescor" in ref:
        assert np.allclose(fit.residual_correlations.to_numpy(), np.array(ref["rescor"]), atol=1e-5)
    if "fs" in ref:
        assert np.allclose(fit.factor_scores().to_numpy()[:3], np.array(ref["fs"]), atol=1e-5)


@pytest.mark.parametrize("name", ["hs", "pd"])
def test_reliability_validity_and_mardia_match_semtools_psych(
    fits: dict[str, S.SEMResult], name: str
) -> None:
    fit, ref = fits[name], REF[name]
    for f, val in ref["rel"].items():
        assert fit.reliability.loc[f, "omega"] == pytest.approx(val, abs=1e-5)  # semTools::compRelSEM
    for f, val in ref["ave"].items():
        assert fit.reliability.loc[f, "ave"] == pytest.approx(val, abs=1e-5)  # semTools::AVE
    if "htmt" in ref:
        assert np.allclose(fit.htmt.to_numpy(), np.array(ref["htmt"]), atol=1e-8)  # htmt(htmt2 = FALSE)
        assert np.allclose(fit.htmt2.to_numpy(), np.array(ref["htmt2"]), atol=1e-8)  # htmt(htmt2 = TRUE)
    for key, val in ref["mardia"].items():  # psych::mardia
        assert fit.mardia[key] == pytest.approx(val, rel=1e-7, abs=1e-12), key


def test_std_lv_and_marker_give_the_same_fit(fits: dict[str, S.SEMResult]) -> None:
    a, b = fits["hs"], fits["hs_stdlv"]
    for key in ("chisq", "cfi", "rmsea", "srmr", "aic"):
        assert a.fit_measures[key] == pytest.approx(b.fit_measures[key], abs=1e-5)
    assert np.allclose(a.standardized["est.std"], b.standardized["est.std"], atol=1e-5)


def test_fixed_x_and_listwise_deletion(fits: dict[str, S.SEMResult]) -> None:
    fit = fits["hs_cov"]
    assert fit.n_dropped == 1 and fit.nobs == 300  # one child has no grade
    x = _row(fit.estimates, "ageyr", "~~", "grade")
    assert not x["free"] and x["se"] == 0
    assert x["est"] == pytest.approx(fit.sample_cov.loc["ageyr", "grade"])
    assert _row(fit.estimates, "visual", "~~", "textual")["free"]  # auto.cov.y as lavaan sem()


# ---------------------------------------------------------------------------------------------------
# Robust ML (MLR) against lavaan: cfa(HS.model, data = HS, estimator = "MLR"),
# sem(med, data = PD, estimator = "MLR"), sem(cov.model, data = HS, estimator = "MLR"),
# cfa(paste(HS.model, "; x7 ~~ x8"), data = HS, estimator = "MLR", std.lv = TRUE)
# ---------------------------------------------------------------------------------------------------

MLR_CASES = {
    "mlr_hs": (S.cfa, HS_MODEL, "hs", {}),
    "mlr_pd_med": (S.sem, MED_MODEL, "pd", {}),
    "mlr_hs_cov": (S.sem, COV_MODEL, "hs", {}),
    "mlr_hs_stdlv": (S.cfa, HS_MODEL + "\n x7 ~~ x8", "hs", {"std_lv": True}),
}


@pytest.mark.parametrize("name", list(MLR_CASES))
def test_mlr_matches_lavaan(name: str, hs: pd.DataFrame, pdem: pd.DataFrame) -> None:
    fn, model, data, kw = MLR_CASES[name]
    fit = fn(model, hs if data == "hs" else pdem, estimator="MLR", **kw)
    ref = REF_MLR[name]
    for lhs, op, rhs, est, se, z, p in ref["pe"]:
        got = fit.defined.set_index("name").loc[lhs] if op == ":=" else _row(fit.estimates, lhs, op, rhs)
        _close(got["est"], est, 1e-4)
        _close(got["se"], se, 1e-4)  # Huber-White SE (observed information)
        if z is not None:
            _close(got["z"], z, 1e-3)
            _close(got["pvalue"], p, 1e-4)
    for lhs, op, rhs, est, se in ref["ss"]:
        got = _row(fit.standardized, lhs, op, rhs.replace(" ", ""))
        _close(got["est.std"], est, 1e-4)
        _close(got["se"], se, 1e-4)
    for key, val in ref["fm"].items():
        tol = 1e-3 if abs(val) > 50 else 1e-4
        assert fit.fit_measures[key] == pytest.approx(val, abs=tol), key
    mi = fit.modification_indices  # lavaan gives the same modification indices as with ML
    assert len(mi) == ref["n_mi"]
    for lhs, op, rhs, val, epc in ref["mi"]:
        got = _row(mi, lhs, op, rhs)
        assert got["mi"] == pytest.approx(val, abs=1e-3)
        assert got["epc"] == pytest.approx(epc, abs=1e-4, rel=1e-3)


def test_mlr_reading_uses_robust_indices(hs: pd.DataFrame) -> None:
    fit = S.cfa(HS_MODEL, hs, estimator="MLR")
    by = {r.key: r for r in fit._pm_report().results}
    assert by["sem_chisq"].statistic == pytest.approx(fit.fit_measures["chisq.scaled"])
    assert by["sem_cfi"].statistic == pytest.approx(fit.fit_measures["cfi.robust"])
    assert by["sem_rmsea"].statistic == pytest.approx(fit.fit_measures["rmsea.robust"])
    assert "(scaled, MLR)" in by["sem_chisq"].test
    text = " ".join(fit.explain().split())
    assert "robust maximum likelihood (MLR)" in text and "scaling factor 0.979" in text
    text_id = " ".join(fit.explain(language="id").split())
    assert "maximum likelihood robust (MLR)" in text_id and "faktor skala 0.979" in text_id
    assert "Yuan-Bentler scaled chi-square" in fit.write_up("en")
    assert "chi-square terskala Yuan-Bentler" in fit.write_up("id")


def test_compare_nested_models_matches_lavaan_anova(hs: pd.DataFrame) -> None:
    # R: anova(f1, f0) and anova(f2, f1) with f1 <- cfa(HS.model), f0 <- cfa(HS.model, orthogonal = TRUE),
    # f2 <- cfa(paste(HS.model, "; x7 ~~ x8")); the same with estimator = "MLR" (satorra.bentler.2001)
    f1, f0 = S.cfa(HS_MODEL, hs), S.cfa(HS_MODEL, hs, orthogonal=True)
    f2 = S.cfa(HS_MODEL + "\n x7 ~~ x8", hs)
    res = f1.compare(f0)
    tab = res.details["table"]
    assert tab["Df"].tolist() == [24, 27]
    assert tab["AIC"].tolist() == pytest.approx([7517.489853, 7579.711429], abs=1e-3)
    assert tab["BIC"].tolist() == pytest.approx([7595.339169, 7646.439414], abs=1e-3)
    assert tab["Chisq"].tolist() == pytest.approx([85.30552, 153.52710], abs=1e-4)
    assert res.statistic == pytest.approx(68.22157617, abs=1e-4)
    assert tab["RMSEA"].iloc[1] == pytest.approx(0.2687520402, abs=1e-6)
    assert res.p_value == pytest.approx(1.0257e-14, rel=1e-3)
    assert res.problem is True and "fits significantly worse" in res.verdict
    res2 = f2.compare(f1)
    assert res2.statistic == pytest.approx(32.03328542, abs=1e-4)
    assert res2.details["table"]["RMSEA"].iloc[1] == pytest.approx(0.3210928464, abs=1e-6)
    assert res2.p_value == pytest.approx(1.5155e-08, rel=1e-3)
    r1, r0 = S.cfa(HS_MODEL, hs, estimator="MLR"), S.cfa(HS_MODEL, hs, orthogonal=True, estimator="MLR")
    r2 = S.cfa(HS_MODEL + "\n x7 ~~ x8", hs, estimator="MLR")
    rob = r1.compare(r0)
    assert (
        rob.statistic == pytest.approx(44.62495933, abs=1e-3)
        and rob.details["method"] == "satorra.bentler.2001"
    )
    assert rob.p_value == pytest.approx(1.1116e-09, rel=1e-3)
    assert "RMSEA" not in rob.details["table"].columns
    assert r2.compare(r1).statistic == pytest.approx(
        322.5386983, rel=1e-3
    )  # a small cd amplifies tiny differences
    assert "Satorra-Bentler" in rob.explain(language="id")


def test_compare_errors_and_simpler_model(hs: pd.DataFrame, clean: pd.DataFrame) -> None:
    f1 = S.cfa(HS_MODEL, hs)
    with pytest.raises(ValueError, match="AIC and BIC"):
        f1.compare(S.cfa(HS_MODEL, hs, std_lv=True))
    with pytest.raises(ValueError, match="different rows"):
        f1.compare(S.cfa(HS_MODEL, hs.head(200)))
    with pytest.raises(ValueError, match="same estimator"):
        f1.compare(S.cfa(HS_MODEL + "\n x7 ~~ x8", hs, estimator="MLR"))
    with pytest.raises(TypeError, match="fitted"):
        f1.compare("model")  # type: ignore[arg-type]
    free = S.cfa(TWO, clean)
    equal = S.cfa("a =~ v1 + l*v2 + l*v3\n b =~ v4 + v5 + v6", clean)
    res = equal.compare(free)
    assert res.problem is False and "simpler" in res.next_step
    assert "lebih sederhana" in res.explain(language="id")
    # a failed scaled difference (non-positive correction) is reported, not hidden
    import dataclasses

    broken = dataclasses.replace(
        S.cfa(HS_MODEL, hs, estimator="MLR"),
        fit_measures=S.cfa(HS_MODEL, hs, estimator="MLR").fit_measures.copy(),
    )
    broken.fit_measures["chisq.scaling.factor"] = 0.5  # gives a negative Satorra-Bentler correction
    odd = broken.compare(S.cfa(HS_MODEL + "\n x7 ~~ x8", hs, estimator="MLR"))
    assert odd.problem is None and "could not be computed" in odd.verdict


def test_optimiser_fallbacks_reach_the_same_solution(fits: dict[str, S.SEMResult]) -> None:
    from plainmetrics import _sem_engine as E

    fit = fits["hs"]
    model = fit._model
    # BFGS takes over when Fisher scoring stops early
    est = E.estimate(model, max_iter=1)
    assert est.converged and est.fmin * fit.nobs == pytest.approx(85.30552, abs=1e-4)
    # a start where Sigma is not positive definite is repaired first
    bad = np.zeros(model.spec.n_free)
    est2 = E.estimate(model, start=bad)
    assert est2.converged and est2.fmin * fit.nobs == pytest.approx(85.30552, abs=1e-4)


def test_model_with_no_free_parameters(hs: pd.DataFrame) -> None:
    fixed = "f =~ 1*x1 + 1*x2 + 1*x3\n f ~~ 0.5*f\n x1 ~~ 0.8*x1\n x2 ~~ 0.9*x2\n x3 ~~ 0.9*x3"
    fit = S.cfa(fixed, hs)
    assert fit.npar == 0 and fit.df == 6 and fit.modification_indices.empty
    assert "Confirmatory" in fit.explain()


PATH_MODEL = "x4 ~ a*x1 + x2\n x5 ~ b*x4 + x1\n ind := a*b"


@pytest.mark.parametrize("estimator", ["ML", "MLR"])
def test_path_analysis_with_observed_variables(hs: pd.DataFrame, estimator: str) -> None:
    # R: sem('x4 ~ a*x1 + x2; x5 ~ b*x4 + x1; ind := a*b', data = HolzingerSwineford1939, estimator = ...)
    fit = S.sem(PATH_MODEL, hs, estimator=estimator)
    se = {
        "ML": [0.055798, 0.055323, 0.046802, 0.046669, 0.09459, 0.062505, 0.047838],
        "MLR": [0.065342, 0.067211, 0.043485, 0.049495, 0.103039, 0.056853, 0.056127],
    }[estimator]
    rows = [("x4", "~", "x1"), ("x4", "~", "x2"), ("x5", "~", "x4"), ("x5", "~", "x1"), ("x4", "~~", "x4")]
    rows.append(("x5", "~~", "x5"))
    est = [0.357952, 0.045669, 0.803064, 0.025914, 1.160417, 0.766802]
    for (lhs, op, rhs), e, s_ in zip(rows, est, se[:6], strict=True):
        got = _row(fit.estimates, lhs, op, rhs)
        assert got["est"] == pytest.approx(e, abs=1e-6) and got["se"] == pytest.approx(s_, abs=1e-6)
    ind = fit.defined.set_index("name").loc["ind"]
    assert ind["est"] == pytest.approx(0.287458, abs=1e-6) and ind["se"] == pytest.approx(se[6], abs=1e-6)
    x = _row(fit.estimates, "x1", "~~", "x2")
    assert not x["free"] and x["est"] == pytest.approx(0.407371, abs=1e-6)
    fm = fit.fit_measures
    for key, val in {
        "chisq": 0.335306,
        "pvalue": 0.562551,
        "tli": 1.012153,
        "srmr": 0.00684,
        "aic": 1685.26082,
    }.items():
        assert fm[key] == pytest.approx(val, abs=1e-5), key
    if estimator == "MLR":
        assert fm["chisq.scaled"] == pytest.approx(0.373876, abs=1e-5)
        assert fm["chisq.scaling.factor"] == pytest.approx(0.896837, abs=1e-5)
        # lavaan sets the scaled RMSEA interval to 0 when df * c < 1
        assert fm["rmsea.ci.upper.scaled"] == 0.0 and fm["rmsea.ci.lower.scaled"] == 0.0
    assert fit.latent == [] and fit.reliability.empty and fit.htmt is None
    text = fit.explain()
    assert "Structural model" in text and "Measurement model" not in text
    by = {r.key: r for r in fit.report().results}
    assert "sem_loadings" not in by and by["sem_identification"].verdict == "The model is identified: df = 1."
    assert by["sem_heywood"].texts["id"]["verdict"] == "Semua varians positif."
    if estimator == "ML":
        # lavaan modindices(): the rows we report (lavaan also lists regressions of the predictors x1, x2)
        mi = fit.modification_indices
        assert _row(mi, "x4", "~~", "x5")["mi"] == pytest.approx(0.335, abs=1e-3)
        assert _row(mi, "x4", "~~", "x5")["epc"] == pytest.approx(-0.662, abs=1e-3)
        assert _row(mi, "x4", "~", "x5")["epc"] == pytest.approx(-0.864, abs=1e-3)
        assert _row(mi, "x5", "~", "x2")["epc"] == pytest.approx(0.026, abs=1e-3)
        mpl = pytest.importorskip("matplotlib")
        mpl.use("Agg")
        assert fit.plot("residuals") is not None
        with pytest.raises(ValueError, match="no factor loadings"):
            fit.plot("loadings")


def test_std_nox_and_sepc_nox_match_lavaan(hs: pd.DataFrame) -> None:
    # R: standardizedSolution(fit, type = "std.nox") and modindices(fit)$sepc.nox for the path model
    # sem('x4 ~ a*x1 + x2; x5 ~ b*x4 + x1; ind := a*b') and hs_cov
    path = S.sem(PATH_MODEL, hs)
    st = path.standardized_solution("std.nox")
    for (lhs, op, rhs), est, se in [
        (("x4", "~", "x1"), 0.308, 0.044),
        (("x5", "~", "x4"), 0.724, 0.031),
        (("x4", "~~", "x4"), 0.859, 0.036),
        (("x1", "~~", "x2"), 0.407, 0.0),
        (("ind", ":=", "a*b"), 0.223, 0.034),
    ]:
        got = _row(st, lhs, op, rhs)
        assert got["est.std"] == pytest.approx(est, abs=5e-4) and got["se"] == pytest.approx(se, abs=5e-4)
    mi = path.modification_indices
    assert _row(mi, "x5", "~", "x2")["sepc.nox"] == pytest.approx(0.020, abs=5e-4)
    assert _row(mi, "x5", "~", "x2")["sepc.all"] == pytest.approx(0.024, abs=5e-4)
    cov = S.sem(COV_MODEL, hs)
    assert np.allclose(cov.modification_indices["sepc.nox"], cov.modification_indices["sepc.all"])
    reg = _row(cov.standardized_solution("std.nox"), "visual", "~", "grade")
    assert reg["est.std"] == pytest.approx(
        _row(cov.standardized, "visual", "~", "grade")["est.std"]
        / cov.sample_cov.loc["grade", "grade"] ** 0.5
    )


# ---------------------------------------------------------------------------------------------------
# Full-information ML (FIML) for missing data, against lavaan:
#   HSm <- HolzingerSwineford1939[, paste0("x", 1:9)]; set.seed(1)
#   for (j in 1:9) HSm[sample(301, 20), j] <- NA; HSm[1:3, ] <- HS[1:3, ]
#   fit <- cfa(HS.model, data = HSm, missing = "ml")
#   parameterEstimates(fit), standardizedSolution(fit), fitMeasures(fit), modindices(fit),
#   lavInspect(fit, "r2"), compRelSEM(fit), AVE(fit), head(lavPredict(fit))
# ---------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def hs_missing(hs: pd.DataFrame) -> pd.DataFrame:
    data = hs[[f"x{i}" for i in range(1, 10)]].copy()
    for col, rows in REF_FIML["na"].items():
        data.iloc[rows, data.columns.get_loc(col)] = np.nan
    return data


@pytest.fixture(scope="module")
def fiml_fit(hs_missing: pd.DataFrame) -> S.SEMResult:
    return S.cfa(HS_MODEL, hs_missing, missing="ml")


def test_fiml_matches_lavaan(fiml_fit: S.SEMResult) -> None:
    fit, ref = fiml_fit, REF_FIML
    assert fit.nobs == 301 and fit.missing == "ml" and fit.converged
    for lhs, op, rhs, est, se in ref["pe"]:  # loadings, variances, covariances and intercepts (~1)
        got = _row(fit.estimates, lhs, op, rhs)
        _close(got["est"], est, 1e-5)
        _close(got["se"], se, 1e-5)  # observed information, as lavaan with missing = "ml"
    for lhs, op, rhs, est, se in ref["ss"]:
        got = _row(fit.standardized, lhs, op, rhs)
        _close(got["est.std"], est, 1e-5)
        _close(got["se"], se, 1e-5)
    for key, val in ref["fm"].items():
        assert fit.fit_measures[key] == pytest.approx(val, abs=1e-3 if abs(val) > 50 else 1e-5), key
    assert np.isnan(fit.fit_measures["gfi"])  # lavaan's GFI with a mean structure is not reproduced
    mi = fit.modification_indices
    assert len(mi) == ref["n_mi"]
    for lhs, op, rhs, val, epc in ref["mi"]:
        got = _row(mi, lhs, op, rhs)
        assert got["mi"] == pytest.approx(val, abs=1e-3) and got["epc"] == pytest.approx(epc, abs=1e-4)
    for var, val in ref["r2"].items():
        assert fit.r2[var] == pytest.approx(val, abs=1e-5)
    for f, val in ref["rel"].items():
        assert fit.reliability.loc[f, "omega"] == pytest.approx(val, abs=1e-5)
        assert fit.reliability.loc[f, "ave"] == pytest.approx(ref["ave"][f], abs=1e-5)
    assert np.allclose(fit.factor_scores().to_numpy()[:3], np.array(ref["fs"]), atol=1e-5)
    assert fit.means is not None and len(fit.means) == 9
    assert np.allclose(fit.estimates["std.all"], fit.standardized["est.std"].iloc[: len(fit.estimates)])


def test_fiml_structural_model_matches_lavaan(pdem: pd.DataFrame) -> None:
    # R: PDm <- PoliticalDemocracy; set.seed(7); for (j in 1:11) PDm[sample(75, 6), j] <- NA
    #    sem(PD.model with labels a, b, c and ind := a*b, data = PDm, missing = "ml")
    data = pdem.copy()
    for col, rows in REF_FIML_PD["na"].items():
        data.iloc[rows, data.columns.get_loc(col)] = np.nan
    model = MED_MODEL.replace("\n total := c + a*b", "")
    fit = S.sem(model, data, missing="ml")
    for lhs, op, rhs, est, se in REF_FIML_PD["pe"]:
        got = fit.defined.set_index("name").loc[lhs] if op == ":=" else _row(fit.estimates, lhs, op, rhs)
        _close(got["est"], est, 1e-4)
        _close(got["se"], se, 1e-4)
    for key, val in REF_FIML_PD["fm"].items():
        assert fit.fit_measures[key] == pytest.approx(val, abs=1e-3 if abs(val) > 50 else 1e-4), key


def test_fiml_reading_bootstrap_and_errors(fiml_fit: S.SEMResult, hs_missing: pd.DataFrame) -> None:
    text = " ".join(fiml_fit.explain().split())
    assert "full-information maximum likelihood (FIML)" in text and "of the answers are missing" in text
    text_id = " ".join(fiml_fit.explain(language="id").split())
    assert "jawaban kosong" in text_id and "FIML" in text_id
    assert "(FIML)" in fiml_fit.write_up("en") and "(FIML)" in fiml_fit.write_up("id")
    assert S.cfa(HS_MODEL, hs_missing, missing="FIML").fit_measures["chisq"] == pytest.approx(
        71.27764, abs=1e-4
    )
    listwise = S.cfa(HS_MODEL, hs_missing)
    assert listwise.nobs < 301 and listwise.missing == "listwise"
    with pytest.raises(ValueError, match="same missing-data option"):
        fiml_fit.compare(S.cfa(HS_MODEL, hs_missing))
    nested = S.cfa(HS_MODEL, hs_missing, missing="ml", orthogonal=True)
    assert fiml_fit.compare(nested).problem is True
    scores = fiml_fit.factor_scores(hs_missing.head(5))
    assert np.allclose(scores.to_numpy(), fiml_fit.factor_scores().to_numpy()[:5])
    boot = fiml_fit.bootstrap(n_boot=20, seed=3)
    assert boot["n_ok"].iloc[0] >= 15 and (boot["ci.lower"] <= boot["est"]).all()
    with pytest.raises(ValueError, match="MLR"):
        S.cfa(HS_MODEL, hs_missing, missing="ml", estimator="MLR")
    with pytest.raises(ValueError, match="observed predictors"):
        S.sem("visual =~ x1 + x2 + x3\n visual ~ x4", hs_missing, missing="ml")
    with pytest.raises(ValueError, match="fewer than two answers"):
        S.cfa(
            "a =~ x1 + x2 + x3",
            hs_missing.assign(x3=np.nan).iloc[:, :3].assign(x3=[1.0] + [np.nan] * 300),
            missing="ml",
        )


# ---------------------------------------------------------------------------------------------------
# Measurement invariance against lavaan:
#   cfa(HS.model, data = HS, group = "school")                                    # configural
#   ... group.equal = "loadings"                                                    # metric
#   ... group.equal = c("loadings", "intercepts")                                   # scalar
#   ... group.equal = c("loadings", "intercepts", "residuals")                      # strict
#   fitMeasures(), parameterEstimates(), anova(f1, f2), anova(f2, f3), anova(f3, f4)
# Published (lavaan tutorial): configural chi-square 115.851 (df 48), metric 124.044 (54), scalar 164.103 (60).
# ---------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def inv(hs: pd.DataFrame) -> S.InvarianceResult:
    return S.measurement_invariance(HS_MODEL, hs, "school")


def test_invariance_matches_lavaan(inv: S.InvarianceResult) -> None:
    assert inv.groups == ["Pasteur", "Grant-White"] and inv.nobs == {"Pasteur": 156, "Grant-White": 145}
    assert all(inv.converged.values())
    for lv in ("configural", "metric", "scalar", "strict"):
        ref = REF_INV[lv]
        for key, val in ref["fm"].items():
            assert inv.fits.loc[lv, key] == pytest.approx(val, abs=1e-3 if abs(val) > 50 else 1e-5), (lv, key)
        tab = inv.parameters[lv]
        for g, lhs, op, rhs, est, se in ref["pe"]:
            sel = (
                (tab["group"] == inv.groups[g - 1])
                & (tab["lhs"] == lhs)
                & (tab["op"] == op)
                & (tab["rhs"] == rhs)
            )
            if op == "~~" and not sel.any():
                sel = (
                    (tab["group"] == inv.groups[g - 1])
                    & (tab["lhs"] == rhs)
                    & (tab["op"] == op)
                    & (tab["rhs"] == lhs)
                )
            got = tab[sel].iloc[0]
            assert got["est"] == pytest.approx(est, abs=1e-4) and got["se"] == pytest.approx(se, abs=1e-4)
    assert inv.fits["chisq"].round(3).tolist()[:3] == [115.851, 124.044, 164.103]  # published values
    for lv, key in (("metric", "a12"), ("scalar", "a23"), ("strict", "a34")):
        diff, ddf, p = REF_INV["anova"][key]
        row = inv.comparisons.loc[lv]
        assert row["chisq diff"] == pytest.approx(diff, abs=1e-4) and row["df diff"] == ddf
        assert row["pvalue"] == pytest.approx(p, rel=1e-4)
    assert inv.comparisons["holds"].tolist() == [True, False, None]
    lm = inv.latent_means.set_index("factor")
    assert lm.loc["textual", "est"] == pytest.approx(0.576, abs=5e-4) and lm.loc[
        "textual", "se"
    ] == pytest.approx(0.117, abs=5e-4)


def test_partial_invariance_matches_lavaan(hs: pd.DataFrame) -> None:
    # R: cfa(HS.model, group = "school", group.equal = c("loadings", "intercepts"), group.partial = c("x3~1", "x7~1"))
    res = S.measurement_invariance(
        HS_MODEL, hs, "school", levels=["configural", "scalar"], partial=["x3~1", "x7~1"]
    )
    f = res.fits.loc["scalar"]
    assert f["npar"] == 50 and f["df"] == 58
    assert f["chisq"] == pytest.approx(129.422, abs=5e-4) and f["cfi"] == pytest.approx(0.919, abs=5e-4)
    assert f["rmsea"] == pytest.approx(0.090, abs=5e-4) and f["srmr"] == pytest.approx(0.073, abs=5e-4)
    tab = res.parameters["scalar"]
    gw = tab[(tab["group"] == "Grant-White") & (tab["op"] == "~1")].set_index("lhs")
    assert gw.loc["x3", "est"] == pytest.approx(1.955, abs=5e-4) and gw.loc["x7", "se"] == pytest.approx(
        0.094, abs=5e-4
    )
    assert gw.loc["visual", "est"] == pytest.approx(0.051, abs=5e-4)
    assert res.comparisons.index.tolist() == ["scalar"]
    assert "x3~1" in res.explain() and "invariansi parsial" in res.explain(language="id")


def test_invariance_reading_and_advice(inv: S.InvarianceResult) -> None:
    text = " ".join(inv.explain().split())
    assert "Measurement invariance" in text and "Latent mean differences" in text and "Grant-White" in text
    text_id = " ".join(inv.explain(language="id").split())
    assert "Invariansi pengukuran" in text_id and "Perbedaan rata-rata laten" in text_id
    assert "metric (equal loadings)" in inv.write_up("en") and "tingkat metrik" in inv.write_up("id")
    assert inv.summary().count("[") >= 4 and inv.to_markdown().startswith("### ")
    assert "<h4" in inv._repr_html_() and str(inv).startswith("Measurement invariance")
    assert isinstance(inv.table("fits"), pd.DataFrame) and isinstance(inv.table("metric"), pd.DataFrame)
    with pytest.raises(KeyError, match="Tables"):
        inv.table("nope")
    d = pm.advise(inv).decision("sem")
    assert d.recommended is None and "group='school', partial=['x3 ~ 1']" in d.option("A").code
    # R: cfa(HS.model, group = "school", group.equal = c("loadings", "intercepts"), group.partial = "x3~1"):
    # chisq 144.578999, the lowest of the nine items (x7: 148.948395, the others 156.37 to 164.07)
    par, drop = inv.partial_suggestions["scalar"]
    assert par == "x3 ~ 1" and drop == pytest.approx(inv.fits.loc["scalar", "chisq"] - 144.578999, abs=1e-4)
    assert set(inv.partial_suggestions) == {"scalar"}
    assert "skalar" in d.text("title", "id")
    by = {r.key: r for r in inv.report().results}
    assert by["sem_inv_metric"].problem is False and by["sem_inv_scalar"].problem is True
    assert by["sem_inv_strict"].problem is None and by["sem_inv_configural"].problem is None
    import copy

    strict = copy.deepcopy(by["sem_inv_strict"])
    strict.problem = True
    assert pm.advise([strict]).decision("sem").recommended == "B"
    metric = copy.deepcopy(by["sem_inv_metric"])
    metric.problem = True
    assert "partial=['factor =~ item']" in pm.advise([metric]).decision("sem").option("A").code
    conf = copy.deepcopy(by["sem_inv_configural"])
    conf.problem = True
    assert pm.advise([conf]).decision("sem").recommended == "A"
    mixed = pm.advise([by["sem_inv_strict"]]).decision("sem")
    assert mixed.status == "unclear" and len(mixed.options) == 2
    assert "sem" in pm.advise([by["sem_inv_metric"]]).clear


def test_invariance_errors(hs: pd.DataFrame) -> None:
    with pytest.raises(KeyError, match="no column 'sexx'"):
        S.measurement_invariance(HS_MODEL, hs, "sexx")
    with pytest.raises(ValueError, match="levels must be taken"):
        S.measurement_invariance(HS_MODEL, hs, "school", levels=["weak"])
    with pytest.raises(ValueError, match="fewer than two groups"):
        S.measurement_invariance(HS_MODEL, hs[hs["school"] == "Pasteur"], "school")
    with pytest.raises(ValueError, match="right of ~"):
        S.measurement_invariance("visual =~ x1 + x2 + x3\n visual ~ ageyr", hs, "school")
    with pytest.raises(ValueError, match=":="):
        S.measurement_invariance("visual =~ x1 + a*x2 + b*x3\n d := a*b", hs, "school")
    with pytest.raises(ValueError, match="only 5 complete rows"):
        S.measurement_invariance(HS_MODEL, pd.concat([hs.head(5).assign(school="tiny"), hs]), "school")
    with pytest.raises(ValueError, match="singular"):
        S.measurement_invariance(
            "f =~ x1 + x2 + k", hs.assign(k=np.where(hs["school"] == "Pasteur", 1.0, hs["x3"])), "school"
        )
    with pytest.raises(TypeError, match="string"):
        S.measurement_invariance(1, hs, "school")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="DataFrame"):
        S.measurement_invariance(HS_MODEL, hs.to_numpy(), "school")  # type: ignore[arg-type]
    with pytest.raises(NotImplementedError, match="measurement_invariance"):
        S.cfa(HS_MODEL, hs, group="school")
    poor = S.measurement_invariance("f =~ x1 + x2 + x3 + x4 + x5 + x6", hs, "school", levels=["configural"])
    conf = poor.report().results[0]
    assert conf.problem is True and poor.comparisons.empty and poor.latent_means is None


def test_mlr_needs_an_identified_model(hs: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="identified"):
        S.cfa("a =~ x1\n b =~ x4 + x5 + x6", hs, estimator="MLR")


# ---------------------------------------------------------------------------------------------------
# Model syntax
# ---------------------------------------------------------------------------------------------------


def test_parser_reads_comments_semicolons_and_modifiers() -> None:
    parsed = parse("f =~ 1*x1 + NA*x2 + a*x3 ! comment\n g =~ x4 + 0.5*x5; x1 ~~ x4 # c\n d := a*2 + sqrt(4)")
    terms = parsed.statements[0].terms
    assert terms[0].fixed == 1.0 and terms[1].free_forced and terms[2].label == "a"
    assert parsed.statements[1].terms[1].fixed == 0.5
    assert parsed.definitions[0].func({"a": 3.0}) == pytest.approx(8.0)


@pytest.mark.parametrize(
    "text, match",
    [
        ("", "empty"),
        ("f x1 x2", "no operator"),
        ("f <~ x1 + x2", "formative"),
        ("y ~ 1", "intercepts"),
        ("f =~ x1 + c(a,b)*x2", "not supported"),
        ("f =~ x1 + *x2", "incomplete"),
        ("f =~ x1 + 2x", "not a valid variable"),
        ("1f =~ x1", "not a valid name"),
        ("f =~ ", "nothing on the right"),
        ("u | t1", "no operator"),
        ("f =~ x1\n1bad := a", "not valid"),
        ("f =~ x1\nd := a +", "could not be read"),
        ("f =~ x1\nd := a.b()", "not supported"),
        ("d := a", "no =~"),
    ],
)
def test_parser_errors(text: str, match: str) -> None:
    with pytest.raises(ModelSyntaxError, match=match):
        parse(text)


def test_defined_parameter_functions_and_powers() -> None:
    d = parse("f =~ x1\n d := -a/b + a^2 + exp(0) + log(1) + abs(-1) + (+a)").definitions[0]
    assert d.func({"a": 2.0, "b": 4.0}) == pytest.approx(-0.5 + 4 + 1 + 0 + 1 + 2)
    assert np.isnan(parse("f =~ x1\n d := a/b").definitions[0].func({"a": 1.0, "b": 0.0}))
    assert np.isnan(parse("f =~ x1\n d := a^0.5").definitions[0].func({"a": -1.0}))
    assert np.isnan(parse("f =~ x1\n d := sqrt(a)").definitions[0].func({"a": -1.0}))


@pytest.mark.parametrize(
    "model, match",
    [
        ("f =~ x1 + x2 + x3\n x1 ~~ x2\n x2 ~~ x1", "specified twice"),
        ("f =~ f + x2", "indicator of itself"),
        ("f =~ x1 + x2 + x3\n x1 ~ x1", "regressed on itself"),
        ("f =~ x1 + x1 + x2", "twice"),
        ("f =~ x1 + x2 + x3\n f ~~ x4", "latent variable and the observed"),
        ("f =~ x1 + x2 + x3\n d := q*2", "not a label"),
        ("f =~ x1 + a*x2 + x3\n f := a*2", "already used"),
    ],
)
def test_model_errors(hs: pd.DataFrame, model: str, match: str) -> None:
    with pytest.raises(ModelSyntaxError, match=match):
        S.cfa(model, hs)


def test_a_factor_can_be_split_over_lines(hs: pd.DataFrame) -> None:
    a = S.cfa("visual =~ x1 + x2\n visual =~ x3", hs)
    b = S.cfa("visual =~ x1 + x2 + x3", hs)
    assert a.estimates["est"].tolist() == pytest.approx(b.estimates["est"].tolist())


def test_fixed_values_free_first_loading_and_equal_labels(hs: pd.DataFrame) -> None:
    fit = S.cfa("visual =~ NA*x1 + x2 + x3\n visual ~~ 1*visual\n textual =~ x4 + 0.9*x5 + x6", hs)
    assert _row(fit.estimates, "visual", "=~", "x1")["free"]
    assert _row(fit.estimates, "textual", "=~", "x5")["est"] == 0.9
    eq = S.cfa(EQ_MODEL, hs)
    a = eq.estimates[eq.estimates["label"] == "a"]
    assert len(a) == 2 and a["est"].nunique() == 1


# ---------------------------------------------------------------------------------------------------
# Helpful errors
# ---------------------------------------------------------------------------------------------------


def test_missing_column_lists_the_columns(hs: pd.DataFrame) -> None:
    with pytest.raises(KeyError, match=r"'x99'.*Columns in the data: id, sex"):
        S.cfa("f =~ x1 + x2 + x99", hs)


def test_bad_inputs(hs: pd.DataFrame) -> None:
    with pytest.raises(TypeError, match="DataFrame"):
        S.cfa(HS_MODEL, hs.to_numpy())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="string"):
        S.cfa(42, hs)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="not numeric: school"):
        S.cfa("f =~ x1 + x2 + school", hs)
    with pytest.raises(ValueError, match="'ML' .* 'MLR' .* or 'MLM'"):
        S.cfa(HS_MODEL, hs, estimator="WLSMV")
    with pytest.raises(ValueError, match="FIML"):
        S.sem(HS_MODEL, hs, missing="pairwise")
    with pytest.raises(NotImplementedError, match="measurement_invariance"):
        S.cfa(HS_MODEL, hs, group="school")
    with pytest.raises(ValueError, match="level"):
        S.cfa(HS_MODEL, hs, level=95)
    const = hs.assign(k=1.0)
    with pytest.raises(ValueError, match="carry no information: k"):
        S.cfa("f =~ x1 + x2 + k", const)
    dup = hs.assign(x1b=hs["x1"])
    with pytest.raises(ValueError, match="singular"):
        S.cfa("f =~ x1 + x2 + x1b", dup)
    with pytest.raises(ValueError, match="complete rows"):
        S.cfa("f =~ x1 + x2 + x3", hs.head(2))


def test_non_text_column_names(clean: pd.DataFrame) -> None:
    data = clean.copy()
    data.columns = [1, 2, 3, "v4", "v5", "v6"]
    fit = S.cfa("a =~ v4 + v5 + v6", data)
    assert fit.nobs == 500


def test_factor_scores_for_new_data_and_errors(fits: dict[str, S.SEMResult], hs: pd.DataFrame) -> None:
    fit = fits["hs"]
    new = fit.factor_scores(hs.head(10))
    assert np.allclose(new.to_numpy(), fit.factor_scores().to_numpy()[:10])
    with pytest.raises(KeyError, match="x9"):
        fit.factor_scores(hs.drop(columns="x9"))


def test_tables_and_accessors(fits: dict[str, S.SEMResult]) -> None:
    fit = fits["pd_med"]
    for name in (
        "estimates",
        "standardized",
        "defined",
        "fit_measures",
        "r2",
        "modification_indices",
        "residual_correlations",
        "reliability",
        "htmt",
        "htmt2",
        "factor_correlations",
        "loadings",
        "regressions",
    ):
        assert isinstance(fit.table(name), pd.DataFrame)
    with pytest.raises(KeyError, match="Tables:"):
        fit.table("nope")
    with pytest.raises(ValueError, match="std.all"):
        fit.standardized_solution("std.xyz")
    assert len(fit.covariances()) > 0
    assert fit.vcov.shape == (31, 31)
    assert fit.df == 35 and fit.npar == 31
    assert set(fit.defined["name"]) == {"ind", "total"}
    tot = fit.defined.set_index("name")
    assert tot.loc["total", "est"] == pytest.approx(
        tot.loc["ind", "est"] + _row(fit.estimates, "dem65", "~", "ind60")["est"]
    )


# ---------------------------------------------------------------------------------------------------
# Reading: explain, summary, markdown, html, write-up, explain()/advise() hooks
# ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("language", ["en", "id"])
def test_reading_in_both_languages(fits: dict[str, S.SEMResult], language: str) -> None:
    fit = fits["pd_med"]
    text = fit.explain(language=language)
    if language == "en":
        for part in (
            "Structural equation modelling",
            "Model fit",
            "Measurement model",
            "Structural model",
            "Defined effects",
            "Reliability",
            "HTMT",
            "Sample size",
        ):
            assert part in text
    else:
        for part in (
            "Model pengukuran",
            "Kecocokan model",
            "Model struktural",
            "Efek yang didefinisikan",
            "Reliabilitas",
            "Ukuran sampel",
            "signifikan",
        ):
            assert part in text
    assert fit.summary(language).count("[") > 5
    md = fit.to_markdown(language=language)
    assert md.startswith("### ")
    up = fit.write_up(language)
    assert ("indirect" in up or "ind =" in up or "Parameter ind" in up) and "CFI" in up


def test_str_html_report_and_hooks(fits: dict[str, S.SEMResult]) -> None:
    fit = fits["hs"]
    assert str(fit).startswith("Confirmatory factor analysis")
    assert "<h4" in fit._repr_html_()
    rep = fit.report(checks=False)
    assert rep.results == [] and "loadings" in rep.tables
    assert "Confirmatory factor analysis" in str(pm.explain(fit))
    adv = pm.advise(fit)
    assert adv.decision("sem").recommended in (None, "A", "B", "C")
    assert "Composite reliability" in pm.explain(fit).summary()


def test_checks_on_holzinger_swineford_1939(fits: dict[str, S.SEMResult]) -> None:
    by = {r.key: r for r in fits["hs"]._pm_report().results}
    assert by["sem_convergence"].problem is False
    assert by["sem_chisq"].problem is True
    assert by["sem_cfi"].problem is None and by["sem_tli"].problem is True
    assert by["sem_rmsea"].outcome == "mediocre" and by["sem_srmr"].problem is False
    assert by["sem_loadings"].details["weak"] == ["x2"]
    assert by["sem_reliability"].details["low"] == ["visual", "speed"]
    assert by["sem_ave"].problem is True
    assert by["sem_discriminant"].problem is False
    assert by["sem_modindices"].problem is None
    assert by["sem_residuals"].problem is None
    assert by["sem_normality"].problem is True
    assert by["sem_sample_size"].problem is False
    # every key is unique, so advise() keeps all of them
    assert len(by) == len(fits["hs"]._pm_report().results)


def test_checks_on_political_democracy(fits: dict[str, S.SEMResult]) -> None:
    by = {r.key: r for r in fits["pd"]._pm_report().results}
    assert by["sem_chisq"].problem is False
    assert by["sem_cfi"].problem is False and by["sem_rmsea"].problem is False
    assert by["sem_sample_size"].problem is True  # N = 75 < 100 (Kline, 2016)
    assert by["sem_identification"].problem is False
    text = fits["pd"].explain(language="id")
    assert "Model struktural (inner model)" in text


# ---------------------------------------------------------------------------------------------------
# Problem scenarios (simulated data with an exact covariance matrix)
# ---------------------------------------------------------------------------------------------------


def _exact(cov: np.ndarray, n: int, seed: int = 1) -> pd.DataFrame:
    """Data whose sample covariance (divided by n) is exactly ``cov``."""
    rng = np.random.default_rng(seed)
    p = len(cov)
    z = rng.standard_normal((n, p))
    z -= z.mean(0)
    z = z @ np.linalg.inv(np.linalg.cholesky(np.cov(z.T, ddof=0))).T
    return pd.DataFrame(z @ np.linalg.cholesky(cov).T + 3, columns=[f"v{i + 1}" for i in range(p)])


def _two_factor(phi: float, n: int, seed: int) -> pd.DataFrame:
    lam = np.zeros((6, 2))
    lam[:3, 0] = 0.8
    lam[3:, 1] = 0.8
    cov = lam @ np.array([[1, phi], [phi, 1]]) @ lam.T
    np.fill_diagonal(cov, 1.0)
    return _exact(cov, n, seed)


TWO = "a =~ v1 + v2 + v3\n b =~ v4 + v5 + v6"


@pytest.fixture(scope="module")
def clean() -> pd.DataFrame:
    return _two_factor(0.3, 500, 3)


def test_clean_model_needs_no_decision(clean: pd.DataFrame) -> None:
    fit = S.cfa(TWO, clean)
    assert all(r.problem is False for r in fit._pm_report().results)
    adv = pm.advise(fit)
    assert adv.decisions == [] and "sem" in adv.clear
    assert "Structural equation model (SEM/CFA)" in adv.summary()
    assert "Keempat indeks" in fit.explain(language="id")
    assert "all four indices" in fit.write_up("en")
    assert fit.htmt.loc["a", "b"] == pytest.approx(0.3, abs=1e-8)  # exact covariance: HTMT = correlation


def test_heywood_case_is_flagged_and_advised() -> None:
    cov = np.eye(6)
    cov[:3, :3] = [[1, 0.8, 0.8], [0.8, 1, 0.5], [0.8, 0.5, 1]]  # implies a loading above 1 for v1
    cov[3:, 3:] = 0.49 + 0.51 * np.eye(3)
    cov[:3, 3:] = cov[3:, :3] = 0.25
    fit = S.cfa(TWO, _exact(cov, 300))
    by = {r.key: r for r in fit._pm_report().results}
    h = by["sem_heywood"]
    assert h.problem is True and h.details["negative_variances"] == ["v1"]
    assert h.details["loadings_over_one"] == [("a", "v1")] and h.details["ci_includes_zero"] is False
    d = pm.advise(fit).decision("sem")
    assert d.recommended == "B" and "Heywood" in d.title
    assert "Heywood" in pm.advise(fit).explain(language="id")
    # a negative variance whose interval includes zero: fixing it is the suggestion
    h.details["ci_includes_zero"] = True
    d2 = pm.advise([h]).decision("sem")
    assert d2.recommended == "A" and "0.001" in d2.option("A").code


def test_discriminant_validity_problem() -> None:
    fit = S.cfa(TWO, _two_factor(0.95, 400, 2))
    by = {r.key: r for r in fit._pm_report().results}
    disc = by["sem_discriminant"]
    assert disc.problem is True and disc.details["pairs_htmt"][0][:2] == ("a", "b")
    d = pm.advise(fit).decision("sem")
    assert d.recommended is None and len(d.options) == 3


def test_fornell_larcker_only_is_unclear() -> None:
    lam = np.zeros((6, 2))
    lam[:3, 0] = 0.6
    lam[3:, 1] = 0.6
    cov = lam @ np.array([[1, 0.75], [0.75, 1]]) @ lam.T
    np.fill_diagonal(cov, 1.0)
    fit = S.cfa(TWO, _exact(cov, 500, 4))
    disc = {r.key: r for r in fit._pm_report().results}["sem_discriminant"]
    assert disc.problem is None and disc.details["fornell_larcker_fail"] == [("a", "b")]


def test_non_normal_data_suggest_bootstrap() -> None:
    rng = np.random.default_rng(5)
    f = rng.standard_normal(600)
    e = rng.exponential(1.0, (600, 4)) - 1
    data = pd.DataFrame(np.outer(f, [0.8, 0.8, 0.7, 0.7]) + 0.6 * e, columns=["v1", "v2", "v3", "v4"])
    fit = S.cfa("a =~ v1 + v2 + v3 + v4", data)
    by = {r.key: r for r in fit._pm_report().results}
    assert by["sem_normality"].problem is True
    d = pm.advise(fit).decision("sem")
    assert d.recommended == "B" and "estimator='MLR'" in d.option("B").code
    assert "bootstrap" in d.option("C").code
    assert "not multivariate normal" in fit.write_up("en")
    assert "tidak berdistribusi normal" in fit.write_up("id")
    # with MLR the non-normality is already handled
    robust = S.cfa("a =~ v1 + v2 + v3 + v4", data, estimator="MLR")
    norm = {r.key: r for r in robust._pm_report().results}["sem_normality"]
    assert norm.problem is False and norm.outcome == "nonnormal_mlr" and "MLR" in norm.meaning
    assert "depart from normality" in norm.verdict
    assert "sem" in pm.advise(robust).clear


def test_identification_problems(clean: pd.DataFrame) -> None:
    under = S.cfa("a =~ v1 + v2", clean)
    assert under.df == -1
    by = {r.key: r for r in under._pm_report().results}
    ident = by["sem_identification"]
    assert ident.problem is True and "df = -1" in ident.verdict
    assert "sem_loadings" not in by and "sem_reliability" not in by  # unreadable estimates are not judged
    assert pm.advise(under).decision("sem").recommended == "A"
    single = S.cfa("a =~ v1\n b =~ v4 + v5 + v6", clean)
    ident = {r.key: r for r in single._pm_report().results}["sem_identification"]
    assert ident.problem is True and ident.details["one"] == ["a"]
    assert not single._info_ok and single.modification_indices.empty
    two = S.cfa("a =~ v1 + v2\n b =~ v4 + v5 + v6", clean)
    ident = {r.key: r for r in two._pm_report().results}["sem_identification"]
    assert ident.problem is None and ident.details["two_items"] == ["a"]
    alone = S.cfa("a =~ v1 + v2\n b =~ v4 + v5 + v6", clean, orthogonal=True)
    ident = {r.key: r for r in alone._pm_report().results}["sem_identification"]
    assert ident.problem is True and ident.details["two_alone"] == ["a"]
    assert "tidak teridentifikasi" in alone.explain(language="id")


def test_saturated_model(clean: pd.DataFrame) -> None:
    fit = S.cfa("a =~ v1 + v2 + v3", clean)
    assert fit.df == 0 and fit.fit_measures["chisq"] == pytest.approx(0, abs=1e-8)
    by = {r.key: r for r in fit._pm_report().results}
    assert by["sem_chisq"].outcome == "saturated" and "sem_cfi" not in by
    assert "cannot be tested" in fit.explain() and "tidak dapat diuji" in fit.explain(language="id")


def test_non_convergence_and_small_samples(fits: dict[str, S.SEMResult], hs: pd.DataFrame) -> None:
    import dataclasses

    broken = dataclasses.replace(fits["hs"], converged=False)
    by = {r.key: r for r in broken._pm_report().results}
    assert by["sem_convergence"].problem is True
    assert set(by) == {"sem_convergence", "sem_identification", "sem_sample_size", "sem_normality"}
    assert pm.advise(broken).decision("sem").recommended == "C"
    assert "did NOT converge" in " ".join(broken.explain().split())
    small = S.cfa(HS_MODEL, hs.head(150))
    by = {r.key: r for r in small._pm_report().results}
    assert by["sem_sample_size"].problem is None
    assert "N = 150" in by["sem_sample_size"].verdict


def test_weak_items_decision(fits: dict[str, S.SEMResult], hs: pd.DataFrame) -> None:
    rep = fits["hs"]._pm_report()
    weak = [r for r in rep.results if r.key in ("sem_loadings", "sem_reliability", "sem_ave")]
    d = pm.advise(weak).decision("sem")
    # visual has only three items, so dropping x2 would leave a two-item factor: keep it
    assert d.recommended == "A" and "x2" in d.option("B").code
    assert "only 3 items" in d.why and "hanya punya 3 butir" in d.text("why", "id")
    import copy

    four = [copy.deepcopy(r) for r in weak]
    four[0].details["items_per_factor"]["visual"] = 4
    assert pm.advise(four).decision("sem").recommended == "B"
    rel_only = [r for r in rep.results if r.key in ("sem_reliability",)]
    assert pm.advise(rel_only).decision("sem").recommended == "A"
    # in the full advice the fit comes first and the weak item is noted
    full = pm.advise(fits["hs"]).decision("sem")
    assert "x2" in full.text("links") and "x2" in full.text("links", "id")


def test_fit_decision_variants(fits: dict[str, S.SEMResult]) -> None:
    rep = fits["hs"]._pm_report()
    by = {r.key: r for r in rep.results}
    import copy

    mixed = [copy.deepcopy(by[k]) for k in ("sem_cfi", "sem_tli", "sem_rmsea", "sem_srmr")]
    mixed[1].problem = None
    assert pm.advise(mixed).decision("sem").recommended == "A"
    poor = [copy.deepcopy(r) for r in mixed]
    poor[0].problem = poor[1].problem = True
    d = pm.advise(poor).decision("sem")
    assert d.recommended == "C" and "item_a ~~ item_b" in d.option("B").code


def test_discriminant_note_for_linked_constructs(fits: dict[str, S.SEMResult]) -> None:
    disc = {r.key: r for r in fits["pd"]._pm_report().results}["sem_discriminant"]
    assert disc.problem is True and disc.details["linked"] == [("dem60", "dem65")]
    assert "predicts" in disc.meaning and "memprediksi" in disc.texts["id"]["meaning"]
    d = pm.advise([disc]).decision("sem")
    assert d.recommended == "B" and "measured twice" in d.why and "diukur dua kali" in d.text("why", "id")


# ---------------------------------------------------------------------------------------------------
# Bootstrap and plots
# ---------------------------------------------------------------------------------------------------


def test_bootstrap_percentile_intervals(pdem: pd.DataFrame) -> None:
    fit = S.sem(MED_MODEL, pdem)
    boot = fit.bootstrap(n_boot=30, seed=7)
    again = S.sem(MED_MODEL, pdem).bootstrap(n_boot=30, seed=7)
    assert boot.equals(again)
    assert list(boot.index[-2:]) == ["ind", "total"]
    ind = boot.loc["ind"]
    assert ind["ci.lower"] < ind["est"] < ind["ci.upper"] and ind["boot.se"] > 0
    assert "Percentile bootstrap with 30 resamples" in " ".join(fit.explain().split())
    assert fit.table("bootstrap").attrs["ci"] == "perc"
    assert "Selang kepercayaan bootstrap" in fit.explain(language="id")
    with pytest.raises(ValueError, match="at least 20"):
        fit.bootstrap(n_boot=5)
    bc = fit.bootstrap(n_boot=30, seed=7, ci="bc")
    assert bc["boot.se"].equals(boot["boot.se"]) and not bc["ci.lower"].equals(boot["ci.lower"])
    assert "Bias-corrected bootstrap with 30 resamples" in " ".join(fit.explain().split())
    assert "Bootstrap terkoreksi bias" in " ".join(fit.explain(language="id").split())
    assert fit.bootstrap(n_boot=20, seed=1, ci="bca.simple").attrs["ci"] == "bc"
    with pytest.raises(ValueError, match="'perc'"):
        fit.bootstrap(n_boot=20, ci="bca")


def test_bootstrap_interval_rules_match_lavaan() -> None:
    # R: t <- qnorm(ppoints(200))^3 + seq(0, 1, length = 200)
    #    boot:::norm.inter(t, c(0.025, 0.975, 0.5, 0.1, 0.005, 0.8))[, 2]   (lavaan's percentile rule)
    #    boot:::norm.inter(t[1:199], c(0.025, 0.975, 0.5))[, 2]
    #    w <- qnorm(sum(t < 0.3) / 200); boot:::norm.inter(t, pnorm(2 * w + qnorm(c(0.025, 0.975))))[, 2]
    #    (lavaan's boot.ci.type = "bca.simple")
    t = stats.norm.ppf((np.arange(1, 201) - 0.5) / 200) ** 3 + np.linspace(0, 1, 200)
    got = S.norm_inter(t, [0.025, 0.975, 0.5, 0.1, 0.005, 0.8])
    want = [-8.009044518141, 9.009044518141, 0.5, -2.066165637573, -22.064384578951, 1.410766128489]
    assert got == pytest.approx(want, abs=1e-10)
    got = S.norm_inter(t[:199], [0.025, 0.975, 0.5])
    assert got == pytest.approx([-8.035883123589, 8.040341605531, 0.497487191093], abs=1e-10)
    arr = np.column_stack([t, t, np.ones(200)])
    lo, hi = S.boot_intervals(arr, np.array([0.3, 99.0, 1.0]), 0.95, "bc")
    assert [lo[0], hi[0]] == pytest.approx([-22.117850160170, 2.737650755466], abs=1e-10)
    assert np.isnan(lo[1]) and np.isnan(hi[1])  # estimate outside the draws
    assert lo[2] == hi[2] == 1.0  # draws that do not vary
    assert S.norm_inter(np.array([1.0, 2.0, 3.0]), [0.0001, 0.9999]).tolist() == [1.0, 3.0]
    # with lavaan's own 300 draws (sem(med, se = "bootstrap", bootstrap = 300), set.seed(11),
    # lavInspect(fit, "boot")) both intervals of all 33 parameters agree to 7e-14 (checked in development)


def test_plots(fits: dict[str, S.SEMResult]) -> None:
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    ax = fits["hs"].plot("loadings")
    assert len(ax.patches) == 9
    ax2 = fits["pd"].plot("residuals", language="id")
    assert ax2.get_title() == "Korelasi residual"
    with pytest.raises(ValueError, match="loadings"):
        fits["hs"].plot("path")


def test_second_order_model(fits: dict[str, S.SEMResult]) -> None:
    fit = fits["hs_second"]
    assert list(fit.reliability.index) == ["visual", "textual", "speed"]  # g has latent indicators
    assert list(fit.htmt.index) == ["visual", "textual", "speed"]
    assert set(fit.factor_scores().columns) == {"visual", "textual", "speed", "g"}


# R reference values (see the module docstring for the R code)
# fmt: off
REF = {'hs': {'nobs': 301,
        'pe': [('visual', '=~', 'x1', 1, 0, None, None, 1, 1),
               ('visual', '=~', 'x2', 0.55350029, 0.099665119, 5.5536009, 2.79844e-08, 0.35816025,
                0.74884034),
               ('visual', '=~', 'x3', 0.72937021, 0.1091097, 6.684742, 2.3133273e-11, 0.51551912,
                0.9432213),
               ('textual', '=~', 'x4', 1, 0, None, None, 1, 1),
               ('textual', '=~', 'x5', 1.1130766, 0.065420109, 17.014288, 0, 0.98485552, 1.2412976),
               ('textual', '=~', 'x6', 0.92614624, 0.055448856, 16.702711, 0, 0.81746848, 1.034824),
               ('speed', '=~', 'x7', 1, 0, None, None, 1, 1),
               ('speed', '=~', 'x8', 1.1799508, 0.16498657, 7.1517992, 8.5642604e-13, 0.8565831, 1.5033186),
               ('speed', '=~', 'x9', 1.0815302, 0.15116744, 7.154518, 8.397727e-13, 0.78524742, 1.3778129),
               ('x1', '~~', 'x1', 0.54905397, 0.11360092, 4.8331823, 1.3436763e-06, 0.32640025, 0.77170769),
               ('x2', '~~', 'x2', 1.133839, 0.10172337, 11.146298, 0, 0.93446487, 1.3332132),
               ('x3', '~~', 'x3', 0.84432405, 0.090623184, 9.3168659, 0, 0.66670587, 1.0219422),
               ('x4', '~~', 'x4', 0.37117299, 0.047717791, 7.7785033, 7.327472e-15, 0.27764784, 0.46469814),
               ('x5', '~~', 'x5', 0.44625507, 0.058392775, 7.6422994, 2.1316282e-14, 0.33180733,
                0.56070281),
               ('x6', '~~', 'x6', 0.35620266, 0.043034968, 8.2770519, 2.220446e-16, 0.27185568, 0.44054965),
               ('x7', '~~', 'x7', 0.79939164, 0.081381559, 9.8227614, 0, 0.63988671, 0.95889656),
               ('x8', '~~', 'x8', 0.48769708, 0.074194091, 6.5732604, 4.9225291e-11, 0.34227934,
                0.63311483),
               ('x9', '~~', 'x9', 0.56613129, 0.070736937, 8.0033334, 1.110223e-15, 0.42748944, 0.70477314),
               ('visual', '~~', 'visual', 0.80931598, 0.14546241, 5.5637466, 2.6404322e-08, 0.5242149,
                1.0944171),
               ('textual', '~~', 'textual', 0.97949137, 0.11210585, 8.7372013, 0, 0.75976795, 1.1992148),
               ('speed', '~~', 'speed', 0.38374765, 0.086209194, 4.4513541, 8.5330508e-06, 0.21478073,
                0.55271457),
               ('visual', '~~', 'textual', 0.40823244, 0.073523882, 5.5523788, 2.8180816e-08, 0.26412828,
                0.5523366),
               ('visual', '~~', 'speed', 0.2622246, 0.056276399, 4.6595838, 3.1684931e-06, 0.15192489,
                0.37252432),
               ('textual', '~~', 'speed', 0.17349468, 0.04931466, 3.5181158, 0.00043462271, 0.076839726,
                0.27014964)],
        'ss': [('visual', '=~', 'x1', 0.77188042, 0.054972729),
               ('visual', '=~', 'x2', 0.42360099, 0.059619117),
               ('visual', '=~', 'x3', 0.58113232, 0.055139308),
               ('textual', '=~', 'x4', 0.85158222, 0.022543095),
               ('textual', '=~', 'x5', 0.85506545, 0.02234125),
               ('textual', '=~', 'x6', 0.83801007, 0.023355178),
               ('speed', '=~', 'x7', 0.56951468, 0.053154868),
               ('speed', '=~', 'x8', 0.72304443, 0.050530578),
               ('speed', '=~', 'x9', 0.66500922, 0.05109434), ('x1', '~~', 'x1', 0.40420062, 0.084864746),
               ('x2', '~~', 'x2', 0.8205622, 0.050509435), ('x3', '~~', 'x3', 0.66228522, 0.064086468),
               ('x4', '~~', 'x4', 0.27480772, 0.038394599), ('x5', '~~', 'x5', 0.26886308, 0.038206461),
               ('x6', '~~', 'x6', 0.29773912, 0.039143748), ('x7', '~~', 'x7', 0.67565302, 0.060544955),
               ('x8', '~~', 'x8', 0.47720675, 0.073071705), ('x9', '~~', 'x9', 0.55776274, 0.067956417),
               ('visual', '~~', 'visual', 1, 0), ('textual', '~~', 'textual', 1, 0),
               ('speed', '~~', 'speed', 1, 0), ('visual', '~~', 'textual', 0.4585093, 0.063779351),
               ('visual', '~~', 'speed', 0.47053454, 0.072826695),
               ('textual', '~~', 'speed', 0.28298473, 0.068729281)],
        'sl': [('visual', '=~', 'x1', 0.89961991, 0.080846591),
               ('visual', '=~', 'x2', 0.49793988, 0.07745487),
               ('visual', '=~', 'x3', 0.65615596, 0.074421243),
               ('textual', '=~', 'x4', 0.98969256, 0.056636703),
               ('textual', '=~', 'x5', 1.1016036, 0.062675736),
               ('textual', '=~', 'x6', 0.91660004, 0.053658475),
               ('speed', '=~', 'x7', 0.61947369, 0.069582612),
               ('speed', '=~', 'x8', 0.7309485, 0.065909374),
               ('speed', '=~', 'x9', 0.66997947, 0.065017011), ('x1', '~~', 'x1', 0.54905397, 0.11360092),
               ('x2', '~~', 'x2', 1.133839, 0.10172337), ('x3', '~~', 'x3', 0.84432405, 0.090623184),
               ('x4', '~~', 'x4', 0.37117299, 0.047717791), ('x5', '~~', 'x5', 0.44625507, 0.058392775),
               ('x6', '~~', 'x6', 0.35620266, 0.043034968), ('x7', '~~', 'x7', 0.79939164, 0.081381559),
               ('x8', '~~', 'x8', 0.48769708, 0.074194091), ('x9', '~~', 'x9', 0.56613129, 0.070736937),
               ('visual', '~~', 'visual', 1, 0), ('textual', '~~', 'textual', 1, 0),
               ('speed', '~~', 'speed', 1, 0), ('visual', '~~', 'textual', 0.4585093, 0.063779351),
               ('visual', '~~', 'speed', 0.47053454, 0.072826695),
               ('textual', '~~', 'speed', 0.28298473, 0.068729281)],
        'fm': {'npar': 21,
               'fmin': 0.14170352,
               'chisq': 85.305522,
               'df': 24,
               'pvalue': 8.5025532e-09,
               'baseline.chisq': 918.85159,
               'baseline.df': 36,
               'baseline.pvalue': 0,
               'cfi': 0.93055965,
               'tli': 0.89583948,
               'nnfi': 0.89583948,
               'rfi': 0.86074108,
               'nfi': 0.90716072,
               'pnfi': 0.60477381,
               'ifi': 0.93149085,
               'rni': 0.93055965,
               'logl': -3737.7449,
               'unrestricted.logl': -3695.0922,
               'aic': 7517.4899,
               'bic': 7595.3392,
               'ntotal': 301,
               'bic2': 7528.7391,
               'rmsea': 0.092121485,
               'rmsea.ci.lower': 0.07141849,
               'rmsea.ci.upper': 0.11367802,
               'rmsea.pvalue': 0.00066123678,
               'rmsea.notclose.pvalue': 0.8395529,
               'rmr': 0.082184333,
               'rmr_nomean': 0.082184333,
               'srmr': 0.065205057,
               'srmr_bentler': 0.065205057,
               'srmr_bentler_nomean': 0.065205057,
               'crmr': 0.072901473,
               'crmr_nomean': 0.072901473,
               'cn_05': 129.4902,
               'cn_01': 152.65403,
               'gfi': 0.94333206,
               'agfi': 0.89374761,
               'pgfi': 0.50311043,
               'mfi': 0.90317729,
               'ecvi': 0.42294193},
        'mi': [('visual', '=~', 'x9', 36.411031, 0.57702154, 0.51910006, 0.51524911),
               ('x7', '~~', 'x8', 34.145089, 0.53644397, 0.53644397, 0.85915098),
               ('visual', '=~', 'x7', 18.630638, -0.42186239, -0.3795158, -0.3489088),
               ('x8', '~~', 'x9', 14.946392, -0.42309592, -0.42309592, -0.80520261),
               ('textual', '=~', 'x3', 9.1508948, -0.27163761, -0.26883773, -0.23809933),
               ('x2', '~~', 'x7', 8.9180222, -0.18272538, -0.18272538, -0.19193023),
               ('textual', '=~', 'x1', 8.9027323, 0.35033114, 0.34672012, 0.29748838),
               ('x2', '~~', 'x3', 8.5318267, 0.21823928, 0.21823928, 0.22305021)],
        'n_mi': 54,
        'r2': {'x1': 0.59579938,
               'x2': 0.1794378,
               'x3': 0.33771478,
               'x4': 0.72519228,
               'x5': 0.73113692,
               'x6': 0.70226088,
               'x7': 0.32434698,
               'x8': 0.52279325,
               'x9': 0.44223726},
        'rescor': [[0, -0.029623801, -0.0078966672, 0.071319095, -0.0091762438, 0.060186395, -0.13998177,
                    -0.038680367, 0.14881146],
                   [-0.029623801, 2.220446e-16, 0.093680752, -0.012468365, -0.026687592, 0.0297694,
                    -0.18918396, -0.051837193, 0.073491663],
                   [-0.0078966672, 0.093680752, 0, -0.068268413, -0.15063787, -0.025630597, -0.083798661,
                    -0.011698686, 0.14680861],
                   [0.071319095, -0.012468365, -0.068268413, -2.220446e-16, 0.0050116333, -0.0091542393,
                    0.036584754, -0.067344318, 0.047591215],
                   [-0.0091762438, -0.026687592, -0.15063787, 0.0050116333, 0, 0.0034020823, -0.03576098,
                    -0.036285416, 0.066553827],
                   [0.060186395, 0.0297694, -0.025630597, -0.0091542393, 0.0034020823, 1.110223e-16,
                    -0.013955325, -0.021854366, 0.05645876],
                   [-0.13998177, -0.18918396, -0.083798661, 0.036584754, -0.03576098, -0.013955325,
                    2.220446e-16, 0.074973504, -0.038086796],
                   [-0.038680367, -0.051837193, -0.011698686, -0.067344318, -0.036285416, -0.021854366,
                    0.074973504, 2.220446e-16, -0.031815766],
                   [0.14881146, 0.073491663, 0.14680861, 0.047591215, 0.066553827, 0.05645876, -0.038086796,
                    -0.031815766, 0]],
        'fs': [[-0.81767524, -0.13754501, 0.061507257], [0.049519398, -1.012724, 0.6254936],
               [-0.7613967, -1.8722863, -0.84057276]],
        'rel': {'visual': 0.61200515, 'textual': 0.88506077, 'speed': 0.68584169},
        'ave': {'visual': 0.37055887, 'textual': 0.72101628, 'speed': 0.42448829},
        'htmt': [[1, 0.42432304, 0.46654974], [0.42432304, 1, 0.28956786], [0.46654974, 0.28956786, 1]],
        'htmt2': [[1, 0.38408856, 0.38677293], [0.38408856, 1, 0.27968355], [0.38677293, 0.27968355, 1]],
        'mardia': {'b1p': 6.8068922,
                   'b2p': 102.90374,
                   'skew': 341.47909,
                   'p_skew': 2.1981637e-14,
                   'small_skew': 345.5691,
                   'p_small': 7.4277651e-15,
                   'kurtosis': 2.4065887,
                   'p_kurt': 0.016102292}},
 'hs_stdlv': {'nobs': 301,
              'pe': [('visual', '=~', 'x1', 0.89962031, 0.080846533),
                     ('visual', '=~', 'x2', 0.49794051, 0.077454782),
                     ('visual', '=~', 'x3', 0.65615609, 0.074421226),
                     ('textual', '=~', 'x4', 0.98969345, 0.056636718),
                     ('textual', '=~', 'x5', 1.1016047, 0.062675756),
                     ('textual', '=~', 'x6', 0.91660098, 0.053658494),
                     ('speed', '=~', 'x7', 0.61947543, 0.069582577),
                     ('speed', '=~', 'x8', 0.7309488, 0.065909316),
                     ('speed', '=~', 'x9', 0.66998011, 0.065016973),
                     ('x1', '~~', 'x1', 0.54905342, 0.11360082), ('x2', '~~', 'x2', 1.1338363, 0.10172317),
                     ('x3', '~~', 'x3', 0.84432465, 0.090623182),
                     ('x4', '~~', 'x4', 0.37117286, 0.047717774), ('x5', '~~', 'x5', 0.446255, 0.058392762),
                     ('x6', '~~', 'x6', 0.35620262, 0.043034963),
                     ('x7', '~~', 'x7', 0.79939004, 0.081381507),
                     ('x8', '~~', 'x8', 0.48769741, 0.074193992),
                     ('x9', '~~', 'x9', 0.56613135, 0.070736896), ('visual', '~~', 'visual', 1, 0),
                     ('textual', '~~', 'textual', 1, 0), ('speed', '~~', 'speed', 1, 0),
                     ('visual', '~~', 'textual', 0.4585098, 0.063779296),
                     ('visual', '~~', 'speed', 0.47053468, 0.072826632),
                     ('textual', '~~', 'speed', 0.28298556, 0.068729222)],
              'ss': [('visual', '=~', 'x1', 0.77188072, 0.054972656),
                     ('visual', '=~', 'x2', 0.42360184, 0.059619065),
                     ('visual', '=~', 'x3', 0.58113226, 0.055139267),
                     ('textual', '=~', 'x4', 0.85158247, 0.022543057),
                     ('textual', '=~', 'x5', 0.85506568, 0.022341211),
                     ('textual', '=~', 'x6', 0.83801034, 0.023355139),
                     ('speed', '=~', 'x7', 0.56951615, 0.053154766),
                     ('speed', '=~', 'x8', 0.72304446, 0.050530471),
                     ('speed', '=~', 'x9', 0.66500955, 0.051094248),
                     ('x1', '~~', 'x1', 0.40420016, 0.084864666),
                     ('x2', '~~', 'x2', 0.82056148, 0.050509492),
                     ('x3', '~~', 'x3', 0.66228529, 0.064086414),
                     ('x4', '~~', 'x4', 0.27480729, 0.038394544),
                     ('x5', '~~', 'x5', 0.26886268, 0.038206406),
                     ('x6', '~~', 'x6', 0.29773867, 0.039143695),
                     ('x7', '~~', 'x7', 0.67565135, 0.060544997),
                     ('x8', '~~', 'x8', 0.47720671, 0.073071555),
                     ('x9', '~~', 'x9', 0.55776229, 0.067956327), ('visual', '~~', 'visual', 1, 0),
                     ('textual', '~~', 'textual', 1, 0), ('speed', '~~', 'speed', 1, 0),
                     ('visual', '~~', 'textual', 0.4585098, 0.063779296),
                     ('visual', '~~', 'speed', 0.47053468, 0.072826632),
                     ('textual', '~~', 'speed', 0.28298556, 0.068729222)],
              'sl': [('visual', '=~', 'x1', 0.89962031, 0.080846533),
                     ('visual', '=~', 'x2', 0.49794051, 0.077454782),
                     ('visual', '=~', 'x3', 0.65615609, 0.074421226),
                     ('textual', '=~', 'x4', 0.98969345, 0.056636718),
                     ('textual', '=~', 'x5', 1.1016047, 0.062675756),
                     ('textual', '=~', 'x6', 0.91660098, 0.053658494),
                     ('speed', '=~', 'x7', 0.61947543, 0.069582577),
                     ('speed', '=~', 'x8', 0.7309488, 0.065909316),
                     ('speed', '=~', 'x9', 0.66998011, 0.065016973),
                     ('x1', '~~', 'x1', 0.54905342, 0.11360082), ('x2', '~~', 'x2', 1.1338363, 0.10172317),
                     ('x3', '~~', 'x3', 0.84432465, 0.090623182),
                     ('x4', '~~', 'x4', 0.37117286, 0.047717774), ('x5', '~~', 'x5', 0.446255, 0.058392762),
                     ('x6', '~~', 'x6', 0.35620262, 0.043034963),
                     ('x7', '~~', 'x7', 0.79939004, 0.081381507),
                     ('x8', '~~', 'x8', 0.48769741, 0.074193992),
                     ('x9', '~~', 'x9', 0.56613135, 0.070736896), ('visual', '~~', 'visual', 1, 0),
                     ('textual', '~~', 'textual', 1, 0), ('speed', '~~', 'speed', 1, 0),
                     ('visual', '~~', 'textual', 0.4585098, 0.063779296),
                     ('visual', '~~', 'speed', 0.47053468, 0.072826632),
                     ('textual', '~~', 'speed', 0.28298556, 0.068729222)],
              'fm': {'npar': 21,
                     'fmin': 0.14170352,
                     'chisq': 85.305522,
                     'df': 24,
                     'pvalue': 8.5025531e-09,
                     'baseline.chisq': 918.85159,
                     'baseline.df': 36,
                     'baseline.pvalue': 0,
                     'cfi': 0.93055965,
                     'tli': 0.89583948,
                     'nnfi': 0.89583948,
                     'rfi': 0.86074108,
                     'nfi': 0.90716072,
                     'pnfi': 0.60477381,
                     'ifi': 0.93149085,
                     'rni': 0.93055965,
                     'logl': -3737.7449,
                     'unrestricted.logl': -3695.0922,
                     'aic': 7517.4899,
                     'bic': 7595.3392,
                     'ntotal': 301,
                     'bic2': 7528.7391,
                     'rmsea': 0.092121485,
                     'rmsea.ci.lower': 0.07141849,
                     'rmsea.ci.upper': 0.11367802,
                     'rmsea.pvalue': 0.00066123678,
                     'rmsea.notclose.pvalue': 0.8395529,
                     'rmr': 0.082184407,
                     'rmr_nomean': 0.082184407,
                     'srmr': 0.065205098,
                     'srmr_bentler': 0.065205098,
                     'srmr_bentler_nomean': 0.065205098,
                     'crmr': 0.072901517,
                     'crmr_nomean': 0.072901517,
                     'cn_05': 129.4902,
                     'cn_01': 152.65403,
                     'gfi': 0.94333203,
                     'agfi': 0.89374756,
                     'pgfi': 0.50311042,
                     'mfi': 0.90317729,
                     'ecvi': 0.42294193},
              'mi': [('visual', '=~', 'x9', 36.410931, 0.51909887, 0.51909887, 0.5152477),
                     ('x7', '~~', 'x8', 34.144881, 0.53644257, 0.53644257, 0.85914931),
                     ('visual', '=~', 'x7', 18.630852, -0.37951785, -0.37951785, -0.3489106),
                     ('x8', '~~', 'x9', 14.946182, -0.42309181, -0.42309181, -0.80519449),
                     ('textual', '=~', 'x3', 9.1508681, -0.26883736, -0.26883736, -0.23809893),
                     ('x2', '~~', 'x7', 8.9180501, -0.18272538, -0.18272538, -0.19193065),
                     ('textual', '=~', 'x1', 8.9027135, 0.3467198, 0.3467198, 0.29748809),
                     ('x2', '~~', 'x3', 8.5318209, 0.21823904, 0.21823904, 0.22305015)],
              'n_mi': 54,
              'r2': {'x1': 0.59579984,
                     'x2': 0.17943852,
                     'x3': 0.33771471,
                     'x4': 0.72519271,
                     'x5': 0.73113732,
                     'x6': 0.70226133,
                     'x7': 0.32434865,
                     'x8': 0.52279329,
                     'x9': 0.44223771},
              'fs': [[-0.90891107, -0.13897739, 0.099288953], [0.055044315, -1.0232705, 1.0097161],
                     [-0.84635334, -1.8917845, -1.3569137]]},
 'hs_orth': {'nobs': 301,
             'pe': [('visual', '=~', 'x1', 1, 0), ('visual', '=~', 'x2', 0.77783095, 0.14061495),
                    ('visual', '=~', 'x3', 1.1072553, 0.21403452), ('textual', '=~', 'x4', 1, 0),
                    ('textual', '=~', 'x5', 1.1328937, 0.067010511),
                    ('textual', '=~', 'x6', 0.92418272, 0.056383126), ('speed', '=~', 'x7', 1, 0),
                    ('speed', '=~', 'x8', 1.2250737, 0.18964293),
                    ('speed', '=~', 'x9', 0.85440607, 0.12126595),
                    ('x1', '~~', 'x1', 0.83464332, 0.11814673), ('x2', '~~', 'x2', 1.0649173, 0.10464423),
                    ('x3', '~~', 'x3', 0.63276851, 0.12916767), ('x4', '~~', 'x4', 0.38168326, 0.048904431),
                    ('x5', '~~', 'x5', 0.41614846, 0.059125263),
                    ('x6', '~~', 'x6', 0.36873825, 0.044068273), ('x7', '~~', 'x7', 0.74623092, 0.08626732),
                    ('x8', '~~', 'x8', 0.36626812, 0.096539513),
                    ('x9', '~~', 'x9', 0.69605649, 0.072203794),
                    ('visual', '~~', 'visual', 0.52372676, 0.13023585),
                    ('textual', '~~', 'textual', 0.96898108, 0.11214822),
                    ('speed', '~~', 'speed', 0.43690855, 0.096659365), ('visual', '~~', 'textual', 0, 0),
                    ('visual', '~~', 'speed', 0, 0), ('textual', '~~', 'speed', 0, 0)],
             'ss': [('visual', '=~', 'x1', 0.62093098, 0.06732704),
                    ('visual', '=~', 'x2', 0.47887006, 0.062636245),
                    ('visual', '=~', 'x3', 0.70968895, 0.071424104),
                    ('textual', '=~', 'x4', 0.84700102, 0.023178664),
                    ('textual', '=~', 'x5', 0.86560716, 0.022200691),
                    ('textual', '=~', 'x6', 0.83173478, 0.024038275),
                    ('speed', '=~', 'x7', 0.6076833, 0.055958552),
                    ('speed', '=~', 'x8', 0.80100581, 0.059758494),
                    ('speed', '=~', 'x9', 0.56056467, 0.05569874),
                    ('x1', '~~', 'x1', 0.61444472, 0.08361089), ('x2', '~~', 'x2', 0.77068346, 0.059989245),
                    ('x3', '~~', 'x3', 0.49634159, 0.1013778), ('x4', '~~', 'x4', 0.28258928, 0.039264702),
                    ('x5', '~~', 'x5', 0.25072424, 0.038434155),
                    ('x6', '~~', 'x6', 0.30821725, 0.039986938),
                    ('x7', '~~', 'x7', 0.63072101, 0.068010155),
                    ('x8', '~~', 'x8', 0.35838969, 0.095733803),
                    ('x9', '~~', 'x9', 0.68576725, 0.062445491), ('visual', '~~', 'visual', 1, 0),
                    ('textual', '~~', 'textual', 1, 0), ('speed', '~~', 'speed', 1, 0),
                    ('visual', '~~', 'textual', 0, 0), ('visual', '~~', 'speed', 0, 0),
                    ('textual', '~~', 'speed', 0, 0)],
             'sl': [('visual', '=~', 'x1', 0.72368968, 0.089980452),
                    ('visual', '=~', 'x2', 0.56290823, 0.082211976),
                    ('visual', '=~', 'x3', 0.80130921, 0.092892445),
                    ('textual', '=~', 'x4', 0.98436837, 0.056964561),
                    ('textual', '=~', 'x5', 1.1151848, 0.062608428),
                    ('textual', '=~', 'x6', 0.90973623, 0.053977314),
                    ('speed', '=~', 'x7', 0.66099058, 0.073117051),
                    ('speed', '=~', 'x8', 0.80976215, 0.074293626),
                    ('speed', '=~', 'x9', 0.56475437, 0.066372941),
                    ('x1', '~~', 'x1', 0.83464332, 0.11814673), ('x2', '~~', 'x2', 1.0649173, 0.10464423),
                    ('x3', '~~', 'x3', 0.63276851, 0.12916767), ('x4', '~~', 'x4', 0.38168326, 0.048904431),
                    ('x5', '~~', 'x5', 0.41614846, 0.059125263),
                    ('x6', '~~', 'x6', 0.36873825, 0.044068273), ('x7', '~~', 'x7', 0.74623092, 0.08626732),
                    ('x8', '~~', 'x8', 0.36626812, 0.096539513),
                    ('x9', '~~', 'x9', 0.69605649, 0.072203794), ('visual', '~~', 'visual', 1, 0),
                    ('textual', '~~', 'textual', 1, 0), ('speed', '~~', 'speed', 1, 0),
                    ('visual', '~~', 'textual', 0, 0), ('visual', '~~', 'speed', 0, 0),
                    ('textual', '~~', 'speed', 0, 0)],
             'fm': {'npar': 18,
                    'fmin': 0.2550284,
                    'chisq': 153.5271,
                    'df': 27,
                    'pvalue': 0,
                    'baseline.chisq': 918.85159,
                    'baseline.df': 36,
                    'baseline.pvalue': 0,
                    'cfi': 0.85668362,
                    'tli': 0.80891149,
                    'nnfi': 0.80891149,
                    'rfi': 0.77721887,
                    'nfi': 0.83291415,
                    'pnfi': 0.62468561,
                    'ifi': 0.85812987,
                    'rni': 0.85668362,
                    'logl': -3771.8557,
                    'unrestricted.logl': -3695.0922,
                    'aic': 7579.7114,
                    'bic': 7646.4394,
                    'ntotal': 301,
                    'bic2': 7589.3537,
                    'rmsea': 0.12477473,
                    'rmsea.ci.lower': 0.10598639,
                    'rmsea.ci.upper': 0.14432341,
                    'rmsea.pvalue': 2.3379521e-10,
                    'rmsea.notclose.pvalue': 0.99993411,
                    'rmr': 0.20268531,
                    'rmr_nomean': 0.20268531,
                    'srmr': 0.1607612,
                    'srmr_bentler': 0.1607612,
                    'srmr_bentler_nomean': 0.1607612,
                    'crmr': 0.17973648,
                    'crmr_nomean': 0.17973648,
                    'cn_05': 79.644715,
                    'cn_01': 93.073945,
                    'gfi': 0.90117777,
                    'agfi': 0.83529628,
                    'pgfi': 0.54070666,
                    'mfi': 0.81044005,
                    'ecvi': 0.62965813},
             'mi': [('visual', '=~', 'x9', 40.044251, 0.55166736, 0.39923598, 0.3962742),
                    ('textual', '=~', 'x1', 31.474898, 0.35951068, 0.35389094, 0.30364099),
                    ('visual', '~~', 'textual', 26.551871, 0.27671951, 0.3884452, 0.3884452),
                    ('visual', '~~', 'speed', 22.633366, 0.18782227, 0.39264442, 0.39264442),
                    ('x1', '~~', 'x9', 14.396225, 0.20030371, 0.20030371, 0.26279451),
                    ('textual', '~~', 'speed', 12.151831, 0.16154796, 0.2482839, 0.2482839),
                    ('speed', '=~', 'x1', 10.503701, 0.33861473, 0.22382115, 0.19204016),
                    ('textual', '=~', 'x9', 10.297982, 0.17749284, 0.17471834, 0.17342217)],
             'n_mi': 48,
             'r2': {'x1': 0.38555528,
                    'x2': 0.22931654,
                    'x3': 0.50365841,
                    'x4': 0.71741072,
                    'x5': 0.74927576,
                    'x6': 0.69178275,
                    'x7': 0.36927899,
                    'x8': 0.64161031,
                    'x9': 0.31423275},
             'fs': [[-0.71041571, -0.035850637, 0.10168762], [-0.063288066, -1.0558063, 0.56961737],
                    [-0.31909546, -1.8619841, -0.89536677]]},
 'hs_second': {'nobs': 301,
               'pe': [('visual', '=~', 'x1', 1, 0), ('visual', '=~', 'x2', 0.55350013, 0.099665279),
                      ('visual', '=~', 'x3', 0.72937007, 0.1091098), ('textual', '=~', 'x4', 1, 0),
                      ('textual', '=~', 'x5', 1.1130762, 0.065420048),
                      ('textual', '=~', 'x6', 0.92614596, 0.055448803), ('speed', '=~', 'x7', 1, 0),
                      ('speed', '=~', 'x8', 1.1799516, 0.16498686),
                      ('speed', '=~', 'x9', 1.0815325, 0.15116792), ('g', '=~', 'visual', 1, 0),
                      ('g', '=~', 'textual', 0.66162704, 0.1729088),
                      ('g', '=~', 'speed', 0.42498903, 0.11799938),
                      ('x1', '~~', 'x1', 0.54905483, 0.11360094), ('x2', '~~', 'x2', 1.1338423, 0.10172363),
                      ('x3', '~~', 'x3', 0.8443257, 0.09062328), ('x4', '~~', 'x4', 0.37117265, 0.04771778),
                      ('x5', '~~', 'x5', 0.44625544, 0.058392778),
                      ('x6', '~~', 'x6', 0.35620262, 0.043034957),
                      ('x7', '~~', 'x7', 0.79939286, 0.081381608),
                      ('x8', '~~', 'x8', 0.48769768, 0.074194097),
                      ('x9', '~~', 'x9', 0.56613069, 0.070736998),
                      ('visual', '~~', 'visual', 0.19230046, 0.17040685),
                      ('textual', '~~', 'textual', 0.70939413, 0.10706733),
                      ('speed', '~~', 'speed', 0.27230415, 0.068870189),
                      ('g', '~~', 'g', 0.61701464, 0.1829885)],
               'ss': [('visual', '=~', 'x1', 0.77188001, 0.054972766),
                      ('visual', '=~', 'x2', 0.42360019, 0.059619164),
                      ('visual', '=~', 'x3', 0.58113166, 0.055139344),
                      ('textual', '=~', 'x4', 0.85158246, 0.022543071),
                      ('textual', '=~', 'x5', 0.8550654, 0.022341242),
                      ('textual', '=~', 'x6', 0.83801016, 0.023355163),
                      ('speed', '=~', 'x7', 0.5695139, 0.053154909),
                      ('speed', '=~', 'x8', 0.723044, 0.050530607),
                      ('speed', '=~', 'x9', 0.66500974, 0.051094358),
                      ('g', '=~', 'visual', 0.87315011, 0.11466395),
                      ('g', '=~', 'textual', 0.52512225, 0.079265025),
                      ('g', '=~', 'speed', 0.53889374, 0.085186418),
                      ('x1', '~~', 'x1', 0.40420126, 0.084864758),
                      ('x2', '~~', 'x2', 0.82056288, 0.050509379),
                      ('x3', '~~', 'x3', 0.66228599, 0.064086437),
                      ('x4', '~~', 'x4', 0.27480731, 0.038394569),
                      ('x5', '~~', 'x5', 0.26886316, 0.038206446),
                      ('x6', '~~', 'x6', 0.29773898, 0.039143728),
                      ('x7', '~~', 'x7', 0.67565392, 0.060544918),
                      ('x8', '~~', 'x8', 0.47720737, 0.073071705),
                      ('x9', '~~', 'x9', 0.55776205, 0.067956491),
                      ('visual', '~~', 'visual', 0.23760889, 0.20023768),
                      ('textual', '~~', 'textual', 0.72424662, 0.083247661),
                      ('speed', '~~', 'speed', 0.70959353, 0.091812857), ('g', '~~', 'g', 1, 0)],
               'sl': [('visual', '=~', 'x1', 0.89961942, 0.08084662),
                      ('visual', '=~', 'x2', 0.49793947, 0.077454979),
                      ('visual', '=~', 'x3', 0.65615548, 0.074421289),
                      ('textual', '=~', 'x4', 0.98969313, 0.056636708),
                      ('textual', '=~', 'x5', 1.1016038, 0.062675748),
                      ('textual', '=~', 'x6', 0.91660029, 0.053658477),
                      ('speed', '=~', 'x7', 0.61947289, 0.069582634),
                      ('speed', '=~', 'x8', 0.73094804, 0.065909387),
                      ('speed', '=~', 'x9', 0.66998006, 0.065017041),
                      ('g', '=~', 'visual', 0.87315011, 0.11466395),
                      ('g', '=~', 'textual', 0.52512225, 0.079265025),
                      ('g', '=~', 'speed', 0.53889374, 0.085186418),
                      ('x1', '~~', 'x1', 0.54905483, 0.11360094), ('x2', '~~', 'x2', 1.1338423, 0.10172363),
                      ('x3', '~~', 'x3', 0.8443257, 0.09062328), ('x4', '~~', 'x4', 0.37117265, 0.04771778),
                      ('x5', '~~', 'x5', 0.44625544, 0.058392778),
                      ('x6', '~~', 'x6', 0.35620262, 0.043034957),
                      ('x7', '~~', 'x7', 0.79939286, 0.081381608),
                      ('x8', '~~', 'x8', 0.48769768, 0.074194097),
                      ('x9', '~~', 'x9', 0.56613069, 0.070736998),
                      ('visual', '~~', 'visual', 0.23760889, 0.20023768),
                      ('textual', '~~', 'textual', 0.72424662, 0.083247661),
                      ('speed', '~~', 'speed', 0.70959353, 0.091812857), ('g', '~~', 'g', 1, 0)],
               'fm': {'npar': 21,
                      'fmin': 0.14170352,
                      'chisq': 85.305522,
                      'df': 24,
                      'pvalue': 8.5025531e-09,
                      'baseline.chisq': 918.85159,
                      'baseline.df': 36,
                      'baseline.pvalue': 0,
                      'cfi': 0.93055965,
                      'tli': 0.89583948,
                      'nnfi': 0.89583948,
                      'rfi': 0.86074108,
                      'nfi': 0.90716072,
                      'pnfi': 0.60477381,
                      'ifi': 0.93149085,
                      'rni': 0.93055965,
                      'logl': -3737.7449,
                      'unrestricted.logl': -3695.0922,
                      'aic': 7517.4899,
                      'bic': 7595.3392,
                      'ntotal': 301,
                      'bic2': 7528.7391,
                      'rmsea': 0.092121485,
                      'rmsea.ci.lower': 0.07141849,
                      'rmsea.ci.upper': 0.11367802,
                      'rmsea.pvalue': 0.00066123678,
                      'rmsea.notclose.pvalue': 0.8395529,
                      'rmr': 0.08218431,
                      'rmr_nomean': 0.08218431,
                      'srmr': 0.065205028,
                      'srmr_bentler': 0.065205028,
                      'srmr_bentler_nomean': 0.065205028,
                      'crmr': 0.072901432,
                      'crmr_nomean': 0.072901432,
                      'cn_05': 129.4902,
                      'cn_01': 152.65403,
                      'gfi': 0.94333204,
                      'agfi': 0.89374758,
                      'pgfi': 0.50311042,
                      'mfi': 0.90317729,
                      'ecvi': 0.42294193},
               'mi': [('visual', '=~', 'x9', 36.410982, 0.57702276, 0.51910088, 0.51524987),
                      ('x7', '~~', 'x8', 34.145279, 0.53644426, 0.53644426, 0.85915025),
                      ('g', '=~', 'x9', 34.14506, 0.76740042, 0.60279517, 0.59832327),
                      ('visual', '=~', 'x7', 18.630546, -0.42186208, -0.37951532, -0.34890832),
                      ('x8', '~~', 'x9', 14.946502, -0.42309792, -0.42309792, -0.80520635),
                      ('g', '=~', 'x7', 14.946244, -0.51743622, -0.4064476, -0.37366858),
                      ('textual', '=~', 'x3', 9.1509308, -0.27163878, -0.26883904, -0.23810039),
                      ('x2', '~~', 'x7', 8.9180021, -0.18272552, -0.18272552, -0.19192994)],
               'n_mi': 63,
               'r2': {'x1': 0.59579874,
                      'x2': 0.17943712,
                      'x3': 0.33771401,
                      'x4': 0.72519269,
                      'x5': 0.73113684,
                      'x6': 0.70226102,
                      'x7': 0.32434608,
                      'x8': 0.52279263,
                      'x9': 0.44223795,
                      'visual': 0.76239111,
                      'textual': 0.27575338,
                      'speed': 0.29040647},
               'fs': [[-0.81767407, -0.13754584, 0.061507657, -0.52884989],
                      [0.049519463, -1.0127242, 0.62549401, 0.035697635],
                      [-0.76139766, -1.8722867, -0.84057146, -0.86622577]]},
 'pd': {'nobs': 75,
        'pe': [('ind60', '=~', 'x1', 1, 0, None, None, 1, 1),
               ('ind60', '=~', 'x2', 2.1803677, 0.13850928, 15.741673, 0, 1.9088945, 2.4518409),
               ('ind60', '=~', 'x3', 1.8185113, 0.15195812, 11.967187, 0, 1.5206789, 2.1163438),
               ('dem60', '=~', 'y1', 1, 0, None, None, 1, 1),
               ('dem60', '=~', 'y2', 1.2567465, 0.18243963, 6.8885611, 5.6359362e-12, 0.8991714, 1.6143216),
               ('dem60', '=~', 'y3', 1.0577168, 0.15138317, 6.987017, 2.8079761e-12, 0.76101121, 1.3544223),
               ('dem60', '=~', 'y4', 1.2647865, 0.14500622, 8.7222918, 0, 0.98057957, 1.5489935),
               ('dem65', '=~', 'y5', 1, 0, None, None, 1, 1),
               ('dem65', '=~', 'y6', 1.1856963, 0.16881042, 7.0238334, 2.1587176e-12, 0.85483395,
                1.5165587),
               ('dem65', '=~', 'y7', 1.2795122, 0.15990163, 8.001871, 1.3322676e-15, 0.96611075, 1.5929136),
               ('dem65', '=~', 'y8', 1.265947, 0.15811113, 8.0066912, 1.110223e-15, 0.95605486, 1.5758391),
               ('dem60', '~', 'ind60', 1.4830005, 0.39914861, 3.7154095, 0.00020287485, 0.70068364,
                2.2653174),
               ('dem65', '~', 'ind60', 0.57233619, 0.22131379, 2.5860846, 0.0097073094, 0.13856913,
                1.0061033),
               ('dem65', '~', 'dem60', 0.83734481, 0.098350958, 8.513845, 0, 0.64458048, 1.0301091),
               ('y1', '~~', 'y5', 0.62367107, 0.35832023, 1.7405411, 0.081764054, -0.078623667, 1.3259658),
               ('y2', '~~', 'y4', 1.3131126, 0.70198327, 1.8705753, 0.061403968, -0.062749347, 2.6889745),
               ('y2', '~~', 'y6', 2.1528613, 0.73377593, 2.9339491, 0.0033467905, 0.71468686, 3.5910357),
               ('y3', '~~', 'y7', 0.79496028, 0.60769805, 1.3081501, 0.1908224, -0.39610601, 1.9860266),
               ('y4', '~~', 'y8', 0.34822604, 0.44224006, 0.78741405, 0.43103953, -0.51854856, 1.2150006),
               ('y6', '~~', 'y8', 1.3561671, 0.56828609, 2.3864162, 0.017013485, 0.24234685, 2.4699874),
               ('x1', '~~', 'x1', 0.081549345, 0.019489739, 4.1842195, 2.8614756e-05, 0.043350159,
                0.11974853),
               ('x2', '~~', 'x2', 0.11980648, 0.06972064, 1.7183789, 0.085727525, -0.016843466, 0.25645642),
               ('x3', '~~', 'x3', 0.46670258, 0.090156495, 5.176583, 2.2598656e-07, 0.28999909, 0.64340606),
               ('y1', '~~', 'y1', 1.8913955, 0.44442379, 4.2558377, 2.0826778e-05, 1.0203409, 2.7624501),
               ('y2', '~~', 'y2', 7.3728685, 1.3738927, 5.3664079, 8.0320168e-08, 4.6800884, 10.065649),
               ('y3', '~~', 'y3', 5.0674621, 0.95172708, 5.3244908, 1.0123622e-07, 3.2021113, 6.9328129),
               ('y4', '~~', 'y4', 3.1479048, 0.73878412, 4.2609264, 2.0358123e-05, 1.6999145, 4.5958951),
               ('y5', '~~', 'y5', 2.3509705, 0.48023861, 4.8954217, 9.8095166e-07, 1.4097201, 3.2922208),
               ('y6', '~~', 'y6', 4.9539678, 0.91424676, 5.4186331, 6.0056423e-08, 3.162077, 6.7458585),
               ('y7', '~~', 'y7', 3.4313739, 0.7128434, 4.8136434, 1.482032e-06, 2.0342265, 4.8285213),
               ('y8', '~~', 'y8', 3.254085, 0.6946042, 4.6848047, 2.8022699e-06, 1.8926858, 4.6154842),
               ('ind60', '~~', 'ind60', 0.44843715, 0.086691709, 5.1727801, 2.3063635e-07, 0.27852452,
                0.61834978),
               ('dem60', '~~', 'dem60', 3.9560331, 0.92118471, 4.2945058, 1.7508287e-05, 2.1505443,
                5.761522),
               ('dem65', '~~', 'dem65', 0.17248133, 0.21480459, 0.80296852, 0.42199293, -0.24852794,
                0.59349059)],
        'ss': [('ind60', '=~', 'x1', 0.91985292, 0.022993492),
               ('ind60', '=~', 'x2', 0.97303256, 0.016461262),
               ('ind60', '=~', 'x3', 0.87213856, 0.031057882),
               ('dem60', '=~', 'y1', 0.85042586, 0.04210087),
               ('dem60', '=~', 'y2', 0.71712207, 0.064276168),
               ('dem60', '=~', 'y3', 0.72234963, 0.063145916),
               ('dem60', '=~', 'y4', 0.84570951, 0.043453591),
               ('dem65', '=~', 'y5', 0.80801752, 0.047962562),
               ('dem65', '=~', 'y6', 0.74600706, 0.057721532),
               ('dem65', '=~', 'y7', 0.82367343, 0.044784276),
               ('dem65', '=~', 'y8', 0.82784127, 0.044803533),
               ('dem60', '~', 'ind60', 0.44671298, 0.10334303),
               ('dem65', '~', 'ind60', 0.18225933, 0.070446669),
               ('dem65', '~', 'dem60', 0.88522897, 0.050861549), ('y1', '~~', 'y5', 0.29576095, 0.13969844),
               ('y2', '~~', 'y4', 0.27256678, 0.12035125), ('y2', '~~', 'y6', 0.35622239, 0.096545404),
               ('y3', '~~', 'y7', 0.19064093, 0.13315379), ('y4', '~~', 'y8', 0.10880178, 0.13076853),
               ('y6', '~~', 'y8', 0.33777086, 0.10971929), ('x1', '~~', 'x1', 0.15387061, 0.042301261),
               ('x2', '~~', 'x2', 0.053207637, 0.032034689), ('x3', '~~', 'x3', 0.23937433, 0.054173552),
               ('y1', '~~', 'y1', 0.27677586, 0.071607339), ('y2', '~~', 'y2', 0.48573594, 0.092187719),
               ('y3', '~~', 'y3', 0.47821102, 0.091226859), ('y4', '~~', 'y4', 0.28477542, 0.073498229),
               ('y5', '~~', 'y5', 0.34710769, 0.07750918), ('y6', '~~', 'y6', 0.44347346, 0.08612134),
               ('y7', '~~', 'y7', 0.32156208, 0.073775234), ('y8', '~~', 'y8', 0.31467883, 0.074180432),
               ('ind60', '~~', 'ind60', 1, 0), ('dem60', '~~', 'dem60', 0.80044751, 0.092329338),
               ('dem65', '~~', 'dem65', 0.039004758, 0.048247854)],
        'sl': [('ind60', '=~', 'x1', 0.6696545, 0.064728684), ('ind60', '=~', 'x2', 1.4600931, 0.12780864),
               ('ind60', '=~', 'x3', 1.2177743, 0.12845343), ('dem60', '=~', 'y1', 2.2231232, 0.25136498),
               ('dem60', '=~', 'y2', 2.7939023, 0.40705498), ('dem60', '=~', 'y3', 2.3514347, 0.33807129),
               ('dem60', '=~', 'y4', 2.8117763, 0.3219037), ('dem65', '=~', 'y5', 2.1028691, 0.25591214),
               ('dem65', '=~', 'y6', 2.4933641, 0.34024442), ('dem65', '=~', 'y7', 2.6906466, 0.31725224),
               ('dem65', '=~', 'y8', 2.6621208, 0.31276225),
               ('dem60', '~', 'ind60', 0.44671298, 0.10334303),
               ('dem65', '~', 'ind60', 0.18225933, 0.070446669),
               ('dem65', '~', 'dem60', 0.88522897, 0.050861549), ('y1', '~~', 'y5', 0.62367107, 0.35832023),
               ('y2', '~~', 'y4', 1.3131126, 0.70198327), ('y2', '~~', 'y6', 2.1528613, 0.73377593),
               ('y3', '~~', 'y7', 0.79496028, 0.60769805), ('y4', '~~', 'y8', 0.34822604, 0.44224006),
               ('y6', '~~', 'y8', 1.3561671, 0.56828609), ('x1', '~~', 'x1', 0.081549345, 0.019489739),
               ('x2', '~~', 'x2', 0.11980648, 0.06972064), ('x3', '~~', 'x3', 0.46670258, 0.090156495),
               ('y1', '~~', 'y1', 1.8913955, 0.44442379), ('y2', '~~', 'y2', 7.3728685, 1.3738927),
               ('y3', '~~', 'y3', 5.0674621, 0.95172708), ('y4', '~~', 'y4', 3.1479048, 0.73878412),
               ('y5', '~~', 'y5', 2.3509705, 0.48023861), ('y6', '~~', 'y6', 4.9539678, 0.91424676),
               ('y7', '~~', 'y7', 3.4313739, 0.7128434), ('y8', '~~', 'y8', 3.254085, 0.6946042),
               ('ind60', '~~', 'ind60', 1, 0), ('dem60', '~~', 'dem60', 0.80044751, 0.092329338),
               ('dem65', '~~', 'dem65', 0.039004758, 0.048247854)],
        'fm': {'npar': 31,
               'fmin': 0.25416812,
               'chisq': 38.125218,
               'df': 35,
               'pvalue': 0.32918035,
               'baseline.chisq': 730.65409,
               'baseline.df': 55,
               'baseline.pvalue': 0,
               'cfi': 0.99537453,
               'tli': 0.9927314,
               'nnfi': 0.9927314,
               'rfi': 0.91800353,
               'nfi': 0.94782043,
               'pnfi': 0.60315845,
               'ifi': 0.99550751,
               'rni': 0.99537453,
               'logl': -1547.7909,
               'unrestricted.logl': -1528.7283,
               'aic': 3157.5819,
               'bic': 3229.424,
               'ntotal': 75,
               'bic2': 3131.7202,
               'rmsea': 0.034504483,
               'rmsea.ci.lower': 0,
               'rmsea.ci.upper': 0.092232676,
               'rmsea.pvalue': 0.61110382,
               'rmsea.notclose.pvalue': 0.11358332,
               'rmr': 0.2763848,
               'rmr_nomean': 0.2763848,
               'srmr': 0.044417546,
               'srmr_bentler': 0.044417546,
               'srmr_bentler_nomean': 0.044417546,
               'crmr': 0.048777384,
               'crmr_nomean': 0.048777384,
               'cn_05': 98.970291,
               'cn_01': 113.80343,
               'gfi': 0.92267099,
               'agfi': 0.85417958,
               'pgfi': 0.48929522,
               'mfi': 0.97938076,
               'ecvi': 1.3350029},
        'mi': [('ind60', '=~', 'y4', 4.7961418, 0.86166251, 0.57701618, 0.17355153),
               ('ind60', '=~', 'y5', 4.4563495, 0.83528525, 0.55935252, 0.21492856),
               ('dem65', '=~', 'y4', 4.2604647, 1.4201406, 2.9863699, 0.89822274),
               ('y1', '~~', 'y3', 3.7714874, 0.84874001, 0.84874001, 0.27414999),
               ('x1', '~~', 'y2', 3.0400923, -0.15504127, -0.15504127, -0.19994881),
               ('dem60', '=~', 'y5', 2.6866965, -0.95436597, -2.1216731, -0.81524286),
               ('ind60', '=~', 'y1', 2.2861261, -0.52744034, -0.3532028, -0.13511298),
               ('y7', '~~', 'y8', 2.1927209, 0.6717005, 0.6717005, 0.20101441)],
        'n_mi': 71,
        'r2': {'x1': 0.84612939,
               'x2': 0.94679236,
               'x3': 0.76062567,
               'y1': 0.72322414,
               'y2': 0.51426406,
               'y3': 0.52178898,
               'y4': 0.71522458,
               'y5': 0.65289231,
               'y6': 0.55652654,
               'y7': 0.67843792,
               'y8': 0.68532117,
               'dem60': 0.19955249,
               'dem65': 0.96099524},
        'rescor': [[0, -0.00055107521, -0.0029938171, 0.032611941, -0.080526913, 0.030420863, 0.12113969,
                    0.13549879, -0.051434566, -0.048729838, 0.023730993],
                   [-0.00055107521, -2.220446e-16, 0.0018829291, -0.048251486, -0.061612085, -0.0008589262,
                    0.075282379, 0.068686648, -0.064988376, -0.061025437, -0.0096613727],
                   [-0.0029938171, 0.0018829291, 2.220446e-16, -0.084098518, -0.068554311, -0.056124427,
                    0.060887704, 0.024051645, -0.044282337, -0.063021154, -0.046202226],
                   [0.032611941, -0.048251486, -0.084098518, -3.3306691e-16, -0.0059872661, 0.064250822,
                    -0.026113419, -0.016893576, 0.036300026, -0.0027789483, -0.014310958],
                   [-0.080526913, -0.061612085, -0.068554311, -0.0059872661, 0, -0.067157076, 0.011362581,
                    -0.016780524, 0.022601667, 0.0099642211, 0.031738384],
                   [0.030420863, -0.0008589262, -0.056124427, 0.064250822, -0.067157076, 3.3306691e-16,
                    -0.002308269, 0.012000309, -0.09368775, -5.4347532e-05, -0.048471422],
                   [0.12113969, 0.075282379, 0.060887704, -0.026113419, 0.011362581, -0.002308269,
                    3.3306691e-16, -0.008953765, 0.048920951, 0.0069299433, 0.027733397],
                   [0.13549879, 0.068686648, 0.024051645, -0.016893576, -0.016780524, 0.012000309,
                    -0.008953765, 0, -0.037985861, 0.012492871, -0.039224279],
                   [-0.051434566, -0.064988376, -0.044282337, 0.036300026, 0.022601667, -0.09368775,
                    0.048920951, -0.037985861, -2.220446e-16, -0.0056284406, 0.0096196149],
                   [-0.048729838, -0.061025437, -0.063021154, -0.0027789483, 0.0099642211, -5.4347532e-05,
                    0.0069299433, 0.012492871, -0.0056284406, 2.220446e-16, 0.029977868],
                   [0.023730993, -0.0096613727, -0.046202226, -0.014310958, 0.031738384, -0.048471422,
                    0.027733397, -0.039224279, 0.0096196149, 0.029977868, 0]],
        'fs': [[-0.53623023, -2.5405373, -2.3690165], [0.15111299, -2.3472843, -1.5139097],
               [0.74022884, 2.9262719, 2.9984024]],
        'rel': {'ind60': 0.94368959, 'dem60': 0.84118005, 'dem65': 0.85755404},
        'ave': {'ind60': 0.85880126, 'dem60': 0.59712863, 'dem65': 0.64002111},
        'mardia': {'b1p': 26.471804,
                   'b2p': 134.56719,
                   'skew': 330.89755,
                   'p_skew': 0.034786795,
                   'kurtosis': -2.1591849,
                   'p_kurt': 0.030835827}},
 'pd_med': {'nobs': 75,
            'pe': [('ind60', '=~', 'x1', 1, 0, None, None, 1, 1),
                   ('ind60', '=~', 'x2', 2.1803677, 0.13850928, 15.741673, 0, 1.9088945, 2.4518409),
                   ('ind60', '=~', 'x3', 1.8185113, 0.15195812, 11.967187, 0, 1.5206789, 2.1163438),
                   ('dem60', '=~', 'y1', 1, 0, None, None, 1, 1),
                   ('dem60', '=~', 'y2', 1.2567465, 0.18243963, 6.8885611, 5.6359362e-12, 0.8991714,
                    1.6143216),
                   ('dem60', '=~', 'y3', 1.0577168, 0.15138317, 6.987017, 2.8079761e-12, 0.76101121,
                    1.3544223),
                   ('dem60', '=~', 'y4', 1.2647865, 0.14500622, 8.7222918, 0, 0.98057957, 1.5489935),
                   ('dem65', '=~', 'y5', 1, 0, None, None, 1, 1),
                   ('dem65', '=~', 'y6', 1.1856963, 0.16881042, 7.0238334, 2.1587176e-12, 0.85483395,
                    1.5165587),
                   ('dem65', '=~', 'y7', 1.2795122, 0.15990163, 8.001871, 1.3322676e-15, 0.96611075,
                    1.5929136),
                   ('dem65', '=~', 'y8', 1.265947, 0.15811113, 8.0066912, 1.110223e-15, 0.95605486,
                    1.5758391),
                   ('dem60', '~', 'ind60', 1.4830005, 0.39914861, 3.7154095, 0.00020287485, 0.70068364,
                    2.2653174),
                   ('dem65', '~', 'ind60', 0.57233619, 0.22131379, 2.5860846, 0.0097073094, 0.13856913,
                    1.0061033),
                   ('dem65', '~', 'dem60', 0.83734481, 0.098350958, 8.513845, 0, 0.64458048, 1.0301091),
                   ('y1', '~~', 'y5', 0.62367107, 0.35832023, 1.7405411, 0.081764054, -0.078623667,
                    1.3259658),
                   ('y2', '~~', 'y4', 1.3131126, 0.70198327, 1.8705753, 0.061403968, -0.062749347,
                    2.6889745),
                   ('y2', '~~', 'y6', 2.1528613, 0.73377593, 2.9339491, 0.0033467905, 0.71468686,
                    3.5910357),
                   ('y3', '~~', 'y7', 0.79496028, 0.60769805, 1.3081501, 0.1908224, -0.39610601, 1.9860266),
                   ('y4', '~~', 'y8', 0.34822604, 0.44224006, 0.78741405, 0.43103953, -0.51854856,
                    1.2150006),
                   ('y6', '~~', 'y8', 1.3561671, 0.56828609, 2.3864162, 0.017013485, 0.24234685, 2.4699874),
                   ('x1', '~~', 'x1', 0.081549345, 0.019489739, 4.1842195, 2.8614756e-05, 0.043350159,
                    0.11974853),
                   ('x2', '~~', 'x2', 0.11980648, 0.06972064, 1.7183789, 0.085727525, -0.016843466,
                    0.25645642),
                   ('x3', '~~', 'x3', 0.46670258, 0.090156495, 5.176583, 2.2598656e-07, 0.28999909,
                    0.64340606),
                   ('y1', '~~', 'y1', 1.8913955, 0.44442379, 4.2558377, 2.0826778e-05, 1.0203409,
                    2.7624501),
                   ('y2', '~~', 'y2', 7.3728685, 1.3738927, 5.3664079, 8.0320168e-08, 4.6800884, 10.065649),
                   ('y3', '~~', 'y3', 5.0674621, 0.95172708, 5.3244908, 1.0123622e-07, 3.2021113,
                    6.9328129),
                   ('y4', '~~', 'y4', 3.1479048, 0.73878412, 4.2609264, 2.0358123e-05, 1.6999145,
                    4.5958951),
                   ('y5', '~~', 'y5', 2.3509705, 0.48023861, 4.8954217, 9.8095166e-07, 1.4097201,
                    3.2922208),
                   ('y6', '~~', 'y6', 4.9539678, 0.91424676, 5.4186331, 6.0056423e-08, 3.162077, 6.7458585),
                   ('y7', '~~', 'y7', 3.4313739, 0.7128434, 4.8136434, 1.482032e-06, 2.0342265, 4.8285213),
                   ('y8', '~~', 'y8', 3.254085, 0.6946042, 4.6848047, 2.8022699e-06, 1.8926858, 4.6154842),
                   ('ind60', '~~', 'ind60', 0.44843715, 0.086691709, 5.1727801, 2.3063635e-07, 0.27852452,
                    0.61834978),
                   ('dem60', '~~', 'dem60', 3.9560331, 0.92118471, 4.2945058, 1.7508287e-05, 2.1505443,
                    5.761522),
                   ('dem65', '~~', 'dem65', 0.17248133, 0.21480459, 0.80296852, 0.42199293, -0.24852794,
                    0.59349059),
                   ('ind', ':=', 'a*b', 1.2417828, 0.35542235, 3.4938231, 0.00047615646, 0.5451678,
                    1.9383978),
                   ('total', ':=', 'c+a*b', 1.814119, 0.37358842, 4.8559295, 1.1982334e-06, 1.0818992,
                    2.5463388)],
            'ss': [('ind60', '=~', 'x1', 0.91985292, 0.022993492),
                   ('ind60', '=~', 'x2', 0.97303256, 0.016461262),
                   ('ind60', '=~', 'x3', 0.87213856, 0.031057882),
                   ('dem60', '=~', 'y1', 0.85042586, 0.04210087),
                   ('dem60', '=~', 'y2', 0.71712207, 0.064276168),
                   ('dem60', '=~', 'y3', 0.72234963, 0.063145916),
                   ('dem60', '=~', 'y4', 0.84570951, 0.043453591),
                   ('dem65', '=~', 'y5', 0.80801752, 0.047962562),
                   ('dem65', '=~', 'y6', 0.74600706, 0.057721532),
                   ('dem65', '=~', 'y7', 0.82367343, 0.044784276),
                   ('dem65', '=~', 'y8', 0.82784127, 0.044803533),
                   ('dem60', '~', 'ind60', 0.44671298, 0.10334303),
                   ('dem65', '~', 'ind60', 0.18225933, 0.070446669),
                   ('dem65', '~', 'dem60', 0.88522897, 0.050861549),
                   ('y1', '~~', 'y5', 0.29576095, 0.13969844), ('y2', '~~', 'y4', 0.27256678, 0.12035125),
                   ('y2', '~~', 'y6', 0.35622239, 0.096545404), ('y3', '~~', 'y7', 0.19064093, 0.13315379),
                   ('y4', '~~', 'y8', 0.10880178, 0.13076853), ('y6', '~~', 'y8', 0.33777086, 0.10971929),
                   ('x1', '~~', 'x1', 0.15387061, 0.042301261),
                   ('x2', '~~', 'x2', 0.053207637, 0.032034689),
                   ('x3', '~~', 'x3', 0.23937433, 0.054173552), ('y1', '~~', 'y1', 0.27677586, 0.071607339),
                   ('y2', '~~', 'y2', 0.48573594, 0.092187719), ('y3', '~~', 'y3', 0.47821102, 0.091226859),
                   ('y4', '~~', 'y4', 0.28477542, 0.073498229), ('y5', '~~', 'y5', 0.34710769, 0.07750918),
                   ('y6', '~~', 'y6', 0.44347346, 0.08612134), ('y7', '~~', 'y7', 0.32156208, 0.073775234),
                   ('y8', '~~', 'y8', 0.31467883, 0.074180432), ('ind60', '~~', 'ind60', 1, 0),
                   ('dem60', '~~', 'dem60', 0.80044751, 0.092329338),
                   ('dem65', '~~', 'dem65', 0.039004758, 0.048247854),
                   ('ind', ':=', 'a*b', 0.39544327, 0.091879852),
                   ('total', ':=', 'c+a*b', 0.5777026, 0.088078875)],
            'sl': [('ind60', '=~', 'x1', 0.6696545, 0.064728684),
                   ('ind60', '=~', 'x2', 1.4600931, 0.12780864),
                   ('ind60', '=~', 'x3', 1.2177743, 0.12845343),
                   ('dem60', '=~', 'y1', 2.2231232, 0.25136498),
                   ('dem60', '=~', 'y2', 2.7939023, 0.40705498),
                   ('dem60', '=~', 'y3', 2.3514347, 0.33807129),
                   ('dem60', '=~', 'y4', 2.8117763, 0.3219037),
                   ('dem65', '=~', 'y5', 2.1028691, 0.25591214),
                   ('dem65', '=~', 'y6', 2.4933641, 0.34024442),
                   ('dem65', '=~', 'y7', 2.6906466, 0.31725224),
                   ('dem65', '=~', 'y8', 2.6621208, 0.31276225),
                   ('dem60', '~', 'ind60', 0.44671298, 0.10334303),
                   ('dem65', '~', 'ind60', 0.18225933, 0.070446669),
                   ('dem65', '~', 'dem60', 0.88522897, 0.050861549),
                   ('y1', '~~', 'y5', 0.62367107, 0.35832023), ('y2', '~~', 'y4', 1.3131126, 0.70198327),
                   ('y2', '~~', 'y6', 2.1528613, 0.73377593), ('y3', '~~', 'y7', 0.79496028, 0.60769805),
                   ('y4', '~~', 'y8', 0.34822604, 0.44224006), ('y6', '~~', 'y8', 1.3561671, 0.56828609),
                   ('x1', '~~', 'x1', 0.081549345, 0.019489739), ('x2', '~~', 'x2', 0.11980648, 0.06972064),
                   ('x3', '~~', 'x3', 0.46670258, 0.090156495), ('y1', '~~', 'y1', 1.8913955, 0.44442379),
                   ('y2', '~~', 'y2', 7.3728685, 1.3738927), ('y3', '~~', 'y3', 5.0674621, 0.95172708),
                   ('y4', '~~', 'y4', 3.1479048, 0.73878412), ('y5', '~~', 'y5', 2.3509705, 0.48023861),
                   ('y6', '~~', 'y6', 4.9539678, 0.91424676), ('y7', '~~', 'y7', 3.4313739, 0.7128434),
                   ('y8', '~~', 'y8', 3.254085, 0.6946042), ('ind60', '~~', 'ind60', 1, 0),
                   ('dem60', '~~', 'dem60', 0.80044751, 0.092329338),
                   ('dem65', '~~', 'dem65', 0.039004758, 0.048247854),
                   ('ind', ':=', 'a*b', 0.39544327, 0.091879852),
                   ('total', ':=', 'c+a*b', 0.5777026, 0.088078875)],
            'fm': {'npar': 31,
                   'fmin': 0.25416812,
                   'chisq': 38.125218,
                   'df': 35,
                   'pvalue': 0.32918035,
                   'baseline.chisq': 730.65409,
                   'baseline.df': 55,
                   'baseline.pvalue': 0,
                   'cfi': 0.99537453,
                   'tli': 0.9927314,
                   'nnfi': 0.9927314,
                   'rfi': 0.91800353,
                   'nfi': 0.94782043,
                   'pnfi': 0.60315845,
                   'ifi': 0.99550751,
                   'rni': 0.99537453,
                   'logl': -1547.7909,
                   'unrestricted.logl': -1528.7283,
                   'aic': 3157.5819,
                   'bic': 3229.424,
                   'ntotal': 75,
                   'bic2': 3131.7202,
                   'rmsea': 0.034504483,
                   'rmsea.ci.lower': 0,
                   'rmsea.ci.upper': 0.092232676,
                   'rmsea.pvalue': 0.61110382,
                   'rmsea.notclose.pvalue': 0.11358332,
                   'rmr': 0.2763848,
                   'rmr_nomean': 0.2763848,
                   'srmr': 0.044417546,
                   'srmr_bentler': 0.044417546,
                   'srmr_bentler_nomean': 0.044417546,
                   'crmr': 0.048777384,
                   'crmr_nomean': 0.048777384,
                   'cn_05': 98.970291,
                   'cn_01': 113.80343,
                   'gfi': 0.92267099,
                   'agfi': 0.85417958,
                   'pgfi': 0.48929522,
                   'mfi': 0.97938076,
                   'ecvi': 1.3350029},
            'mi': [('ind60', '=~', 'y4', 4.7961418, 0.86166251, 0.57701618, 0.17355153),
                   ('ind60', '=~', 'y5', 4.4563495, 0.83528525, 0.55935252, 0.21492856),
                   ('dem65', '=~', 'y4', 4.2604647, 1.4201406, 2.9863699, 0.89822274),
                   ('y1', '~~', 'y3', 3.7714874, 0.84874001, 0.84874001, 0.27414999),
                   ('x1', '~~', 'y2', 3.0400923, -0.15504127, -0.15504127, -0.19994881),
                   ('dem60', '=~', 'y5', 2.6866965, -0.95436597, -2.1216731, -0.81524286),
                   ('ind60', '=~', 'y1', 2.2861261, -0.52744034, -0.3532028, -0.13511298),
                   ('y7', '~~', 'y8', 2.1927209, 0.6717005, 0.6717005, 0.20101441)],
            'n_mi': 71,
            'r2': {'x1': 0.84612939,
                   'x2': 0.94679236,
                   'x3': 0.76062567,
                   'y1': 0.72322414,
                   'y2': 0.51426406,
                   'y3': 0.52178898,
                   'y4': 0.71522458,
                   'y5': 0.65289231,
                   'y6': 0.55652654,
                   'y7': 0.67843792,
                   'y8': 0.68532117,
                   'dem60': 0.19955249,
                   'dem65': 0.96099524},
            'rescor': [[0, -0.00055107521, -0.0029938171, 0.032611941, -0.080526913, 0.030420863,
                        0.12113969, 0.13549879, -0.051434566, -0.048729838, 0.023730993],
                       [-0.00055107521, -2.220446e-16, 0.0018829291, -0.048251486, -0.061612085,
                        -0.0008589262, 0.075282379, 0.068686648, -0.064988376, -0.061025437,
                        -0.0096613727],
                       [-0.0029938171, 0.0018829291, 2.220446e-16, -0.084098518, -0.068554311, -0.056124427,
                        0.060887704, 0.024051645, -0.044282337, -0.063021154, -0.046202226],
                       [0.032611941, -0.048251486, -0.084098518, -3.3306691e-16, -0.0059872661, 0.064250822,
                        -0.026113419, -0.016893576, 0.036300026, -0.0027789483, -0.014310958],
                       [-0.080526913, -0.061612085, -0.068554311, -0.0059872661, 0, -0.067157076,
                        0.011362581, -0.016780524, 0.022601667, 0.0099642211, 0.031738384],
                       [0.030420863, -0.0008589262, -0.056124427, 0.064250822, -0.067157076, 3.3306691e-16,
                        -0.002308269, 0.012000309, -0.09368775, -5.4347532e-05, -0.048471422],
                       [0.12113969, 0.075282379, 0.060887704, -0.026113419, 0.011362581, -0.002308269,
                        3.3306691e-16, -0.008953765, 0.048920951, 0.0069299433, 0.027733397],
                       [0.13549879, 0.068686648, 0.024051645, -0.016893576, -0.016780524, 0.012000309,
                        -0.008953765, 0, -0.037985861, 0.012492871, -0.039224279],
                       [-0.051434566, -0.064988376, -0.044282337, 0.036300026, 0.022601667, -0.09368775,
                        0.048920951, -0.037985861, -2.220446e-16, -0.0056284406, 0.0096196149],
                       [-0.048729838, -0.061025437, -0.063021154, -0.0027789483, 0.0099642211,
                        -5.4347532e-05, 0.0069299433, 0.012492871, -0.0056284406, 2.220446e-16,
                        0.029977868],
                       [0.023730993, -0.0096613727, -0.046202226, -0.014310958, 0.031738384, -0.048471422,
                        0.027733397, -0.039224279, 0.0096196149, 0.029977868, 0]],
            'fs': [[-0.53623023, -2.5405373, -2.3690165], [0.15111299, -2.3472843, -1.5139097],
                   [0.74022884, 2.9262719, 2.9984024]]},
 'hs_cov': {'nobs': 300,
            'pe': [('visual', '=~', 'x1', 1, 0, None, None, 1, 1),
                   ('visual', '=~', 'x2', 0.57574919, 0.10519457, 5.4731837, 4.4202146e-08, 0.36957163,
                    0.78192675),
                   ('visual', '=~', 'x3', 0.72199096, 0.11594541, 6.2269905, 4.7547988e-10, 0.49474214,
                    0.94923979),
                   ('textual', '=~', 'x4', 1, 0, None, None, 1, 1),
                   ('textual', '=~', 'x5', 1.1074069, 0.063974525, 17.310124, 0, 0.98201916, 1.2327947),
                   ('textual', '=~', 'x6', 0.91078802, 0.054445202, 16.728527, 0, 0.80407739, 1.0174987),
                   ('visual', '~', 'ageyr', -0.18835577, 0.067760446, -2.7797304, 0.0054404052, -0.3211638,
                    -0.055547735),
                   ('visual', '~', 'grade', 0.63019654, 0.14448485, 4.361679, 1.2906813e-05, 0.34701144,
                    0.91338164),
                   ('textual', '~', 'ageyr', -0.44193139, 0.062949335, -7.0204299, 2.2117863e-12,
                    -0.56530982, -0.31855296),
                   ('textual', '~', 'grade', 0.89927622, 0.13216619, 6.8041321, 1.016609e-11, 0.64023525,
                    1.1583172),
                   ('x1', '~~', 'x1', 0.55400874, 0.12282803, 4.5104421, 6.4692654e-06, 0.31327021,
                    0.79474726),
                   ('x2', '~~', 'x2', 1.1186281, 0.10251948, 10.911371, 0, 0.91769357, 1.3195625),
                   ('x3', '~~', 'x3', 0.85386713, 0.093775489, 9.1054404, 0, 0.67007055, 1.0376637),
                   ('x4', '~~', 'x4', 0.36034887, 0.046668704, 7.7214245, 1.1546319e-14, 0.26887989,
                    0.45181785),
                   ('x5', '~~', 'x5', 0.44018481, 0.057136381, 7.7041074, 1.3100632e-14, 0.32819956,
                    0.55217006),
                   ('x6', '~~', 'x6', 0.37306372, 0.043088081, 8.6581651, 0, 0.28861263, 0.45751481),
                   ('visual', '~~', 'visual', 0.73314617, 0.14368694, 5.1023856, 3.3539846e-07, 0.45152494,
                    1.0147674),
                   ('textual', '~~', 'textual', 0.789593, 0.091345432, 8.6440337, 0, 0.61055924,
                    0.96862675),
                   ('visual', '~~', 'textual', 0.29816405, 0.063030646, 4.7304616, 2.2400995e-06,
                    0.17462625, 0.42170185),
                   ('ageyr', '~~', 'ageyr', 1.1033222, 0, None, None, 1.1033222, 1.1033222),
                   ('ageyr', '~~', 'grade', 0.26825556, 0, None, None, 0.26825556, 0.26825556),
                   ('grade', '~~', 'grade', 0.24945556, 0, None, None, 0.24945556, 0.24945556)],
            'ss': [('visual', '=~', 'x1', 0.77015882, 0.05928473),
                   ('visual', '=~', 'x2', 0.43945412, 0.060238334),
                   ('visual', '=~', 'x3', 0.57466507, 0.057663983),
                   ('textual', '=~', 'x4', 0.85665133, 0.021825167),
                   ('textual', '=~', 'x5', 0.85709772, 0.021798086),
                   ('textual', '=~', 'x6', 0.82970336, 0.023541932),
                   ('visual', '~', 'ageyr', -0.22014638, 0.077047728),
                   ('visual', '~', 'grade', 0.35023056, 0.074817784),
                   ('textual', '~', 'ageyr', -0.46569585, 0.057299361),
                   ('textual', '~', 'grade', 0.45059465, 0.057791111),
                   ('x1', '~~', 'x1', 0.40685538, 0.091317315), ('x2', '~~', 'x2', 0.80688007, 0.052943969),
                   ('x3', '~~', 'x3', 0.66976005, 0.066274955), ('x4', '~~', 'x4', 0.2661485, 0.037393117),
                   ('x5', '~~', 'x5', 0.2653835, 0.037366179), ('x6', '~~', 'x6', 0.31159233, 0.039065641),
                   ('visual', '~~', 'visual', 0.90772319, 0.039026905),
                   ('textual', '~~', 'textual', 0.79468671, 0.042892065),
                   ('visual', '~~', 'textual', 0.39188474, 0.06929753), ('ageyr', '~~', 'ageyr', 1, 0),
                   ('ageyr', '~~', 'grade', 0.51132962, 0), ('grade', '~~', 'grade', 1, 0)],
            'sl': [('visual', '=~', 'x1', 0.89870792, 0.084957661),
                   ('visual', '=~', 'x2', 0.51743036, 0.078712316),
                   ('visual', '=~', 'x3', 0.648859, 0.07666488),
                   ('textual', '=~', 'x4', 0.99678999, 0.055834851),
                   ('textual', '=~', 'x5', 1.1038521, 0.06178397),
                   ('textual', '=~', 'x6', 0.90786438, 0.053301397),
                   ('visual', '~', 'ageyr', -0.20958508, 0.073351442),
                   ('visual', '~', 'grade', 0.70122508, 0.14979877),
                   ('textual', '~', 'ageyr', -0.44335456, 0.054550482),
                   ('textual', '~', 'grade', 0.90217221, 0.11570828),
                   ('x1', '~~', 'x1', 0.55400874, 0.12282803), ('x2', '~~', 'x2', 1.1186281, 0.10251948),
                   ('x3', '~~', 'x3', 0.85386713, 0.093775489), ('x4', '~~', 'x4', 0.36034887, 0.046668704),
                   ('x5', '~~', 'x5', 0.44018481, 0.057136381), ('x6', '~~', 'x6', 0.37306372, 0.043088081),
                   ('visual', '~~', 'visual', 0.90772319, 0.039026905),
                   ('textual', '~~', 'textual', 0.79468671, 0.042892065),
                   ('visual', '~~', 'textual', 0.39188474, 0.06929753),
                   ('ageyr', '~~', 'ageyr', 1.1033222, 0), ('ageyr', '~~', 'grade', 0.26825556, 0),
                   ('grade', '~~', 'grade', 0.24945556, 0)],
            'fm': {'npar': 17,
                   'fmin': 0.051743501,
                   'chisq': 31.046101,
                   'df': 16,
                   'pvalue': 0.013275007,
                   'baseline.chisq': 739.56321,
                   'baseline.df': 27,
                   'baseline.pvalue': 0,
                   'cfi': 0.97888454,
                   'tli': 0.96436766,
                   'nnfi': 0.96436766,
                   'rfi': 0.92916049,
                   'nfi': 0.95802103,
                   'pnfi': 0.56771617,
                   'ifi': 0.97920555,
                   'rni': 0.97888454,
                   'logl': -2479.9337,
                   'unrestricted.logl': -2464.4107,
                   'aic': 4993.8675,
                   'bic': 5056.8318,
                   'ntotal': 300,
                   'bic2': 5002.9178,
                   'rmsea': 0.055987537,
                   'rmsea.ci.lower': 0.024995952,
                   'rmsea.ci.upper': 0.085229818,
                   'rmsea.pvalue': 0.33521804,
                   'rmsea.notclose.pvalue': 0.092729485,
                   'rmr': 0.053906103,
                   'rmr_nomean': 0.053906103,
                   'srmr': 0.039972962,
                   'srmr_bentler': 0.039972962,
                   'srmr_bentler_nomean': 0.039972962,
                   'crmr': 0.045325075,
                   'crmr_nomean': 0.045325075,
                   'cn_05': 255.10174,
                   'cn_01': 310.21687,
                   'gfi': 0.96701494,
                   'agfi': 0.92578361,
                   'pgfi': 0.42978442,
                   'mfi': 0.97523498,
                   'ecvi': 0.21682034},
            'mi': [('textual', '=~', 'x1', 11.502331, 0.42983492, 0.42845514, 0.36716991),
                   ('textual', '=~', 'x3', 10.479357, -0.30188452, -0.30091547, -0.26650722),
                   ('x1', '~~', 'x2', 9.1922473, -0.3362878, -0.3362878, -0.42717905),
                   ('x2', '~~', 'x3', 8.8822944, 0.24138078, 0.24138078, 0.24698165),
                   ('visual', '=~', 'x5', 8.163134, -0.22179845, -0.19933203, -0.15477347),
                   ('x3', '~~', 'x5', 7.3205239, -0.12560323, -0.12560323, -0.20487461),
                   ('visual', '=~', 'x6', 2.9556109, 0.11571839, 0.10399704, 0.095043589),
                   ('x1', '~~', 'x4', 2.696551, 0.068807682, 0.068807682, 0.15399869)],
            'n_mi': 21,
            'r2': {'x1': 0.59314462,
                   'x2': 0.19311993,
                   'x3': 0.33023995,
                   'x4': 0.7338515,
                   'x5': 0.7346165,
                   'x6': 0.68840767,
                   'visual': 0.092276809,
                   'textual': 0.20531329},
            'rescor': [[2.220446e-16, -0.041097787, 0.00073140455, 0.071077921, -0.0069686096, 0.065561277,
                        -0.028373137, -0.011090386],
                       [-0.041097787, 2.220446e-16, 0.088125589, -0.019682687, -0.032962471, 0.025621228,
                        0.0027861048, 0.035099043],
                       [0.00073140455, 0.088125589, 0, -0.068744632, -0.15226736, -0.02354847, 0.060828026,
                        0.002189283],
                       [0.071077921, -0.019682687, -0.068744632, 0, -0.001169378, -0.0065887771,
                        0.0035435282, 0.025878564],
                       [-0.0069686096, -0.032962471, -0.15226736, -0.001169378, 0, 0.0079797706,
                        -0.021114256, -0.0086346003],
                       [0.065561277, 0.025621228, -0.02354847, -0.0065887771, 0.0079797706, -1.110223e-16,
                        0.021325797, -0.020809135],
                       [-0.028373137, 0.0027861048, 0.060828026, 0.0035435282, -0.021114256, 0.021325797, 0,
                        0],
                       [-0.011090386, 0.035099043, 0.002189283, 0.025878564, -0.0086346003, -0.020809135, 0,
                        0]],
            'fs': [[1.3487937, 0.80087227], [2.1024287, -0.094497259], [1.5934246, -0.89152271]]},
 'hs_eq': {'nobs': 301,
           'pe': [('visual', '=~', 'x1', 1, 0), ('visual', '=~', 'x2', 0.67223569, 0.083463313),
                  ('visual', '=~', 'x3', 0.67223569, 0.083463313), ('textual', '=~', 'x4', 1, 0),
                  ('textual', '=~', 'x5', 1.1149808, 0.065513091),
                  ('textual', '=~', 'x6', 0.92620514, 0.055514043), ('speed', '=~', 'x7', 1, 0),
                  ('speed', '=~', 'x8', 1.2424399, 0.19359718), ('speed', '=~', 'x9', 2.5395609, 0.6551101),
                  ('x7', '~~', 'x8', 0.35456802, 0.067579213), ('x1', '~~', 'x1', 0.57738522, 0.10207868),
                  ('x2', '~~', 'x2', 1.1022982, 0.10081079), ('x3', '~~', 'x3', 0.86434896, 0.082564772),
                  ('x4', '~~', 'x4', 0.37232325, 0.047763045), ('x5', '~~', 'x5', 0.44352897, 0.058347751),
                  ('x6', '~~', 'x6', 0.35708219, 0.043073041), ('x7', '~~', 'x7', 1.0377176, 0.090226526),
                  ('x8', '~~', 'x8', 0.79750279, 0.079883808), ('x9', '~~', 'x9', 0.077127915, 0.19316309),
                  ('visual', '~~', 'visual', 0.7809839, 0.13509287),
                  ('textual', '~~', 'textual', 0.97834144, 0.11207445),
                  ('speed', '~~', 'speed', 0.14542133, 0.055960147),
                  ('visual', '~~', 'textual', 0.40489838, 0.072712599),
                  ('visual', '~~', 'speed', 0.18202406, 0.053800527),
                  ('textual', '~~', 'speed', 0.10106591, 0.035712786)],
           'ss': [('visual', '=~', 'x1', 0.75824951, 0.050336851),
                  ('visual', '=~', 'x2', 0.49246738, 0.041151436),
                  ('visual', '=~', 'x3', 0.53845329, 0.043394555),
                  ('textual', '=~', 'x4', 0.85108209, 0.022578602),
                  ('textual', '=~', 'x5', 0.85602533, 0.022292842),
                  ('textual', '=~', 'x6', 0.83757131, 0.023387218),
                  ('speed', '=~', 'x7', 0.35058731, 0.063149899),
                  ('speed', '=~', 'x8', 0.4686704, 0.066120366),
                  ('speed', '=~', 'x9', 0.96125553, 0.099033614),
                  ('x7', '~~', 'x8', 0.38975696, 0.054575839), ('x1', '~~', 'x1', 0.42505767, 0.076335785),
                  ('x2', '~~', 'x2', 0.75747588, 0.04053148), ('x3', '~~', 'x3', 0.71006805, 0.046731884),
                  ('x4', '~~', 'x4', 0.27565927, 0.038432487), ('x5', '~~', 'x5', 0.26722064, 0.038166474),
                  ('x6', '~~', 'x6', 0.29847431, 0.039176926), ('x7', '~~', 'x7', 0.87708854, 0.044279107),
                  ('x8', '~~', 'x8', 0.78034806, 0.061977318), ('x9', '~~', 'x9', 0.075987808, 0.19039321),
                  ('visual', '~~', 'visual', 1, 0), ('textual', '~~', 'textual', 1, 0),
                  ('speed', '~~', 'speed', 1, 0), ('visual', '~~', 'textual', 0.46321197, 0.063993204),
                  ('visual', '~~', 'speed', 0.54012429, 0.078931563),
                  ('textual', '~~', 'speed', 0.26794484, 0.065067612)],
           'sl': [('visual', '=~', 'x1', 0.88373294, 0.076433088),
                  ('visual', '=~', 'x2', 0.59407682, 0.055105343),
                  ('visual', '=~', 'x3', 0.59407682, 0.055105342),
                  ('textual', '=~', 'x4', 0.98911144, 0.056654109),
                  ('textual', '=~', 'x5', 1.1028403, 0.062649729),
                  ('textual', '=~', 'x6', 0.9161201, 0.053672548),
                  ('speed', '=~', 'x7', 0.38134148, 0.073372749),
                  ('speed', '=~', 'x8', 0.47379389, 0.073640166),
                  ('speed', '=~', 'x9', 0.96843993, 0.10839516),
                  ('x7', '~~', 'x8', 0.35456802, 0.067579213), ('x1', '~~', 'x1', 0.57738522, 0.10207868),
                  ('x2', '~~', 'x2', 1.1022982, 0.10081079), ('x3', '~~', 'x3', 0.86434896, 0.082564772),
                  ('x4', '~~', 'x4', 0.37232325, 0.047763045), ('x5', '~~', 'x5', 0.44352897, 0.058347751),
                  ('x6', '~~', 'x6', 0.35708219, 0.043073041), ('x7', '~~', 'x7', 1.0377176, 0.090226526),
                  ('x8', '~~', 'x8', 0.79750279, 0.079883808), ('x9', '~~', 'x9', 0.077127915, 0.19316309),
                  ('visual', '~~', 'visual', 1, 0), ('textual', '~~', 'textual', 1, 0),
                  ('speed', '~~', 'speed', 1, 0), ('visual', '~~', 'textual', 0.46321197, 0.063993204),
                  ('visual', '~~', 'speed', 0.54012429, 0.078931563),
                  ('textual', '~~', 'speed', 0.26794484, 0.065067612)],
           'fm': {'npar': 21,
                  'fmin': 0.092884809,
                  'chisq': 55.916655,
                  'df': 24,
                  'pvalue': 0.00023523033,
                  'baseline.chisq': 918.85159,
                  'baseline.df': 36,
                  'baseline.pvalue': 0,
                  'cfi': 0.96384822,
                  'tli': 0.94577233,
                  'nnfi': 0.94577233,
                  'rfi': 0.9087176,
                  'nfi': 0.93914506,
                  'pnfi': 0.62609671,
                  'ifi': 0.96433302,
                  'rni': 0.96384822,
                  'logl': -3723.0505,
                  'unrestricted.logl': -3695.0922,
                  'aic': 7488.101,
                  'bic': 7565.9503,
                  'ntotal': 301,
                  'bic2': 7499.3502,
                  'rmsea': 0.066469103,
                  'rmsea.ci.lower': 0.043808203,
                  'rmsea.ci.upper': 0.089353559,
                  'rmsea.pvalue': 0.10900578,
                  'rmsea.notclose.pvalue': 0.1750662,
                  'rmr': 0.066822828,
                  'rmr_nomean': 0.066822828,
                  'srmr': 0.05079926,
                  'srmr_bentler': 0.05079926,
                  'srmr_bentler_nomean': 0.05079926,
                  'crmr': 0.054596082,
                  'crmr_nomean': 0.054596082,
                  'cn_05': 197.02252,
                  'cn_01': 232.36087,
                  'gfi': 0.96271692,
                  'agfi': 0.93009422,
                  'pgfi': 0.51344902,
                  'mfi': 0.94836323,
                  'ecvi': 0.3253045},
           'r2': {'x1': 0.57494233,
                  'x2': 0.24252412,
                  'x3': 0.28993195,
                  'x4': 0.72434073,
                  'x5': 0.73277936,
                  'x6': 0.70152569,
                  'x7': 0.12291146,
                  'x8': 0.21965194,
                  'x9': 0.92401219},
           'fs': [[-0.53541922, -0.11619381, 0.32663138], [0.29204941, -0.99876622, 0.89048806],
                  [-0.75289805, -1.8633402, -0.37689776]]}}
# fmt: on

# fmt: off
REF_MLR = {'mlr_hs': {'pe': [('visual', '=~', 'x1', 1, 0, None, None),
                   ('visual', '=~', 'x2', 0.55350029, 0.13207791, 4.1907107, 2.7808206e-05),
                   ('visual', '=~', 'x3', 0.72937021, 0.14108703, 5.1696474, 2.3453603e-07),
                   ('textual', '=~', 'x4', 1, 0, None, None),
                   ('textual', '=~', 'x5', 1.1130766, 0.065685592, 16.945521, 0),
                   ('textual', '=~', 'x6', 0.92614624, 0.061378004, 15.08922, 0),
                   ('speed', '=~', 'x7', 1, 0, None, None),
                   ('speed', '=~', 'x8', 1.1799508, 0.13044474, 9.0455992, 0),
                   ('speed', '=~', 'x9', 1.0815302, 0.2663759, 4.0601652, 4.9037999e-05),
                   ('x1', '~~', 'x1', 0.54905397, 0.15646819, 3.5090453, 0.00044971827),
                   ('x2', '~~', 'x2', 1.133839, 0.11187874, 10.134535, 0),
                   ('x3', '~~', 'x3', 0.84432405, 0.10028583, 8.419176, 0),
                   ('x4', '~~', 'x4', 0.37117299, 0.050281852, 7.3818481, 1.5609736e-13),
                   ('x5', '~~', 'x5', 0.44625507, 0.056703631, 7.8699558, 3.5527137e-15),
                   ('x6', '~~', 'x6', 0.35620266, 0.046516531, 7.6575501, 1.8873791e-14),
                   ('x7', '~~', 'x7', 0.79939164, 0.097222096, 8.2223247, 2.220446e-16),
                   ('x8', '~~', 'x8', 0.48769708, 0.11953308, 4.0800176, 4.5032294e-05),
                   ('x9', '~~', 'x9', 0.56613129, 0.11873916, 4.7678565, 1.8619633e-06),
                   ('visual', '~~', 'visual', 0.80931598, 0.18039627, 4.4863233, 7.2462752e-06),
                   ('textual', '~~', 'textual', 0.97949137, 0.1212976, 8.0751093, 6.6613381e-16),
                   ('speed', '~~', 'speed', 0.38374765, 0.10670487, 3.5963462, 0.0003227183),
                   ('visual', '~~', 'textual', 0.40823244, 0.099317346, 4.1103841, 3.9500147e-05),
                   ('visual', '~~', 'speed', 0.2622246, 0.060059639, 4.3660702, 1.2650182e-05),
                   ('textual', '~~', 'speed', 0.17349468, 0.056306576, 3.0812508, 0.0020613291)],
            'ss': [('visual', '=~', 'x1', 0.77188042, 0.074338844),
                   ('visual', '=~', 'x2', 0.42360099, 0.067799499),
                   ('visual', '=~', 'x3', 0.58113232, 0.065611119),
                   ('textual', '=~', 'x4', 0.85158222, 0.025120778),
                   ('textual', '=~', 'x5', 0.85506545, 0.021195079),
                   ('textual', '=~', 'x6', 0.83801007, 0.022719304),
                   ('speed', '=~', 'x7', 0.56951468, 0.070456498),
                   ('speed', '=~', 'x8', 0.72304443, 0.078580134),
                   ('speed', '=~', 'x9', 0.66500922, 0.088010443),
                   ('x1', '~~', 'x1', 0.40420062, 0.1147614), ('x2', '~~', 'x2', 0.8205622, 0.057439871),
                   ('x3', '~~', 'x3', 0.66228522, 0.076257483), ('x4', '~~', 'x4', 0.27480772, 0.042784817),
                   ('x5', '~~', 'x5', 0.26886308, 0.036246358), ('x6', '~~', 'x6', 0.29773912, 0.03807801),
                   ('x7', '~~', 'x7', 0.67565302, 0.08025202), ('x8', '~~', 'x8', 0.47720675, 0.11363386),
                   ('x9', '~~', 'x9', 0.55776274, 0.11705552), ('visual', '~~', 'visual', 1, 0),
                   ('textual', '~~', 'textual', 1, 0), ('speed', '~~', 'speed', 1, 0),
                   ('visual', '~~', 'textual', 0.4585093, 0.073268657),
                   ('visual', '~~', 'speed', 0.47053454, 0.11901311),
                   ('textual', '~~', 'speed', 0.28298473, 0.085472576)],
            'fm': {'chisq': 85.305522,
                   'df': 24,
                   'pvalue': 8.5025532e-09,
                   'chisq.scaled': 87.131603,
                   'pvalue.scaled': 4.2784328e-09,
                   'chisq.scaling.factor': 0.97904226,
                   'baseline.chisq.scaled': 880.08172,
                   'baseline.pvalue.scaled': 0,
                   'baseline.chisq.scaling.factor': 1.0440526,
                   'cfi.scaled': 0.92520676,
                   'tli.scaled': 0.88781015,
                   'cfi.robust': 0.92986394,
                   'tli.robust': 0.8947959,
                   'nnfi.scaled': 0.88781015,
                   'rfi.scaled': 0.85149401,
                   'nfi.scaled': 0.90099601,
                   'pnfi.scaled': 0.60066401,
                   'ifi.scaled': 0.92625517,
                   'rni.scaled': 0.92520676,
                   'nnfi.robust': 0.8947959,
                   'rni.robust': 0.92986394,
                   'scaling.factor.h1': 1.0510101,
                   'scaling.factor.h0': 1.1332591,
                   'rmsea.scaled': 0.093483409,
                   'rmsea.ci.lower.scaled': 0.0726206,
                   'rmsea.ci.upper.scaled': 0.11522567,
                   'rmsea.pvalue.scaled': 0.00050732236,
                   'rmsea.notclose.pvalue.scaled': 0.86185879,
                   'rmsea.robust': 0.092498621,
                   'rmsea.ci.lower.robust': 0.072067731,
                   'rmsea.ci.upper.robust': 0.11378131,
                   'rmsea.pvalue.robust': 0.00051459641,
                   'rmsea.notclose.pvalue.robust': 0.849362,
                   'srmr': 0.065205057,
                   'aic': 7517.4899,
                   'bic': 7595.3392},
            'mi': [('visual', '=~', 'x9', 36.411031, 0.57702154), ('x7', '~~', 'x8', 34.145089, 0.53644397),
                   ('visual', '=~', 'x7', 18.630638, -0.42186239)],
            'n_mi': 54},
 'mlr_pd_med': {'pe': [('ind60', '=~', 'x1', 1, 0, None, None),
                       ('ind60', '=~', 'x2', 2.1803677, 0.14493331, 15.043938, 0),
                       ('ind60', '=~', 'x3', 1.8185113, 0.14042731, 12.949841, 0),
                       ('dem60', '=~', 'y1', 1, 0, None, None),
                       ('dem60', '=~', 'y2', 1.2567465, 0.14976189, 8.3916309, 0),
                       ('dem60', '=~', 'y3', 1.0577168, 0.13047064, 8.106933, 4.4408921e-16),
                       ('dem60', '=~', 'y4', 1.2647865, 0.14603429, 8.6608872, 0),
                       ('dem65', '=~', 'y5', 1, 0, None, None),
                       ('dem65', '=~', 'y6', 1.1856963, 0.18127463, 6.5408837, 6.1156413e-11),
                       ('dem65', '=~', 'y7', 1.2795122, 0.172567, 7.4145821, 1.2190249e-13),
                       ('dem65', '=~', 'y8', 1.265947, 0.18937657, 6.684813, 2.3121949e-11),
                       ('dem60', '~', 'ind60', 1.4830005, 0.34233424, 4.3320252, 1.4774402e-05),
                       ('dem65', '~', 'ind60', 0.57233619, 0.22476226, 2.546407, 0.010883821),
                       ('dem65', '~', 'dem60', 0.83734481, 0.087273379, 9.5945043, 0),
                       ('y1', '~~', 'y5', 0.62367107, 0.45434817, 1.3726722, 0.16985429),
                       ('y2', '~~', 'y4', 1.3131126, 0.72686236, 1.8065491, 0.070832605),
                       ('y2', '~~', 'y6', 2.1528613, 0.86224154, 2.4968192, 0.012531282),
                       ('y3', '~~', 'y7', 0.79496028, 0.6150869, 1.2924357, 0.1962063),
                       ('y4', '~~', 'y8', 0.34822604, 0.4336694, 0.80297581, 0.42198872),
                       ('y6', '~~', 'y8', 1.3561671, 0.73843484, 1.8365427, 0.066277431),
                       ('x1', '~~', 'x1', 0.081549345, 0.018510089, 4.4056701, 1.0545735e-05),
                       ('x2', '~~', 'x2', 0.11980648, 0.072543685, 1.651508, 0.098634884),
                       ('x3', '~~', 'x3', 0.46670258, 0.082864678, 5.6321051, 1.7802309e-08),
                       ('y1', '~~', 'y1', 1.8913955, 0.47703332, 3.9649128, 7.3422787e-05),
                       ('y2', '~~', 'y2', 7.3728685, 1.2965602, 5.6864838, 1.2968166e-08),
                       ('y3', '~~', 'y3', 5.0674621, 1.0863749, 4.664561, 3.092766e-06),
                       ('y4', '~~', 'y4', 3.1479048, 0.7932659, 3.9682845, 7.2391867e-05),
                       ('y5', '~~', 'y5', 2.3509705, 0.60517897, 3.8847524, 0.00010243422),
                       ('y6', '~~', 'y6', 4.9539678, 0.90195666, 5.4924676, 3.9635627e-08),
                       ('y7', '~~', 'y7', 3.4313739, 0.62162887, 5.5199719, 3.390538e-08),
                       ('y8', '~~', 'y8', 3.254085, 0.90024709, 3.6146576, 0.00030074477),
                       ('ind60', '~~', 'ind60', 0.44843715, 0.07293156, 6.1487393, 7.8101214e-10),
                       ('dem60', '~~', 'dem60', 3.9560331, 0.91571184, 4.3201725, 1.5590728e-05),
                       ('dem65', '~~', 'dem65', 0.17248133, 0.2271445, 0.75934624, 0.44764546),
                       ('ind', ':=', 'a*b', 1.2417828, 0.3404644, 3.6473206, 0.00026498924),
                       ('total', ':=', 'c+a*b', 1.814119, 0.40192249, 4.5136041, 6.3735132e-06)],
                'ss': [('ind60', '=~', 'x1', 0.91985292, 0.022256802),
                       ('ind60', '=~', 'x2', 0.97303256, 0.016397853),
                       ('ind60', '=~', 'x3', 0.87213856, 0.028904466),
                       ('dem60', '=~', 'y1', 0.85042586, 0.04453227),
                       ('dem60', '=~', 'y2', 0.71712207, 0.0598754),
                       ('dem60', '=~', 'y3', 0.72234963, 0.068945966),
                       ('dem60', '=~', 'y4', 0.84570951, 0.046475937),
                       ('dem65', '=~', 'y5', 0.80801752, 0.058875472),
                       ('dem65', '=~', 'y6', 0.74600706, 0.053509535),
                       ('dem65', '=~', 'y7', 0.82367343, 0.038218557),
                       ('dem65', '=~', 'y8', 0.82784127, 0.055957656),
                       ('dem60', '~', 'ind60', 0.44671298, 0.11251214),
                       ('dem65', '~', 'ind60', 0.18225933, 0.066578108),
                       ('dem65', '~', 'dem60', 0.88522897, 0.049081109),
                       ('y1', '~~', 'y5', 0.29576095, 0.16890875),
                       ('y2', '~~', 'y4', 0.27256678, 0.1218108), ('y2', '~~', 'y6', 0.35622239, 0.135673),
                       ('y3', '~~', 'y7', 0.19064093, 0.14570558),
                       ('y4', '~~', 'y8', 0.10880178, 0.13112059),
                       ('y6', '~~', 'y8', 0.33777086, 0.13712609),
                       ('x1', '~~', 'x1', 0.15387061, 0.040945968),
                       ('x2', '~~', 'x2', 0.053207637, 0.031911292),
                       ('x3', '~~', 'x3', 0.23937433, 0.050417398),
                       ('y1', '~~', 'y1', 0.27677586, 0.07574279),
                       ('y2', '~~', 'y2', 0.48573594, 0.085875942),
                       ('y3', '~~', 'y3', 0.47821102, 0.099606187),
                       ('y4', '~~', 'y4', 0.28477542, 0.078610285),
                       ('y5', '~~', 'y5', 0.34710769, 0.095144825),
                       ('y6', '~~', 'y6', 0.44347346, 0.079836982),
                       ('y7', '~~', 'y7', 0.32156208, 0.062959218),
                       ('y8', '~~', 'y8', 0.31467883, 0.092648117), ('ind60', '~~', 'ind60', 1, 0),
                       ('dem60', '~~', 'dem60', 0.80044751, 0.10052126),
                       ('dem65', '~~', 'dem65', 0.039004758, 0.052551483),
                       ('ind', ':=', 'a*b', 0.39544327, 0.096019646),
                       ('total', ':=', 'c+a*b', 0.5777026, 0.10242066)],
                'fm': {'chisq': 38.125218,
                       'df': 35,
                       'pvalue': 0.32918035,
                       'chisq.scaled': 41.400691,
                       'pvalue.scaled': 0.21143339,
                       'chisq.scaling.factor': 0.92088361,
                       'baseline.chisq.scaled': 702.8412,
                       'baseline.pvalue.scaled': 0,
                       'baseline.chisq.scaling.factor': 1.0395721,
                       'cfi.scaled': 0.99011997,
                       'tli.scaled': 0.98447424,
                       'cfi.robust': 0.99124798,
                       'tli.robust': 0.98624682,
                       'nnfi.scaled': 0.98447424,
                       'rfi.scaled': 0.90743538,
                       'nfi.scaled': 0.94109524,
                       'pnfi.scaled': 0.59887879,
                       'ifi.scaled': 0.99041585,
                       'rni.scaled': 0.99011997,
                       'nnfi.robust': 0.98624682,
                       'rni.robust': 0.99124798,
                       'scaling.factor.h1': 0.96385392,
                       'scaling.factor.h0': 1.0123688,
                       'rmsea.scaled': 0.049379739,
                       'rmsea.ci.lower.scaled': 0,
                       'rmsea.ci.upper.scaled': 0.1027831,
                       'rmsea.pvalue.scaled': 0.47414762,
                       'rmsea.notclose.pvalue.scaled': 0.2015337,
                       'rmsea.robust': 0.047386121,
                       'rmsea.ci.lower.robust': 0,
                       'rmsea.ci.upper.robust': 0.096763246,
                       'rmsea.pvalue.robust': 0.49852683,
                       'rmsea.notclose.pvalue.robust': 0.15950954,
                       'srmr': 0.044417546,
                       'aic': 3157.5819,
                       'bic': 3229.424},
                'mi': [('ind60', '=~', 'y4', 4.7961418, 0.86166251),
                       ('ind60', '=~', 'y5', 4.4563495, 0.83528525),
                       ('dem65', '=~', 'y4', 4.2604647, 1.4201406)],
                'n_mi': 71},
 'mlr_hs_cov': {'pe': [('visual', '=~', 'x1', 1, 0, None, None),
                       ('visual', '=~', 'x2', 0.57574919, 0.16126366, 3.5702351, 0.00035666098),
                       ('visual', '=~', 'x3', 0.72199096, 0.15946408, 4.5276087, 5.9654929e-06),
                       ('textual', '=~', 'x4', 1, 0, None, None),
                       ('textual', '=~', 'x5', 1.1074069, 0.064484842, 17.173135, 0),
                       ('textual', '=~', 'x6', 0.91078802, 0.059129311, 15.403326, 0),
                       ('visual', '~', 'ageyr', -0.18835577, 0.080660737, -2.3351605, 0.019535036),
                       ('visual', '~', 'grade', 0.63019654, 0.16221397, 3.8849709, 0.00010234215),
                       ('textual', '~', 'ageyr', -0.44193139, 0.058781137, -7.5182518, 5.5511151e-14),
                       ('textual', '~', 'grade', 0.89927622, 0.12959443, 6.9391579, 3.9444004e-12),
                       ('x1', '~~', 'x1', 0.55400874, 0.18674043, 2.9667316, 0.0030098356),
                       ('x2', '~~', 'x2', 1.1186281, 0.11931606, 9.3753355, 0),
                       ('x3', '~~', 'x3', 0.85386713, 0.10626628, 8.0351655, 8.8817842e-16),
                       ('x4', '~~', 'x4', 0.36034887, 0.04984328, 7.229638, 4.8427928e-13),
                       ('x5', '~~', 'x5', 0.44018481, 0.05734913, 7.6755273, 1.6431301e-14),
                       ('x6', '~~', 'x6', 0.37306372, 0.048209848, 7.7383302, 9.9920072e-15),
                       ('visual', '~~', 'visual', 0.73314617, 0.1901882, 3.8548457, 0.00011580266),
                       ('textual', '~~', 'textual', 0.789593, 0.095315971, 8.2839527, 2.220446e-16),
                       ('visual', '~~', 'textual', 0.29816405, 0.087452138, 3.4094541, 0.00065093039),
                       ('ageyr', '~~', 'ageyr', 1.1033222, 0, None, None),
                       ('ageyr', '~~', 'grade', 0.26825556, 0, None, None),
                       ('grade', '~~', 'grade', 0.24945556, 0, None, None)],
                'ss': [('visual', '=~', 'x1', 0.77015882, 0.089312718),
                       ('visual', '=~', 'x2', 0.43945412, 0.077171163),
                       ('visual', '=~', 'x3', 0.57466507, 0.069700487),
                       ('textual', '=~', 'x4', 0.85665133, 0.024353015),
                       ('textual', '=~', 'x5', 0.85709772, 0.020833838),
                       ('textual', '=~', 'x6', 0.82970336, 0.023611822),
                       ('visual', '~', 'ageyr', -0.22014638, 0.081922841),
                       ('visual', '~', 'grade', 0.35023056, 0.076515411),
                       ('textual', '~', 'ageyr', -0.46569585, 0.049327205),
                       ('textual', '~', 'grade', 0.45059465, 0.056832433),
                       ('x1', '~~', 'x1', 0.40685538, 0.13756995),
                       ('x2', '~~', 'x2', 0.80688007, 0.067826373),
                       ('x3', '~~', 'x3', 0.66976005, 0.080108872),
                       ('x4', '~~', 'x4', 0.2661485, 0.041724087),
                       ('x5', '~~', 'x5', 0.2653835, 0.035713269),
                       ('x6', '~~', 'x6', 0.31159233, 0.039181616),
                       ('visual', '~~', 'visual', 0.90772319, 0.040137939),
                       ('textual', '~~', 'textual', 0.79468671, 0.037777938),
                       ('visual', '~~', 'textual', 0.39188474, 0.081645837), ('ageyr', '~~', 'ageyr', 1, 0),
                       ('ageyr', '~~', 'grade', 0.51132962, 0), ('grade', '~~', 'grade', 1, 0)],
                'fm': {'chisq': 31.046101,
                       'df': 16,
                       'pvalue': 0.013275007,
                       'chisq.scaled': 30.409822,
                       'pvalue.scaled': 0.015989628,
                       'chisq.scaling.factor': 1.0209235,
                       'baseline.chisq.scaled': 690.52358,
                       'baseline.pvalue.scaled': 0,
                       'baseline.chisq.scaling.factor': 1.071018,
                       'cfi.scaled': 0.97828288,
                       'tli.scaled': 0.96335236,
                       'cfi.robust': 0.97929865,
                       'tli.robust': 0.96506647,
                       'nnfi.scaled': 0.96335236,
                       'rfi.scaled': 0.92568454,
                       'nfi.scaled': 0.95596121,
                       'pnfi.scaled': 0.56649553,
                       'ifi.scaled': 0.97863704,
                       'rni.scaled': 0.97828288,
                       'nnfi.robust': 0.96506647,
                       'rni.robust': 0.97929865,
                       'scaling.factor.h1': 1.0612051,
                       'scaling.factor.h0': 1.0991172,
                       'rmsea.scaled': 0.054790932,
                       'rmsea.ci.lower.scaled': 0.023590631,
                       'rmsea.ci.upper.scaled': 0.083882232,
                       'rmsea.pvalue.scaled': 0.35927104,
                       'rmsea.notclose.pvalue.scaled': 0.080030463,
                       'rmsea.robust': 0.055361173,
                       'rmsea.ci.lower.robust': 0.023451353,
                       'rmsea.ci.upper.robust': 0.08506126,
                       'rmsea.pvalue.robust': 0.34947456,
                       'rmsea.notclose.pvalue.robust': 0.090362019,
                       'srmr': 0.039972962,
                       'aic': 4993.8675,
                       'bic': 5056.8318},
                'mi': [('textual', '=~', 'x1', 11.502331, 0.42983492),
                       ('textual', '=~', 'x3', 10.479357, -0.30188452),
                       ('x1', '~~', 'x2', 9.1922473, -0.3362878)],
                'n_mi': 21},
 'mlr_hs_stdlv': {'pe': [('visual', '=~', 'x1', 0.88460506, 0.090298573, 9.7964455, 0),
                         ('visual', '=~', 'x2', 0.50920118, 0.081514034, 6.2467916, 4.1896953e-10),
                         ('visual', '=~', 'x3', 0.66539329, 0.072178492, 9.2187198, 0),
                         ('textual', '=~', 'x4', 0.98914911, 0.061301928, 16.135693, 0),
                         ('textual', '=~', 'x5', 1.1027808, 0.054659738, 20.175377, 0),
                         ('textual', '=~', 'x6', 0.91613338, 0.058271419, 15.721831, 0),
                         ('speed', '=~', 'x7', 0.38298347, 0.067834825, 5.6458238, 1.6439217e-08),
                         ('speed', '=~', 'x8', 0.47661979, 0.084352185, 5.650355, 1.6011679e-08),
                         ('speed', '=~', 'x9', 0.96305542, 0.11230774, 8.5751475, 0),
                         ('x7', '~~', 'x8', 0.35270788, 0.065342712, 5.3978152, 6.7457306e-08),
                         ('x1', '~~', 'x1', 0.57584333, 0.13271373, 4.3389883, 1.4314015e-05),
                         ('x2', '~~', 'x2', 1.1224981, 0.10850337, 10.345283, 0),
                         ('x3', '~~', 'x3', 0.83211676, 0.086930933, 9.5721596, 0),
                         ('x4', '~~', 'x4', 0.37224812, 0.050403268, 7.3853965, 1.5210055e-13),
                         ('x5', '~~', 'x5', 0.44365984, 0.056769176, 7.8151538, 5.5511151e-15),
                         ('x6', '~~', 'x6', 0.35705751, 0.046563937, 7.6681125, 1.7541524e-14),
                         ('x7', '~~', 'x7', 1.036463, 0.080617532, 12.856546, 0),
                         ('x8', '~~', 'x8', 0.79481684, 0.096075195, 8.2728621, 2.220446e-16),
                         ('x9', '~~', 'x9', 0.087527795, 0.20810191, 0.42060062, 0.67404674),
                         ('visual', '~~', 'visual', 1, 0, None, None),
                         ('textual', '~~', 'textual', 1, 0, None, None),
                         ('speed', '~~', 'speed', 1, 0, None, None),
                         ('visual', '~~', 'textual', 0.45661007, 0.074235633, 6.1508206, 7.7083051e-10),
                         ('visual', '~~', 'speed', 0.54421377, 0.082200115, 6.6205961, 3.5775383e-11),
                         ('textual', '~~', 'speed', 0.26969144, 0.078672475, 3.4280279, 0.00060798296)],
                  'ss': [('visual', '=~', 'x1', 0.75899771, 0.064115328),
                         ('visual', '=~', 'x2', 0.43318093, 0.06212197),
                         ('visual', '=~', 'x3', 0.5893134, 0.056832087),
                         ('textual', '=~', 'x4', 0.8511147, 0.02518116),
                         ('textual', '=~', 'x5', 0.85597925, 0.021180851),
                         ('textual', '=~', 'x6', 0.83758357, 0.022832088),
                         ('speed', '=~', 'x7', 0.3520968, 0.057647441),
                         ('speed', '=~', 'x8', 0.47146578, 0.07454813),
                         ('speed', '=~', 'x9', 0.95591109, 0.10684056),
                         ('x7', '~~', 'x8', 0.38860173, 0.053072341),
                         ('x1', '~~', 'x1', 0.42392247, 0.097326775),
                         ('x2', '~~', 'x2', 0.81235428, 0.053820107),
                         ('x3', '~~', 'x3', 0.65270971, 0.066983821),
                         ('x4', '~~', 'x4', 0.27560378, 0.042864111),
                         ('x5', '~~', 'x5', 0.26729952, 0.036260738),
                         ('x6', '~~', 'x6', 0.29845376, 0.038247563),
                         ('x7', '~~', 'x7', 0.87602784, 0.04059496),
                         ('x8', '~~', 'x8', 0.77772001, 0.070293787),
                         ('x9', '~~', 'x9', 0.08623398, 0.20426015), ('visual', '~~', 'visual', 1, 0),
                         ('textual', '~~', 'textual', 1, 0), ('speed', '~~', 'speed', 1, 0),
                         ('visual', '~~', 'textual', 0.45661007, 0.074235633),
                         ('visual', '~~', 'speed', 0.54421377, 0.082200115),
                         ('textual', '~~', 'speed', 0.26969144, 0.078672475)],
                  'fm': {'chisq': 53.272236,
                         'df': 23,
                         'pvalue': 0.00033656611,
                         'chisq.scaled': 52.366731,
                         'pvalue.scaled': 0.00044635106,
                         'chisq.scaling.factor': 1.0172916,
                         'baseline.chisq.scaled': 880.08172,
                         'baseline.pvalue.scaled': 0,
                         'baseline.chisq.scaling.factor': 1.0440526,
                         'cfi.scaled': 0.96520866,
                         'tli.scaled': 0.945544,
                         'cfi.robust': 0.96610043,
                         'tli.robust': 0.9469398,
                         'nnfi.scaled': 0.945544,
                         'rfi.scaled': 0.90686624,
                         'nfi.scaled': 0.94049788,
                         'pnfi.scaled': 0.60087364,
                         'ifi.scaled': 0.96573637,
                         'rni.scaled': 0.96520866,
                         'nnfi.robust': 0.9469398,
                         'rni.robust': 0.96610043,
                         'scaling.factor.h1': 1.0510101,
                         'scaling.factor.h0': 1.0862613,
                         'rmsea.scaled': 0.065129934,
                         'rmsea.ci.lower.scaled': 0.041982771,
                         'rmsea.ci.upper.scaled': 0.088412919,
                         'rmsea.pvalue.scaled': 0.13109765,
                         'rmsea.notclose.pvalue.scaled': 0.15507848,
                         'rmsea.robust': 0.065690621,
                         'rmsea.ci.lower.robust': 0.042140952,
                         'rmsea.ci.upper.robust': 0.08937792,
                         'rmsea.pvalue.robust': 0.12687574,
                         'rmsea.notclose.pvalue.robust': 0.169828,
                         'srmr': 0.047112236,
                         'aic': 7487.4566,
                         'bic': 7569.013},
                  'mi': [('textual', '=~', 'x3', 9.0566583, -0.25386865),
                         ('textual', '=~', 'x1', 8.7336488, 0.30943774),
                         ('x3', '~~', 'x5', 8.7118102, -0.13579722)],
                  'n_mi': 53}}
# fmt: on

# fmt: off
REF_FIML = {'na': {'x1': [19, 36, 41, 43, 69, 78, 84, 88, 104, 110, 128, 164, 166, 186, 212, 216, 262, 269, 276, 298],
        'x2': [13, 21, 24, 38, 39, 44, 102, 103, 120, 129, 159, 171, 192, 197, 205, 229, 247, 254, 279,
               284],
        'x3': [12, 28, 32, 44, 63, 83, 101, 106, 107, 109, 117, 140, 144, 148, 175, 216, 220, 251, 278,
               295],
        'x4': [23, 42, 47, 50, 102, 128, 137, 142, 162, 169, 180, 203, 213, 220, 223, 224, 281, 284, 289],
        'x5': [19, 28, 48, 50, 52, 60, 77, 85, 109, 110, 115, 134, 218, 232, 238, 241, 245, 246, 283, 292],
        'x6': [15, 18, 30, 39, 64, 74, 76, 91, 97, 104, 121, 123, 129, 151, 173, 193, 217, 236, 264, 272],
        'x7': [13, 15, 35, 40, 63, 64, 115, 125, 126, 129, 132, 137, 139, 159, 206, 211, 228, 248, 270,
               272],
        'x8': [14, 26, 40, 49, 61, 71, 72, 77, 101, 112, 115, 116, 120, 128, 131, 167, 211, 233, 253, 285],
        'x9': [27, 30, 34, 36, 59, 61, 76, 92, 104, 126, 147, 152, 184, 201, 230, 254, 267, 283, 284, 295]},
 'pe': [('visual', '=~', 'x1', 1, 0), ('visual', '=~', 'x2', 0.63910438, 0.12062202),
        ('visual', '=~', 'x3', 0.8319647, 0.13561651), ('textual', '=~', 'x4', 1, 0),
        ('textual', '=~', 'x5', 1.0679039, 0.06934716), ('textual', '=~', 'x6', 0.90001446, 0.058197112),
        ('speed', '=~', 'x7', 1, 0), ('speed', '=~', 'x8', 1.2315324, 0.16694943),
        ('speed', '=~', 'x9', 1.1442654, 0.22256523), ('x1', '~~', 'x1', 0.63398196, 0.11682045),
        ('x2', '~~', 'x2', 1.0715262, 0.1062264), ('x3', '~~', 'x3', 0.78486614, 0.10224285),
        ('x4', '~~', 'x4', 0.35019609, 0.052000773), ('x5', '~~', 'x5', 0.49606386, 0.06333548),
        ('x6', '~~', 'x6', 0.32655992, 0.044377862), ('x7', '~~', 'x7', 0.82804594, 0.092871985),
        ('x8', '~~', 'x8', 0.47685949, 0.10060453), ('x9', '~~', 'x9', 0.56251863, 0.098145234),
        ('visual', '~~', 'visual', 0.72657505, 0.14528012),
        ('textual', '~~', 'textual', 0.9970232, 0.11759966),
        ('speed', '~~', 'speed', 0.36216712, 0.095773615),
        ('visual', '~~', 'textual', 0.37862112, 0.080958755),
        ('visual', '~~', 'speed', 0.23659032, 0.053531342),
        ('textual', '~~', 'speed', 0.17293174, 0.049772268), ('x1', '~1', '', 4.9445221, 0.068908479),
        ('x2', '~1', '', 6.0874681, 0.069471462), ('x3', '~1', '', 2.2425155, 0.067171851),
        ('x4', '~1', '', 3.0423863, 0.067772944), ('x5', '~1', '', 4.3515236, 0.074742125),
        ('x6', '~1', '', 2.1847631, 0.062256521), ('x7', '~1', '', 4.1542653, 0.064653431),
        ('x8', '~1', '', 5.5377996, 0.059826973), ('x9', '~1', '', 5.3809692, 0.060174764),
        ('visual', '~1', '', 0, 0), ('textual', '~1', '', 0, 0), ('speed', '~1', '', 0, 0)],
 'ss': [('visual', '=~', 'x1', 0.73077195, 0.059186367), ('visual', '=~', 'x2', 0.4657164, 0.063349925),
        ('visual', '=~', 'x3', 0.62492076, 0.061013977), ('textual', '=~', 'x4', 0.86026744, 0.024178396),
        ('textual', '=~', 'x5', 0.83441103, 0.025108849), ('textual', '=~', 'x6', 0.84384396, 0.024969873),
        ('speed', '=~', 'x7', 0.55162273, 0.063133384), ('speed', '=~', 'x8', 0.7316364, 0.067453162),
        ('speed', '=~', 'x9', 0.67631746, 0.068712445), ('x1', '~~', 'x1', 0.46597236, 0.086503474),
        ('x2', '~~', 'x2', 0.78310824, 0.059006199), ('x3', '~~', 'x3', 0.60947404, 0.076257803),
        ('x4', '~~', 'x4', 0.25993993, 0.041599773), ('x5', '~~', 'x5', 0.30375823, 0.0419022),
        ('x6', '~~', 'x6', 0.28792736, 0.042141354), ('x7', '~~', 'x7', 0.69571237, 0.06965162),
        ('x8', '~~', 'x8', 0.46470818, 0.098702377), ('x9', '~~', 'x9', 0.5425947, 0.092942852),
        ('visual', '~~', 'visual', 1, 0), ('textual', '~~', 'textual', 1, 0),
        ('speed', '~~', 'speed', 1, 0), ('visual', '~~', 'textual', 0.44484832, 0.067734369),
        ('visual', '~~', 'speed', 0.46121373, 0.089213653),
        ('textual', '~~', 'speed', 0.28778462, 0.073261145), ('x1', '~1', '', 4.2390248, 0.18798618),
        ('x2', '~1', '', 5.2041067, 0.22602393), ('x3', '~1', '', 1.9761289, 0.10213081),
        ('x4', '~1', '', 2.6211701, 0.12444696), ('x5', '~1', '', 3.4051526, 0.15376098),
        ('x6', '~1', '', 2.0514662, 0.10354196), ('x7', '~1', '', 3.8078679, 0.1714917),
        ('x8', '~1', '', 5.4667873, 0.2362184), ('x9', '~1', '', 5.2848154, 0.22936711),
        ('visual', '~1', '', 0, 0), ('textual', '~1', '', 0, 0), ('speed', '~1', '', 0, 0)],
 'fm': {'npar': 30,
        'chisq': 71.27764,
        'df': 24,
        'pvalue': 1.3980441e-06,
        'baseline.chisq': 811.04821,
        'baseline.df': 36,
        'cfi': 0.93900039,
        'tli': 0.90850058,
        'nfi': 0.91211664,
        'ifi': 0.93993044,
        'rni': 0.93900039,
        'logl': -3501.8273,
        'unrestricted.logl': -3466.1885,
        'aic': 7063.6546,
        'bic': 7174.8679,
        'bic2': 7079.725,
        'rmsea': 0.080898231,
        'rmsea.ci.lower': 0.059610919,
        'rmsea.ci.upper': 0.10291721,
        'rmsea.pvalue': 0.010009103,
        'rmr': 0.071436633,
        'rmr_nomean': 0.078241227,
        'srmr': 0.056573903,
        'srmr_bentler_nomean': 0.061960795,
        'crmr': 0.062078215,
        'crmr_nomean': 0.069391257,
        'cn_05': 154.77787,
        'mfi': 0.92447036,
        'ecvi': 0.43613834},
 'mi': [('visual', '=~', 'x9', 29.874182, 0.59942318), ('x7', '~~', 'x8', 27.743603, 0.51064751),
        ('visual', '=~', 'x7', 16.203868, -0.44030058), ('x8', '~~', 'x9', 12.04991, -0.4368692),
        ('x1', '~~', 'x9', 9.5430557, 0.17126827)],
 'n_mi': 54,
 'r2': {'x1': 0.53402764,
        'x2': 0.21689176,
        'x3': 0.39052596,
        'x4': 0.74006007,
        'x5': 0.69624177,
        'x6': 0.71207264,
        'x7': 0.30428763,
        'x8': 0.53529182,
        'x9': 0.4574053},
 'rel': {'visual': 0.63596691, 'textual': 0.88226552, 'speed': 0.68194802},
 'ave': {'visual': 0.3803873, 'textual': 0.71546223, 'speed': 0.42495578},
 'fs': [[-0.7350233, -0.21419405, 0.078837681], [0.0051315579, -1.0312362, 0.61657699],
        [-0.73237223, -1.8972666, -0.82341407]]}
# fmt: on

# fmt: off
REF_FIML_PD = {'na': {'y1': [7, 14, 30, 41, 65, 66],
        'y2': [7, 11, 21, 39, 46, 58],
        'y3': [5, 15, 19, 30, 39, 50],
        'y4': [3, 10, 20, 21, 25, 58],
        'y5': [1, 2, 35, 37, 42, 71],
        'y6': [7, 21, 40, 44, 52, 74],
        'y7': [11, 20, 30, 31, 33, 40],
        'y8': [4, 31, 45, 57, 58, 71],
        'x1': [15, 27, 37, 54, 61, 66],
        'x2': [9, 17, 37, 39, 49, 63],
        'x3': [5, 21, 38, 43, 55, 67]},
 'pe': [('ind60', '=~', 'x1', 1.0, 0.0), ('ind60', '=~', 'x2', 2.1973505, 0.13349051),
        ('ind60', '=~', 'x3', 1.7411569, 0.16297889), ('dem60', '=~', 'y1', 1.0, 0.0),
        ('dem60', '=~', 'y2', 1.2401701, 0.19012568), ('dem60', '=~', 'y3', 1.0416713, 0.15389974),
        ('dem60', '=~', 'y4', 1.25418, 0.16083923), ('dem65', '=~', 'y5', 1.0, 0.0),
        ('dem65', '=~', 'y6', 1.2377451, 0.18373921), ('dem65', '=~', 'y7', 1.2766179, 0.17575397),
        ('dem65', '=~', 'y8', 1.2634125, 0.17732265), ('dem60', '~', 'ind60', 1.3605691, 0.39536169),
        ('dem65', '~', 'ind60', 0.62445058, 0.22617926), ('dem65', '~', 'dem60', 0.82244736, 0.10143914),
        ('y1', '~~', 'y5', 0.80446181, 0.41119748), ('y2', '~~', 'y4', 1.5650631, 0.74687541),
        ('y2', '~~', 'y6', 2.617573, 0.84071548), ('y3', '~~', 'y7', 0.73529149, 0.69833331),
        ('y4', '~~', 'y8', 0.40990107, 0.5220585), ('y6', '~~', 'y8', 1.2088281, 0.63045225),
        ('x1', '~~', 'x1', 0.080165732, 0.020994766), ('x2', '~~', 'x2', 0.053387695, 0.076604184),
        ('x3', '~~', 'x3', 0.51722352, 0.10091163), ('y1', '~~', 'y1', 1.9063753, 0.51166813),
        ('y2', '~~', 'y2', 7.2847342, 1.4086439), ('y3', '~~', 'y3', 5.2027182, 1.0481955),
        ('y4', '~~', 'y4', 3.233199, 0.81907397), ('y5', '~~', 'y5', 2.4735694, 0.53083198),
        ('y6', '~~', 'y6', 4.8398729, 0.93646586), ('y7', '~~', 'y7', 3.6650979, 0.82110447),
        ('y8', '~~', 'y8', 3.4928363, 0.82475358), ('ind60', '~~', 'ind60', 0.4753163, 0.092540976),
        ('dem60', '~~', 'dem60', 4.1626398, 1.020089), ('dem65', '~~', 'dem65', 0.13411076, 0.23953444),
        ('x1', '~1', '', 5.0593946, 0.086789609), ('x2', '~1', '', 4.7678784, 0.17807488),
        ('x3', '~1', '', 3.5517401, 0.16361603), ('y1', '~1', '', 5.5129749, 0.30870008),
        ('y2', '~1', '', 4.2377527, 0.45586137), ('y3', '~1', '', 6.5953241, 0.38580193),
        ('y4', '~1', '', 4.3692077, 0.39126925), ('y5', '~1', '', 5.0652991, 0.30729636),
        ('y6', '~1', '', 2.9781669, 0.39960937), ('y7', '~1', '', 6.2870818, 0.38635862),
        ('y8', '~1', '', 4.0401475, 0.37950731), ('ind60', '~1', '', 0.0, 0.0),
        ('dem60', '~1', '', 0.0, 0.0), ('dem65', '~1', '', 0.0, 0.0),
        ('ind', ':=', 'a*b', 1.1189965, 0.35108094)],
 'fm': {'chisq': 36.408631,
        'df': 35.0,
        'pvalue': 0.40296391,
        'cfi': 0.9977043,
        'tli': 0.99639247,
        'rmsea': 0.023165089,
        'srmr': 0.04242119,
        'logl': -1433.5832,
        'unrestricted.logl': -1415.3789,
        'aic': 2951.1665,
        'bic': 3048.501,
        'baseline.chisq': 668.59552}}
# fmt: on

# fmt: off
REF_INV = {'configural': {'fm': {'npar': 60.0,
                       'chisq': 115.85134,
                       'df': 48.0,
                       'pvalue': 1.5452831e-07,
                       'baseline.chisq': 957.76905,
                       'baseline.df': 72.0,
                       'cfi': 0.92339838,
                       'tli': 0.88509757,
                       'rmsea': 0.096914857,
                       'rmsea.ci.lower': 0.074505287,
                       'rmsea.ci.upper': 0.11958283,
                       'rmsea.pvalue': 0.00059253879,
                       'srmr': 0.067864012,
                       'aic': 7484.395,
                       'bic': 7706.8216,
                       'logl': -3682.1975,
                       'unrestricted.logl': -3624.2718},
                'pe': [(1, 'visual', '=~', 'x1', 1.0, 0.0), (1, 'visual', '=~', 'x2', 0.393718, 0.12225568),
                       (1, 'visual', '=~', 'x3', 0.56992916, 0.1398162),
                       (1, 'textual', '=~', 'x4', 1.0, 0.0),
                       (1, 'textual', '=~', 'x5', 1.1833321, 0.10189706),
                       (1, 'textual', '=~', 'x6', 0.87496006, 0.076606817),
                       (1, 'speed', '=~', 'x7', 1.0, 0.0), (1, 'speed', '=~', 'x8', 1.12469, 0.27718808),
                       (1, 'speed', '=~', 'x9', 0.92200179, 0.22468286),
                       (1, 'x1', '~~', 'x1', 0.29832341, 0.23189274),
                       (1, 'x2', '~~', 'x2', 1.3337128, 0.15757202),
                       (1, 'x3', '~~', 'x3', 0.9894959, 0.13608886),
                       (1, 'x4', '~~', 'x4', 0.42538117, 0.069300125),
                       (1, 'x5', '~~', 'x5', 0.45563717, 0.086098843),
                       (1, 'x6', '~~', 'x6', 0.28980925, 0.050143238),
                       (1, 'x7', '~~', 'x7', 0.82027926, 0.12466251),
                       (1, 'x8', '~~', 'x8', 0.50972085, 0.11569247),
                       (1, 'x9', '~~', 'x9', 0.68032752, 0.10441098),
                       (1, 'visual', '~~', 'visual', 1.0969008, 0.27649472),
                       (1, 'textual', '~~', 'textual', 0.8943023, 0.14996845),
                       (1, 'speed', '~~', 'speed', 0.34964017, 0.1258394),
                       (1, 'visual', '~~', 'textual', 0.4791184, 0.10574043),
                       (1, 'visual', '~~', 'speed', 0.18513564, 0.077242487),
                       (1, 'textual', '~~', 'speed', 0.18181663, 0.069189484),
                       (1, 'x1', '~1', '', 4.9412393, 0.094571373),
                       (1, 'x2', '~1', '', 5.9839744, 0.098180488),
                       (1, 'x3', '~1', '', 2.4871795, 0.092880899),
                       (1, 'x4', '~1', '', 2.8226496, 0.091975591),
                       (1, 'x5', '~1', '', 3.9951923, 0.10463325),
                       (1, 'x6', '~1', '', 1.9221612, 0.079034516),
                       (1, 'x7', '~1', '', 4.4322743, 0.086599559),
                       (1, 'x8', '~1', '', 5.563141, 0.078118513),
                       (1, 'x9', '~1', '', 5.417735, 0.079160345), (1, 'visual', '~1', '', 0.0, 0.0),
                       (1, 'textual', '~1', '', 0.0, 0.0), (1, 'speed', '~1', '', 0.0, 0.0),
                       (2, 'visual', '=~', 'x1', 1.0, 0.0),
                       (2, 'visual', '=~', 'x2', 0.7361616, 0.15465331),
                       (2, 'visual', '=~', 'x3', 0.92479917, 0.16563117),
                       (2, 'textual', '=~', 'x4', 1.0, 0.0),
                       (2, 'textual', '=~', 'x5', 0.98979125, 0.086686147),
                       (2, 'textual', '=~', 'x6', 0.96333987, 0.084677286),
                       (2, 'speed', '=~', 'x7', 1.0, 0.0), (2, 'speed', '=~', 'x8', 1.2258375, 0.18661245),
                       (2, 'speed', '=~', 'x9', 1.0579038, 0.16456249),
                       (2, 'x1', '~~', 'x1', 0.71489982, 0.12596188),
                       (2, 'x2', '~~', 'x2', 0.89919028, 0.12252901),
                       (2, 'x3', '~~', 'x3', 0.55701122, 0.10298525),
                       (2, 'x4', '~~', 'x4', 0.31530469, 0.064739788),
                       (2, 'x5', '~~', 'x5', 0.41889064, 0.072068678),
                       (2, 'x6', '~~', 'x6', 0.40602978, 0.069057589),
                       (2, 'x7', '~~', 'x7', 0.60049752, 0.091211541),
                       (2, 'x8', '~~', 'x8', 0.40119272, 0.094429792),
                       (2, 'x9', '~~', 'x9', 0.53477996, 0.088981854),
                       (2, 'visual', '~~', 'visual', 0.60374266, 0.16047207),
                       (2, 'textual', '~~', 'textual', 0.94190251, 0.15247841),
                       (2, 'speed', '~~', 'speed', 0.46130077, 0.11799404),
                       (2, 'visual', '~~', 'textual', 0.40771728, 0.098165684),
                       (2, 'visual', '~~', 'speed', 0.2761901, 0.075892869),
                       (2, 'textual', '~~', 'speed', 0.22156667, 0.073314655),
                       (2, 'x1', '~1', '', 4.9298851, 0.095362918), (2, 'x2', '~1', '', 6.2, 0.091966219),
                       (2, 'x3', '~1', '', 1.9956897, 0.086037852),
                       (2, 'x4', '~1', '', 3.3172414, 0.093114953),
                       (2, 'x5', '~1', '', 4.712069, 0.09619162),
                       (2, 'x6', '~1', '', 2.4689655, 0.093960286),
                       (2, 'x7', '~1', '', 3.9208396, 0.085573049),
                       (2, 'x8', '~1', '', 5.4882759, 0.086876011),
                       (2, 'x9', '~1', '', 5.3272031, 0.085138813), (2, 'visual', '~1', '', 0.0, 0.0),
                       (2, 'textual', '~1', '', 0.0, 0.0), (2, 'speed', '~1', '', 0.0, 0.0)]},
 'metric': {'fm': {'npar': 54.0,
                   'chisq': 124.04354,
                   'df': 54.0,
                   'pvalue': 1.9627982e-07,
                   'baseline.chisq': 957.76905,
                   'baseline.df': 72.0,
                   'cfi': 0.92092347,
                   'tli': 0.89456462,
                   'rmsea': 0.092836536,
                   'rmsea.ci.lower': 0.071396132,
                   'rmsea.ci.upper': 0.1144111,
                   'rmsea.pvalue': 0.00095096874,
                   'srmr': 0.071651584,
                   'aic': 7480.5872,
                   'bic': 7680.7712,
                   'logl': -3686.2936,
                   'unrestricted.logl': -3624.2718},
            'pe': [(1, 'visual', '=~', 'x1', 1.0, 0.0), (1, 'visual', '=~', 'x2', 0.59864336, 0.1001304),
                   (1, 'visual', '=~', 'x3', 0.78443173, 0.10794401), (1, 'textual', '=~', 'x4', 1.0, 0.0),
                   (1, 'textual', '=~', 'x5', 1.0829765, 0.067479763),
                   (1, 'textual', '=~', 'x6', 0.9116042, 0.0577523), (1, 'speed', '=~', 'x7', 1.0, 0.0),
                   (1, 'speed', '=~', 'x8', 1.2013788, 0.15525229),
                   (1, 'speed', '=~', 'x9', 1.0375114, 0.13599722),
                   (1, 'x1', '~~', 'x1', 0.5509462, 0.13739221),
                   (1, 'x2', '~~', 'x2', 1.2580511, 0.15499763),
                   (1, 'x3', '~~', 'x3', 0.88218121, 0.12815411),
                   (1, 'x4', '~~', 'x4', 0.43445261, 0.069649457),
                   (1, 'x5', '~~', 'x5', 0.50791269, 0.081545094),
                   (1, 'x6', '~~', 'x6', 0.26648963, 0.050340509),
                   (1, 'x7', '~~', 'x7', 0.84876019, 0.11364865),
                   (1, 'x8', '~~', 'x8', 0.5152721, 0.095268426),
                   (1, 'x9', '~~', 'x9', 0.65755847, 0.095784146),
                   (1, 'visual', '~~', 'visual', 0.80546544, 0.17088458),
                   (1, 'textual', '~~', 'textual', 0.91299718, 0.13727054),
                   (1, 'speed', '~~', 'speed', 0.30493279, 0.077781645),
                   (1, 'visual', '~~', 'textual', 0.41552061, 0.097292377),
                   (1, 'visual', '~~', 'speed', 0.16869643, 0.063816454),
                   (1, 'textual', '~~', 'speed', 0.17591253, 0.061040348),
                   (1, 'x1', '~1', '', 4.9412393, 0.093246696), (1, 'x2', '~1', '', 5.9839744, 0.099573091),
                   (1, 'x3', '~1', '', 2.4871795, 0.093979362), (1, 'x4', '~1', '', 2.8226496, 0.092938144),
                   (1, 'x5', '~1', '', 3.9951923, 0.10059791), (1, 'x6', '~1', '', 1.9221612, 0.081067025),
                   (1, 'x7', '~1', '', 4.4322743, 0.085996906), (1, 'x8', '~1', '', 5.563141, 0.078257668),
                   (1, 'x9', '~1', '', 5.417735, 0.079493478), (1, 'visual', '~1', '', 0.0, 0.0),
                   (1, 'textual', '~1', '', 0.0, 0.0), (1, 'speed', '~1', '', 0.0, 0.0),
                   (2, 'visual', '=~', 'x1', 1.0, 0.0), (2, 'visual', '=~', 'x2', 0.59864336, 0.1001304),
                   (2, 'visual', '=~', 'x3', 0.78443173, 0.10794401), (2, 'textual', '=~', 'x4', 1.0, 0.0),
                   (2, 'textual', '=~', 'x5', 1.0829765, 0.067479763),
                   (2, 'textual', '=~', 'x6', 0.9116042, 0.0577523), (2, 'speed', '=~', 'x7', 1.0, 0.0),
                   (2, 'speed', '=~', 'x8', 1.2013788, 0.15525229),
                   (2, 'speed', '=~', 'x9', 1.0375114, 0.13599722),
                   (2, 'x1', '~~', 'x1', 0.6452607, 0.12691978),
                   (2, 'x2', '~~', 'x2', 0.93323719, 0.12070244),
                   (2, 'x3', '~~', 'x3', 0.60527199, 0.096349395),
                   (2, 'x4', '~~', 'x4', 0.32851808, 0.062226044),
                   (2, 'x5', '~~', 'x5', 0.38405149, 0.072880119),
                   (2, 'x6', '~~', 'x6', 0.43749061, 0.066533358),
                   (2, 'x7', '~~', 'x7', 0.59886338, 0.090041838),
                   (2, 'x8', '~~', 'x8', 0.40556612, 0.089310793),
                   (2, 'x9', '~~', 'x9', 0.53229046, 0.085826755),
                   (2, 'visual', '~~', 'visual', 0.72229874, 0.16085521),
                   (2, 'textual', '~~', 'textual', 0.90610523, 0.13633635),
                   (2, 'speed', '~~', 'speed', 0.47525504, 0.10933425),
                   (2, 'visual', '~~', 'textual', 0.43700642, 0.098801887),
                   (2, 'visual', '~~', 'speed', 0.31385113, 0.07930007),
                   (2, 'textual', '~~', 'speed', 0.22607085, 0.071913455),
                   (2, 'x1', '~1', '', 4.9298851, 0.097115624), (2, 'x2', '~1', '', 6.2, 0.090671449),
                   (2, 'x3', '~1', '', 1.9956897, 0.085085204), (2, 'x4', '~1', '', 3.3172414, 0.092274826),
                   (2, 'x5', '~1', '', 4.712069, 0.09988843), (2, 'x6', '~1', '', 2.4689655, 0.090610351),
                   (2, 'x7', '~1', '', 3.9208396, 0.086068073), (2, 'x8', '~1', '', 5.4882759, 0.08676194),
                   (2, 'x9', '~1', '', 5.3272031, 0.084847498), (2, 'visual', '~1', '', 0.0, 0.0),
                   (2, 'textual', '~1', '', 0.0, 0.0), (2, 'speed', '~1', '', 0.0, 0.0)]},
 'scalar': {'fm': {'npar': 48.0,
                   'chisq': 164.10283,
                   'df': 60.0,
                   'pvalue': 1.296141e-11,
                   'baseline.chisq': 957.76905,
                   'baseline.df': 72.0,
                   'cfi': 0.88247181,
                   'tli': 0.85896618,
                   'rmsea': 0.1073711,
                   'rmsea.ci.lower': 0.087903859,
                   'rmsea.ci.upper': 0.12719438,
                   'rmsea.pvalue': 3.1553983e-06,
                   'srmr': 0.082447059,
                   'aic': 7508.6465,
                   'bic': 7686.5878,
                   'logl': -3706.3233,
                   'unrestricted.logl': -3624.2718},
            'pe': [(1, 'visual', '=~', 'x1', 1.0, 0.0), (1, 'visual', '=~', 'x2', 0.57566127, 0.10077203),
                   (1, 'visual', '=~', 'x3', 0.79843088, 0.11172744), (1, 'textual', '=~', 'x4', 1.0, 0.0),
                   (1, 'textual', '=~', 'x5', 1.1199337, 0.066013428),
                   (1, 'textual', '=~', 'x6', 0.93197456, 0.056117311), (1, 'speed', '=~', 'x7', 1.0, 0.0),
                   (1, 'speed', '=~', 'x8', 1.1295234, 0.14506471),
                   (1, 'speed', '=~', 'x9', 1.0090768, 0.13161204),
                   (1, 'x1', '~~', 'x1', 0.5554409, 0.1394646),
                   (1, 'x2', '~~', 'x2', 1.2962962, 0.15836278),
                   (1, 'x3', '~~', 'x3', 0.94439963, 0.1362968),
                   (1, 'x4', '~~', 'x4', 0.44542803, 0.069273504),
                   (1, 'x5', '~~', 'x5', 0.50240105, 0.081882331),
                   (1, 'x6', '~~', 'x6', 0.26320682, 0.050001969),
                   (1, 'x7', '~~', 'x7', 0.88834256, 0.11979399),
                   (1, 'x8', '~~', 'x8', 0.54071123, 0.094760131),
                   (1, 'x9', '~~', 'x9', 0.65356579, 0.096045113),
                   (1, 'visual', '~~', 'visual', 0.79620837, 0.17157739),
                   (1, 'textual', '~~', 'textual', 0.87944758, 0.13138378),
                   (1, 'speed', '~~', 'speed', 0.32238814, 0.082376125),
                   (1, 'visual', '~~', 'textual', 0.4097389, 0.09545381),
                   (1, 'visual', '~~', 'speed', 0.17805813, 0.066265845),
                   (1, 'textual', '~~', 'speed', 0.18009861, 0.062107082),
                   (1, 'x1', '~1', '', 5.0014036, 0.089695885), (1, 'x2', '~1', '', 6.1512056, 0.07698157),
                   (1, 'x3', '~1', '', 2.271215, 0.082930097), (1, 'x4', '~1', '', 2.7779359, 0.086936871),
                   (1, 'x5', '~1', '', 4.0347236, 0.096391593), (1, 'x6', '~1', '', 1.9256236, 0.07883401),
                   (1, 'x7', '~1', '', 4.2421283, 0.073172197), (1, 'x8', '~1', '', 5.6304582, 0.071697072),
                   (1, 'x9', '~1', '', 5.4652892, 0.069167019), (1, 'visual', '~1', '', 0.0, 0.0),
                   (1, 'textual', '~1', '', 0.0, 0.0), (1, 'speed', '~1', '', 0.0, 0.0),
                   (2, 'visual', '=~', 'x1', 1.0, 0.0), (2, 'visual', '=~', 'x2', 0.57566127, 0.10077203),
                   (2, 'visual', '=~', 'x3', 0.79843088, 0.11172744), (2, 'textual', '=~', 'x4', 1.0, 0.0),
                   (2, 'textual', '=~', 'x5', 1.1199337, 0.066013428),
                   (2, 'textual', '=~', 'x6', 0.93197456, 0.056117311), (2, 'speed', '=~', 'x7', 1.0, 0.0),
                   (2, 'speed', '=~', 'x8', 1.1295234, 0.14506471),
                   (2, 'speed', '=~', 'x9', 1.0090768, 0.13161204),
                   (2, 'x1', '~~', 'x1', 0.65370637, 0.12833792),
                   (2, 'x2', '~~', 'x2', 0.96415826, 0.12341266),
                   (2, 'x3', '~~', 'x3', 0.64057136, 0.10141709),
                   (2, 'x4', '~~', 'x4', 0.34313066, 0.061999045),
                   (2, 'x5', '~~', 'x5', 0.37631926, 0.073315008),
                   (2, 'x6', '~~', 'x6', 0.43708502, 0.066634228),
                   (2, 'x7', '~~', 'x7', 0.62504766, 0.095078701),
                   (2, 'x8', '~~', 'x8', 0.43405915, 0.088326983),
                   (2, 'x9', '~~', 'x9', 0.52214205, 0.085566565),
                   (2, 'visual', '~~', 'visual', 0.70800588, 0.16027722),
                   (2, 'textual', '~~', 'textual', 0.87009215, 0.13066512),
                   (2, 'speed', '~~', 'speed', 0.50500323, 0.11533569),
                   (2, 'visual', '~~', 'textual', 0.42697294, 0.096663206),
                   (2, 'visual', '~~', 'speed', 0.32861224, 0.082034074),
                   (2, 'textual', '~~', 'speed', 0.23612032, 0.073242762),
                   (2, 'x1', '~1', '', 5.0014036, 0.089695885), (2, 'x2', '~1', '', 6.1512056, 0.07698157),
                   (2, 'x3', '~1', '', 2.271215, 0.082930097), (2, 'x4', '~1', '', 2.7779359, 0.086936871),
                   (2, 'x5', '~1', '', 4.0347236, 0.096391593), (2, 'x6', '~1', '', 1.9256236, 0.07883401),
                   (2, 'x7', '~1', '', 4.2421283, 0.073172197), (2, 'x8', '~1', '', 5.6304582, 0.071697072),
                   (2, 'x9', '~1', '', 5.4652892, 0.069167019),
                   (2, 'visual', '~1', '', -0.14769906, 0.12196814),
                   (2, 'textual', '~1', '', 0.57636315, 0.11719028),
                   (2, 'speed', '~1', '', -0.17735025, 0.090135201)]},
 'strict': {'fm': {'npar': 39.0,
                   'chisq': 181.51135,
                   'df': 69.0,
                   'pvalue': 4.6463944e-12,
                   'baseline.chisq': 957.76905,
                   'baseline.df': 72.0,
                   'cfi': 0.87297892,
                   'tli': 0.86745626,
                   'rmsea': 0.10408913,
                   'rmsea.ci.lower': 0.085774984,
                   'rmsea.ci.upper': 0.12268137,
                   'rmsea.pvalue': 2.9681635e-06,
                   'srmr': 0.08826265,
                   'aic': 7508.055,
                   'bic': 7652.6323,
                   'logl': -3715.0275,
                   'unrestricted.logl': -3624.2718},
            'pe': [(1, 'visual', '=~', 'x1', 1.0, 0.0), (1, 'visual', '=~', 'x2', 0.59146037, 0.10393354),
                   (1, 'visual', '=~', 'x3', 0.83660643, 0.11648351), (1, 'textual', '=~', 'x4', 1.0, 0.0),
                   (1, 'textual', '=~', 'x5', 1.1250912, 0.065663777),
                   (1, 'textual', '=~', 'x6', 0.93333037, 0.055714226), (1, 'speed', '=~', 'x7', 1.0, 0.0),
                   (1, 'speed', '=~', 'x8', 1.1207529, 0.15097221),
                   (1, 'speed', '=~', 'x9', 1.0284184, 0.1398028),
                   (1, 'x1', '~~', 'x1', 0.63814132, 0.10212462),
                   (1, 'x2', '~~', 'x2', 1.1298259, 0.10156567),
                   (1, 'x3', '~~', 'x3', 0.77076963, 0.089536986),
                   (1, 'x4', '~~', 'x4', 0.38311892, 0.047329278),
                   (1, 'x5', '~~', 'x5', 0.43503705, 0.057118019),
                   (1, 'x6', '~~', 'x6', 0.35352407, 0.04238607),
                   (1, 'x7', '~~', 'x7', 0.76852612, 0.080299603),
                   (1, 'x8', '~~', 'x8', 0.50119062, 0.07138791),
                   (1, 'x9', '~~', 'x9', 0.57648862, 0.06901953),
                   (1, 'visual', '~~', 'visual', 0.76727548, 0.16374741),
                   (1, 'textual', '~~', 'textual', 0.89359749, 0.13089315),
                   (1, 'speed', '~~', 'speed', 0.34037588, 0.084764729),
                   (1, 'visual', '~~', 'textual', 0.36727284, 0.093818626),
                   (1, 'visual', '~~', 'speed', 0.17446986, 0.065445393),
                   (1, 'textual', '~~', 'speed', 0.17602385, 0.062258843),
                   (1, 'x1', '~1', '', 5.0115692, 0.090362197), (1, 'x2', '~1', '', 6.1328718, 0.076840002),
                   (1, 'x3', '~1', '', 2.3138295, 0.082526373), (1, 'x4', '~1', '', 2.7840491, 0.086479402),
                   (1, 'x5', '~1', '', 4.0290399, 0.09636165), (1, 'x6', '~1', '', 1.9271709, 0.081155864),
                   (1, 'x7', '~1', '', 4.2708047, 0.073095795), (1, 'x8', '~1', '', 5.6222317, 0.071618614),
                   (1, 'x9', '~1', '', 5.461439, 0.069627138), (1, 'visual', '~1', '', 0.0, 0.0),
                   (1, 'textual', '~1', '', 0.0, 0.0), (1, 'speed', '~1', '', 0.0, 0.0),
                   (2, 'visual', '=~', 'x1', 1.0, 0.0), (2, 'visual', '=~', 'x2', 0.59146037, 0.10393354),
                   (2, 'visual', '=~', 'x3', 0.83660643, 0.11648351), (2, 'textual', '=~', 'x4', 1.0, 0.0),
                   (2, 'textual', '=~', 'x5', 1.1250912, 0.065663777),
                   (2, 'textual', '=~', 'x6', 0.93333037, 0.055714226), (2, 'speed', '=~', 'x7', 1.0, 0.0),
                   (2, 'speed', '=~', 'x8', 1.1207529, 0.15097221),
                   (2, 'speed', '=~', 'x9', 1.0284184, 0.1398028),
                   (2, 'x1', '~~', 'x1', 0.63814132, 0.10212462),
                   (2, 'x2', '~~', 'x2', 1.1298259, 0.10156567),
                   (2, 'x3', '~~', 'x3', 0.77076963, 0.089536986),
                   (2, 'x4', '~~', 'x4', 0.38311892, 0.047329278),
                   (2, 'x5', '~~', 'x5', 0.43503705, 0.057118019),
                   (2, 'x6', '~~', 'x6', 0.35352407, 0.04238607),
                   (2, 'x7', '~~', 'x7', 0.76852612, 0.080299603),
                   (2, 'x8', '~~', 'x8', 0.50119062, 0.07138791),
                   (2, 'x9', '~~', 'x9', 0.57648862, 0.06901953),
                   (2, 'visual', '~~', 'visual', 0.65678329, 0.14999216),
                   (2, 'textual', '~~', 'textual', 0.87591498, 0.13229454),
                   (2, 'speed', '~~', 'speed', 0.47838674, 0.11559812),
                   (2, 'visual', '~~', 'textual', 0.42202438, 0.094918155),
                   (2, 'visual', '~~', 'speed', 0.33077674, 0.081290538),
                   (2, 'textual', '~~', 'speed', 0.23563484, 0.073769184),
                   (2, 'x1', '~1', '', 5.0115692, 0.090362197), (2, 'x2', '~1', '', 6.1328718, 0.076840002),
                   (2, 'x3', '~1', '', 2.3138295, 0.082526373), (2, 'x4', '~1', '', 2.7840491, 0.086479402),
                   (2, 'x5', '~1', '', 4.0290399, 0.09636165), (2, 'x6', '~1', '', 1.9271709, 0.081155864),
                   (2, 'x7', '~1', '', 4.2708047, 0.073095795), (2, 'x8', '~1', '', 5.6222317, 0.071618614),
                   (2, 'x9', '~1', '', 5.461439, 0.069627138),
                   (2, 'visual', '~1', '', -0.1573491, 0.11959801),
                   (2, 'textual', '~1', '', 0.57472185, 0.11758993),
                   (2, 'speed', '~1', '', -0.17624664, 0.090002718)]},
 'anova': {'a12': (8.1922003, 6, 0.22435775),
           'a23': (40.059287, 6, 4.4345662e-07),
           'a34': (17.408514, 9, 0.042690011)}}
# fmt: on


def test_invariance_labels_and_partial_spelling(hs: pd.DataFrame) -> None:
    # R (lavaan 0.6-17): m <- 'visual =~ x1 + a*x2 + x3; textual =~ x4 + x5 + x6; speed =~ x7 + x8 + x9'
    # cfa(m, HolzingerSwineford1939, group = "school"): one label is one parameter in every group
    # chisq 118.2520846, df 49, npar 59, cfi 0.9218170, rmsea 0.0969059, a = 0.5862219 (SE 0.0998519)
    lab = HS_MODEL.replace("x1 + x2", "x1 + a*x2")
    res = S.measurement_invariance(lab, hs, "school", levels=["configural"])
    f = res.fits.loc["configural"]
    assert f["npar"] == 59 and f["df"] == 49
    assert f["chisq"] == pytest.approx(118.2520846, abs=1e-5) and f["cfi"] == pytest.approx(
        0.9218170, abs=1e-6
    )
    assert f["rmsea"] == pytest.approx(0.0969059, abs=1e-6)
    tab = res.parameters["configural"]
    x2 = tab[(tab["op"] == "=~") & (tab["rhs"] == "x2")]
    assert x2["est"].to_numpy() == pytest.approx([0.5862219] * 2, abs=1e-5)
    assert x2["se"].to_numpy() == pytest.approx([0.0998519] * 2, abs=1e-5)
    # group.partial may be written with spaces, as lavaan accepts "x3 ~ 1"
    spaced = S.measurement_invariance(HS_MODEL, hs, "school", levels=["scalar"], partial=["x3 ~ 1", " x7~1"])
    assert spaced.fits.loc["scalar", "chisq"] == pytest.approx(129.422, abs=5e-4)
    one = S.measurement_invariance(HS_MODEL, hs, "school", levels=["scalar"], partial="x3~1")
    assert one.partial == ("x3~1",)
    with pytest.raises(ValueError, match="not in the model: x10~1"):
        S.measurement_invariance(HS_MODEL, hs, "school", partial=["x10 ~ 1"])


def test_invariance_warns_on_non_convergence(inv: S.InvarianceResult) -> None:
    import dataclasses

    bad = dataclasses.replace(inv, converged={**inv.converged, "strict": False})
    assert "did not converge for strict" in " ".join(bad.explain().split())
    assert "tidak konvergen untuk ketat" in " ".join(bad.explain(language="id").split())
    text = " ".join(inv.explain().split())
    assert "This is the last level tested" in text and "Go on to the next level" in text
    assert "Ini tingkat terakhir yang diuji" in " ".join(inv.explain(language="id").split())


def test_bartlett_factor_scores_match_lavaan(fits: dict[str, S.SEMResult], fiml_fit: S.SEMResult) -> None:
    # R (lavaan 0.6-17): lavPredict(fit, method = "Bartlett") for hs (rows 1, 2, 3, 301), pd (rows 1, 2, 75) and
    # the FIML fit cfa(HS.model, HSm, missing = "ml") (rows 1, 13, 14, 15; rows 13-15 have missing answers)
    ref = {
        "hs": (
            [0, 1, 2, 300],
            [
                [-1.36953833179, -0.09954953104, 0.23183680419],
                [0.07592893985, -1.19815080261, 0.98864250779],
                [-0.56109959182, -2.10473911970, -1.12167739211],
                [-0.06199719310, 0.96929510663, 0.47352810255],
            ],
        ),
        "pd": (
            [0, 1, 74],
            [
                [-0.5490686305, -3.0481784147, -2.2243596692],
                [0.1526284543, -3.8429977117, -0.4486470355],
                [-0.1305105978, -2.9737800483, -3.5333884331],
            ],
        ),
    }
    for name, (rows, vals) in ref.items():
        got = fits[name].factor_scores(method="bartlett").iloc[rows].to_numpy()
        assert got == pytest.approx(np.array(vals), abs=1e-5), name
    fiml = fiml_fit.factor_scores(method="Bartlett").iloc[[0, 12, 13, 14]].to_numpy()
    assert fiml == pytest.approx(
        np.array(
            [
                [-1.24255127223, -0.19541358596, 0.24128211065],
                [0.09814923965, -0.20319703525, 0.32398007993],
                [0.46468703392, 0.28697985780, -0.73867399022],
                [0.93863704550, 1.35027150490, 0.22357202018],
            ]
        ),
        abs=1e-5,
    )
    new = fits["hs"].factor_scores(fits["hs"].data.head(4), method="bartlett")
    assert new.to_numpy() == pytest.approx(np.array(ref["hs"][1][:3] + [new.iloc[3].tolist()]), abs=1e-5)
    with pytest.raises(ValueError, match="'regression' or 'bartlett'"):
        fits["hs"].factor_scores(method="anderson")
    for name in ("hs_second", "hs_cov"):
        with pytest.raises(ValueError, match="second-order"):
            fits[name].factor_scores(method="bartlett")
    path = S.sem("x4 ~ x1 + x2", fits["hs"].data)
    with pytest.raises(ValueError, match="second-order"):
        path.factor_scores(method="bartlett")
    heywood = S.cfa("f =~ x1 + x2 + x3\n x1 ~~ 0*x1", fits["hs"].data)
    with pytest.raises(ValueError, match="residual variance is zero"):
        heywood.factor_scores(method="bartlett")


# R (lavaan 0.6-17): residuals(fit, type = ...)$cov, lower triangle by column (6 decimals); hs and pd models
REF_ZRES = {
    "hs": {
        "normalized": [
            -0.0,
            -0.492636,
            -0.125369,
            1.15943,
            -0.152761,
            0.983478,
            -2.423182,
            -0.654862,
            2.405052,
            1e-06,
            1.538862,
            -0.213831,
            -0.458578,
            0.507166,
            -3.272862,
            -0.895536,
            1.248801,
            0.0,
            -1.169784,
            -2.605716,
            -0.436234,
            -1.450105,
            -0.199542,
            2.419707,
            0.0,
            0.070122,
            -0.129836,
            0.625344,
            -1.161761,
            0.8084,
            0.0,
            0.047902,
            -0.617224,
            -0.623561,
            1.125906,
            0.0,
            -0.24036,
            -0.374985,
            0.957804,
            0.0,
            1.169548,
            -0.625486,
            0.0,
            -0.50355,
            0.0,
        ],
        "standardized": [
            -0.0,
            -1.996059,
            -0.996917,
            2.679217,
            -0.359319,
            2.155319,
            -3.77309,
            -1.380015,
            4.077483,
            1e-06,
            2.688983,
            -0.284151,
            -0.590711,
            0.680812,
            -3.654099,
            -1.119244,
            1.60622,
            0.0,
            -1.899358,
            -4.15702,
            -0.710675,
            -1.858346,
            -0.299925,
            3.517659,
            0.0,
            1.545167,
            -2.588014,
            0.8653,
            -2.020999,
            1.2252,
            0.0,
            0.941649,
            -0.842235,
            -1.098902,
            1.7011,
            0.0,
            -0.325766,
            -0.64081,
            1.423003,
            0.0,
            4.82307,
            -2.324602,
            0.0,
            -4.132057,
            0.0,
        ],
        "standardized.mplus": [
            -0.0,
            -2.196354,
            -1.198838,
            2.464624,
            -0.362222,
            2.032142,
            -3.786734,
            -1.456372,
            4.061944,
            1e-06,
            2.691999,
            -0.283069,
            -0.609659,
            0.661167,
            -3.800322,
            -1.137251,
            1.517036,
            0.0,
            -1.947538,
            -4.443301,
            -0.701366,
            -1.881503,
            -0.304654,
            3.327817,
            0.0,
            0.856459,
            None,
            0.839134,
            -2.049016,
            1.237452,
            0.0,
            0.633141,
            -0.837476,
            -1.099669,
            1.722834,
            0.0,
            -0.320646,
            -0.635185,
            1.435626,
            0.0,
            3.804086,
            -2.771459,
            0.0,
            None,
            0.0,
        ],
    },
    "pd": {
        "normalized": [
            0.0,
            -0.003555,
            -0.020251,
            0.254094,
            -0.666181,
            0.253151,
            0.951845,
            1.012509,
            -0.413435,
            -0.395887,
            0.195183,
            1e-06,
            0.012423,
            -0.408322,
            -0.501113,
            -0.004163,
            0.598138,
            0.51722,
            -0.522428,
            -0.493078,
            -0.066872,
            0.0,
            -0.71662,
            -0.565992,
            -0.471476,
            0.493047,
            0.182068,
            -0.356728,
            -0.517296,
            -0.366595,
            -0.042246,
            -0.031336,
            0.450273,
            -0.199932,
            -0.150807,
            0.258824,
            -0.040259,
            -0.107598,
            0.077015,
            -0.499805,
            0.114712,
            -0.112847,
            0.201751,
            0.098483,
            0.272597,
            0.013848,
            -0.008831,
            0.082814,
            -0.731667,
            0.001501,
            -0.354798,
            0.008495,
            -0.075258,
            0.367239,
            0.049447,
            0.209251,
            -0.034869,
            -0.288621,
            0.07249,
            -0.288969,
            0.02882,
            -0.034238,
            0.091625,
            -0.00895,
            0.22015,
            0.030902,
        ],
        "standardized": [
            0.0,
            -0.496261,
            -0.388684,
            0.592922,
            -1.053423,
            0.451688,
            2.149326,
            2.403878,
            -0.796928,
            -0.93252,
            0.475455,
            1e-06,
            0.809796,
            -1.128585,
            -0.886132,
            -0.008007,
            1.555439,
            1.328181,
            -1.120038,
            -1.457737,
            -0.193627,
            0.0,
            -1.370353,
            -0.849254,
            -0.734373,
            0.991403,
            0.365083,
            -0.629023,
            -1.07076,
            -0.745804,
            -1.62659,
            -0.146526,
            1.87368,
            -2.050161,
            -1.996386,
            0.978144,
            -0.224053,
            -0.624883,
            1.02377,
            -1.411179,
            1.25339,
            -0.338807,
            1.198576,
            0.339249,
            0.890252,
            0.799277,
            -0.040474,
            0.255743,
            -1.980594,
            0.017847,
            -1.257971,
            0.510949,
            -0.396616,
            1.433695,
            0.286542,
            1.937624,
            -1.530561,
            -1.113161,
            0.361488,
            -1.673136,
            0.349503,
            -0.13637,
            0.988729,
            -0.495947,
            1.259011,
            1.798429,
        ],
        "standardized.mplus": [
            0.0,
            None,
            None,
            0.567442,
            -1.146496,
            0.421466,
            1.859185,
            1.951384,
            -0.854116,
            -1.038347,
            0.448978,
            1e-06,
            0.272527,
            -1.363119,
            -0.940032,
            -0.007698,
            1.428847,
            1.227011,
            -1.260417,
            -1.740942,
            -0.197983,
            0.0,
            -1.563357,
            -0.901652,
            -0.760187,
            0.922618,
            0.36357,
            -0.663148,
            -1.178177,
            -0.817089,
            None,
            -0.146313,
            1.452303,
            None,
            None,
            0.861894,
            -0.280331,
            -0.841051,
            0.439241,
            -1.628939,
            0.638722,
            -0.373785,
            0.810626,
            0.30228,
            0.766852,
            0.198893,
            -0.039867,
            0.26492,
            -2.581142,
            0.015754,
            -1.591481,
            0.15442,
            -0.446164,
            1.095372,
            0.242233,
            1.013627,
            None,
            -1.512053,
            0.354935,
            None,
            0.232348,
            -0.142646,
            0.566974,
            None,
            0.911137,
            0.304013,
        ],
    },
}


def test_standardized_residuals_match_lavaan(fits: dict[str, S.SEMResult]) -> None:
    for name in ("hs", "pd"):
        fit = fits[name]
        p = len(fit.observed)
        for kind, ref in REF_ZRES[name].items():
            z = fit.residuals(kind).to_numpy()
            ours = [z[i, j] for j in range(p) for i in range(j, p)]
            for got, want in zip(ours, ref, strict=True):
                if want is None:
                    assert np.isnan(got), (name, kind)
                else:
                    # 1e-3: z of a residual of about -0.0006 (x1, x2 in pd) depends on the 7th decimal of the
                    # estimates, where lavaan's own optimiser settings change it by 3e-4
                    assert got == pytest.approx(want, abs=1e-3 if kind == "standardized" else 1e-4), (
                        name,
                        kind,
                    )
    hs = fits["hs"]
    assert hs.residuals().equals(hs.residual_covariances) and hs.residuals("cor").equals(
        hs.residual_correlations
    )
    assert hs.residuals("cor.bollen").equals(hs.residual_correlations)
    with pytest.raises(ValueError, match="type must be"):
        hs.residuals("weird")
    with pytest.raises(ValueError, match="right of ~"):
        fits["hs_cov"].residuals("standardized")


def test_standardized_residuals_need_ml_complete(fiml_fit: S.SEMResult, hs: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="ML on complete data"):
        fiml_fit.residuals("normalized")
    with pytest.raises(ValueError, match="ML on complete data"):
        S.cfa(HS_MODEL, hs, estimator="MLR").residuals("standardized.mplus")
    assert fiml_fit.residuals("raw").shape == (9, 9)


def test_residual_check_reports_standardized_residuals(
    fits: dict[str, S.SEMResult], fiml_fit: S.SEMResult
) -> None:
    by = {r.key: r for r in fits["hs"].report().results}
    res = by["sem_residuals"]
    # lavaan: residuals(fit, type = "standardized"): 10 pairs beyond 2.58, the largest x7-x8 with z = 4.823
    assert res.details["std_residuals_beyond_2.58"] == 10
    a, b, z = res.details["max_std_residual"]
    assert (a, b) == ("x7", "x8") and z == pytest.approx(4.82307, abs=1e-3)
    text = " ".join(fits["hs"].explain().split())
    assert "Standardised residuals (z): 10 pair(s) beyond +/-2.58; the largest is x7-x8 (z = 4.82)" in text
    assert "Residual terstandar (z): 10 pasangan" in " ".join(fits["hs"].explain(language="id").split())
    fiml_res = {r.key: r for r in fiml_fit.report().results}["sem_residuals"]
    assert fiml_res.details["max_std_residual"] is None
    # a large sample with a small unmodelled residual covariance: correlations fine, z large
    rng = np.random.default_rng(7)
    n = 4000
    f = rng.normal(size=n)
    e = rng.normal(size=(n, 4)) * 0.6
    e[:, 1] += 0.15 * e[:, 0]
    big_n = pd.DataFrame(0.8 * f[:, None] + e, columns=["a", "b", "c", "d"])
    r = {x.key: x for x in S.cfa("f =~ a + b + c + d", big_n).report().results}["sem_residuals"]
    assert r.problem is False and r.details["std_residuals_beyond_2.58"] >= 1
    assert "too small to matter" in r.text("meaning", "en") and "terlalu kecil" in r.text("meaning", "id")


# R (lavaan 0.6-17), estimator = "MLM": cfa(HS.model, HS, estimator = "MLM") and sem(MED_MODEL, PD, estimator =
# "MLM"): fitMeasures(), parameterEstimates() (est, se), standardizedSolution() (est.std, se); anova(f1, f0) with
# f0 = cfa(HS.model, HS, estimator = "MLM", orthogonal = TRUE) (method = "satorra.bentler.2001")
REF_MLM = {
    "anova": {"chisq": 55.8994995225851, "df": 3, "p": 4.41359661378282e-12},
    "hs": {
        "fm": {
            "aic": 7517.489853,
            "baseline.chisq.scaled": 789.2975042,
            "baseline.chisq.scaling.factor": 1.16413847,
            "baseline.pvalue.scaled": 0.0,
            "bic": 7595.339169,
            "cfi.robust": 0.9315921721,
            "cfi.scaled": 0.9245028914,
            "chisq": 85.30552177,
            "chisq.scaled": 80.87178349,
            "chisq.scaling.factor": 1.054824292,
            "df": 24.0,
            "df.scaled": 24.0,
            "ifi.scaled": 0.9256866994,
            "nfi.scaled": 0.8975395424,
            "nnfi.robust": 0.8973882581,
            "pnfi.scaled": 0.5983596949,
            "pvalue": 8.502553217e-09,
            "pvalue.scaled": 4.416190014e-08,
            "rfi.scaled": 0.8463093135,
            "rmsea.ci.lower.robust": 0.06971129973,
            "rmsea.ci.lower.scaled": 0.06841236173,
            "rmsea.ci.upper.robust": 0.1133958156,
            "rmsea.ci.upper.scaled": 0.1098293921,
            "rmsea.pvalue.robust": 0.001211058944,
            "rmsea.pvalue.scaled": 0.001277218741,
            "rmsea.robust": 0.09112753373,
            "rmsea.scaled": 0.08872776771,
            "rni.robust": 0.9315921721,
            "rni.scaled": 0.9245028914,
            "srmr": 0.06520505718,
            "tli.robust": 0.8973882581,
            "tli.scaled": 0.8867543371,
        },
        "pe": [
            ("visual", "=~", "x1", 1, 0),
            ("visual", "=~", "x2", 0.55350029, 0.10328946),
            ("visual", "=~", "x3", 0.72937021, 0.11456023),
            ("textual", "=~", "x4", 1, 0),
            ("textual", "=~", "x5", 1.11307658, 0.06640381),
            ("textual", "=~", "x6", 0.92614624, 0.05976417),
            ("speed", "=~", "x7", 1, 0),
            ("speed", "=~", "x8", 1.17995084, 0.15209769),
            ("speed", "=~", "x9", 1.08153016, 0.13239801),
            ("x1", "~~", "x1", 0.54905397, 0.13835434),
            ("x2", "~~", "x2", 1.13383902, 0.10743573),
            ("x3", "~~", "x3", 0.84432405, 0.084561),
            ("x4", "~~", "x4", 0.37117299, 0.05000163),
            ("x5", "~~", "x5", 0.44625507, 0.05804385),
            ("x6", "~~", "x6", 0.35620266, 0.04625807),
            ("x7", "~~", "x7", 0.79939164, 0.07861806),
            ("x8", "~~", "x8", 0.48769708, 0.07426921),
            ("x9", "~~", "x9", 0.56613129, 0.06794659),
            ("visual", "~~", "visual", 0.80931598, 0.16730783),
            ("textual", "~~", "textual", 0.97949137, 0.1207967),
            ("speed", "~~", "speed", 0.38374765, 0.08280166),
            ("visual", "~~", "textual", 0.40823244, 0.08220985),
            ("visual", "~~", "speed", 0.2622246, 0.05507179),
            ("textual", "~~", "speed", 0.17349468, 0.0552786),
        ],
        "ss": [
            ("visual", "=~", "x1", 0.77188042, 0.06621475),
            ("visual", "=~", "x2", 0.42360099, 0.05705748),
            ("visual", "=~", "x3", 0.58113232, 0.053477),
            ("textual", "=~", "x4", 0.85158222, 0.02491796),
            ("textual", "=~", "x5", 0.85506545, 0.02149523),
            ("textual", "=~", "x6", 0.83801007, 0.02263565),
            ("speed", "=~", "x7", 0.56951468, 0.05190984),
            ("speed", "=~", "x8", 0.72304443, 0.04521311),
            ("speed", "=~", "x9", 0.66500922, 0.04432506),
            ("x1", "~~", "x1", 0.40420062, 0.10221973),
            ("x2", "~~", "x2", 0.8205622, 0.04833921),
            ("x3", "~~", "x3", 0.66228522, 0.06215442),
            ("x4", "~~", "x4", 0.27480772, 0.04243939),
            ("x5", "~~", "x5", 0.26886308, 0.03675966),
            ("x6", "~~", "x6", 0.29773912, 0.03793781),
            ("x7", "~~", "x7", 0.67565302, 0.05912683),
            ("x8", "~~", "x8", 0.47720675, 0.06538217),
            ("x9", "~~", "x9", 0.55776274, 0.05895315),
            ("visual", "~~", "visual", 1, 0),
            ("textual", "~~", "textual", 1, 0),
            ("speed", "~~", "speed", 1, 0),
            ("visual", "~~", "textual", 0.4585093, 0.07202976),
            ("visual", "~~", "speed", 0.47053454, 0.07286745),
            ("textual", "~~", "speed", 0.28298473, 0.07477616),
        ],
    },
    "pd": {
        "fm": {
            "aic": 3157.581887,
            "baseline.chisq.scaled": 750.3878944,
            "baseline.chisq.scaling.factor": 0.9737018559,
            "baseline.pvalue.scaled": 0.0,
            "bic": 3229.424018,
            "cfi.robust": 0.992997098,
            "cfi.scaled": 0.9928510943,
            "chisq": 38.12521823,
            "chisq.scaled": 39.97126252,
            "chisq.scaling.factor": 0.9538157123,
            "df": 35.0,
            "df.scaled": 35.0,
            "ifi.scaled": 0.9930509552,
            "nfi.scaled": 0.9467325328,
            "nnfi.robust": 0.9889954398,
            "pnfi.scaled": 0.6024661573,
            "pvalue": 0.3291803532,
            "pvalue.scaled": 0.2587962699,
            "rfi.scaled": 0.9162939802,
            "rmsea.ci.lower.robust": 0.0,
            "rmsea.ci.lower.scaled": 0.0,
            "rmsea.ci.upper.robust": 0.09491995848,
            "rmsea.ci.upper.scaled": 0.09832060773,
            "rmsea.pvalue.robust": 0.5472252401,
            "rmsea.pvalue.scaled": 0.5322153149,
            "rmsea.robust": 0.04250117443,
            "rmsea.scaled": 0.04351797665,
            "rni.robust": 0.992997098,
            "rni.scaled": 0.9928510943,
            "srmr": 0.0444175458,
            "tli.robust": 0.9889954398,
            "tli.scaled": 0.9887660053,
        },
        "pe": [
            ("ind60", "=~", "x1", 1, 0),
            ("ind60", "=~", "x2", 2.18036773, 0.14358745),
            ("ind60", "=~", "x3", 1.8185113, 0.13914134),
            ("dem60", "=~", "y1", 1, 0),
            ("dem60", "=~", "y2", 1.2567465, 0.14020491),
            ("dem60", "=~", "y3", 1.05771677, 0.13418577),
            ("dem60", "=~", "y4", 1.26478654, 0.12683642),
            ("dem65", "=~", "y5", 1, 0),
            ("dem65", "=~", "y6", 1.1856963, 0.171195),
            ("dem65", "=~", "y7", 1.27951218, 0.16630507),
            ("dem65", "=~", "y8", 1.26594698, 0.17110732),
            ("dem60", "~", "ind60", 1.48300054, 0.33786959),
            ("dem65", "~", "ind60", 0.57233619, 0.20616327),
            ("dem65", "~", "dem60", 0.83734481, 0.08642603),
            ("y1", "~~", "y5", 0.62367107, 0.41874631),
            ("y2", "~~", "y4", 1.31311258, 0.74130906),
            ("y2", "~~", "y6", 2.15286127, 0.8758325),
            ("y3", "~~", "y7", 0.79496028, 0.58190231),
            ("y4", "~~", "y8", 0.34822604, 0.39354761),
            ("y6", "~~", "y8", 1.35616712, 0.72963077),
            ("x1", "~~", "x1", 0.08154935, 0.01803886),
            ("x2", "~~", "x2", 0.11980648, 0.07264976),
            ("x3", "~~", "x3", 0.46670258, 0.08570636),
            ("y1", "~~", "y1", 1.89139552, 0.41029202),
            ("y2", "~~", "y2", 7.37286854, 1.30381195),
            ("y3", "~~", "y3", 5.0674621, 0.9966263),
            ("y4", "~~", "y4", 3.1479048, 0.7764806),
            ("y5", "~~", "y5", 2.35097047, 0.56168139),
            ("y6", "~~", "y6", 4.95396775, 0.96787593),
            ("y7", "~~", "y7", 3.43137392, 0.58660757),
            ("y8", "~~", "y8", 3.25408501, 0.84974218),
            ("ind60", "~~", "ind60", 0.44843715, 0.07245694),
            ("dem60", "~~", "dem60", 3.95603311, 0.87006166),
            ("dem65", "~~", "dem65", 0.17248133, 0.22011413),
            ("ind", ":=", "a*b", 1.24178281, 0.33082875),
            ("total", ":=", "c+a*b", 1.814119, 0.37025535),
        ],
        "ss": [
            ("ind60", "=~", "x1", 0.91985292, 0.02165332),
            ("ind60", "=~", "x2", 0.97303256, 0.01647339),
            ("ind60", "=~", "x3", 0.87213856, 0.02964075),
            ("dem60", "=~", "y1", 0.85042586, 0.03968111),
            ("dem60", "=~", "y2", 0.71712207, 0.05968518),
            ("dem60", "=~", "y3", 0.72234963, 0.06371642),
            ("dem60", "=~", "y4", 0.84570951, 0.04435399),
            ("dem65", "=~", "y5", 0.80801752, 0.05577083),
            ("dem65", "=~", "y6", 0.74600706, 0.05419489),
            ("dem65", "=~", "y7", 0.82367343, 0.03592807),
            ("dem65", "=~", "y8", 0.82784127, 0.05192495),
            ("dem60", "~", "ind60", 0.44671298, 0.10836756),
            ("dem65", "~", "ind60", 0.18225933, 0.06378294),
            ("dem65", "~", "dem60", 0.88522897, 0.04966454),
            ("y1", "~~", "y5", 0.29576095, 0.16197619),
            ("y2", "~~", "y4", 0.27256678, 0.12326359),
            ("y2", "~~", "y6", 0.35622239, 0.13253963),
            ("y3", "~~", "y7", 0.19064093, 0.13734412),
            ("y4", "~~", "y8", 0.10880178, 0.11864104),
            ("y6", "~~", "y8", 0.33777086, 0.13410432),
            ("x1", "~~", "x1", 0.15387061, 0.03983573),
            ("x2", "~~", "x2", 0.05320764, 0.0320583),
            ("x3", "~~", "x3", 0.23937433, 0.05170167),
            ("y1", "~~", "y1", 0.27677586, 0.06749169),
            ("y2", "~~", "y2", 0.48573594, 0.08560312),
            ("y3", "~~", "y3", 0.47821102, 0.09205107),
            ("y4", "~~", "y4", 0.28477542, 0.07502118),
            ("y5", "~~", "y5", 0.34710769, 0.09012761),
            ("y6", "~~", "y6", 0.44347346, 0.08085955),
            ("y7", "~~", "y7", 0.32156208, 0.059186),
            ("y8", "~~", "y8", 0.31467883, 0.08597124),
            ("ind60", "~~", "ind60", 1, 0),
            ("dem60", "~~", "dem60", 0.80044751, 0.09681838),
            ("dem65", "~~", "dem65", 0.03900476, 0.0500803),
        ],
    },
}


def _find(tab: pd.DataFrame, lhs: str, op: str, rhs: str) -> pd.Series:
    sel = tab[(tab["lhs"] == lhs) & (tab["op"] == op) & (tab["rhs"] == rhs)]
    if not len(sel):
        sel = tab[(tab["lhs"] == rhs) & (tab["op"] == op) & (tab["rhs"] == lhs)]
    return sel.iloc[0]


@pytest.fixture(scope="module")
def mlm_fits(hs: pd.DataFrame, pdem: pd.DataFrame) -> dict[str, S.SEMResult]:
    return {"hs": S.cfa(HS_MODEL, hs, estimator="MLM"), "pd": S.sem(MED_MODEL, pdem, estimator="mlm")}


def test_mlm_matches_lavaan(mlm_fits: dict[str, S.SEMResult], hs: pd.DataFrame) -> None:
    for name, fit in mlm_fits.items():
        ref = REF_MLM[name]
        assert fit.estimator == "MLM"
        for key, val in ref["fm"].items():
            tol = 1e-3 if abs(val) > 50 else 1e-5
            assert fit.fit_measures[key] == pytest.approx(val, abs=tol), (name, key)
        assert "scaling.factor.h1" not in fit.fit_measures.index
        for lhs, op, rhs, est, se in ref["pe"]:
            got = fit.defined.set_index("name").loc[lhs] if op == ":=" else _find(fit.estimates, lhs, op, rhs)
            assert got["est"] == pytest.approx(est, abs=1e-4) and got["se"] == pytest.approx(se, abs=1e-5), (
                lhs,
                rhs,
            )
        for lhs, op, rhs, est, se in ref["ss"]:
            got = _find(fit.standardized, lhs, op, rhs)
            assert got["est.std"] == pytest.approx(est, abs=1e-5) and got["se"] == pytest.approx(se, abs=1e-5)
    # modification indices are the expected-information ones, as lavaan: modindices(f1)
    mi = mlm_fits["hs"].modification_indices
    assert len(mi) == 54 and mi.iloc[0]["mi"] == pytest.approx(36.411, abs=1e-3)
    assert mi.iloc[1]["epc"] == pytest.approx(0.536, abs=5e-4) and mi.iloc[2]["sepc.all"] == pytest.approx(
        -0.349, abs=5e-4
    )
    comp = mlm_fits["hs"].compare(S.cfa(HS_MODEL, hs, estimator="MLM", orthogonal=True))
    assert comp.details["method"] == "satorra.bentler.2001"
    row = comp.details["table"].iloc[1]
    assert row["Chisq diff"] == pytest.approx(REF_MLM["anova"]["chisq"], abs=1e-4)
    assert row["Pr(>Chisq)"] == pytest.approx(REF_MLM["anova"]["p"], rel=1e-3)


def test_mlm_reading_and_errors(mlm_fits: dict[str, S.SEMResult], hs: pd.DataFrame) -> None:
    fit = mlm_fits["hs"]
    text = " ".join(fit.explain().split())
    assert "Satorra-Bentler scaled chi-square (MLM)" in text and "With MLM the chi-square is scaled" in text
    assert "Chi-square test of exact fit (scaled, MLM)" in text
    assert "You used MLM" in text and "Satorra & Bentler, 1994" in text
    text_id = " ".join(fit.explain(language="id").split())
    assert "Satorra-Bentler (MLM)" in text_id and "Anda memakai MLM" in text_id
    assert "Satorra-Bentler scaled chi-square" in fit.write_up(
        "en"
    ) and "Satorra-Bentler robust corrections (MLM)" in fit.write_up("en")
    assert "terskala Satorra-Bentler" in fit.write_up(
        "id"
    ) and "koreksi robust Satorra-Bentler (MLM)" in fit.write_up("id")
    by = {r.key: r for r in fit.report().results}
    assert by["sem_normality"].problem is False and by["sem_normality"].outcome == "nonnormal_mlr"
    assert by["sem_cfi"].statistic == pytest.approx(REF_MLM["hs"]["fm"]["cfi.robust"], abs=1e-6)
    with pytest.raises(ValueError, match="MLM"):
        S.cfa(HS_MODEL, hs.assign(x1=hs["x1"].mask(hs.index < 3)), estimator="MLM", missing="ml")
    with pytest.raises(ValueError, match="estimator='MLR'"):
        S.sem(COV_MODEL, hs, estimator="MLM")
    with pytest.raises(ValueError, match="'MLM'"):
        S.cfa(HS_MODEL, hs, estimator="WLSMV")
    with pytest.raises(ValueError, match="same estimator"):
        fit.compare(S.cfa(HS_MODEL, hs, orthogonal=True))
    with pytest.raises(ValueError, match="MLM"):
        S.cfa("f =~ x1 + x2", hs, estimator="MLM")


def test_cor_bentler_residuals_match_lavaan(fits: dict[str, S.SEMResult]) -> None:
    # R: r <- residuals(cfa(HS.model, HS), type = "cor.bentler")$cov; r[lower.tri(r, diag = TRUE)][1:12]
    want = [-0.00000008, -0.029623729, -0.007896655, 0.071319099, -0.009176240, 0.060186392, -0.139981761]
    want += [-0.038680375, 0.148811459, 0.000000522, 0.093680833, -0.012468313]
    r = fits["hs"].residuals("cor.bentler").to_numpy()
    got = [r[i, j] for j in range(9) for i in range(j, 9)][:12]
    assert got == pytest.approx(want, abs=1e-6)


def test_bollen_stine_bootstrap(
    fits: dict[str, S.SEMResult], fiml_fit: S.SEMResult, pdem: pd.DataFrame
) -> None:
    # R (lavaan 0.6-17): set.seed(2027); sem(PD_MODEL, PoliticalDemocracy, test = "bollen.stine", bootstrap = 2000)
    # gives p = 0.4405 (881 of 2000 larger); plainmetrics with 2000 draws (seed 2027) gave 0.432, within Monte Carlo
    # error (SE 0.011). For cfa(HS.model) both give p = 0 (chi-square 85.31 far beyond every bootstrap value).
    import dataclasses

    fit = S.sem(PD_MODEL, pdem)
    bs = fit.bollen_stine(n_boot=100, seed=5)
    assert bs["chisq"] == pytest.approx(38.125, abs=1e-3) and bs["df"] == 35 and bs["n_ok"] == 100
    assert 0.25 < bs["pvalue"] < 0.65 and bs["pvalue"] == bs["boot.larger"] / bs["n_ok"]
    assert S.sem(PD_MODEL, pdem).bollen_stine(n_boot=100, seed=5).equals(bs)
    text = " ".join(fit.explain().split())
    assert (
        "The Bollen-Stine bootstrap (100 resamples), which does not assume normal data" in text
        and "agrees" in text
    )
    assert "Bootstrap Bollen-Stine (100 sampel ulang)" in " ".join(fit.explain(language="id").split())
    assert "Bollen-Stine bootstrap p-value (100 resamples)" in fit.write_up("en")
    assert "bootstrap Bollen-Stine (100 sampel ulang)" in fit.write_up("id")
    by = {r.key: r for r in fit.report().results}
    assert by["sem_chisq"].details["bollen_stine_p"] == bs["pvalue"]
    hs = dataclasses.replace(fits["hs"])
    assert hs.bollen_stine(n_boot=30, seed=1)["pvalue"] == 0.0
    hs._bollen_stine = hs._bollen_stine.copy()
    hs._bollen_stine["pvalue"] = 0.3
    assert "which disagrees" in " ".join(hs.explain().split())
    assert "tidak sejalan" in " ".join(hs.explain(language="id").split())
    with pytest.raises(ValueError, match="at least 20"):
        fit.bollen_stine(n_boot=10)
    with pytest.raises(ValueError, match="complete data"):
        fiml_fit.bollen_stine(n_boot=20)
    with pytest.raises(ValueError, match="df = 0"):
        S.cfa("f =~ x1 + x2 + x3", fits["hs"].data).bollen_stine(n_boot=20)


def test_invariance_write_up_levels(hs: pd.DataFrame) -> None:
    res = S.measurement_invariance(HS_MODEL, hs, "school", levels=["scalar", "metric"])
    assert res.levels == ["metric", "scalar"]
    text = res.write_up("en")
    assert "The metric (equal loadings) level gave chi-square = 124.04" in text
    assert "the highest level of invariance supported was metric" in text
    assert "tingkat metrik" in res.write_up("id")


def test_invariance_release_search_matches_lavaan(hs: pd.DataFrame) -> None:
    # R: the chi-square of cfa(HS.model, group = "school", group.equal = ..., group.partial = <one parameter>) for
    # every candidate; the lowest is textual=~x5 (119.434779) for "loadings" and x6~~x6 (178.065849) for
    # c("loadings", "intercepts", "residuals")
    from plainmetrics import _sem_engine as E
    from plainmetrics import _sem_invariance as I

    spec = E.build_spec(parse(HS_MODEL), list(hs.columns), std_lv=False, orthogonal=False, auto_cov_y=True)
    covs, means, ns = [], [], []
    for g in ("Pasteur", "Grant-White"):
        x = hs.loc[hs["school"] == g, spec.observed].to_numpy(dtype=float)
        covs.append(np.cov(x.T, ddof=0))
        means.append(x.mean(axis=0))
        ns.append(len(x))
    par, drop = I._best_release(spec, covs, means, ns, "metric", (), 124.043544)
    assert par == "textual =~ x5" and drop == pytest.approx(124.043544 - 119.434779, abs=1e-4)
    par, drop = I._best_release(spec, covs, means, ns, "strict", (), 181.511345)
    assert par == "x6 ~~ x6" and drop == pytest.approx(181.511345 - 178.065849, abs=1e-4)
    assert (
        I._best_release(spec, covs, means, ns, "scalar", tuple(f"x{i}~1" for i in range(1, 10)), 1.0) is None
    )


def test_invariance_reading_names_the_release(inv: S.InvarianceResult) -> None:
    import dataclasses

    assert "Freeing x3 ~ 1 lowers the chi-square most (by 19.52)" in " ".join(inv.explain().split())
    assert "Membebaskan x3 ~ 1 paling menurunkan chi-square" in " ".join(inv.explain(language="id").split())
    bare = dataclasses.replace(inv, partial_suggestions={})
    assert "Run pm.advise(res) to weigh partial invariance" in " ".join(bare.explain().split())


def test_drop_item_code_runs_for_a_weak_marker_item() -> None:
    rng = np.random.default_rng(3)
    n = 400
    f = rng.normal(size=n)
    df = pd.DataFrame({f"i{k}": (0.8 if k else 0.2) * f + rng.normal(size=n) * 0.6 for k in range(5)})
    model = "f =~ i0 + i1 + i2 + i3 + i4"
    d = pm.advise(S.cfa(model, df)).decision("sem")
    code = d.option("B").code
    assert "i0" in code and "model2" in code
    ns: dict[str, object] = {"model": model, "df": df, "pm": S}
    exec(code, ns)  # noqa: S102 - the advice code, run on its own example
    assert ns["model2"] == "f =~ i1 + i2 + i3 + i4"
    assert ns["fit2"].observed == ["i1", "i2", "i3", "i4"]  # type: ignore[attr-defined]


def test_srmr_mplus_and_rmsea_settings_match_lavaan(
    fits: dict[str, S.SEMResult], fiml_fit: S.SEMResult
) -> None:
    # R: fitMeasures(fit, c("srmr_mplus", "srmr_mplus_nomean", "rmsea.ci.level", "rmsea.close.h0", "rmsea.notclose.h0"))
    ref = {"hs": 0.0652050595246683, "hs_cov": 0.0399729591682277, "pd": 0.044577613039457}
    for name, val in ref.items():
        fm = fits[name].fit_measures
        assert (
            fm["srmr_mplus"] == pytest.approx(val, abs=1e-7) and fm["srmr_mplus_nomean"] == fm["srmr_mplus"]
        )
        assert (fm["rmsea.ci.level"], fm["rmsea.close.h0"], fm["rmsea.notclose.h0"]) == (0.90, 0.05, 0.08)
    assert "srmr_mplus" not in fiml_fit.fit_measures.index


def test_noncentral_chi_square_never_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    from plainmetrics import _sem_engine as E

    assert E.ncx2_cdf(30.0, 24, 5.0) == pytest.approx(stats.ncx2.cdf(30.0, 24, 5.0))
    assert E.ncx2_sf(30.0, 24, 5.0) == pytest.approx(stats.ncx2.sf(30.0, 24, 5.0))
    assert E.ncx2_cdf(30.0, 24, 0.0) == pytest.approx(stats.chi2.cdf(30.0, 24))
    assert E.ncx2_sf(30.0, 24, 0.0) == pytest.approx(stats.chi2.sf(30.0, 24))

    def boom(*args: object, **kwargs: object) -> float:
        raise OverflowError("tgamma too large (older SciPy)")

    monkeypatch.setattr(E.stats.ncx2, "cdf", boom)
    monkeypatch.setattr(E.stats.ncx2, "sf", boom)
    # normal approximation: mean df + nc, variance 2 (df + 2 nc)
    z = (1e6 - 24 - 9e5) / np.sqrt(2 * (24 + 2 * 9e5))
    assert E.ncx2_cdf(1e6, 24, 9e5) == pytest.approx(stats.norm.cdf(z))
    assert E.ncx2_sf(1e6, 24, 9e5) == pytest.approx(stats.norm.sf(z))
    lo, hi = E._rmsea_ci(5e5, 24, 300)
    assert np.isfinite(lo) and np.isfinite(hi)


def test_higher_order_reliability_and_discriminant(fits: dict[str, S.SEMResult], hs: pd.DataFrame) -> None:
    # R: compRelSEM(cfa(paste(HS.model, "; g =~ visual + textual + speed"), HS), higher = "g")
    #    visual 0.6120043211, textual 0.8850613882, speed 0.6858412383, g 0.5636629285
    fit = fits["hs_second"]
    assert fit.reliability["omega"].to_numpy() == pytest.approx(
        [0.6120043211, 0.8850613882, 0.6858412383], abs=1e-6
    )
    assert fit.reliability_higher.loc["g", "omega_l1"] == pytest.approx(0.5636629285, abs=1e-6)
    assert fit.reliability_higher.loc["g", "items"] == 9
    # the visual-g correlation (0.87) is a second-order loading, not a discriminant-validity problem
    assert "g" not in set(fit.reliability["max_r_with"])
    by = {r.key: r for r in fit.report().results}
    assert by["sem_discriminant"].problem is False and by["sem_discriminant"].details["pairs_r"] == []
    assert "The largest factor correlation is 0.47" in by["sem_discriminant"].text("verdict", "en")
    text = " ".join(fit.explain().split())
    assert "Higher-order factor g: omega_L1 = 0.564" in text
    assert "Faktor orde lebih tinggi g: omega_L1 = 0.564" in " ".join(fit.explain(language="id").split())
    assert fits["hs"].reliability_higher.empty
    # only nested factors: no discriminant-validity check at all
    only_nested = S.cfa("f1 =~ x1 + x2 + x3\n g =~ f1 + x4 + x5", hs)
    assert "sem_discriminant" not in {r.key for r in only_nested.report().results}
    assert S.nested(only_nested._spec, "f1", "g") and S.nested(only_nested._spec, "g", "f1")
    assert S.observed_under(only_nested._spec, "g") == ["x1", "x2", "x3", "x4", "x5"]
    assert only_nested.reliability_higher.empty  # g is also measured by observed items
