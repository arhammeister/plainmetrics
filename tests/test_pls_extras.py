"""PLS-SEM extras added in 0.5.0: SRMR and d_ULS, Q-squared by blindfolding, BCa intervals.

References (tests/reference/pls_extras.R -> tests/data/pls_extras_reference.json, R 4.3.3):
* cSEM 0.7.1 calculateSRMR / calculateDL, traditional PLS (.disattenuate = FALSE, path scheme), for the
  saturated and the estimated model of corp_rep (simple, extended with formative constructs) and mobi (ECSI).
* semPLS 1.0-10 qSquared(impfun = meanrep), path weighting, omission distance 7 and 9, by data points and by
  cases (dlines). semPLS needed two one-line fixes for R 4 (class(x) != "matrix" -> !is.matrix(x)).
* boot 1.3-30 boot.ci(type = "bca", L = empinf(type = "jack")): the 1,999 draws are tests/data/pls_bca_draws.csv.
Every difference found is below 1e-12.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_pls_sem import CORP_EXT, CORP_SIMPLE, MOBI

import plainmetrics as pm
from plainmetrics import _pls_extras as px

DATA = Path(__file__).parent / "data"
REF = json.loads((DATA / "pls_extras_reference.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def corp() -> pd.DataFrame:
    return pm.datasets.load("corp_rep")


@pytest.fixture(scope="module")
def mobi() -> pd.DataFrame:
    return pm.datasets.load("mobi")


@pytest.fixture(scope="module")
def fits(corp, mobi):
    kw = {"bootstrap": 0, "tol": 1e-12, "max_iter": 1000}
    return {
        "corp_simple": pm.pls_sem(corp, CORP_SIMPLE, **kw),
        "corp_ext": pm.pls_sem(corp, CORP_EXT, **kw),
        "mobi": pm.pls_sem(mobi, MOBI, **kw),
    }


@pytest.mark.parametrize("name", ["corp_simple", "corp_ext", "mobi"])
def test_srmr_and_duls_match_csem(fits, name):
    res = fits[name].fit_indices()
    tab = res.details["table"]
    ref = REF["fit"][name]
    assert tab.loc["estimated", "srmr"] == pytest.approx(ref["srmr_estimated"], abs=1e-12)
    assert tab.loc["saturated", "srmr"] == pytest.approx(ref["srmr_saturated"], abs=1e-12)
    assert tab.loc["estimated", "d_uls"] == pytest.approx(ref["duls_estimated"], abs=1e-11)
    assert tab.loc["saturated", "d_uls"] == pytest.approx(ref["duls_saturated"], abs=1e-11)


def test_srmr_verdicts(fits, monkeypatch):
    good = fits["corp_simple"].fit_indices()
    assert good.outcome == "good" and good.problem is False and "0.074" in good.verdict
    poor = fits["mobi"].fit_indices()
    assert poor.outcome == "poor" and poor.problem is True and "0.075" in poor.next_step
    monkeypatch.setattr(px, "SRMR_GOOD", 0.07)
    mid = fits["corp_simple"].fit_indices()
    assert mid.outcome == "acceptable" and mid.problem is None
    assert "Kecocokan model" in mid.text("name", "id")


@pytest.mark.parametrize(
    ("key", "model", "omission", "by"),
    [
        ("corp_simple_d7_points", "corp_simple", 7, "data points"),
        ("corp_simple_d7_cases", "corp_simple", 7, "cases"),
        ("mobi_d7_points", "mobi", 7, "data points"),
        ("mobi_d9_points", "mobi", 9, "data_points"),
    ],
)
def test_q2_matches_sempls(fits, key, model, omission, by):
    res = fits[model].blindfolding(omission, by)
    q2 = res.details["table"]["q2"]
    for construct, value in REF["q2"][key].items():
        assert q2[construct] == pytest.approx(value, abs=1e-12)
    assert fits[model].q2 is res.details["table"]
    assert set(q2.index) == set(REF["q2"][key])


def test_q2_reading(fits):
    res = fits["corp_simple"].blindfolding()
    assert res.problem is False and "CUSA (0.277, medium)" in res.verdict
    assert "sedang" in res.text("verdict", "id")
    tab = res.details["table"]
    assert (tab["q2"] == 1 - tab["sse"] / tab["sso"]).all()
    assert list(tab["relevance"]) == ["medium", "medium"]


def test_q2_no_relevance_and_even_division():
    rng = np.random.default_rng(0)
    n = 84
    latent = rng.normal(size=(n, 1))
    df = pd.DataFrame(latent + rng.normal(scale=0.5, size=(n, 3)), columns=["a1", "a2", "a3"])
    for j in range(3):
        df[f"y{j + 1}"] = rng.normal(size=n)
    fit = pm.pls_sem(df, "A =~ a1 + a2 + a3; Y =~ y1 + y2 + y3; Y ~ A", bootstrap=0)
    res = fit.blindfolding(7)
    assert res.problem is True and "Y" in res.verdict
    assert "divides evenly" in res.next_step
    assert px._q2_size(float("nan")) == "none" and px._q2_size(0.6) == "large" and px._q2_size(0.1) == "small"


def test_q2_errors(fits, corp):
    f = fits["corp_simple"]
    for bad in (1, True, 7.5, 10_000):
        with pytest.raises(ValueError, match="omission"):
            f.blindfolding(bad)
    with pytest.raises(ValueError, match="by must"):
        f.blindfolding(7, by="rows")
    form = pm.pls_sem(
        corp, "QUAL <~ qual_1 + qual_2 + qual_3; PERF <~ perf_1 + perf_2; PERF ~ QUAL", bootstrap=0
    )
    with pytest.raises(ValueError, match="reflective"):
        form.blindfolding()


def test_hoc_and_interaction_models_refused(mobi, corp):
    from test_pls_sem import HOC, MOD

    hoc = pm.pls_sem(mobi, HOC, bootstrap=0)
    mod = pm.pls_sem(corp, MOD, bootstrap=0)
    for f in (hoc, mod):
        with pytest.raises(ValueError, match="higher-order"):
            f.fit_indices()
        with pytest.raises(ValueError, match="higher-order"):
            f.blindfolding()


def test_bca_interval_matches_boot():
    t = pd.read_csv(DATA / "pls_bca_draws.csv")["t"].to_numpy()
    b = REF["bca"]
    infl = np.array(b["L"])
    assert px.bca_interval(b["t0"], t, infl, 0.90) == pytest.approx(b["ci90"], abs=1e-12)
    assert px.bca_interval(b["t0"], t, infl, 0.95) == pytest.approx(b["ci95"], abs=1e-12)
    y = np.array(b["y"])
    jack = np.array([np.mean(np.delete(y, i)) / np.std(np.delete(y, i), ddof=1) for i in range(y.size)])
    assert px.jackknife_influence(jack, b["t0"]) == pytest.approx(infl, abs=1e-10)


def test_bca_interval_edges():
    t = np.arange(1.0, 11.0)
    assert np.isnan(px.bca_interval(0.0, t, np.ones(5), 0.95)[0])  # all draws above t0
    lo, hi = px.bca_interval(5.5, t, np.zeros(5), 0.999)  # beyond the extreme draws, zero acceleration
    assert lo == 1.0 and hi == 10.0
    assert px._norm_inter(np.arange(1.0, 20.0), np.array([0.5]))[0] == 10.0  # exact order statistic


@pytest.fixture(scope="module")
def booted(corp):
    return pm.pls_sem(corp, CORP_SIMPLE, bootstrap=300, seed=11)


def test_bca_on_pls(booted):
    res = booted.bca()
    assert booted.bca_paths is res.details["paths"]
    for tab in (booted.bca_paths, booted.bca_total, booted.bca_indirect):
        assert {"bca_low", "bca_high", "bca_significant"} <= set(tab.columns)
        assert (tab["bca_low"] <= tab["bca_high"]).all()
    # by hand for one path: same draws, jackknife refits, boot's formula
    row = booted.paths.iloc[0]
    i, j = booted.constructs.index(row["from"]), booted.constructs.index(row["to"])
    jack = px._jackknife_paths(booted)[:, i, j]
    lo, hi = px.bca_interval(
        row["estimate"], booted.boot.paths[:, i, j], px.jackknife_influence(jack, row["estimate"]), 0.95
    )
    assert booted.bca_paths.iloc[0]["bca_low"] == pytest.approx(lo)
    assert booted.bca_paths.iloc[0]["bca_high"] == pytest.approx(hi)
    assert res.outcome in ("same", "changed")
    ninety = booted.bca(ci=0.9)
    assert ninety.details["ci"] == 0.9


def test_bca_changed_branch(booted, monkeypatch):
    flipped = booted.paths.copy()
    flipped.loc[0, "significant"] = not bool(flipped.loc[0, "significant"])
    monkeypatch.setattr(booted, "paths", flipped)
    res = booted.bca()
    assert res.outcome == "changed" and res.details["changed"]
    assert "batas signifikansi" in res.text("meaning", "id")


def test_bca_errors(fits, booted):
    with pytest.raises(ValueError, match="bootstrap"):
        fits["corp_simple"].bca()
    for bad in (1.5, True, "x"):
        with pytest.raises(ValueError, match="ci must"):
            booted.bca(ci=bad)


def test_bca_with_moderation(corp):
    from test_pls_sem import MOD

    f = pm.pls_sem(corp, MOD, bootstrap=60, seed=2)
    res = f.bca()
    assert len(res.details["paths"]) == len(f.paths)
