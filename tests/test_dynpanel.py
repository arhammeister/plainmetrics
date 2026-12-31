"""Arellano-Bond difference GMM (0.4.0), checked against R's plm::pgmm (plm 2.6-3) on the
Arellano and Bond (1991) employment data. Script: tests/reference/dynamic_panel.R.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import plainmetrics as pm

DATA = Path(__file__).parent / "data"
EXOG = {"lwage": [0, 1], "lcapital": [0], "loutput": [0, 1]}


@pytest.fixture(scope="module")
def empl():
    e = pd.read_csv(DATA / "emplUK.csv")
    for c in ("emp", "wage", "capital", "output"):
        e["l" + c] = np.log(e[c])
    return e


@pytest.fixture(scope="module")
def two_step(empl):
    return pm.arellano_bond(empl, "lemp", EXOG, entity="firm", time="year", y_lags=2)


@pytest.fixture(scope="module")
def one_step(empl):
    return pm.arellano_bond(empl, "lemp", EXOG, entity="firm", time="year", y_lags=2, two_step=False)


def test_two_step_matches_pgmm(two_step):
    r = two_step
    # R: pgmm(..., effect = "twoways", model = "twosteps"); summary(robust = TRUE) (Windmeijer standard errors).
    assert r.params.iloc[:7].to_numpy() == pytest.approx(
        [0.474150601, -0.052967494, -0.513204781, 0.22463981, 0.292723087, 0.609774823, -0.446372588],
        abs=1e-8,
    )
    assert r.bse.iloc[:7].to_numpy() == pytest.approx(
        [0.185398454, 0.051749102, 0.145565319, 0.141949507, 0.06262712, 0.15626252, 0.21730203], abs=1e-8
    )
    assert r.nobs == 611 and r.n_units == 140 and r.n_instruments == 38
    assert r.sargan == pytest.approx(30.11246658, rel=1e-8) and r.sargan_df == 25
    assert r.ar1[0] == pytest.approx(-1.538450154, rel=1e-8)
    assert r.ar2[0] == pytest.approx(-0.2796829232, rel=1e-8)
    assert r.wald[0] == pytest.approx(142.0352927, rel=1e-8) and r.wald[1] == 7
    assert r.wald_time[0] == pytest.approx(16.97045898, rel=1e-8) and r.wald_time[1] == 6


def test_one_step_matches_pgmm(one_step):
    r = one_step
    assert r.params.iloc[:7].to_numpy() == pytest.approx(
        [0.53461362, -0.075069188, -0.591573112, 0.291509611, 0.358502455, 0.597198477, -0.611704453],
        abs=1e-8,
    )
    assert r.bse.iloc[:2].to_numpy() == pytest.approx([0.166449278, 0.067978878], abs=1e-8)
    assert r.sargan == pytest.approx(44.61875415, rel=1e-8)
    assert r.ar1[0] == pytest.approx(-2.493371772, rel=1e-8)
    assert r.ar2[0] == pytest.approx(-0.3594475547, rel=1e-8)
    assert r.wald[0] == pytest.approx(219.6233302, rel=1e-8)


def test_explain_dynamic_panel(two_step, one_step):
    rep = pm.explain(two_step)
    assert pm.model_kind(two_step) == "dynamic_panel"
    assert rep.model == "Dynamic panel model, Arellano-Bond difference GMM (two-step)"
    assert [c.name for c in rep.coefficients][:2] == ["lemp.L1", "lemp.L2"]
    assert len(rep.coefficients) == 7  # time effects are summed up by their Wald test, not listed
    assert "carries over" in rep.coefficient("lemp.L1").sentence
    assert any("Persistence" in f for f in rep.fit) and any("Time effects" in f for f in rep.fit)
    keys = [r.key for r in rep.results]
    assert keys == ["ab_ar", "ab_ar", "gmm_overid", "instrument_count"]
    assert rep.results[0].problem is False and rep.results[1].problem is False
    assert rep.results[2].problem is False and rep.results[3].problem is False
    assert "Windmeijer" in rep.reading
    assert pm.overid_test(one_step).problem is True  # one-step Sargan p = 0.009
    assert "GMM difference Arellano-Bond" in rep.summary(language="id")


def test_instrument_limits_and_options(empl):
    r = pm.arellano_bond(empl, "lemp", EXOG, entity="firm", time="year", y_lags=2, gmm_lags=(2, 3))
    assert r.n_instruments < 38
    lag_list = pm.arellano_bond(
        empl, "lemp", {"lwage": [0]}, entity="firm", time="year", y_lags=[1], time_effects=False
    )
    assert list(lag_list.params.index) == ["lemp.L1", "lwage"] and lag_list.wald_time is None
    too_many = pm.instrument_count(
        pm.arellano_bond(empl.query("firm <= 20"), "lemp", EXOG, entity="firm", time="year", y_lags=2)
    )
    assert too_many.problem is True


def test_ab_tests_flag_problems(two_step):
    bad = pm.dynpanel.DynamicPanelResults(**{**two_step.__dict__, "ar2": (-3.0, 0.0027), "sargan_p": 0.999})
    assert pm.ab_ar_test(bad, 2).problem is True
    assert pm.overid_test(bad).problem is None and "too many" in pm.overid_test(bad).meaning
    with pytest.raises(ValueError):
        pm.ab_ar_test(two_step, 3)


def test_inputs_are_checked(empl):
    with pytest.raises(TypeError):
        pm.arellano_bond(empl.to_numpy(), "lemp", entity="firm", time="year")
    with pytest.raises(ValueError, match="y_lags"):
        pm.arellano_bond(empl, "lemp", entity="firm", time="year", y_lags=[0])
    with pytest.raises(ValueError, match="gmm_lags"):
        pm.arellano_bond(empl, "lemp", entity="firm", time="year", gmm_lags=(1, None))
    with pytest.raises(ValueError, match="no column"):
        pm.arellano_bond(empl, "lemp", {"nope": [0]}, entity="firm", time="year")
    with pytest.raises(ValueError, match="lags of 0"):
        pm.arellano_bond(empl, "lemp", {"lwage": []}, entity="firm", time="year")
    gappy = empl.drop(index=empl.index[(empl.firm == 1) & (empl.year == 1978)])
    with pytest.raises(ValueError, match="gaps"):
        pm.arellano_bond(gappy, "lemp", entity="firm", time="year")
    dup = pd.concat([empl, empl.iloc[[0]]])
    with pytest.raises(ValueError, match="twice"):
        pm.arellano_bond(dup, "lemp", entity="firm", time="year")
    miss = empl.copy()
    miss.loc[0, "lemp"] = np.nan
    with pytest.raises(ValueError, match="missing"):
        pm.arellano_bond(miss, "lemp", entity="firm", time="year")
    for fn in (pm.ab_ar_test, pm.overid_test, pm.instrument_count):
        with pytest.raises(TypeError):
            fn(object())
