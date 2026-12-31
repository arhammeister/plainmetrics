"""Multivariate normality tests added in 0.4.0.

Reference numbers are the published example of R's MVN package (Korkmaz,
Goksuluk and Zararsiz, 2014; vignette "Implementation of MVN package") on
the iris setosa data, and psych::mardia from tests/reference/normality_more.R.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import plainmetrics as pm


@pytest.fixture(scope="module")
def iris():
    return pd.read_csv(Path(__file__).parent / "reference" / "iris.csv")


@pytest.fixture(scope="module")
def setosa(iris):
    return iris.iloc[:50, :4]


def test_mardia_matches_mvn_vignette(setosa):
    skew, kurt = pm.mardia(setosa).results
    assert skew.statistic == pytest.approx(25.6643445196298, rel=1e-10)
    assert skew.p_value == pytest.approx(0.177185884467652, rel=1e-10)
    assert kurt.statistic == pytest.approx(1.29499223711605, rel=1e-10)
    assert kurt.p_value == pytest.approx(0.195322907441935, rel=1e-10)
    assert skew.problem is False and kurt.problem is False


def test_mardia_matches_psych(setosa, iris):
    """psych::mardia divides the covariance by n - 1, so b1p and b2p shrink by ((n-1)/n)^3 and ^2."""
    skew, kurt = pm.mardia(setosa).results
    n = 50
    assert skew.details["b1p"] * ((n - 1) / n) ** 3 == pytest.approx(2.89860908965433, rel=1e-10)
    assert kurt.details["b2p"] * ((n - 1) / n) ** 2 == pytest.approx(25.4867649774467, rel=1e-10)
    small, _ = pm.mardia(iris.iloc[:15, :3]).results
    assert small.details["small_sample_used"] is True
    assert small.statistic == small.details["small_sample_skew"]


def test_henze_zirkler_matches_mvn_vignette(iris, setosa):
    res = pm.henze_zirkler(setosa)
    assert res.statistic == pytest.approx(0.9488453, rel=1e-7)
    assert res.p_value == pytest.approx(0.04995356, rel=1e-6)
    assert res.problem is True
    for start, hz, p in ((50, 0.8388009, 0.2261991), (100, 0.7570095, 0.4970237)):
        r = pm.henze_zirkler(iris.iloc[start : start + 50, :4])
        assert (r.statistic, r.p_value) == (pytest.approx(hz, rel=1e-6), pytest.approx(p, rel=1e-6))


def test_royston_matches_mvn_vignette(setosa):
    res = pm.royston(setosa)
    assert res.statistic == pytest.approx(31.51803, rel=1e-6)
    assert res.p_value == pytest.approx(2.187653e-06, rel=1e-6)
    three = pm.royston(setosa.drop(columns="Petal.Width"))
    assert (round(three.statistic, 3), round(three.p_value, 3)) == (7.255, 0.060)


def test_royston_small_samples_and_limits(setosa):
    res = pm.royston(setosa.iloc[:10])
    assert np.isfinite(res.statistic) and 0 <= res.p_value <= 1
    big = pd.DataFrame(np.random.default_rng(0).normal(size=(2001, 2)))
    with pytest.raises(ValueError, match="2,000"):
        pm.royston(big)


def test_multivariate_normality_report(setosa):
    rep = pm.multivariate_normality(setosa)
    assert [r.key for r in rep.results] == ["mardia_skewness", "mardia_kurtosis", "henze_zirkler", "royston"]
    assert rep.notes[0].startswith("Overall: 2 of 4")
    assert "Pemeriksaan normalitas multivariat (50 baris, 4 variabel)" in rep.summary(language="id")
    rng = np.random.default_rng(5)
    calm = pm.multivariate_normality(rng.normal(size=(200, 3)))
    assert calm.notes[0].startswith("Overall: none")
    assert "bentuk lonceng bersama" in " ".join(calm.summary(language="id").split())
    wild = pm.multivariate_normality(rng.exponential(size=(300, 3)))
    assert wild.notes[0].startswith("Overall: all")
    assert "ke-4 uji sepakat" in " ".join(wild.summary(language="id").split())
    many = pm.multivariate_normality(rng.normal(size=(2500, 2)))
    assert any(n.startswith("Royston was skipped") for n in many.notes)


def test_bad_inputs_get_clear_messages():
    rng = np.random.default_rng(1)
    with pytest.raises(ValueError, match="at least 2 variables"):
        pm.henze_zirkler(rng.normal(size=(50, 1)))
    with pytest.raises(ValueError, match="not numbers"):
        pm.mardia(pd.DataFrame({"a": rng.normal(size=20), "b": ["x"] * 20}))
    with pytest.raises(ValueError, match="complete rows"):
        pm.mardia(rng.normal(size=(5, 3)))
    x = rng.normal(size=(40, 2))
    with pytest.raises(ValueError, match="exact mix"):
        pm.mardia(np.c_[x, x[:, 0] + x[:, 1]])
    with pytest.raises(ValueError, match="random sample"):
        pm.henze_zirkler(np.zeros((5001, 2)))
    with pytest.raises(ValueError, match="alpha"):
        pm.royston(x, alpha=0)
