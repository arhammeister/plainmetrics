"""Dummy variables, the Chow test and power analysis.

Power values are checked against R 4.3.3 pwr 1.3-0 (pwr.t.test, pwr.t2n.test, pwr.anova.test, pwr.f2.test,
pwr.r.test, pwr.chisq.test) and G*Power's regression formula; the Chow test against strucchange 1.5-3
(sctest(type = "Chow")). The script is tests/reference/power_and_chow.R.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf

import plainmetrics as pm

DF = pd.read_csv(Path(__file__).parent / "data" / "process_sim.csv")


@pytest.mark.parametrize(
    "call,field,expected,tol",
    [
        (lambda: pm.power_ttest(0.5, power=0.8), "n", 63.76561044, 1e-5),
        (lambda: pm.power_ttest(0.5, n=40), "power", 0.5981469011, 1e-8),
        (lambda: pm.power_ttest(n=50, power=0.8), "effect_size", 0.5658579528, 1e-4),
        (lambda: pm.power_ttest(0.3, power=0.9, kind="one_sample"), "n", 118.6865061, 1e-4),
        (lambda: pm.power_ttest(0.4, power=0.8, kind="paired", alternative="larger"), "n", 40.02908476, 1e-4),
        (lambda: pm.power_ttest(0.5, n=30, ratio=2), "power", 0.599361091, 1e-8),
        (lambda: pm.power_anova(0.25, power=0.8, groups=3), "n", 52.39660161, 1e-4),
        (lambda: pm.power_anova(0.2, n=30, groups=4), "power", 0.41151631, 1e-7),
        (lambda: pm.power_regression(0.15, power=0.8, predictors=3), "n", 72.70582656 + 3 + 1, 1e-4),
        (lambda: pm.power_regression(0.05, n=100, predictors=4), "power", 0.3779330282, 1e-8),
        (lambda: pm.power_regression(0.05, n=100, predictors=4, tested=2), "power", 0.4904224895, 1e-8),
        (lambda: pm.power_correlation(0.3, power=0.8), "n", 84.07363978, 1e-4),
        (lambda: pm.power_correlation(0.2, n=100), "power", 0.5181042065, 1e-8),
        (lambda: pm.power_chisq(0.3, power=0.8, df=1), "n", 87.20953792, 1e-3),
        (lambda: pm.power_chisq(0.2, n=200, df=3), "power", 0.6541111034, 1e-8),
    ],
)
def test_power_matches_r_pwr(call, field, expected, tol):
    assert call().details[field] == pytest.approx(expected, abs=tol)


def test_power_solves_effect_and_text():
    for res in (
        pm.power_anova(n=30, power=0.8, groups=3),
        pm.power_regression(n=120, power=0.8, predictors=5),
        pm.power_correlation(n=80, power=0.8),
        pm.power_chisq(n=150, power=0.8, df=2),
        pm.power_ttest(n=40, power=0.8, kind="paired"),
    ):
        assert res.outcome == "effect" and res.details["effect_size"] > 0
        assert "smallest effect" in res.verdict and res.text("verdict", "id")
    low = pm.power_ttest(0.2, n=30)
    assert low.problem is True and "below 80%" in low.next_step
    ok = pm.power_ttest(0.5, power=0.8)
    assert ok.mark == "[->]" and "64 people per group" in ok.verdict
    assert "orang per kelompok" in ok.text("verdict", "id")
    assert "people in group 1" in pm.power_ttest(0.5, power=0.8, ratio=2).verdict
    assert pm.power_correlation(-0.3, power=0.8).details["n"] == pytest.approx(84.07363978, abs=1e-4)


def test_power_errors():
    with pytest.raises(ValueError, match="exactly two"):
        pm.power_ttest(0.5)
    with pytest.raises(ValueError, match="exactly two"):
        pm.power_ttest(0.5, n=20, power=0.8)
    with pytest.raises(ValueError, match="alpha"):
        pm.power_ttest(0.5, n=20, alpha=2)
    with pytest.raises(ValueError, match="power must"):
        pm.power_ttest(0.5, power=1.2)
    with pytest.raises(ValueError, match="at least"):
        pm.power_ttest(0.5, n=1)
    with pytest.raises(ValueError, match="above 0"):
        pm.power_ttest(-0.5, n=20)
    with pytest.raises(ValueError, match="kind"):
        pm.power_ttest(0.5, n=20, kind="x")
    with pytest.raises(ValueError, match="alternative"):
        pm.power_ttest(0.5, n=20, alternative="x")
    with pytest.raises(ValueError, match="2 groups"):
        pm.power_anova(0.25, n=20, groups=1)
    with pytest.raises(ValueError, match="tested"):
        pm.power_regression(0.1, n=50, predictors=2, tested=3)
    with pytest.raises(ValueError, match="between -1 and 1"):
        pm.power_correlation(1.5, n=50)
    with pytest.raises(ValueError, match="df"):
        pm.power_chisq(0.3, n=50, df=0)


def test_make_dummies():
    df = pd.DataFrame(
        {"region": ["Java", "Bali", "Java", "Sumatra", "Java", "Bali"], "y": [1.0, 2, 3, 4, 5, 6]}
    )
    out = pm.make_dummies(df, "region")
    assert out.attrs["dummies"]["reference"] == "Java"  # most common
    assert out.attrs["dummies"]["columns"] == ["region_Bali", "region_Sumatra"]
    expected = pd.get_dummies(df["region"], dtype=float).drop(columns="Java").add_prefix("region_")
    pd.testing.assert_frame_equal(out[["region_Bali", "region_Sumatra"]], expected)
    out2 = pm.make_dummies(df, "region", reference="Bali", prefix="r", keep_original=False)
    assert "region" not in out2.columns and list(out2.columns[-2:]) == ["r_Java", "r_Sumatra"]
    odd = pd.DataFrame({"g": ["a b", "a-b", "x"], "g_a_b": [0, 0, 0]})
    names = pm.make_dummies(odd, "g", reference="x").attrs["dummies"]["columns"]
    assert len(set(names)) == 2 and "g_a_b" not in names
    with pytest.raises(TypeError):
        pm.make_dummies(df.to_numpy(), "region")
    with pytest.raises(KeyError):
        pm.make_dummies(df, "nope")
    with pytest.raises(ValueError, match="missing"):
        pm.make_dummies(pd.DataFrame({"g": ["a", None]}), "g")
    with pytest.raises(ValueError, match="only one group"):
        pm.make_dummies(pd.DataFrame({"g": ["a", "a"]}), "g")
    with pytest.raises(ValueError, match="not in"):
        pm.make_dummies(df, "region", reference="Papua")


def test_seasonal_dummies():
    q = pm.seasonal_dummies(pd.period_range("2020Q1", periods=8, freq="Q"))
    assert list(q.columns) == ["Q2", "Q3", "Q4"]
    assert q.iloc[1].tolist() == [1.0, 0.0, 0.0] and q.iloc[0].sum() == 0
    m = pm.seasonal_dummies(pd.date_range("2021-01-01", periods=24, freq="MS"), reference=12)
    assert list(m.columns) == [f"M{i}" for i in range(1, 12)]
    d = pm.seasonal_dummies(pd.Series(pd.date_range("2024-01-01", periods=14, freq="D")))
    assert d.shape == (14, 6)
    n = pm.seasonal_dummies(10, period=4, reference=4, prefix="S")
    assert list(n.columns) == ["S1", "S2", "S3"] and n.shape == (10, 3)
    with pytest.raises(ValueError, match="period"):
        pm.seasonal_dummies(10)
    with pytest.raises(ValueError, match="at least 1"):
        pm.seasonal_dummies(0, period=4)
    with pytest.raises(ValueError, match="reference"):
        pm.seasonal_dummies(10, period=4, reference=5)
    with pytest.raises(ValueError, match="period"):
        pm.seasonal_dummies(pd.date_range("2024-01-01", periods=5, freq="YS"))
    with pytest.raises(ValueError, match="4, 12 or 7"):
        pm.seasonal_dummies(pd.date_range("2024-01-01", periods=12, freq="MS"), period=5)


def test_dummy_trap():
    df = pd.DataFrame({"region": ["Java", "Bali", "Sumatra"] * 20, "x": np.arange(60.0)})
    full = pd.get_dummies(df["region"], prefix="region", dtype=float)
    X = pd.concat([full, df[["x"]]], axis=1)
    trap = pm.dummy_trap(X)
    assert trap.problem is True and trap.details["sets"] == [["region_Bali", "region_Java", "region_Sumatra"]]
    assert "reference" in trap.next_step and trap.text("verdict", "id").startswith("Ada jebakan")
    ok = pm.dummy_trap(pm.make_dummies(df, "region").drop(columns="region"))
    assert ok.problem is False
    no_const = pm.dummy_trap(X, constant=False)
    assert no_const.problem is False and "no constant" in no_const.verdict
    y = df["x"] * 0.1 + np.random.default_rng(0).normal(size=60)
    model = smf.ols("y ~ C(region)", data=df.assign(y=y)).fit()
    assert pm.dummy_trap(model).problem is False
    with pytest.raises(TypeError):
        pm.dummy_trap([1, 2, 3])


def test_chow_matches_strucchange():
    res = pm.chow_test(DF, "y ~ x + cov", split=150)
    assert res.statistic == pytest.approx(1.0897162, abs=1e-6)
    assert res.p_value == pytest.approx(0.3537258, abs=1e-6)
    assert res.problem is False and res.details["n1"] == 150
    by_label = pm.chow_test(DF, "y ~ x + cov", split=DF.index[150])
    assert by_label.statistic == pytest.approx(res.statistic)
    by_col = pm.chow_test(
        DF.assign(after=(np.arange(len(DF)) >= 150).astype(int)), "y ~ x + cov", split="after"
    )
    assert by_col.statistic == pytest.approx(res.statistic)
    by_arr = pm.chow_test(DF, "y ~ x + cov", split=np.arange(len(DF)) >= 150)
    assert by_arr.statistic == pytest.approx(res.statistic)
    # A clear break: the slope of x doubles in the second half.
    d = DF.copy()
    d.loc[150:, "y"] += 2 * d.loc[150:, "x"]
    broke = pm.chow_test(d, "y ~ x + cov", split=150)
    assert broke.problem is True and broke.text("verdict", "id").startswith("Koefisien berbeda")
    with pytest.raises(ValueError, match="more rows"):
        pm.chow_test(DF, "y ~ x + cov", split=2)
    with pytest.raises(KeyError):
        pm.chow_test(DF, "y ~ x + cov", split="nope")
    with pytest.raises(ValueError, match="one value per row"):
        pm.chow_test(DF, "y ~ x + cov", split=[True, False])
    with pytest.raises(TypeError):
        pm.chow_test(DF.to_numpy(), "y ~ x", split=10)
