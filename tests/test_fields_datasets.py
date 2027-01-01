"""The 0.5.0 synthetic field datasets load, describe themselves and recover what they were made from."""

import numpy as np
import pytest

import plainmetrics as pm

NEW = (
    "ore_grades",
    "joint_orientations",
    "well_log",
    "pumping_test",
    "earthquake_catalogue",
    "annual_max_rain",
    "stream_sediments",
)


@pytest.mark.parametrize("name", NEW)
def test_listed_and_described(name):
    av = pm.datasets.available()
    assert name in av and av[name]
    about = pm.datasets.describe(name)
    assert "Source" in about and "Not real data" in about and "Columns:" in about
    assert len(pm.datasets.load(name)) > 20


def test_datasets_recover_their_settings():
    j = pm.datasets.load("joint_orientations")
    j1 = pm.orientation_stats(j[j.set == "J1"].strike, j[j.set == "J1"].dip)
    assert j1.values["mean_strike"] == pytest.approx(120, abs=3)
    w = pm.well_log(pm.datasets.load("well_log"))
    assert w.values["net_pay"] == pytest.approx(25, abs=1.5)
    assert w.values["mean_sw_pay"] == pytest.approx(0.25, abs=0.03)
    p = pm.datasets.load("pumping_test")
    pt = pm.pumping_test(p.time_day, p.drawdown_m, 500, 30)
    assert pt.values["T_theis"] == pytest.approx(400, rel=0.02)
    q = pm.datasets.load("earthquake_catalogue")
    assert pm.b_value(q.magnitude, years=10).values["b"] == pytest.approx(1.0, abs=0.12)
    om = pm.omori(q[q.aftershock == 1].time_day - 2000, end=365)
    assert abs(om.values["p"] - 1.1) < 3 * om.values["p_se"]
    g = pm.fit_gev(pm.datasets.load("annual_max_rain").rain_mm)
    assert g.values["loc"] == pytest.approx(80, abs=8)
    s = pm.datasets.load("stream_sediments")
    t = pm.anomaly_threshold(s.cu_ppm).tables["thresholds"]
    assert np.all(t["n_above"] >= 1)


def test_shared_input_checks_explain_the_problem():
    from plainmetrics import _field_core as fc

    with pytest.raises(pm.DataProblem, match="only numbers"):
        fc.numbers(["1", "2 m"], "x")
    with pytest.raises(pm.DataProblem, match="limit"):
        fc.numbers(np.zeros(fc.MAX_VALUES + 1), "x")
    with pytest.raises(pm.DataProblem, match="infinite"):
        fc.numbers([1, np.inf], "x")
    with pytest.raises(pm.DataProblem, match="missing"):
        fc.numbers([1, np.nan], "x", drop_missing=False)
    with pytest.raises(pm.DataProblem, match="at least 3"):
        fc.numbers([1, 2], "x", min_n=3)
    with pytest.raises(pm.DataProblem, match="above 0"):
        fc.numbers([1, 0], "x", positive=True)
    with pytest.raises(pm.DataProblem, match="negative"):
        fc.numbers([1, -1], "x", nonnegative=True)
    with pytest.raises(pm.DataProblem, match="same length"):
        fc.same_length(a=np.ones(2), b=np.ones(3))
    with pytest.raises(pm.DataProblem, match="must be a number"):
        fc.positive_number("abc", "rate")
    with pytest.raises(pm.DataProblem, match="at least 0"):
        fc.positive_number(-1, "rate", allow_zero=True)
    with pytest.raises(pm.DataProblem, match="must be a number"):
        fc.probability("x", "level")
    with pytest.raises(pm.DataProblem, match="between 0 and 1"):
        fc.probability(1.5, "level")
    with pytest.raises(pm.DataProblem, match="Did you mean"):
        fc.choice("welsh", ("welch", "periodogram"), "method")
    assert fc.trapezoid(np.array([0.0, 1.0]), np.array([0.0, 2.0])) == 1.0
    rep = pm.recurrence(return_period=100)
    assert rep["probability"] == rep.values["probability"]
    with pytest.raises(pm.DataProblem, match="no picture"):
        rep.plot()
