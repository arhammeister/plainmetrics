"""Every app form of the project management and actuarial modules runs on small data (0.5.0 parts i and m)."""

import numpy as np
import pandas as pd
import pytest

from plainmetrics._gui_calc import grid, grid_code, plot_of
from plainmetrics._gui_registry import form, forms, run_form

try:  # the "oldest" CI job runs without matplotlib; chart tests are skipped there
    import matplotlib

    matplotlib.use("Agg")
    HAS_MPL = True
except ImportError:  # pragma: no cover - only without matplotlib
    HAS_MPL = False
needs_mpl = pytest.mark.skipif(not HAS_MPL, reason="needs matplotlib")


NETWORK = pd.DataFrame(
    {
        "activity": list("ABCDEFGH"),
        "predecessors": ["", "", "A", "A, B", "C", "C", "D, E", "F, G"],
        "duration": [2, 3, 2, 4, 4, 3, 5, 2],
        "optimistic": [1, 2, 1, 2, 1, 1, 3, 1],
        "most_likely": [2, 3, 2, 4, 4, 2, 4, 2],
        "pessimistic": [3, 4, 3, 6, 7, 9, 11, 3],
        "crash_duration": [1, 1, 1, 3, 2, 2, 2, 1],
        "cost": [22000, 30000, 26000, 48000, 56000, 30000, 80000, 15000],
        "crash_cost": [22750, 34000, 27000, 49000, 58000, 30500, 84500, 19000],
        "workers": [2, 3, 2, 1, 2, 1, 3, 2],
    }
)

RAA = """5012 8269 10907 11805 13539 16181 18009 18608 18662 18834
106 4285 5396 10666 13782 15599 15496 16169 16704
3410 8992 13873 16141 18735 22214 22863 23466
5655 11555 15766 21266 23425 26083 27067
1092 9565 15836 22169 25955 26180
1513 6445 11702 12935 15852
557 4020 10946 12314
1351 6947 13112
3133 5395
2063"""


def _life_table() -> pd.DataFrame:
    ages = np.arange(20, 101)
    q = 0.0007 + 0.00005 * 10 ** (0.04 * ages)
    q = np.minimum(q, 0.99)
    q[-1] = 1.0
    return pd.DataFrame({"age": ages, "qx": q})


def _ok(key, data, values):
    out = run_form(form(key), data, values)
    assert out.ok, (key, out.problems, out.error)
    assert out.result is not None
    assert out.code.startswith("pm.")
    return out


def test_every_form_is_registered_in_its_module():
    keys = {f.key for f in forms()}
    pm_keys = {k for k in keys if k.startswith("project_management.")}
    act_keys = {k for k in keys if k.startswith("actuarial.")}
    assert {
        "project_management.cpm",
        "project_management.typed_network",
        "project_management.earned_value",
    } <= pm_keys
    assert {"actuarial.chain_ladder", "actuarial.life_table", "actuarial.net_premium"} <= act_keys


@pytest.mark.parametrize(
    "key, values",
    [
        ("project_management.cpm", {"unit": "weeks"}),
        ("project_management.pert", {"deadline": 16.0, "unit": "weeks"}),
        (
            "project_management.schedule_risk",
            {"deadline": 16.0, "n": 500, "distribution": "pert", "unit": "weeks"},
        ),
        ("project_management.crash", {"target": 13.0, "unit": "weeks"}),
        ("project_management.resource_plan", {"resource": "workers", "limit": 5.0, "unit": "days"}),
        ("project_management.critical_chain", {"cut": 0.5, "buffer": "ssq", "unit": "days"}),
    ],
)
def test_network_forms(key, values):
    out = _ok(key, NETWORK, values)
    assert "pm." in out.code


@needs_mpl
def test_cpm_form_gives_the_textbook_answer_and_a_chart():
    out = _ok("project_management.cpm", NETWORK, {"unit": "weeks"})
    assert out.result.values["duration"] == 15
    fig = plot_of(out.result)
    assert fig is not None


def test_typed_network_and_pert():
    text = "A; 2; -\nB; 3\nC; 2; A\nD; 4; A, B"
    out = _ok("project_management.typed_network", None, {"table": text, "unit": "days"})
    assert out.result.values["duration"] == 7
    assert out.code.startswith("pm.cpm(pm.parse_activities(")
    out = _ok("project_management.typed_pert", None, {"table": "A; 1 2 3; -\nB; 2 3 4; A", "deadline": 6.0})
    assert out.result.values["expected_duration"] == pytest.approx(5.0)


def test_typed_network_bad_text_gives_a_message_not_a_crash():
    out = run_form(form("project_management.typed_network"), None, {"table": "A 2", "unit": "days"})
    assert not out.ok and "name; numbers; predecessors" in out.error


def test_earned_value_risk_selection_cost_forms():
    evm = pd.DataFrame(
        {"pv": [100, 200, 300, 400], "ev": [90, 170, None, None], "ac": [100, 200, None, None]}
    )
    out = _ok("project_management.earned_value", evm, {"unit": "months"})
    assert out.result.values["spi"] == pytest.approx(0.85)
    risks = pd.DataFrame(
        {
            "risk": ["late supplier", "rain", "staff leave"],
            "probability": [0.6, 0.3, 0.1],
            "impact": [4, 2, 5],
            "cost": [20000, 5000, 40000],
        }
    )
    out = _ok(
        "project_management.risk_register",
        risks,
        {"probability": "probability", "impact": "impact", "cost": "cost"},
    )
    assert out.result.values["emv_total"] == pytest.approx(17500)
    flows = pd.DataFrame({"A": [-100, 39, 59, 55, 20], "B": [-200, 60, 80, 90, 60]})
    out = _ok("project_management.compare_projects", flows, {"rate": 0.08})
    assert out.result.values["best"] == "A"
    past = pd.DataFrame({"area": [100, 200, 400, 800, 1600, 120], "cost": [50, 90, 160, 300, 560, 62]})
    _ok(
        "project_management.cost_estimate",
        past,
        {"cost": "cost", "size": "area", "new_size": 500.0, "level": 0.8},
    )


def test_life_forms():
    table = _life_table()
    _ok("actuarial.life_table", table, {"qx": "qx"})
    base = {"age": 50, "rate": 0.06}
    out = _ok("actuarial.annuity", table, {**base, "timing": "due", "frequency": 1})
    assert out.result.values is not None
    for key in ("actuarial.life_insurance", "actuarial.net_premium", "actuarial.policy_reserve"):
        _ok(key, table, {**base, "kind": "whole", "benefit": 100000.0})
    _ok("actuarial.net_premium", table, {**base, "kind": "term", "term": 20, "benefit": 100000.0})
    _ok(
        "actuarial.pension_value",
        table,
        {"age": 40, "retirement_age": 60, "rate": 0.05, "annual_pension": 12000.0},
    )


def test_reserving_forms_match_mack_on_raa():
    out = _ok("actuarial.chain_ladder", None, {"triangle": RAA, "tail": 1.0})
    assert out.result.values["ibnr"] == pytest.approx(52135.2277, rel=1e-6)
    assert out.result.values["mack_se"] == pytest.approx(26909.01, rel=1e-6)
    assert out.code.startswith("pm.chain_ladder(pm.as_triangle([[5012,")
    assert "None" in out.code and "nan" not in out.code
    _ok("actuarial.bootstrap_reserve", None, {"triangle": RAA, "n": 200})


def test_loss_risk_pricing_forms():
    rng = np.random.default_rng(1)
    losses = pd.DataFrame({"amount": rng.lognormal(7, 1, 300)})
    _ok("actuarial.fit_losses", losses, {"column": "amount"})
    out = _ok("actuarial.coverage", losses, {"losses": "amount", "deductible": 500.0, "coinsurance": 0.8})
    assert out.code.startswith("pm.coverage(pm.fit_losses(data['amount'])")
    out = _ok("actuarial.risk_measures", losses, {"losses": "amount"})
    assert out.code == "pm.risk_measures(data['amount'])"
    exp = pd.DataFrame({"deaths": [10, 20, 15, 8], "expected": [12.0, 15.5, 15.0, 9.0]})
    out = _ok("actuarial.actual_vs_expected", exp, {"actual": "deaths", "expected": "expected"})
    assert "expected=data['expected']" in out.code
    out = _ok(
        "actuarial.ruin_probability", None, {"mean_claim": 1000.0, "loading": 0.2, "initial_surplus": 2000.0}
    )
    assert "params={'scale': 1000.0}" in out.code
    cred = pd.DataFrame({"group": list("AAABBBCCC"), "ratio": [1, 2, 3, 2, 3, 4, 5, 5, 6.0]})
    _ok("actuarial.credibility", cred, {"method": "buhlmann", "group": "group", "value": "ratio"})
    pol = pd.DataFrame(
        {
            "age_group": rng.choice(["young", "middle", "old"], 400),
            "exposure": rng.uniform(0.5, 1, 400),
        }
    )
    pol["claims"] = rng.poisson(0.2 * pol["exposure"] * np.where(pol["age_group"] == "young", 2, 1))
    _ok(
        "actuarial.pricing_glm",
        pol,
        {"rating_factors": ["age_group"], "kind": "frequency", "claims": "claims", "exposure": "exposure"},
    )


def test_grid_helpers():
    assert grid("1 2 3\n4 5\n6")[1][2] != grid("1 2 3\n4 5\n6")[1][2]  # NaN fills the triangle
    assert grid_code("1 2.5\n3 -") == "[[1, 2.5], [3, None]]"
    with pytest.raises(ValueError, match="one row per line"):
        grid("  ")
    with pytest.raises(ValueError, match="not a number"):
        grid("1 x")
    with pytest.raises(ValueError, match="too big"):
        grid("\n".join(" ".join(["1"] * 200) for _ in range(60)))


@needs_mpl
def test_plot_of_without_a_chart_is_none():
    out = _ok("actuarial.ruin_probability", None, {"mean_claim": 1000.0, "loading": 0.2})
    result = out.result
    result.plotter = None
    assert plot_of(result) is None


def test_parse_activities_messages():
    from plainmetrics.projects import parse_activities

    table = parse_activities("# plan\nA; 2 3 4; -\n\nB; 1, 2, 3; A")
    assert list(table.columns) == ["activity", "predecessors", "optimistic", "most_likely", "pessimistic"]
    crash_table = parse_activities("A; 2 1 100 150")
    assert crash_table["crash_cost"].tolist() == [150.0]
    with pytest.raises(TypeError, match="needs text"):
        parse_activities(None)
    with pytest.raises(ValueError, match="too long"):
        parse_activities("A; 1\n" * 100_001)
    with pytest.raises(ValueError, match="not a number"):
        parse_activities("A; two")
    with pytest.raises(ValueError, match="1, 3 or 4 numbers"):
        parse_activities("A; 1 2")
    with pytest.raises(ValueError, match="same count"):
        parse_activities("A; 1\nB; 1 2 3")
    with pytest.raises(ValueError, match="no activities"):
        parse_activities("# nothing here")
