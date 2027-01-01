"""The no-code app forms of part h: engineering & quality, chemistry & lab, logistics, operations."""

from __future__ import annotations

import importlib.util
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import plainmetrics as pm
from plainmetrics import _gui_forms_engineering as forms
from plainmetrics import _gui_registry as registry
from plainmetrics._gui_registry import form, run_form

DATA = Path(__file__).parent / "data"
MODULES = ["engineering", "chemistry", "logistics", "operations"]


@pytest.fixture(autouse=True)
def _english():
    pm.language("en")
    yield
    pm.language("en")


# ---------------------------------------------------------------------------------------------------
# Small data sets (textbook examples where there is one)
# ---------------------------------------------------------------------------------------------------


def shaft() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    return pd.DataFrame(
        {"diameter": np.round(rng.normal(10, 0.02, 60), 4), "sample": np.repeat(np.arange(1, 13), 5)}
    )


def attributes() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "defective": [12, 15, 8, 10, 4, 7, 16, 9, 14, 10, 5, 6, 17, 12, 22, 8, 10, 5, 13, 11],
            "checked": [100] * 20,
            "cause": list("ABACADABAEABACABAFAB"),
        }
    )


def gage() -> pd.DataFrame:
    return pd.read_csv(DATA / "gage_rr.csv")


def life() -> pd.DataFrame:
    return pd.read_csv(DATA / "life_data.csv")


def montgomery_62() -> pd.DataFrame:
    """Montgomery, Design and Analysis of Experiments, Example 6.2 (filtration rate, 2^4)."""
    levels = np.array([[a, b, c, d] for d in (-1, 1) for c in (-1, 1) for b in (-1, 1) for a in (-1, 1)])
    rate = [45, 71, 48, 65, 68, 60, 80, 65, 43, 100, 45, 104, 75, 86, 70, 96]
    return pd.DataFrame(levels, columns=list("ABCD")).assign(rate=rate)


def surface() -> pd.DataFrame:
    rng = np.random.default_rng(4)
    x1, x2 = np.meshgrid([-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0])
    x1, x2 = np.tile(x1.ravel(), 2), np.tile(x2.ravel(), 2)
    y = 80 - 3 * (x1 - 0.2) ** 2 - 2 * (x2 + 0.1) ** 2 + rng.normal(0, 0.05, x1.size)
    return pd.DataFrame({"temp": x1, "time": x2, "yield_": y})


def calibration() -> pd.DataFrame:
    """Miller & Miller, Statistics and Chemometrics for Analytical Chemistry, fluorescence example."""
    return pd.DataFrame(
        {"conc": [0, 2, 4, 6, 8, 10, 12.0], "signal": [2.1, 5.0, 9.0, 12.6, 17.3, 21.0, 24.7]}
    )


def methods() -> pd.DataFrame:
    rng = np.random.default_rng(8)
    ref = rng.uniform(50, 150, 30)
    return pd.DataFrame(
        {"ref": ref, "new": 1.02 * ref + rng.normal(0, 2, 30), "blank": rng.normal(0.1, 0.02, 30)}
    )


def demand() -> pd.DataFrame:
    y = pd.read_csv(DATA / "airpassengers.csv")["passengers"].to_numpy(dtype=float)
    return pd.DataFrame({"month": np.arange(1, y.size + 1), "sales": y, "forecast": np.roll(y, 1)})


def items() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "item": [f"#{i}" for i in range(1, 11)],
            "annual": [90000, 48000, 20000, 9000, 4000, 2500, 1500, 1000, 700, 300.0],
            "x": [30, 90, 130, 60, 40, 20, 110, 75, 55, 100.0],
            "y": [120, 110, 130, 40, 90, 20, 60, 85, 30, 70.0],
        }
    )


def jobs() -> pd.DataFrame:
    """Heizer & Render, Operations Management: sequencing example (jobs A-E)."""
    return pd.DataFrame(
        {
            "job": list("ABCDE"),
            "days": [6, 2, 8, 3, 9.0],
            "due": [8, 6, 18, 15, 23.0],
            "m2": [3, 6, 4, 7, 5.0],
        }
    )


def risks() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "mode": ["leak", "crack", "wrong label", "loose cap"],
            "sev": [8, 9, 4, 6],
            "occ": [5, 2, 6, 7],
            "det": [4, 7, 3, 5],
        }
    )


def suppliers() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "supplier": ["Alpha", "Beta", "Gamma"],
            "price": [250.0, 200, 300],
            "quality": [16.0, 16, 32],
            "delivery": [12.0, 8, 16],
        }
    )


def times() -> pd.DataFrame:
    return pd.DataFrame({"t": [4.2, 4.5, 4.1, 4.4, 4.3, 4.6, 4.2]})


def growth() -> pd.DataFrame:
    """Crow (1974) / MIL-HDBK-189 style cumulative test hours at each failure."""
    return pd.DataFrame(
        {
            "hours": [
                2.6,
                16.5,
                16.5,
                17.0,
                21.4,
                29.1,
                33.3,
                56.5,
                63.1,
                70.6,
                73.0,
                77.7,
                93.9,
                95.5,
                98.1,
                102.5,
                107.5,
                118.4,
                119.4,
                120.0,
            ]
        }
    )


def orders() -> pd.DataFrame:
    rng = np.random.default_rng(2)
    d = rng.normal(100, 10, 52)
    return pd.DataFrame(
        {"demand": d, "orders": d + rng.normal(0, 25, 52), "sds": np.r_[np.full(4, 20.0), np.full(48, 0)]}
    )


HEIZER_LB = "A, 10\nB, 11, A\nC, 5, B\nD, 4, B\nE, 12, A\nF, 3, C D\nG, 7, F\nH, 11, E\nI, 3, G H"

VALUES: dict[str, tuple[object, dict[str, object]]] = {
    # Engineering & quality
    "engineering.control_chart": (shaft, {"value": "diameter", "subgroup": "sample"}),
    "engineering.capability": (shaft, {"value": "diameter", "lsl": 9.94, "usl": 10.06, "subgroup": "sample"}),
    "engineering.pareto": (attributes, {"cause": "cause"}),
    "engineering.p_chart": (attributes, {"defectives": "defective", "sizes": "checked"}),
    "engineering.c_chart": (attributes, {"defects": "defective"}),
    "engineering.u_chart": (attributes, {"defects": "defective", "sizes": "checked"}),
    "engineering.cusum_chart": (shaft, {"value": "diameter", "target": 10.0}),
    "engineering.ewma_chart": (shaft, {"value": "diameter", "target": 10.0, "lam": 0.1}),
    "engineering.dpmo": (None, {"defects": 50, "units": 1000, "opportunities": 10}),
    "engineering.gage_rr": (
        gage,
        {"part": "part", "operator": "operator", "measurement": "y", "tolerance": 1.0},
    ),
    "engineering.gage_linearity": (methods, {"reference": "ref", "measurement": "new"}),
    "engineering.factorial_design": (None, {"count": 3, "center_points": 2}),
    "engineering.central_composite": (None, {"names": "temperature, time"}),
    "engineering.analyze_factorial": (montgomery_62, {"response": "rate", "factors": ["A", "B", "C", "D"]}),
    "engineering.response_surface": (surface, {"response": "yield_", "factors": ["temp", "time"]}),
    "engineering.weibull": (life, {"times": "time", "failed": "failed", "at": 1000.0}),
    "engineering.exponential_life": (life, {"times": "time", "failed": "failed"}),
    "engineering.lognormal_life": (life, {"times": "time", "failed": "failed", "at": 1000.0}),
    "engineering.crow_amsaa": (growth, {"failure_times": "hours"}),
    "engineering.availability": (None, {"mtbf": 500, "mttr": 20}),
    "engineering.sampling_plan": (None, {"n": 89, "c": 2, "aql": 0.01, "ltpd": 0.06}),
    "engineering.find_sampling_plan": (None, {"aql": 0.01, "ltpd": 0.06}),
    "engineering.tolerance_interval": (shaft, {"values": "diameter"}),
    "engineering.fmea": (risks, {"mode": "mode", "severity": "sev", "occurrence": "occ", "detection": "det"}),
    # Chemistry & lab
    "chemistry.calibration_curve": (
        calibration,
        {"concentration": "conc", "response": "signal", "unknown": 2.9},
    ),
    "chemistry.lod_loq": (calibration, {"concentration": "conc", "response": "signal"}),
    "chemistry.bland_altman": (methods, {"method1": "ref", "method2": "new"}),
    "chemistry.deming_regression": (methods, {"method1": "ref", "method2": "new"}),
    "chemistry.passing_bablok": (methods, {"method1": "ref", "method2": "new"}),
    "chemistry.grubbs": (times, {"values": "t"}),
    "chemistry.recovery": (methods, {"measured": "new", "spiked": "ref"}),
    "chemistry.tolerance_interval": (methods, {"values": "blank"}),
    # Logistics
    "logistics.forecast": (
        demand,
        {"series": "sales", "method": "holt_winters", "season": 12, "horizon": 12},
    ),
    "logistics.forecast_accuracy": (demand, {"actual": "sales", "predicted": "forecast"}),
    "logistics.eoq": (None, {"demand": 1000, "order_cost": 10, "holding_cost": 0.5, "lead_time_days": 3}),
    "logistics.eoq_discounts": (
        None,
        {
            "demand": 5000,
            "order_cost": 49,
            "holding_rate": 0.2,
            "price_breaks": "0, 5\n1000, 4.8\n2000, 4.75",
        },
    ),
    "logistics.production_order_quantity": (
        None,
        {"demand": 1000, "setup_cost": 10, "holding_cost": 0.5, "production_rate": 8, "demand_rate": 4},
    ),
    "logistics.safety_stock": (None, {"daily_demand": 50, "lead_time": 4, "demand_sd": 10}),
    "logistics.order_up_to": (
        None,
        {"demand_per_period": 20, "demand_sd": 5, "review_period": 7, "lead_time": 3, "on_hand": 60},
    ),
    "logistics.newsvendor": (None, {"price": 10, "cost": 4, "salvage": 1, "mean": 100, "sd": 20}),
    "logistics.abc_analysis": (items, {"annual_value": "annual", "names": "item"}),
    "logistics.bullwhip": (orders, {"demand": "demand", "orders": "orders"}),
    "logistics.risk_pooling": (suppliers, {"demand_sds": "delivery"}),
    "logistics.center_of_gravity": (items, {"x": "x", "y": "y", "volume": "annual", "names": "item"}),
    "logistics.transportation": (
        None,
        {
            "costs": "5 4 3\n8 4 3\n9 7 5",
            "supply": "100, 300, 300",
            "demand": "300 200 200",
            "sources": "Des Moines, Evansville, Fort Lauderdale",
        },
    ),
    "logistics.queue": (None, {"arrival_rate": 2, "service_rate": 3}),
    # Operations
    "operations.break_even": (None, {"fixed_cost": 10000, "price": 2, "variable_cost": 1.5}),
    "operations.decision_table": (
        None,
        {
            "payoffs": "200000 -180000\n100000 -20000\n0 0",
            "probabilities": "0.5 0.5",
            "alternatives": "large plant, small plant, do nothing",
        },
    ),
    "operations.oee": (
        None,
        {"planned_time": 420, "downtime": 47, "ideal_cycle_time": 1.0, "total_count": 300, "good_count": 285},
    ),
    "operations.capacity": (None, {"design": 50000, "effective": 40000, "actual": 36000}),
    "operations.forecast": (demand, {"series": "sales", "method": "ses", "horizon": 2}),
    "operations.queue": (None, {"arrival_rate": 2, "service_rate": 3, "servers": 2}),
    "operations.schedule_jobs": (jobs, {"jobs": "job", "times": "days", "due": "due"}),
    "operations.johnson_rule": (jobs, {"jobs": "job", "machine1": "days", "machine2": "m2"}),
    "operations.line_balancing": (None, {"tasks": HEIZER_LB, "available_time": 480, "demand": 40}),
    "operations.learning_curve": (None, {"first_unit_time": 100, "rate": 0.8, "units": 8}),
    "operations.ahp": (None, {"criteria": "1 3 5\n1/3 1 3\n1/5 1/3 1", "names": "price, quality, delivery"}),
    "operations.topsis": (
        suppliers,
        {
            "options": "supplier",
            "criteria": ["price", "quality", "delivery"],
            "weights": "0.5, 0.3, 0.2",
            "cost_criteria": "price, delivery",
        },
    ),  # fmt: skip
    "operations.saw": (
        suppliers,
        {
            "options": "supplier",
            "criteria": ["price", "quality", "delivery"],
            "weights": "0.5 0.3 0.2",
            "cost_criteria": "price",
        },
    ),  # fmt: skip
    "operations.time_study": (times, {"observed_times": "t", "rating": 1.1}),
    "operations.work_sampling_size": (None, {"proportion": 0.1, "accuracy": 0.03}),
    "operations.overbooking": (None, {"no_show_mean": 10, "no_show_sd": 3, "revenue": 100, "bump_cost": 300}),
    "operations.linear_program": (
        None,
        {
            "objective": "3, 5",
            "constraints": "1, 0, <=, 4\n0, 2, <=, 12\n3, 2, <=, 18",
            "variables": "doors, windows",
        },
    ),
    "operations.assignment": (None, {"costs": "11 14 6\n8 10 11\n9 12 7", "workers": "Adams, Brown, Cooper"}),
    "operations.fmea": (risks, {"mode": "mode", "severity": "sev", "occurrence": "occ", "detection": "det"}),
    "operations.transportation": (
        None,
        {"costs": "5; 4; 3\n8; 4; 3\n9; 7; 5", "supply": "100 300 300", "demand": "300 200 200"},
    ),  # fmt: skip
}


def _run(key: str):
    maker, values = VALUES[key]
    data = maker() if callable(maker) else None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = run_form(form(key), data, values)
    return out, data


# ---------------------------------------------------------------------------------------------------
# Every form runs, shows code, and that code gives the same result
# ---------------------------------------------------------------------------------------------------


def test_every_form_has_test_values():
    keys = {f.key for f in registry.forms(MODULES)}
    assert keys == set(VALUES)


@pytest.mark.parametrize("key", sorted(VALUES))
def test_every_form_runs_and_its_code_gives_the_same_result(key):
    out, data = _run(key)
    assert out.ok, (out.problems, out.error)
    shown = str(out.result)
    assert shown
    assert out.code.startswith("pm.") and "..." not in out.code
    assert "eval(" not in out.code and "exec(" not in out.code
    # The code the student copies reproduces the app's result exactly.
    namespace = {"pm": pm, "data": data, "pd": pd}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        again = eval(out.code, namespace)  # noqa: S307 - our own generated code, in a test
    assert str(again) == shown


@pytest.mark.parametrize("key", sorted(VALUES))
def test_every_form_chart_draws_or_is_absent(key):
    if importlib.util.find_spec("matplotlib") is None:
        pytest.skip("matplotlib is not installed")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out, _ = _run(key)
    fig = form(key).plot(out.result)
    assert fig is None or hasattr(fig, "savefig")
    plt.close("all")


def test_forms_have_both_languages_and_search_words():
    for f in registry.forms(MODULES):
        assert len(f.title.en) > 3 and len(f.title.id) > 3, f.key
        assert len(f.summary.en) > 10 and len(f.summary.id) > 10, f.key
        for fld in f.fields:
            assert fld.label.en and fld.label.id, (f.key, fld.name)
    assert any(f.key == "operations.ahp" for f in registry.search("saaty"))
    assert any(f.key == "logistics.eoq" for f in registry.search("persediaan"))
    assert registry.forms(["engineering"])[0].key == "engineering.control_chart"


# ---------------------------------------------------------------------------------------------------
# The numbers match the textbook examples
# ---------------------------------------------------------------------------------------------------


def test_forms_reproduce_textbook_numbers():
    assert _run("logistics.eoq")[0].result.value("eoq") == pytest.approx(200)  # Heizer: 200 units
    assert _run("operations.ahp")[0].result.value("cr") < 0.1
    lp = _run("operations.linear_program")[0].result  # Hillier & Lieberman Wyndor: 36 at (2, 6)
    assert lp.value("objective") == pytest.approx(36)
    tr = _run("logistics.transportation")[0].result  # Heizer Arizona Plumbing: 3,900
    assert tr.value("total_cost") == pytest.approx(3900)
    assert _run("operations.transportation")[0].result.value("total_cost") == pytest.approx(3900)
    asg = _run("operations.assignment")[0].result
    assert asg.value("total") == pytest.approx(25)  # Heizer: 25
    lb = _run("operations.line_balancing")[0].result  # Heizer Example: 6 stations, 12-minute cycle
    assert lb.value("stations") == 6
    fx = _run("engineering.analyze_factorial")[0].result  # Montgomery 6.2: A effect 21.625
    assert fx.value("effects")["A"] == pytest.approx(21.625)
    dt = _run("operations.decision_table")[0].result  # Heizer: EMV small plant 40,000
    assert dt.value("emv")["small plant"] == pytest.approx(40000)


# ---------------------------------------------------------------------------------------------------
# Bad input gives a plain problem, never a crash
# ---------------------------------------------------------------------------------------------------


def test_bad_typed_tables_give_plain_messages():
    out = run_form(form("operations.ahp"), None, {"criteria": "1 3\n1/3 1 2"})
    assert not out.ok and "same number of values" in out.error
    out = run_form(form("operations.ahp"), None, {"criteria": "1 x\n1 1"})
    assert not out.ok and "'x' is not a number" in out.error
    out = run_form(form("operations.ahp"), None, {"criteria": "__import__('os').system('echo hi')"})
    assert not out.ok and "not a number" in out.error
    out = run_form(form("operations.linear_program"), None, {"objective": "3 5", "constraints": "1 0 4"})
    assert not out.ok and "needs a sign" in out.error
    out = run_form(
        form("operations.linear_program"), None, {"objective": "3 5 1", "constraints": "1, 0, <=, 4"}
    )
    assert not out.ok and "goal has 3 numbers" in out.error
    out = run_form(form("operations.topsis"), suppliers(), {"criteria": ["price", "quality"], "weights": "1 1",
                                                             "cost_criteria": "cost"})  # fmt: skip
    assert not out.ok and "'cost' is not one of" in out.error
    out = run_form(form("logistics.eoq"), None, {"demand": 1000, "order_cost": 10})
    assert not out.ok and out.problems
    out = run_form(form("engineering.control_chart"), shaft(), {"value": "sample", "subgroup": "sample"})
    assert not out.ok and out.problems  # one column, two roles
    out = run_form(form("logistics.eoq_discounts"), None, {"demand": 1, "order_cost": 1, "holding_rate": 0.2,
                                                           "price_breaks": "0 5 1"})  # fmt: skip
    assert not out.ok and "two numbers per line" in out.error
    out = run_form(form("operations.line_balancing"), None, {"tasks": "A", "cycle_time": 10})
    assert not out.ok and "its time" in out.error


def test_code_for_a_table_that_cannot_be_read_is_a_placeholder():
    f = form("operations.ahp")
    assert f.code({"criteria": "1 x"}) == "pm.ahp(...)"


def test_parsers():
    assert forms.parse_numbers("0.3, 0.5\n1/5") == pytest.approx([0.3, 0.5, 0.2])
    assert forms.parse_numbers("0,3; 0,7") == pytest.approx([0.3, 0.7])  # decimal commas with semicolons
    assert forms.parse_matrix("1 3\n1/3 1") == [[1, 3], [1 / 3, 1]]
    assert forms.parse_names(" a, b ;c\n d ") == ["a", "b", "c", "d"]
    assert forms.parse_names("  ") is None and forms.parse_names(None) is None
    assert forms.parse_pairs("0, 5\n1000, 4.8") == [(0, 5), (1000, 4.8)]
    assert forms.parse_constraints("2 1 <= 100\n1 1 >= 10\n1 0 = 3") == [
        ([2, 1], "<=", 100),
        ([1, 1], ">=", 10),
        ([1, 0], "=", 3),
    ]
    assert forms.parse_constraints("1 2 ≤ 3")[0][1] == "<="
    assert forms.parse_tasks("A, 10\nB, 11, A\nC, 5, A B") == {
        "A": (10, []),
        "B": (11, ["A"]),
        "C": (5, ["A", "B"]),
    }
    for bad, fn in [
        ("", forms.parse_numbers),
        ("", forms.parse_matrix),
        ("1/0", forms.parse_numbers),
        ("nan", forms.parse_numbers),
        ("1 2 <=", forms.parse_constraints),
        ("", forms.parse_constraints),
        ("1 <= 2\n1 2 <= 3", forms.parse_constraints),
        ("", forms.parse_tasks),
        (", 3", forms.parse_tasks),
    ]:
        with pytest.raises(ValueError):
            fn(bad)
    with pytest.raises(ValueError, match="too many"):
        forms.parse_numbers(" ".join(["1"] * 10_001))
    with pytest.raises(ValueError, match="too big"):
        forms.parse_matrix("\n".join([" ".join(["1"] * 101)] * 100))
    with pytest.raises(ValueError, match="too many"):
        forms.parse_names(",".join(["a"] * 10_001))


def test_messages_follow_the_language():
    pm.language("id")
    out = run_form(form("operations.ahp"), None, {"criteria": "1 x\n1 1"})
    assert "bukan angka" in out.error
