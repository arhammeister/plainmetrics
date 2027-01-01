"""Project risk, control and selection (plainmetrics 0.5.0, part i).

Reference numbers:
- npv/irr: the numpy-financial documentation examples, npv(0.08, [-40000, 5000, 8000, 12000, 30000])
  = 3065.22267 and irr([-100, 39, 59, 55, 20]) = 0.28094842, and R 4.3.3 (sum of discounted flows,
  uniroot) in tests/reference/project_control.R.
- earned_value: the PMBOK / PMI Practice Standard formulas and Lipke's earned schedule worked by hand
  (comments below) and again in R.
- cost_estimate: R lm(log(cost) ~ log(size)) and predict(..., interval = "prediction", level = 0.8).
- schedule_risk: beta-PERT means (a + 4m + b) / 6 and variances alpha beta w^2 / (36 x 7) in closed
  form, within Monte Carlo error.
- resource_plan, critical_chain, risk_register: small examples worked by hand (comments below).
"""

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest

import plainmetrics as pm  # noqa: E402
from plainmetrics import project_control as pc  # noqa: E402
from plainmetrics.project_control import (  # noqa: E402
    compare_projects,
    cost_estimate,
    critical_chain,
    earned_value,
    irr,
    npv,
    resource_plan,
    risk_register,
    schedule_risk,
)

try:  # the "oldest" CI job runs without matplotlib; chart tests are skipped there
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: E402

    HAS_MPL = True
except ImportError:  # pragma: no cover - only without matplotlib
    HAS_MPL = False
needs_mpl = pytest.mark.skipif(not HAS_MPL, reason="needs matplotlib")


EN, ID = "English\n=======", "Bahasa Indonesia\n================"


@pytest.fixture(autouse=True)
def _english():
    pm.set_options(language="en")
    yield
    pm.set_options(language="en")
    if HAS_MPL:
        plt.close("all")


def say(result, **kwargs):
    """The explanation on one line (the printed text is wrapped at 79 characters)."""
    return " ".join(result.explain(**kwargs).split())


def close(a, b, rel=1e-9, abs_=1e-9):
    assert a == pytest.approx(b, rel=rel, abs=abs_)


# --------------------------------------------------------------------------------------------------
# Monte Carlo schedule risk
# --------------------------------------------------------------------------------------------------
CHAIN = {
    "activity": ["A", "B", "C"],
    "predecessors": ["", "A", "B"],
    "optimistic": [1, 2, 1],
    "most_likely": [2, 4, 1],
    "pessimistic": [3, 9, 1],
}


def _beta_pert_var(a, m, b):
    """Variance of a beta-PERT draw: alpha = 1 + 4 (m - a) / w, beta = 1 + 4 (b - m) / w, alpha + beta = 6."""
    w = b - a
    if w == 0:
        return 0.0
    al, be = 1 + 4 * (m - a) / w, 1 + 4 * (b - m) / w
    return al * be * w**2 / (36 * 7)


def test_single_chain_reproduces_beta_pert_means():
    r = schedule_risk(CHAIN, 8, n=200_000)
    expected = (1 + 8 + 3) / 6 + (2 + 16 + 9) / 6 + 1  # 2 + 4.5 + 1 = 7.5
    var = sum(_beta_pert_var(*t) for t in [(1, 2, 3), (2, 4, 9), (1, 1, 1)])  # 1/7 + 405/252 = 1.75
    se = np.sqrt(var / 200_000)
    assert abs(r.values["mean"] - expected) < 4 * se
    close(r.values["sd"], np.sqrt(var), rel=0.01)
    acts = r.table_named("activities").set_index("activity")
    assert (acts["criticality_index"] == 1.0).all()  # a single chain is always critical
    close(acts.loc["B", "mean_duration"], 4.5, rel=0.005)
    assert acts.loc["C", "mean_duration"] == 1.0  # a == m == b is never drawn
    assert r.values["planned"] == 7.0  # most likely times
    assert r.values["p10"] < r.values["p50"] < r.values["p80"] < r.values["p90"] < r.values["p95"]
    close(r.values["probability"], float(np.mean(r.values["draws"] <= 8)))
    assert r.problem is True  # below 80% by the deadline
    text = say(r)
    assert "simulating it 200,000 times" in text
    assert "The same activities are critical in almost every run" in text
    assert "A is critical in 100.0% of runs" in text
    idn = say(r, language="id")
    assert "Peluang selesai pada 8" in idn and "jalur kritisnya stabil" in idn


def test_fixed_times_give_exactly_the_cpm_length():
    fixed = {
        "activity": ["A", "B", "C", "D"],
        "predecessors": ["", "", "A", "B, C"],
        "optimistic": [2, 3, 4, 1],
        "most_likely": [2, 3, 4, 1],
        "pessimistic": [2, 3, 4, 1],
    }
    r = schedule_risk(fixed, 7, n=500)
    assert r.values["sd"] == 0 and r.values["p50"] == r.values["p95"] == 7.0  # CPM: A-C-D = 2 + 4 + 1
    assert r.values["probability"] == 1.0 and r.problem is False
    ci = r.table_named("activities").set_index("activity")["criticality_index"]
    assert ci.to_dict() == {"A": 1.0, "C": 1.0, "D": 1.0, "B": 0.0}


def test_triangular_means_and_parallel_paths():
    r = schedule_risk(CHAIN, n=200_000, distribution="triangular")
    expected = (1 + 2 + 3) / 3 + (2 + 4 + 9) / 3 + 1  # 2 + 5 + 1 = 8
    var = (1 + 4 + 9 - 2 - 3 - 6) / 18 + (4 + 16 + 81 - 8 - 18 - 36) / 18  # triangular variances
    assert abs(r.values["mean"] - expected) < 4 * np.sqrt(var / 200_000)
    # Two identical parallel activities: each is critical in about half the runs, and the finish is
    # later than either one alone (merge bias).
    twins = {"activity": ["X", "Y"], "optimistic": [1, 1], "most_likely": [5, 5], "pessimistic": [9, 9]}
    r = schedule_risk(twins, n=50_000)
    ci = r.table_named("activities")["criticality_index"]
    assert ci.sum() == pytest.approx(1.0, abs=1e-3) and abs(ci.iloc[0] - 0.5) < 0.02
    assert r.values["mean"] > 5.5 and r.values["planned"] == 5
    assert "2 activities are critical in some runs but not others" in say(r)
    assert "2 aktivitas kritis di sebagian simulasi saja" in say(r, language="id")
    assert r.problem is None and "probability" not in r.values


def test_seeds_repeat_and_costs():
    df = pd.DataFrame(CHAIN)
    df["cost_low"] = [100, 200, 50]
    df["cost_likely"] = [150, 300, 50]
    df["cost_high"] = [260, 700, 50]
    one = schedule_risk(df, n=1000, seed=7)
    two = schedule_risk(df, n=1000, seed=7)
    assert np.array_equal(one.values["draws"], two.values["draws"])
    assert np.array_equal(one.values["cost_draws"], two.values["cost_draws"])
    assert not np.array_equal(one.values["draws"], schedule_risk(df, n=1000, seed=8).values["draws"])
    assert schedule_risk(df, n=200, seed=None).values["n"] == 200
    big = schedule_risk(df, n=200_000, budget=600)
    mean_cost = (100 + 600 + 260) / 6 + (200 + 1200 + 700) / 6 + 50  # 160 + 350 + 50 = 560
    var_cost = _beta_pert_var(100, 150, 260) + _beta_pert_var(200, 300, 700)
    assert abs(big.values["cost_mean"] - mean_cost) < 4 * np.sqrt(var_cost / 200_000)
    close(big.values["budget_probability"], float(np.mean(big.values["cost_draws"] <= 600)))
    assert big.values["cost_p50"] < big.values["cost_p80"] < big.values["cost_p90"]
    costs = big.table_named("costs")
    assert costs["probability"].tolist() == [0.5, 0.8, 0.9]
    text = say(big)
    assert "Cost: P50" in text and "The chance of staying within 600 is" in text
    assert "Peluang tidak melebihi 600" in say(big, language="id")
    # Your own column names.
    renamed = df.rename(columns={"optimistic": "lo", "most_likely": "mid", "pessimistic": "hi"})
    same = schedule_risk(renamed, n=1000, seed=7, optimistic="lo", most_likely="mid", pessimistic="hi")
    assert np.array_equal(same.values["draws"], one.values["draws"])


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"n": 50}, "from 100 to 1,000,000"),
        ({"n": 2_000_000}, "from 100 to 1,000,000"),
        ({"n": 1000.0}, "whole number"),
        ({"n": True}, "whole number"),
        ({"distribution": "normal"}, "'pert' or 'triangular'; got 'normal'"),
        ({"deadline": float("nan")}, "deadline must be an ordinary number"),
        ({"budget": 500}, "budget needs cost columns"),
    ],
)
def test_schedule_risk_argument_errors(kwargs, message):
    with pytest.raises(ValueError, match=message):
        schedule_risk(CHAIN, **kwargs)


def test_schedule_risk_table_errors():
    bad = dict(CHAIN, most_likely=[4, 4, 1])
    with pytest.raises(ValueError, match="not true for A"):
        schedule_risk(bad)
    part = dict(CHAIN, cost_low=[1, 1, 1])
    with pytest.raises(ValueError, match="give all three columns"):
        schedule_risk(part)
    wrong = dict(CHAIN, cost_low=[5, 1, 1], cost_likely=[2, 2, 2], cost_high=[3, 3, 3])
    with pytest.raises(ValueError, match="cost_low <= cost_likely <= cost_high"):
        schedule_risk(wrong)
    ok = dict(CHAIN, cost_low=[1, 1, 1], cost_likely=[2, 2, 2], cost_high=[3, 3, 3])
    with pytest.raises(ValueError, match="budget must be an ordinary number"):
        schedule_risk(ok, budget=float("inf"))
    many = pd.DataFrame({"activity": range(2000), "optimistic": 1, "most_likely": 2, "pessimistic": 3})
    with pytest.raises(ValueError, match="too many random draws.*n=5,000"):
        schedule_risk(many, n=10_000)


@needs_mpl
def test_schedule_risk_plot():
    r = schedule_risk(CHAIN, 8, n=1000)
    ax = r.plot()
    assert ax.get_title() == "Simulated finish times" and ax.get_xlabel() == "project length (days)"
    assert {t.get_text() for t in ax.get_legend().get_texts()} == {"P50", "P80", "deadline"}
    ax = schedule_risk(CHAIN, n=1000, unit="weeks").plot()
    assert {t.get_text() for t in ax.get_legend().get_texts()} == {"P50", "P80"}


# --------------------------------------------------------------------------------------------------
# Earned value management
# --------------------------------------------------------------------------------------------------
# A 10-month plan with a budget (BAC) of 100,000; status at the end of month 5.
PV = [5_000, 15_000, 30_000, 45_000, 60_000, 72_000, 82_000, 90_000, 96_000, 100_000]
EV = [4_000, 12_000, 25_000, 38_000, 50_000]
AC = [5_000, 14_000, 28_000, 42_000, 56_000]


def test_earned_value_by_hand():
    r = earned_value(PV, EV, AC, unit="months")
    v = r.values
    # Hand arithmetic (PMBOK / PMI Practice Standard for EVM), checked again in R:
    close(v["sv"], 50_000 - 60_000)  # SV = EV - PV = -10,000
    close(v["cv"], 50_000 - 56_000)  # CV = EV - AC = -6,000
    close(v["spi"], 50 / 60)  # 0.8333
    close(v["cpi"], 50 / 56)  # 0.8929
    close(v["eac"], 100_000 / (50 / 56))  # BAC / CPI = 112,000
    close(v["eac_atypical"], 56_000 + 50_000)  # AC + (BAC - EV) = 106,000
    close(v["eac_cpi_spi"], 56_000 + 50_000 / ((50 / 56) * (50 / 60)))  # = 123,200
    close(v["etc"], 112_000 - 56_000)
    close(v["vac"], 100_000 - 112_000)
    close(v["tcpi"], 50_000 / 44_000)  # (BAC - EV) / (BAC - AC) = 1.1364
    close(v["tcpi_eac"], 50_000 / 56_000)  # (BAC - EV) / (EAC - AC) = CPI here
    # Lipke's earned schedule: PV <= 50,000 for 4 months, so C = 4 and
    # ES = 4 + (50,000 - 45,000) / (60,000 - 45,000) = 4.3333; SPI(t) = ES / AT = 4.3333 / 5;
    # IEAC(t) = PD / SPI(t) = 10 / 0.8667 = 11.538 months.
    close(v["es"], 4 + 5 / 15)
    close(v["sv_t"], 4 + 5 / 15 - 5)
    close(v["spi_t"], (4 + 5 / 15) / 5)
    close(v["ieac_t"], 10 / ((4 + 5 / 15) / 5))
    assert v["planned_duration"] == 10 and v["actual_time"] == 5 and v["bac"] == 100_000
    assert r.problem is True
    m = r.table_named("measures").set_index("measure")["value"]
    close(m["ieac_t"], 11.538461538461538)
    per = r.table_named("periods")
    assert per["period"].tolist() == list(range(1, 11)) and per["ev"].isna().sum() == 5
    close(per["cpi"].iloc[1], 12 / 14)
    text = say(r)
    assert "behind schedule (SPI 0.833) and over budget (CPI 0.893)" in text
    assert "end at 112,000 against a budget of 100,000 (VAC -12,000)" in text
    assert "0.67 months behind, heading for about 11.538 months instead of 10" in text
    assert "at a CPI of 1.136" in text
    idn = say(r, language="id")
    assert "terlambat 0.67 bulan" in idn and "melebihi anggaran" in idn


@needs_mpl
def test_earned_value_table_scalars_and_ahead():
    df = pd.DataFrame({"Planned Value": PV, "earned_value": EV + [None] * 5, "ACWP": AC + [np.nan] * 5})
    close(earned_value(df).values["es"], 4 + 5 / 15)
    one = earned_value(60, 50, 56, bac=100)
    assert "es" not in one.values and "periods" not in one.tables
    close(one.values["eac"], 112)
    with pytest.raises(ValueError, match="has no chart"):
        one.plot()
    # Ahead of schedule and under budget.
    ahead = earned_value([10, 20, 30, 40], [15], [12])
    close(ahead.values["es"], 1.5)  # C = 1, ES = 1 + (15 - 10) / (20 - 10)
    close(ahead.values["spi_t"], 1.5)
    assert ahead.problem is False
    text = say(ahead)
    assert "ahead of schedule" in text and "under budget" in text and "0.5 months ahead" in text
    assert "lebih cepat dari jadwal" in say(ahead, language="id")
    # Exactly on plan.
    exact = earned_value([10, 20], [10], [10])
    assert "on schedule" in say(exact) and "on budget" in say(exact)
    assert "tepat jadwal" in say(exact, language="id") and "sesuai anggaran" in say(exact, language="id")


def test_earned_schedule_caps_at_the_planned_duration():
    # The plan reaches the budget (30) in month 3 and stays flat for two more months.
    r = earned_value([10, 20, 30, 30, 30], [12, 25, 30], [12, 24, 29])
    assert r.values["planned_duration"] == 3
    close(r.values["es"], 3.0)  # not 5: all work earned means ES = PD (Lipke)
    close(r.values["spi_t"], 1.0)
    assert "By earned schedule it is on time, heading for about 3 months." in say(r)
    assert "proyek tepat waktu" in say(r, language="id")
    assert pc._earned_schedule(np.array([10.0, 20.0, 20.0, 30.0]), 20.0) == 3.0  # Lipke: largest C
    assert pc._earned_schedule(np.array([10.0, 20.0]), 5.0) == 0.5
    assert pc._earned_schedule(np.array([0.0, 0.0, 10.0]), 0.0) == 2.0


def test_earned_value_when_the_budget_is_spent():
    r = earned_value([50, 100], [60], [100])
    assert r.values["tcpi"] == float("inf")  # BAC = AC
    assert "The whole budget is already spent" in say(r)
    assert "Seluruh anggaran sudah habis" in say(r, language="id")
    done = earned_value([50, 100], [50, 100], [60, 120])
    assert done.values["tcpi_eac"] == float("inf")  # all work earned: EAC = AC


@pytest.mark.parametrize(
    ("args", "kwargs", "message"),
    [
        ((PV,), {}, "needs pv, ev and ac"),
        ((PV, EV, AC[:4]), {}, "must cover the same periods; got 5 EV and 4 AC"),
        ((PV, ["a"], [1]), {}, "ev must hold numbers"),
        (([[1, 2]], [1], [1]), {}, "pv must be one number or a list"),
        (([], [1], [1]), {}, "pv must be one number or a list"),
        ((list(range(1, 100_002)), [1], [1]), {}, "more than 100,000 periods"),
        (([10, None], [1], [1]), {}, "every planned value \\(PV\\) must be a number"),
        (([10, 20], [-1], [1]), {}, "cannot be negative"),
        (([10, 20], [None], [1]), {}, "at least one period with both EV and AC"),
        (([10], [1, 2], [1, 2]), {"bac": 10}, "must cover at least as many periods"),
        (([10, 5], [1], [1]), {}, "PV must be cumulative"),
        ((10, 5, 5), {}, "needs bac"),
        ((10, 5, 5), {"bac": 0}, "bac \\(budget at completion\\) must be above 0"),
        ((10, 5, 5), {"bac": float("nan")}, "must be above 0"),
        ((0, 5, 5), {"bac": 10}, "must be above 0 at the latest period"),
    ],
)
def test_earned_value_errors(args, kwargs, message):
    with pytest.raises(ValueError, match=message):
        earned_value(*args, **kwargs)


@needs_mpl
def test_earned_value_table_missing_column_and_plot():
    with pytest.raises(ValueError, match="needs a column for AC"):
        earned_value(pd.DataFrame({"pv": [1], "ev": [1]}))
    r = earned_value(PV, EV, AC)
    ax = r.plot()
    assert ax.get_title() == "S-curve" and ax.get_xlabel() == "period (months)"
    assert len(ax.get_lines()) == 3
    one = earned_value(60, 50, 56, bac=100)
    with pytest.raises(ValueError, match="needs amounts for several periods"):
        pc._evm_plot(one)


# --------------------------------------------------------------------------------------------------
# Resource loading and levelling
# --------------------------------------------------------------------------------------------------
# A (4 days, 1 worker) is critical; B and C (1 day, 3 workers each) can start any time in days 0-3;
# D (1 day, 1 worker) follows all three. Early start puts 1 + 3 + 3 = 7 workers on day 1.
CREW = {
    "activity": ["A", "B", "C", "D"],
    "predecessors": ["", "", "", "A, B, C"],
    "duration": [4, 1, 1, 1],
    "workers": [1, 3, 3, 1],
}


def test_resource_smoothing_by_hand():
    r = resource_plan(CREW, "workers")
    load = r.table_named("loading")
    assert load["load_before"].tolist() == [7, 1, 1, 1, 1]  # sum of squares 49 + 4 = 53
    # Burgess, last activity first: D and A cannot move; B to day 1 lowers the sum of squares most
    # (2 x 3 x 1 + 9 = 15 instead of 2 x 3 x 4 + 9 = 33); C stays on day 0 (15, the earliest tie).
    assert load["load_after"].tolist() == [4, 4, 1, 1, 1]  # sum of squares 35
    assert r.values["starts"] == {"A": 0, "B": 1, "C": 0, "D": 4}
    assert (r.values["peak_before"], r.values["peak_after"], r.values["length"]) == (7, 4, 5)
    assert r.values["limit"] is None and r.problem is None
    text = say(r)
    assert (
        "needs up to 7 workers at once; smoothed within float, the peak is 4. The project takes 5 days."
        in text
    )
    assert "fell from 53 to 35" in text
    assert "dihaluskan di dalam kelonggaran" in say(r, language="id")
    sched = r.table_named("schedule").set_index("activity")
    assert sched.loc["B", "shift"] == 1 and sched.loc["D", "finish"] == 5


@needs_mpl
def test_resource_levelling_to_a_limit_by_hand():
    # Limit 4: A day 0-3 (1), then B fits on day 0 (1 + 3 = 4), C waits to day 1; nothing gets longer.
    r = resource_plan(CREW, "workers", limit=4)
    assert r.values["starts"] == {"A": 0, "B": 0, "C": 1, "D": 4}
    assert r.values["length"] == 5 and r.problem is False
    # Limit 3: A takes 1 worker on days 0-3, so B (3) waits until day 4 and C until day 5; D starts on
    # day 6 and the project takes 7 days, 2 more than without the limit.
    r = resource_plan(CREW, "workers", limit=3, unit="weeks")
    assert r.values["starts"] == {"A": 0, "B": 4, "C": 5, "D": 6}
    assert r.values["length"] == 7 and r.values["original_length"] == 5 and r.problem is True
    assert r.table_named("loading")["load_after"].tolist() == [1, 1, 1, 1, 3, 3, 1]
    assert r.table_named("loading")["load_before"].tolist() == [7, 1, 1, 1, 1, 0, 0]
    assert "(2 longer than without the limit)" in say(r)
    assert "(2 lebih lama daripada tanpa batas)" in say(r, language="id")
    ax = r.plot()
    assert ax.get_ylabel() == "workers" and "limit" in {t.get_text() for t in ax.get_legend().get_texts()}
    ax = resource_plan(CREW, "workers").plot()
    assert "limit" not in {t.get_text() for t in ax.get_legend().get_texts()}


def test_resource_plan_zero_duration_and_serial_order():
    plan = {
        "activity": ["S", "A", "B", "E"],
        "predecessors": ["", "S", "S", "A, B"],
        "duration": [0, 2, 2, 0],
        "crew": [0, 2, 2, 0],
    }
    r = resource_plan(plan, "crew", limit=2)
    assert r.values["starts"] == {"S": 0, "A": 0, "B": 2, "E": 4}
    smooth = resource_plan(plan, "crew")
    assert smooth.values["starts"] == {"S": 0, "A": 0, "B": 0, "E": 2}


@pytest.mark.parametrize(
    ("change", "kwargs", "message"),
    [
        ({"duration": [4.5, 1, 1, 1]}, {}, "whole periods; every duration must be a whole number"),
        ({}, {"resource": "people"}, "no column 'people'"),
        ({}, {"limit": 0}, "limit must be above 0"),
        ({}, {"limit": float("nan")}, "limit must be an ordinary number"),
        ({}, {"limit": 2}, "B, C alone needs more than the limit of 2"),
        ({"duration": [200_001, 1, 1, 1]}, {}, "too long to level"),
    ],
)
def test_resource_plan_errors(change, kwargs, message):
    kwargs = {"resource": "workers", **kwargs}
    with pytest.raises(ValueError, match=message):
        resource_plan(dict(CREW, **change), **kwargs)


def _sum_squares(starts, d, r, length):
    return float((pc._loading(np.asarray(starts), d, r, length) ** 2).sum())


@pytest.mark.parametrize("seed", range(10))
def test_smoothing_keeps_precedence_and_end_date_and_never_worsens(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 12))
    names = [f"T{i}" for i in range(n)]
    preds = [
        [names[j] for j in rng.choice(i, size=min(i, int(rng.integers(0, 3))), replace=False)]
        for i in range(n)
    ]
    df = pd.DataFrame(
        {
            "activity": names,
            "predecessors": [",".join(p) for p in preds],
            "duration": rng.integers(0, 5, size=n),
            "crew": rng.integers(1, 5, size=n),
        }
    )
    r = resource_plan(df, "crew")
    sched = r.tables["schedule"].set_index("activity")
    for i, row in enumerate(preds):
        for p in row:
            assert sched.loc[names[i], "start"] >= sched.loc[p, "finish"]
    assert r.values["length"] == r.values["original_length"]
    assert r.values["peak_after"] <= r.values["peak_before"]
    before = (r.tables["loading"]["load_before"] ** 2).sum()
    after = (r.tables["loading"]["load_after"] ** 2).sum()
    assert after <= before + 1e-9
    limited = resource_plan(df, "crew", limit=float(df["crew"].max()))
    assert limited.tables["loading"]["load_after"].max() <= df["crew"].max()
    lsched = limited.tables["schedule"].set_index("activity")
    for i, row in enumerate(preds):
        for p in row:
            assert lsched.loc[names[i], "start"] >= lsched.loc[p, "finish"]


# --------------------------------------------------------------------------------------------------
# Critical chain
# --------------------------------------------------------------------------------------------------
# A (10) -> B (6) -> D (4), with C (8) feeding D. Halving every estimate: A 5, B 3, C 4, D 2.
BUFFERS = {"activity": ["A", "B", "C", "D"], "predecessors": ["", "A", "", "B, C"], "duration": [10, 6, 8, 4]}


def test_critical_chain_by_hand():
    r = critical_chain(BUFFERS)
    v = r.values
    assert v["chain"] == ["A", "B", "D"] and v["chain_length"] == 10  # 5 + 3 + 2
    assert v["project_buffer"] == 5  # half of the safety removed on the chain: (5 + 3 + 2) / 2
    assert v["finish"] == 15 and v["usual_length"] == 20  # 10 + 6 + 4
    buf = r.table_named("buffers")
    assert buf["buffer"].tolist() == ["project", "feeding"]
    assert buf.loc[1, "feeds_into"] == "D" and buf.loc[1, "size"] == 2 and buf.loc[1, "activities"] == "C"
    acts = r.table_named("activities").set_index("activity")
    assert acts["on_chain"].to_dict() == {"A": True, "B": True, "C": False, "D": True}
    assert acts["cut_duration"].tolist() == [5, 3, 4, 2]
    text = say(r)
    assert "The critical chain is A -> B -> D (10 days with cut estimates)" in text
    assert "the promised finish is 15 days, against 20 days" in text and "1 feeding buffer(s)" in text
    assert "Rantai kritisnya A -> B -> D" in say(r, language="id")
    ssq = critical_chain(BUFFERS, buffer="ssq", cut=0.5)
    close(ssq.values["project_buffer"], np.sqrt(25 + 9 + 4))  # Leach's SSQ method
    close(ssq.table_named("buffers").loc[1, "size"], 4.0)


def test_critical_chain_feeding_chain_of_several_activities():
    # X and Y both lead to Z, which feeds B on the chain A -> B. Cutting 40%: Y (2.4) finishes after
    # X (1.2), so the feeding chain is Y -> Z and its buffer is half of 0.4 x 4 + 0.4 x 2.
    plan = {
        "activity": ["A", "B", "X", "Y", "Z"],
        "predecessors": ["", "A, Z", "", "", "X, Y"],
        "duration": [10, 10, 2, 4, 2],
    }
    r = critical_chain(plan, cut=0.4)
    buf = r.table_named("buffers")
    feeding = buf[buf["buffer"] == "feeding"].iloc[0]
    assert feeding["feeds_into"] == "B" and feeding["activities"] == "Y -> Z"  # Y is the longer of X and Y
    close(feeding["size"], (0.4 * 4 + 0.4 * 2) / 2)


def test_critical_chain_errors():
    with pytest.raises(ValueError, match="cut must be between 0 and 1"):
        critical_chain(BUFFERS, cut=1)
    with pytest.raises(ValueError, match="cut must be between 0 and 1"):
        critical_chain(BUFFERS, cut=float("nan"))
    with pytest.raises(ValueError, match="buffer must be 'half' or 'ssq'; got 'big'"):
        critical_chain(BUFFERS, buffer="big")


# --------------------------------------------------------------------------------------------------
# Risk register
# --------------------------------------------------------------------------------------------------
RISKS = pd.DataFrame(
    {
        "risk": ["Supplier late", "Rain", "Permit", "Price rise"],
        "probability": [4, 2, 1, 3],
        "impact": [4, 3, 5, 2],
        "cost": [8000, 2000, 15000, -1000],
    }
)


def test_risk_register_by_hand():
    r = risk_register(RISKS, cost="cost")
    tab = r.table_named("register")
    # Scores: 4 x 4 = 16 (high, above 12), 2 x 3 = 6, 3 x 2 = 6, 1 x 5 = 5 (medium, 5-12).
    assert tab["risk"].tolist() == ["Supplier late", "Rain", "Price rise", "Permit"]
    assert tab["score"].tolist() == [16, 6, 6, 5]
    assert tab["rating"].tolist() == ["high", "medium", "medium", "medium"]
    # EMV uses the middle of each probability band: level k of 5 -> (k - 0.5) / 5.
    # 0.7 x 8,000 + 0.3 x 2,000 + 0.5 x (-1,000) + 0.1 x 15,000 = 5,600 + 600 - 500 + 1,500 = 7,200.
    assert tab["emv"].tolist() == pytest.approx([5600, 600, -500, 1500])
    close(r.values["emv_total"], 7200)
    assert (r.values["high"], r.values["medium"], r.values["low"], r.values["top"]) == (
        1,
        3,
        0,
        "Supplier late",
    )
    m = r.table_named("matrix").set_index("probability")
    assert m.loc[4, "impact_4"] == 1 and m.loc[1, "impact_5"] == 1 and int(m.to_numpy().sum()) == 4
    assert list(m.index) == [5, 4, 3, 2, 1]
    assert r.problem is True
    text = say(r)
    assert "1 risk(s) rate high, 3 medium and 0 low. The top risk is Supplier late (score 16)." in text
    assert "expected monetary value of all risks is 7,200" in text
    idn = say(r, language="id")
    assert "Risiko teratas adalah Supplier late" in idn and "cadangan kontinjensi" in idn


@needs_mpl
def test_risk_register_shares_small_scale_and_plot():
    shares = {"name": ["R1", "R2", "R3"], "probability": [0.05, 0.5, 1.0], "impact": [1, 2, 3]}
    r = risk_register(shares, scale=3, cuts=(2, 4))
    tab = r.table_named("register").set_index("risk")
    # Equal bands on a 3-level scale: 0.05 -> 1, 0.5 -> 2, 1.0 -> 3.
    assert tab["probability_level"].to_dict() == {"R1": 1, "R2": 2, "R3": 3}
    assert tab["rating"].to_dict() == {"R1": "low", "R2": "medium", "R3": "high"}
    assert "emv" not in tab.columns and "emv_total" not in r.values
    ax = r.plot()
    assert ax.get_title() == "Probability-impact matrix" and len(ax.texts) == 3
    # All probabilities equal to 1 are read as levels (level 1), not as certainty.
    ones = risk_register({"risk": ["a"], "probability": [1], "impact": [1]})
    assert ones.table_named("register")["probability_level"].tolist() == [1]
    assert ones.problem is False and "0 risk(s) rate high" in say(ones)
    # Shares keep their own value in EMV.
    emv = risk_register(
        {"risk": ["a", "b"], "p": [0.25, 0.5], "impact": [2, 2], "k": [100, 100]}, probability="p", cost="k"
    )
    close(emv.values["emv_total"], 75)
    named = risk_register({"hazard": ["a"], "probability": [2], "impact": [2], "x": [0]}, risk="hazard")
    assert named.values["top"] == "a"


@pytest.mark.parametrize(
    ("kwargs", "data", "message"),
    [
        ({"scale": 1}, None, "scale must be a whole number from 2 to 10"),
        ({"scale": 5.0}, None, "scale must be a whole number"),
        ({"cuts": (12, 4)}, None, "0 < low < high"),
        ({"cuts": (0, 4)}, None, "0 < low < high"),
        ({"impact": "severity"}, None, "no column 'severity'"),
        ({"risk": "hazard"}, None, "no column 'hazard'"),
        ({"cost": "money"}, None, "no column 'money'"),
        ({}, {"impact": [6, 1, 1, 1]}, "impact levels must be whole numbers from 1 to 5"),
        ({}, {"impact": [2.5, 1, 1, 1]}, "impact levels must be whole numbers"),
        ({}, {"probability": [7, 1, 1, 1]}, "share from 0 to 1 or a whole-number level"),
        ({}, {"probability": [2.5, 1, 1, 1]}, "share from 0 to 1 or a whole-number level"),
        ({"cost": "cost"}, {"cost": [1, None, 1, 1]}, "every value in 'cost' must be a number"),
    ],
)
def test_risk_register_errors(kwargs, data, message):
    df = RISKS.copy()
    for k, v in (data or {}).items():
        df[k] = v
    with pytest.raises(ValueError, match=message):
        risk_register(df, **kwargs)


# --------------------------------------------------------------------------------------------------
# NPV, IRR and project selection
# --------------------------------------------------------------------------------------------------
def test_npv_irr_match_numpy_financial_and_r():
    close(npv(0.08, [-40_000, 5_000, 8_000, 12_000, 30_000]), 3065.22267, rel=1e-9)  # numpy-financial docs
    close(npv(0.08, [-40_000, 5_000, 8_000, 12_000, 30_000]), 3065.2226681795, rel=1e-12)  # R
    close(irr([-100, 39, 59, 55, 20]), 0.28094842, rel=1e-8)  # numpy-financial docs
    close(irr([-100, 39, 59, 55, 20]), 0.280948421160, rel=1e-10)  # R uniroot
    close(npv(0.1, [-50_000, 15_000, 18_000, 20_000, 20_000]), 7198.9618195478, rel=1e-12)  # R
    close(irr([-50_000, 15_000, 18_000, 20_000, 20_000]), 0.161587586576, rel=1e-10)  # R uniroot
    close(npv(0.1, np.array([-20_000, 9_000, 9_000, 9_000])), 2381.6679188580, rel=1e-12)  # R
    close(irr([-20_000, 9_000, 9_000, 9_000]), 0.166487417265, rel=1e-10)  # R uniroot
    close(npv(0, [-1, 1]), 0)


def test_irr_special_cases(monkeypatch):
    assert np.isnan(irr([100, 50]))  # no sign change: no rate
    assert np.isnan(irr([-100, -50]))
    # Two sign changes, two rates (10% and 20%): the one closest to 0 is returned.
    close(irr([-100, 230, -132]), 0.1, rel=1e-10)
    close(npv(0.2, [-100, 230, -132]), 0, abs_=1e-9)
    # If the polynomial roots come out slightly complex (very long cash flows), a scan finds the rate.
    monkeypatch.setattr(pc.np, "roots", lambda c: np.array([1 + 1j]))
    close(irr([-100, 39, 59, 55, 20]), 0.280948421160, rel=1e-10)
    close(irr([-100, 230, -132]), 0.1, rel=1e-10)
    assert np.isnan(irr([-1, 100]))  # 9,900% is outside the scan


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: npv(0.1, [5]), "at least two amounts"),
        (lambda: npv(0.1, np.ones(1001)), "at most 1,000 periods"),
        (lambda: npv(0.1, [1, np.nan]), "every amount must be a number"),
        (lambda: npv(-1, [1, 2]), "rate must be a yearly rate as a share"),
        (lambda: npv(12, [1, 2]), "rate must be a yearly rate"),
        (lambda: npv(float("nan"), [1, 2]), "rate must be a yearly rate"),
        (lambda: irr([1]), "at least two amounts"),
    ],
)
def test_npv_irr_errors(call, message):
    with pytest.raises(ValueError, match=message):
        call()


def test_compare_projects_npv_irr_payback_by_hand():
    flows = {"cafe": [-50_000, 15_000, 18_000, 20_000, 20_000], "kiosk": [-20_000, 9_000, 9_000, 9_000]}
    r = compare_projects(flows, 0.1)
    tab = r.table_named("projects").set_index("project")
    assert tab["rank"].to_dict() == {"cafe": 1, "kiosk": 2}
    close(tab.loc["cafe", "npv"], 7198.9618195478, rel=1e-12)  # R
    close(tab.loc["cafe", "irr"], 0.161587586576, rel=1e-10)  # R
    # Payback by hand: running totals -50,000, -35,000, -17,000, +3,000 -> 2 + 17,000 / 20,000 = 2.85 years.
    close(tab.loc["cafe", "payback"], 2.85)
    close(tab.loc["kiosk", "payback"], 2 + 2_000 / 9_000)
    # Discounted payback: discounted flows at 10% and the same interpolation.
    disc = np.array(flows["cafe"]) / 1.1 ** np.arange(5)
    run = np.cumsum(disc)
    close(tab.loc["cafe", "discounted_payback"], 3 + -run[3] / disc[4])
    close(tab.loc["cafe", "profitability_index"], disc[1:].sum() / 50_000)
    assert r.values["best"] == "cafe" and r.problem is False
    text = say(r)
    assert "cafe has the highest NPV, 7,199 (IRR 16.2%, payback 2.85 years). 2 of 2 project(s)" in text
    assert "cafe punya NPV tertinggi" in say(r, language="id")


def test_compare_projects_tables_scores_and_weights():
    df = pd.DataFrame({"A": [-100, 60, 60, 60], "B": [-100, 150, None, None]})
    r = compare_projects(df, rate=0.05)
    tab = r.table_named("projects").set_index("project")
    close(tab.loc["B", "npv"], -100 + 150 / 1.05)  # empty cells at the bottom are dropped
    scores = pd.DataFrame({"project": ["A", "B"], "fit": [8, 4], "risk": [5, 9]})
    r = compare_projects(df, 0.05, scores=scores, weights={"fit": 3, "risk": 1})
    sc = r.table_named("scoring").set_index("project")
    close(sc.loc["A", "weighted_score"], 0.75 * 8 + 0.25 * 5)
    assert r.values["best_score"] == "A" and r.values["weights"] == {"fit": 0.75, "risk": 0.25}
    assert "On the weighted scores, A comes first (7.25)" in say(r)
    assert "Berdasarkan skor tertimbang, A" in say(r, language="id")
    same = compare_projects(df, 0.05, scores=scores.set_index("project"), weights=[3, 1])
    assert same.values["weights"] == r.values["weights"]
    series = compare_projects(df, 0.05, scores=scores, weights=pd.Series({"risk": 1, "fit": 3}))
    assert series.values["weights"] == r.values["weights"]

    class Ahp:  # anything with .values["weights"] (like a pm.ahp result) or .weights works
        values = {"weights": {"fit": 0.75, "risk": 0.25}}

    class Plain:
        weights = [0.75, 0.25]

    assert compare_projects(df, 0.05, scores=scores, weights=Ahp()).values["weights"] == r.values["weights"]
    assert compare_projects(df, 0.05, scores=scores, weights=Plain()).values["weights"] == r.values["weights"]


def test_compare_projects_edge_cases():
    r = compare_projects({"loss": [-100, 10, 10], "gift": [5, 5]}, 0.1)
    tab = r.table_named("projects").set_index("project")
    assert tab.loc["gift", "payback"] == 0 and np.isnan(tab.loc["gift", "irr"])
    assert np.isnan(tab.loc["gift", "profitability_index"])
    assert tab.loc["loss", "payback"] == float("inf")
    assert r.values["best"] == "gift" and "IRR n/a" in say(r)
    bad = compare_projects({"loss": [-100, 10, 10]}, 0.1)
    assert bad.problem is True and "0 of 1 project(s) have a positive NPV" in say(bad)
    empty_col = compare_projects(pd.DataFrame({"X": [-1.0, 2.0], "Y": [np.nan, np.nan]}).iloc[:, :1], 0.1)
    assert empty_col.values["best"] == "X"


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"cash_flows": [[-1, 2]]}, TypeError, "needs a table or a dict"),
        ({"cash_flows": {}}, ValueError, "at least one project"),
        ({"cash_flows": {"A": [-1]}}, ValueError, "cash flows of A needs at least two amounts"),
        ({"cash_flows": pd.DataFrame({"A": [np.nan, np.nan]})}, ValueError, "every amount must be a number"),
        ({"rate": 20}, ValueError, "rate must be a yearly rate"),
        ({"scores": {"fit": {"A": 1}}}, ValueError, "give weights for the scores"),
        ({"scores": {"fit": {"A": 1}}, "weights": {"risk": 1}}, ValueError, "no weight for fit"),
        ({"scores": {"fit": {"A": 1}}, "weights": [1, 2]}, ValueError, "one weight per criterion \\(1\\)"),
        ({"scores": {"fit": {"A": 1}}, "weights": [-1]}, ValueError, "weights must be 0 or more"),
        ({"scores": {"fit": {"A": 1}}, "weights": [0]}, ValueError, "not all 0"),
        ({"scores": {"fit": {"A": "high"}}, "weights": [1]}, ValueError, "every score must be a number"),
    ],
)
def test_compare_projects_errors(kwargs, error, message):
    kwargs = {"cash_flows": {"A": [-10, 20]}, **kwargs}
    with pytest.raises(error, match=message):
        compare_projects(**kwargs)


# --------------------------------------------------------------------------------------------------
# Parametric cost estimate
# --------------------------------------------------------------------------------------------------
PAST = pd.DataFrame(
    {"size": [40, 55, 60, 75, 90, 110, 130, 150], "cost": [120, 150, 168, 190, 228, 262, 300, 335]}
)


@needs_mpl
def test_cost_estimate_matches_r():
    r = cost_estimate(PAST, "cost", "size", 100)
    v = r.values
    # R 4.3.3: fit <- lm(log(cost) ~ log(size)); predict(fit, data.frame(size = 100), interval = "prediction",
    # level = 0.8), then exp().
    close(v["a"], 6.70657388411, rel=1e-10)
    close(v["b"], 0.780413183298, rel=1e-10)
    close(v["r_squared"], 0.997794704465, rel=1e-10)
    close(v["estimate"], 243.9647497368, rel=1e-10)
    close(v["low"], 237.2477492147, rel=1e-10)
    close(v["high"], 250.8719231737, rel=1e-10)
    close(v["mean_estimate"], 243.9647497368 * 1.000122056106, rel=1e-10)  # Duan's smearing, from R
    assert v["outside_range"] is False and r.problem is None
    text = say(r)
    assert "For a size of 100, the estimate is 244; the 80% prediction range is 237 to 251." in text
    assert "economies of scale" in text
    assert "skala ekonomis" in say(r, language="id")
    assert r.figures[1].value is None and "237 - 251" in r.numbers_line()


def test_cost_estimate_outside_range_and_diseconomies():
    grow = pd.DataFrame({"km": [1, 2, 3, 4, 5], "cost": [10, 25, 45, 70, 100], "note": list("abcde")})
    r = cost_estimate(grow, "cost", "km", 9, level=0.9)
    assert r.values["b"] > 1 and r.values["outside_range"] is True and r.problem is True
    text = say(r)
    assert "diseconomies of scale" in text and "outside the past range" in text and "90%" in text
    idn = say(r, language="id")
    assert "skala tidak ekonomis" in idn and "di luar rentang data lama" in idn
    # Rows with missing values are left out.
    holes = pd.concat([grow, pd.DataFrame({"km": [np.nan], "cost": [50]})], ignore_index=True)
    close(cost_estimate(holes, "cost", "km", 3).values["b"], cost_estimate(grow, "cost", "km", 3).values["b"])


@pytest.mark.parametrize(
    ("args", "kwargs", "error", "message"),
    [
        (([1, 2], "cost", "size", 1), {}, TypeError, "needs a table of past projects"),
        ((PAST, "price", "size", 1), {}, ValueError, "no column 'price'"),
        ((PAST, "cost", "cost", 1), {}, ValueError, "two different columns"),
        ((PAST, "cost", "size", 1), {"level": 1.5}, ValueError, "level must be between 0 and 1"),
        ((PAST.assign(cost=0), "cost", "size", 1), {}, ValueError, "must be above 0"),
        ((PAST.head(3), "cost", "size", 1), {}, ValueError, "at least 4 past projects"),
        ((PAST, "cost", "size", -5), {}, ValueError, "new_size must be above 0"),
        ((PAST, "cost", "size", float("inf")), {}, ValueError, "new_size must be an ordinary number"),
        ((PAST.assign(size=50), "cost", "size", 60), {}, ValueError, "all have the same size"),
    ],
)
def test_cost_estimate_errors(args, kwargs, error, message):
    with pytest.raises(error, match=message):
        cost_estimate(*args, **kwargs)


# --------------------------------------------------------------------------------------------------
# Output forms and languages
# --------------------------------------------------------------------------------------------------
def test_output_forms_for_every_tool():
    results = [
        schedule_risk(CHAIN, 8, n=500),
        earned_value(PV, EV, AC),
        resource_plan(CREW, "workers"),
        critical_chain(BUFFERS),
        risk_register(RISKS, cost="cost"),
        compare_projects({"cafe": [-50_000, 15_000, 18_000, 20_000, 20_000]}, 0.1),
        cost_estimate(PAST, "cost", "size", 100),
    ]
    for r in results:
        d = r.to_dict()
        assert set(d["values"]) == set(r.values) and d["figures"] and d["tables"]
        assert r.to_markdown().startswith("**\\[") and "| " in r.to_markdown(language="id")
        html = r._repr_html_()
        assert html.startswith("<div") and "<table" in html
        assert r.explain(language="id") != r.explain()
    assert isinstance(results[0].to_dict()["values"]["draws"], list)
    assert "indeks_kekritisan" in results[0].explain(language="id")
    assert "beban_sesudah" in results[2].explain(language="id")
    assert "Warning" in results[1]._repr_html_()


def test_both_languages_mode_for_a_control_result():
    r = earned_value(PV, EV, AC)
    pm.language("both")
    text = str(r)
    assert text.startswith(EN) and text.count(ID) == 1
    assert "behind schedule" in text and "melebihi anggaran" in text
    assert r.to_markdown().startswith("#### English")
