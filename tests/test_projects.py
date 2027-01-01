"""Project scheduling: CPM, PERT, crashing and Gantt charts (plainmetrics 0.5.0, part i).

Reference numbers:
- Heizer, Render & Munson, *Operations Management*, ch. 3: the Milwaukee Paper Manufacturing
  project (activities A-H). CPM 15 weeks, critical path A-C-E-G-H, slack B 1, D 1, F 6; PERT
  project variance 3.11, standard deviation 1.76, P(finish <= 16 weeks) = 71.57% in the book (z
  rounded to 0.57; the exact z = 0.5669 gives 0.7146); crashing to 13 weeks costs 2,250 (A 750 +
  G 1,500), to 14 weeks 750.
- The same numbers from R 4.3.3 (hand forward/backward pass, pnorm, and lpSolve 5.6.20 for the
  crashing linear programme): tests/reference/project_control.R.
- crash() is also checked against a brute-force search over every whole-number set of cuts.
"""

import itertools

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest

import plainmetrics as pm  # noqa: E402
from plainmetrics import _network as nw  # noqa: E402
from plainmetrics._calc import CalcResult  # noqa: E402
from plainmetrics.project_control import resource_plan  # noqa: E402
from plainmetrics.projects import cpm, crash, gantt, pert  # noqa: E402

try:  # the "oldest" CI job runs without matplotlib; chart tests are skipped there
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: E402

    HAS_MPL = True
except ImportError:  # pragma: no cover - only without matplotlib
    HAS_MPL = False
needs_mpl = pytest.mark.skipif(not HAS_MPL, reason="needs matplotlib")


EN, ID = "English\n=======", "Bahasa Indonesia\n================"

# Milwaukee Paper Manufacturing (Heizer, Render & Munson). Normal and crash times in weeks, costs in dollars.
MILWAUKEE = pd.DataFrame(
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
    }
)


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
# CPM
# --------------------------------------------------------------------------------------------------
def test_cpm_milwaukee_matches_heizer_and_r():
    r = cpm(MILWAUKEE, unit="weeks")
    assert isinstance(r, CalcResult)
    assert r.values["duration"] == 15.0  # Heizer: 15 weeks; R hand pass: 15
    assert r.values["critical_paths"] == [["A", "C", "E", "G", "H"]]
    tab = r.table_named("schedule").set_index("activity")
    # Early/late starts and finishes from R (tests/reference/project_control.R).
    assert tab["early_start"].tolist() == [0, 0, 2, 3, 4, 4, 8, 13]
    assert tab["early_finish"].tolist() == [2, 3, 4, 7, 8, 7, 13, 15]
    assert tab["late_start"].tolist() == [0, 1, 2, 4, 4, 10, 8, 13]
    assert tab["late_finish"].tolist() == [2, 4, 4, 8, 8, 13, 13, 15]
    assert tab["total_float"].to_dict() == {"A": 0, "B": 1, "C": 0, "D": 1, "E": 0, "F": 6, "G": 0, "H": 0}
    # Free float: B can slip 0 without delaying D (D also waits for A... D starts at 3 = B's finish).
    assert tab["free_float"].to_dict() == {"A": 0, "B": 0, "C": 0, "D": 1, "E": 0, "F": 6, "G": 0, "H": 0}
    assert tab["critical"].sum() == 5
    assert tab.loc["D", "predecessors"] == "A, B" and tab.loc["A", "predecessors"] == "-"
    text = say(r)
    assert "The project takes 15 weeks. Critical path: A -> C -> E -> G -> H." in text
    assert "F has the most room (6 weeks)" in text
    assert "one week late" in text
    assert r.mark == "[=]"
    idn = say(r, language="id")
    assert "Proyek butuh 15 minggu" in idn and "kelonggaran_total" in idn and "terlambat satu minggu" in idn


def test_cpm_two_critical_paths_and_all_critical():
    plan = [
        {"activity": "A", "predecessors": "", "duration": 3},
        {"activity": "B", "predecessors": "", "duration": 3},
        {"activity": "C", "predecessors": "A;B", "duration": 2},
    ]
    r = cpm(plan)
    assert r.values["critical_paths"] == [["A", "C"], ["B", "C"]]
    assert "Critical paths: A -> C; B -> C." in say(r)
    assert "Every activity is critical" in say(r)
    assert "Semua aktivitas kritis" in say(r, language="id")


def test_cpm_one_activity_with_float():
    plan = {"activity": ["A", "B", "C"], "predecessors": ["", "", "A, B"], "duration": [4, 1, 2]}
    r = cpm(plan, unit="weeks")
    assert "The other activity, B, can slip up to 3 weeks without delaying the end." in say(r)
    assert "Satu aktivitas lainnya, B, boleh terlambat hingga 3 minggu" in say(r, language="id")
    assert " ya" in r.explain(language="id") and "tidak" in r.explain(language="id")


def test_cpm_column_names_in_indonesian_and_your_own():
    df = pd.DataFrame({"kegiatan": ["X", "Y"], "pendahulu": ["-", "X"], "durasi": [1.5, 2.25]})
    assert cpm(df).values["duration"] == 3.75
    own = pd.DataFrame({"step": ["X", "Y"], "needs": [None, ["X"]], "len": [1, 2]})
    r = cpm(own, activity="step", predecessors="needs", duration="len", unit="hari")
    assert r.values["duration"] == 3.0 and r.values["unit"] == "hari"
    # A dictionary of columns works too; no predecessor column means everything starts at once.
    r = cpm({"task": ["P", "Q"], "time": [4, 2]})
    assert r.values["duration"] == 4.0 and r.values["critical_paths"] == [["P"]]


def test_numeric_activity_codes_with_empty_predecessor_cells():
    # From Excel: codes 1, 2, 3 and a predecessor column that pandas reads as floats (1.0, NaN).
    df = pd.DataFrame({"code": [1, 2, 3], "predecessor": [np.nan, 1.0, 2.0], "duration": [2, 3, 4]})
    r = cpm(df)
    assert r.values["duration"] == 9.0
    assert r.values["critical_paths"] == [["1", "2", "3"]]


def test_zero_duration_milestone():
    plan = {"activity": ["S", "A", "M"], "predecessors": ["", "S", "A"], "duration": [0, 5, 0]}
    r = cpm(plan)
    assert r.values["duration"] == 5.0 and r.values["critical_paths"] == [["S", "A", "M"]]


# --------------------------------------------------------------------------------------------------
# PERT
# --------------------------------------------------------------------------------------------------
def test_pert_milwaukee_matches_heizer_and_r():
    r = pert(MILWAUKEE, 16, unit="weeks")
    v = r.values
    close(v["expected_duration"], 15.0)
    close(v["variance"], 28 / 9)  # 3.111 (Heizer); R: 3.11111111111
    close(v["sd"], 1.76383420738, rel=1e-10)  # R: sqrt(sum(v[crit]))
    close(v["z"], 1 / 1.76383420738, rel=1e-10)
    close(v["probability"], 0.714624805971, rel=1e-10)  # R: pnorm(1 / 1.7638); Heizer 71.57% (z = .57)
    assert v["path_used"] == ["A", "C", "E", "G", "H"]
    assert r.problem is False and r.mark == "[ok]"
    tab = r.table_named("schedule").set_index("activity")
    close(tab.loc["F", "expected"], 3.0)  # (1 + 8 + 9) / 6
    close(tab.loc["G", "variance"], (8 / 6) ** 2)
    assert list(tab.columns[:6]) == [
        "predecessors",
        "optimistic",
        "most_likely",
        "pessimistic",
        "expected",
        "variance",
    ]
    ft = r.table_named("finish_times")
    close(ft.loc[ft["probability"] == 0.5, "deadline"].iloc[0], 15.0)
    close(
        ft.loc[ft["probability"] == 0.95, "deadline"].iloc[0],
        15 + 1.6448536269514722 * 1.76383420738,
        rel=1e-9,
    )
    text = say(r)
    assert "the chance of finishing by 16 is 71.5% (z = 0.57)" in text
    assert "more likely to be met than missed" in text
    assert "lebih mungkin tercapai" in say(r, language="id")


def test_pert_without_deadline_and_with_a_tight_deadline():
    r = pert(MILWAUKEE, unit="weeks")
    assert "probability" not in r.values and r.problem is None
    assert "Critical path: A -> C -> E -> G -> H" in say(r)
    assert "finish_times" not in r.tables
    assert "Beri tenggat" in say(r, language="id")
    late = pert(MILWAUKEE, 14, unit="weeks")
    close(late.values["probability"], 1 - 0.714624805971, rel=1e-9)
    assert late.problem is True and late.mark == "[!!]"
    assert "more likely to be missed than met" in say(late)
    assert "lebih mungkin terlewat" in say(late, language="id")


def test_pert_with_no_uncertainty_and_largest_variance_path():
    fixed = {"activity": ["A", "B"], "predecessors": ["", "A"], "a": [2, 3], "m": [2, 3], "b": [2, 3]}
    r = pert(fixed, 5)
    assert r.values["sd"] == 0 and r.values["probability"] == 1.0 and r.values["z"] == float("inf")
    r = pert(fixed, 4.5)
    assert r.values["probability"] == 0.0 and r.values["z"] == float("-inf")
    # Two critical paths with the same expected length: the one with more variance is used.
    two = pd.DataFrame(
        {
            "activity": ["A", "B", "C"],
            "predecessors": ["", "", "A, B"],
            "optimistic": [3, 1, 1],
            "most_likely": [3, 3, 1],
            "pessimistic": [3, 5, 1],
        }
    )
    r = pert(two)
    assert r.values["critical_paths"] == [["A", "C"], ["B", "C"]]
    assert r.values["path_used"] == ["B", "C"]
    close(r.values["variance"], (4 / 6) ** 2)


def test_pert_errors():
    bad = MILWAUKEE.copy()
    bad.loc[1, "optimistic"] = 5
    with pytest.raises(ValueError, match="optimistic <= most likely <= pessimistic; not true for B"):
        pert(bad)
    with pytest.raises(ValueError, match="deadline must be an ordinary number"):
        pert(MILWAUKEE, float("nan"))
    with pytest.raises(ValueError, match="deadline must be a number"):
        pert(MILWAUKEE, "soon")
    with pytest.raises(ValueError, match="no column 'low'"):
        pert(MILWAUKEE, optimistic="low")


# --------------------------------------------------------------------------------------------------
# Crashing
# --------------------------------------------------------------------------------------------------
def test_crash_milwaukee_matches_heizer_and_lpsolve():
    r = crash(MILWAUKEE, 13, unit="weeks")
    v = r.values
    close(v["extra_cost"], 2250)  # Heizer: A 750 + G 1,500; R lpSolve: 2250
    assert v["cuts"] == {"A": 1, "B": 0, "C": 0, "D": 0, "E": 0, "F": 0, "G": 1, "H": 0}
    assert v["normal_length"] == 15 and v["fastest_length"] == 7
    close(v["normal_cost"], 307000)
    close(v["total_direct_cost"], 309250)
    plan = r.table_named("plan").set_index("activity")
    close(plan.loc["B", "cost_per_period"], 2000)
    close(plan.loc["G", "new_duration"], 4)
    trade = r.table_named("tradeoff").set_index("project_length")["extra_cost"]
    close(trade[14], 750)  # R lpSolve: 750
    close(trade[7], 17250)  # R lpSolve: 17250 (everything that matters crashed)
    assert list(trade.index) == [15, 14, 13, 12, 11, 10, 9, 8, 7]
    assert "cut A by 1, G by 1. The extra cost is 2,250" in say(r)
    assert "kurangi A sebanyak 1, G sebanyak 1" in say(r, language="id")
    close(crash(MILWAUKEE, 14).values["extra_cost"], 750)


def test_crash_curve_indirect_cost_and_no_cut_needed():
    curve = crash(MILWAUKEE, unit="weeks")
    assert "plan" not in curve.tables
    assert "can go from 15 down to 7 weeks; going all the way costs 17,250 more" in say(curve)
    assert "dari 15 hingga 7 minggu" in say(curve, language="id")
    # Overhead of 1,000 a week: cutting a week is worth it while it costs less than 1,000 (only A, 750).
    best = crash(MILWAUKEE, indirect_cost=1000, unit="weeks")
    assert best.values["best_length"] == 14
    close(best.values["best_total_cost"], 307750 + 14000)
    assert best.values["target"] == 14
    trade = best.table_named("tradeoff")
    close(trade["total_cost"].iloc[0], 307000 + 15000)
    nothing = crash(MILWAUKEE, 20)
    assert nothing.values["extra_cost"] == 0
    assert "already takes 15 days, so nothing needs to be cut for 20" in say(nothing)
    assert "tidak ada yang perlu dikurangi" in say(nothing, language="id")


def test_crash_fractional_lengths_add_rows():
    plan = {
        "activity": ["A", "B"],
        "predecessors": ["", "A"],
        "duration": [2.5, 3],
        "crash_duration": [1.5, 2.5],
        "cost": [100, 100],
        "crash_cost": [300, 200],
    }
    r = crash(plan)
    # 5.5 (normal) then 5 and 4, then 4 (fastest: 1.5 + 2.5) - 4 is a whole number, no extra row.
    assert r.table_named("tradeoff")["project_length"].tolist() == [5.5, 5.0, 4.0]
    plan["crash_duration"] = [1.25, 2.5]
    lengths = crash(plan).table_named("tradeoff")["project_length"].tolist()
    assert lengths == [5.5, 5.0, 4.0, 3.75]
    # 5.5 -> 5: A costs 200 / 1.25 = 160 per period, B 100 / 0.5 = 200, so cut A: 0.5 x 160 = 80.
    close(crash(plan, 5).values["extra_cost"], 80)
    assert crash(plan, 5).values["cuts"] == {"A": 0.5, "B": 0.0}


def test_crash_errors():
    bad = MILWAUKEE.copy()
    bad.loc[0, "crash_duration"] = 3
    with pytest.raises(ValueError, match="crash time cannot be longer than the normal time \\(A\\)"):
        crash(bad)
    cheap = MILWAUKEE.copy()
    cheap.loc[2, "crash_cost"] = 1000
    with pytest.raises(ValueError, match="crashing should cost more, not less \\(C\\)"):
        crash(cheap)
    with pytest.raises(ValueError, match="cannot be shorter than 7 weeks"):
        crash(MILWAUKEE, 6, unit="weeks")
    with pytest.raises(ValueError, match="indirect_cost must be 0 or more"):
        crash(MILWAUKEE, indirect_cost=-1)
    with pytest.raises(ValueError, match="indirect_cost must be an ordinary number"):
        crash(MILWAUKEE, indirect_cost=float("inf"))
    with pytest.raises(ValueError, match="target must be an ordinary number"):
        crash(MILWAUKEE, float("nan"))


def _brute_force(durations, crashes, slopes, preds, target):
    """The cheapest whole-number cuts that reach ``target``, by trying every combination."""
    best = float("inf")
    ranges = [range(int(d - c) + 1) for d, c in zip(durations, crashes, strict=True)]
    for cuts in itertools.product(*ranges):
        d = [dd - cc for dd, cc in zip(durations, cuts, strict=True)]
        finish = []
        for i in range(len(d)):
            finish.append(max((finish[p] for p in preds[i]), default=0) + d[i])
        if max(finish) <= target:
            best = min(best, sum(s * c for s, c in zip(slopes, cuts, strict=True)))
    return best


def test_crash_milwaukee_equals_brute_force():
    names = list(MILWAUKEE["activity"])
    preds = [
        [names.index(p.strip()) for p in row.split(",") if p.strip()] for row in MILWAUKEE["predecessors"]
    ]
    d, c = MILWAUKEE["duration"].tolist(), MILWAUKEE["crash_duration"].tolist()
    slopes = (
        (MILWAUKEE["crash_cost"] - MILWAUKEE["cost"]) / (MILWAUKEE["duration"] - MILWAUKEE["crash_duration"])
    ).tolist()
    trade = crash(MILWAUKEE).tables["tradeoff"]
    for length, extra in zip(trade["project_length"], trade["extra_cost"], strict=True):
        close(extra, _brute_force(d, c, slopes, preds, length), abs_=1e-6)


@pytest.mark.parametrize("seed", range(1, 13))
def test_crash_equals_brute_force_on_small_networks(seed):
    rng = np.random.default_rng(seed)
    n = 6
    preds = [
        sorted(rng.choice(i, size=min(i, int(rng.integers(0, 3))), replace=False).tolist()) for i in range(n)
    ]
    dur = rng.integers(2, 6, size=n)
    cut = np.minimum(rng.integers(0, 3, size=n), dur)
    slope = rng.integers(1, 10, size=n) * 100
    plan = pd.DataFrame(
        {
            "activity": [f"T{i}" for i in range(n)],
            "predecessors": [", ".join(f"T{p}" for p in row) for row in preds],
            "duration": dur,
            "crash_duration": dur - cut,
            "cost": 1000,
            "crash_cost": 1000 + slope * cut,
        }
    )
    r = crash(plan)
    for length, extra in zip(
        r.tables["tradeoff"]["project_length"], r.tables["tradeoff"]["extra_cost"], strict=True
    ):
        expected = _brute_force(dur.tolist(), (dur - cut).tolist(), slope.tolist(), preds, length)
        close(extra, expected, abs_=1e-6)


# --------------------------------------------------------------------------------------------------
# Gantt charts
# --------------------------------------------------------------------------------------------------
@needs_mpl
def test_gantt_from_results_tables_and_levelled_plans():
    r = cpm(MILWAUKEE, unit="weeks")
    ax = r.plot()
    assert ax.get_xlabel() == "time (weeks)" and "red = critical" in ax.get_title()
    assert len(ax.patches) == 16  # one bar and one float bar per activity
    ax = pert(MILWAUKEE).plot()
    assert [t.get_text() for t in ax.get_yticklabels()] == list("ABCDEFGH")
    _, own = plt.subplots()
    assert gantt(MILWAUKEE, ax=own, title="Plan") is own and own.get_title() == "Plan"
    plain = gantt({"activity": ["A"], "duration": [1]})
    assert plain.get_xlabel() == "time (days)"
    levelled = resource_plan(
        {"activity": ["A", "B"], "predecessors": ["", ""], "duration": [2, 2], "crew": [2, 2]},
        "crew",
        limit=2,
    )
    ax = gantt(levelled)
    assert "after levelling" in ax.get_title()
    colours = [p.get_facecolor() for p in ax.patches]
    assert colours[0] != colours[1]  # B was moved, A was not
    ax = levelled.plot()  # the loading chart, not a Gantt chart
    assert ax.get_title() == "Resource loading"


@needs_mpl
def test_gantt_errors():
    with pytest.raises(ValueError, match="gantt needs a schedule"):
        gantt(crash(MILWAUKEE, 13))
    r = cpm(MILWAUKEE)
    r.tables["schedule"] = r.tables["schedule"].drop(columns="critical")
    with pytest.raises(ValueError, match="gantt needs a schedule"):
        gantt(r)
    with pytest.raises(ValueError, match="has no chart"):
        crash(MILWAUKEE, 13).plot()


# --------------------------------------------------------------------------------------------------
# Reading the activity table (shared by every project tool)
# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("activities", "error", "message"),
    [
        ("A,B", TypeError, "needs a table of activities"),
        (42, TypeError, "needs a table of activities"),
        (pd.DataFrame(), ValueError, "the table is empty"),
        ({"activity": ["A", ""], "duration": [1, 2]}, ValueError, "every activity needs a name"),
        ({"activity": ["A", None], "duration": [1, 2]}, ValueError, "every activity needs a name"),
        ({"activity": ["A", "A", "B", "B"], "duration": [1, 2, 3, 4]}, ValueError, "repeated: A, B"),
        ({"activity": ["A"], "predecessors": ["Z"], "duration": [1]}, ValueError, "no activity called 'Z'"),
        ({"activity": ["A"], "predecessors": ["A"], "duration": [1]}, ValueError, "cannot come after itself"),
        (
            {"activity": ["A", "B", "C"], "predecessors": ["C", "A", "B"], "duration": [1, 1, 1]},
            ValueError,
            "go round in a loop.*A, B, C",
        ),
        ({"activity": ["A", "B"], "duration": [1, "x"]}, ValueError, "row\\(s\\) 2 do not"),
        ({"activity": ["A", "B"], "duration": [1, None]}, ValueError, "must hold numbers"),
        ({"activity": ["A"], "duration": [-1]}, ValueError, "must be 0 or more"),
        (
            {"activity": ["A"], "span": [1]},
            ValueError,
            "needs a column for 'duration'.*duration='your column name'",
        ),
        ({"what": ["A"], "duration": [1]}, ValueError, "needs a column for 'activity'"),
    ],
)
def test_activity_table_errors(activities, error, message):
    with pytest.raises(error, match=message):
        cpm(activities)


def test_activity_table_limits_and_own_names():
    big = pd.DataFrame({"activity": range(nw.MAX_ACTIVITIES + 1), "duration": 1})
    with pytest.raises(ValueError, match="up to 5,000 activities; got 5,001"):
        cpm(big)
    with pytest.raises(ValueError, match="no column 'step'"):
        cpm(MILWAUKEE, activity="step")
    with pytest.raises(ValueError, match="no column 'after_these'"):
        cpm(MILWAUKEE, predecessors="after_these")
    with pytest.raises(ValueError, match="no column 'weeks_needed'"):
        cpm(MILWAUKEE, duration="weeks_needed")


def test_parse_predecessors_and_helpers():
    assert nw.parse_predecessors("A, B;C / D") == ["A", "B", "C", "D"]
    assert nw.parse_predecessors(["A", " B "]) == ["A", "B"]
    assert nw.parse_predecessors(("A",)) == ["A"]
    assert nw.parse_predecessors(None) == []
    assert nw.parse_predecessors(float("nan")) == []
    assert nw.parse_predecessors(np.float64(4.0)) == ["4"]
    assert nw.parse_predecessors(2.5) == ["2.5"]
    assert nw.parse_predecessors("-") == [] and nw.parse_predecessors("Start") == []
    assert nw.parse_predecessors("tidak ada") == [] and nw.parse_predecessors(7) == ["7"]
    assert nw.path_text([["A", "B"], ["C"]]) == "A -> B; C"
    assert nw.finite_number("2.5", "x", "f") == 2.5
    with pytest.raises(ValueError, match="f: x must be a number; got None"):
        nw.finite_number(None, "x", "f")
    # numbers() with zero not allowed
    df = pd.DataFrame({"d": [1, 0]})
    with pytest.raises(ValueError, match="must be above 0"):
        nw.numbers(df, "d", "f", allow_zero=False)
    assert nw.find_column(df, "cost", "f", required=False) is None


def test_passes_with_a_later_finish_and_critical_tolerance():
    df = pd.DataFrame({"activity": ["A", "B"], "predecessors": ["", "A"], "duration": [1, 2]})
    net = nw.build_network(df, "t")
    assert net.size == 2
    p = nw.passes(net, np.array([1.0, 2.0]), finish=5)
    assert p.duration == 3 and p.total_float.tolist() == [2, 2] and p.free_float.tolist() == [0, 2]
    assert not p.critical().any()
    # Floating-point dust does not hide a critical activity.
    p = nw.passes(net, np.array([0.1 + 0.2, 0.3]))
    assert p.critical().all()


def test_long_chain_has_no_recursion_limit():
    n = 3000  # longer than Python's default recursion limit of 1,000
    names = [f"A{i}" for i in range(n)]
    df = pd.DataFrame({"activity": names, "predecessors": [""] + names[:-1], "duration": 1})
    r = cpm(df)
    assert r.values["duration"] == n and len(r.values["critical_paths"][0]) == n


def test_number_of_critical_paths_is_capped():
    # Three layers of three equal parallel activities: 27 critical paths, only 20 are listed.
    rows = []
    for layer in range(3):
        for k in range(3):
            prev = ", ".join(f"L{layer - 1}{j}" for j in range(3)) if layer else ""
            rows.append({"activity": f"L{layer}{k}", "predecessors": prev, "duration": 2})
    r = cpm(rows)
    assert len(r.values["critical_paths"]) == 20
    assert r.values["critical_paths"][0] == ["L00", "L10", "L20"]
    net = nw.build_network(pd.DataFrame(rows), "t")
    p = nw.passes(net, np.full(9, 2.0))
    assert len(nw.critical_paths(net, p, limit=50)) == 27


@pytest.mark.parametrize("seed", range(25))
def test_fuzz_random_networks(seed):
    """Random small DAGs: floats are never negative and every critical path is as long as the project."""
    rng = np.random.default_rng(1000 + seed)
    n = int(rng.integers(1, 15))
    names = [f"N{i}" for i in range(n)]
    order = rng.permutation(n)  # rows in a random order, links only from earlier to later in `order`
    preds = {}
    for pos, i in enumerate(order):
        k = int(rng.integers(0, min(pos, 3) + 1))
        preds[i] = [names[j] for j in rng.choice(order[:pos], size=k, replace=False)] if k else []
    dur = np.round(rng.uniform(0, 10, size=n), int(rng.integers(0, 3)))
    df = pd.DataFrame(
        {"activity": names, "predecessors": [",".join(preds[i]) for i in range(n)], "duration": dur}
    )
    r = cpm(df)
    tab = r.tables["schedule"].set_index("activity")
    assert (tab["total_float"] >= 0).all() and (tab["free_float"] >= 0).all()
    assert (tab["free_float"] <= tab["total_float"] + 1e-9).all()
    assert (tab["early_start"] <= tab["late_start"] + 1e-9).all()
    assert r.values["duration"] == pytest.approx(tab["early_finish"].max())
    assert r.values["critical_paths"]
    for path in r.values["critical_paths"]:
        assert sum(tab.loc[a, "duration"] for a in path) == pytest.approx(r.values["duration"])
        assert tab.loc[path, "critical"].all()


# --------------------------------------------------------------------------------------------------
# Output forms and languages
# --------------------------------------------------------------------------------------------------
def test_output_forms():
    r = pert(MILWAUKEE, 16, unit="weeks")
    d = r.to_dict()
    assert d["values"]["variance"] == pytest.approx(28 / 9)
    assert d["tables"]["schedule"][0]["activity"] == "A"
    assert d["figures"][0] == {"label": "expected length", "value": 15.0, "shown": "15 weeks"}
    md = r.to_markdown()
    assert md.startswith("**\\[ok\\] PERT schedule**") and "| activity |" in md
    assert "*Finish time for each level of confidence*" in md
    md_id = r.to_markdown(language="id")
    assert "| aktivitas |" in md_id and "Jadwal PERT" in md_id
    html = r._repr_html_()
    assert "<table" in html and "Good news" in html and "#047857" in html
    assert r.summary().startswith("[ok] PERT schedule:")
    assert "expected length = 15 weeks" in r.numbers_line()
    assert "lama harapan = 15 minggu" in r.numbers_line("id")
    assert say(r, level="researcher").count("What it means") == 0
    with pytest.raises(KeyError, match="The tables are: schedule, finish_times"):
        r.table_named("nope")
    assert str(crash(MILWAUKEE, 13)).startswith("[=] Project crashing")


def test_both_languages_mode():
    r = cpm(MILWAUKEE, unit="weeks")
    pm.language("both")
    for text in (str(r), r.explain(), r.summary()):
        assert text.startswith(EN)
        assert text.count(EN) == 1 and text.count(ID) == 1
    assert "The project takes 15 weeks" in str(r) and "Proyek butuh 15 minggu" in str(r)
    assert r.to_markdown().startswith("#### English") and "#### Bahasa Indonesia" in r.to_markdown()
    assert "<hr>" in r._repr_html_()
    pm.language("id")
    assert str(r).startswith("[=] Metode jalur kritis (CPM)")
    assert "Jalur kritis" in r._repr_html_()
