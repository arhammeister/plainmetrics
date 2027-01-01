"""Tests for plainmetrics.reserving (claims reserving, added in 0.5.0).

Reference numbers come from tests/reference/reserving.R, run with R 4.3.3 and the ChainLadder
package (packageVersion "0.3.0" as installed here): MackChainLadder(..., est.sigma = "Mack") and
BootChainLadder(...). Bornhuetter-Ferguson and Cape Cod have no ChainLadder function; they are
checked against hand calculations with exact fractions (the same numbers are printed by the R script).
"""

from __future__ import annotations

import json
import warnings
from fractions import Fraction

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest

from plainmetrics import reserving as rs  # noqa: E402
from plainmetrics.reserving import (  # noqa: E402
    as_triangle,
    bootstrap_reserve,
    bornhuetter_ferguson,
    cape_cod,
    chain_ladder,
)

try:  # the "oldest" CI job runs without matplotlib; chart tests are skipped there
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: E402

    HAS_MPL = True
except ImportError:  # pragma: no cover - only without matplotlib
    HAS_MPL = False
needs_mpl = pytest.mark.skipif(not HAS_MPL, reason="needs matplotlib")


REL = 1e-9  # deterministic results match R to (much better than) the 1e-6 the brief asks for

_RAA_ROWS = [
    [5012, 8269, 10907, 11805, 13539, 16181, 18009, 18608, 18662, 18834],
    [106, 4285, 5396, 10666, 13782, 15599, 15496, 16169, 16704],
    [3410, 8992, 13873, 16141, 18735, 22214, 22863, 23466],
    [5655, 11555, 15766, 21266, 23425, 26083, 27067],
    [1092, 9565, 15836, 22169, 25955, 26180],
    [1513, 6445, 11702, 12935, 15852],
    [557, 4020, 10946, 12314],
    [1351, 6947, 13112],
    [3133, 5395],
    [2063],
]
_GENINS_ROWS = [
    [357848, 1124788, 1735330, 2218270, 2745596, 3319994, 3466336, 3606286, 3833515, 3901463],
    [352118, 1236139, 2170033, 3353322, 3799067, 4120063, 4647867, 4914039, 5339085],
    [290507, 1292306, 2218525, 3235179, 3985995, 4132918, 4628910, 4909315],
    [310608, 1418858, 2195047, 3757447, 4029929, 4381982, 4588268],
    [443160, 1136350, 2128333, 2897821, 3402672, 3873311],
    [396132, 1333217, 2180715, 2985752, 3691712],
    [440832, 1288463, 2419861, 3483130],
    [359480, 1421128, 2864498],
    [376686, 1363294],
    [344014],
]


def _wide(rows, origins):
    n = len(rows[0])
    return pd.DataFrame([r + [np.nan] * (n - len(r)) for r in rows], index=origins, columns=range(1, n + 1))


@pytest.fixture
def raa():
    return _wide(_RAA_ROWS, range(1981, 1991))


@pytest.fixture
def genins():
    return _wide(_GENINS_ROWS, range(1, 11))


@pytest.fixture
def small():
    """A Friedland-style 4 x 4 reported claims triangle (accident years 2019-2022)."""
    return _wide(
        [[1000, 1500, 1650, 1700], [1100, 1700, 1850], [1250, 1900], [1400]], [2019, 2020, 2021, 2022]
    )


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    if HAS_MPL:
        plt.close("all")


def flat(text):
    """Explain() wraps long lines; join them back for searching."""
    return " ".join(text.split())


def quiet(func, *args, **kwargs):
    """Call without the RAA 'cumulative amount goes down' warning (1982 falls at period 7)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return func(*args, **kwargs)


# ---------------------------------------------------------------------------------------------------
# chain_ladder against ChainLadder::MackChainLadder
# ---------------------------------------------------------------------------------------------------


def test_raa_mack_totals_match_r(raa):
    # MackChainLadder(RAA, est.sigma = "Mack"), ChainLadder 0.3.0
    res = quiet(chain_ladder, raa)
    v = res.values
    assert v["latest"] == 160987
    assert v["ultimate"] == pytest.approx(213122.228261210, rel=REL)
    assert v["ibnr"] == pytest.approx(52135.2282612101, rel=REL)
    assert v["mack_se"] == pytest.approx(26909.0111556436, rel=REL)
    assert v["cv"] == pytest.approx(0.516138742518264, rel=REL)
    assert v["process_se"] == pytest.approx(24919.9622312918, rel=REL)
    assert v["parameter_se"] == pytest.approx(10153.3424922803, rel=REL)


def test_raa_mack_by_origin_match_r(raa):
    v = quiet(chain_ladder, raa).values
    r_ult = [18834, 16857.9539170507, 24083.3709238149, 28703.1421634209, 28926.7363434222,
             19501.1031839964, 17749.3025902952, 24019.1925095073, 16044.9841007021, 18402.4425290003]  # fmt: skip
    r_se = [0, 206.220059401110, 623.376672631966, 747.175225081491, 1469.457149589433,
            2001.856930931854, 2209.242093642076, 5357.869297697072, 6333.165865736359, 24566.287910989577]  # fmt: skip
    r_proc = [0, 149.801798980489, 469.544052365724, 548.693347426867, 1226.855895714144,
              1823.787480691725, 2041.685288784637, 4947.425234602031, 6034.847217003947, 23464.106389479974]  # fmt: skip
    r_par = [0, 141.725558462849, 410.032753410842, 507.155230146625, 808.782372230595,
             825.366825836869, 843.961971821253, 2056.634862883531, 1920.835482374240, 7275.865107930311]  # fmt: skip
    np.testing.assert_allclose(v["origin_ultimate"], r_ult, rtol=REL)
    np.testing.assert_allclose(v["origin_mack_se"], r_se, rtol=REL, atol=1e-9)
    np.testing.assert_allclose(v["origin_process_se"], r_proc, rtol=REL, atol=1e-9)
    np.testing.assert_allclose(v["origin_parameter_se"], r_par, rtol=REL, atol=1e-9)
    r_f = [2.99935865133538, 1.62352275375345, 1.27088811503565, 1.17167463308837, 1.11338488620646,
           1.04193463791101, 1.03326355378938, 1.01693648100756, 1.00921658986175]  # fmt: skip
    r_sigma = [166.98347042160677, 33.29453838293913, 26.29529966699589, 7.82495976925387, 10.92881759344964,
               6.38904239186817, 1.15906232171720, 2.80770434956889, 1.15906232171720]  # fmt: skip
    np.testing.assert_allclose(v["factors"], r_f, rtol=REL)
    np.testing.assert_allclose(v["sigma"], r_sigma, rtol=REL)
    # The last sigma follows Mack's rule: min(s8^4 / s7^2, s7^2, s8^2) = s7^2 here.
    assert v["sigma"][-1] == pytest.approx(v["sigma"][6], rel=1e-12)
    assert np.isnan(v["origin_cv"][0])


def test_genins_matches_r(genins):
    # MackChainLadder(GenIns, est.sigma = "Mack")
    v = chain_ladder(genins).values
    assert v["latest"] == 34358090
    assert v["ultimate"] == pytest.approx(53038945.6119243, rel=REL)
    assert v["ibnr"] == pytest.approx(18680855.6119243, rel=REL)
    assert v["mack_se"] == pytest.approx(2447094.86083466, rel=REL)
    assert v["process_se"] == pytest.approx(1878291.79790749, rel=REL)
    assert v["parameter_se"] == pytest.approx(1568532.17366966, rel=REL)
    r_se = [0, 75535.0407574893, 121698.5616454236, 133548.8530120788, 261406.4493426853, 411009.7038810528,
            558316.8580711895, 875327.5119113583, 971257.8064699416, 1363154.9117323062]  # fmt: skip
    np.testing.assert_allclose(v["origin_mack_se"], r_se, rtol=REL, atol=1e-9)
    r_fse = [0.2194772434420109, 0.0606728590701566, 0.0528089552706589, 0.0286883267879997, 0.0276479948431737,
             0.0226507190278245, 0.0059201081301691, 0.0116044056471229, 0.0107936622148797]  # fmt: skip
    np.testing.assert_allclose(v["factor_se"], r_fse, rtol=REL)


def test_raa_tail_matches_r(raa):
    # MackChainLadder(RAA, est.sigma = "Mack", tail = 1.05)
    v = quiet(chain_ladder, raa, tail=1.05).values
    assert v["ultimate"] == pytest.approx(223778.339674271, rel=REL)
    assert v["ibnr"] == pytest.approx(62791.3396742706, rel=REL)
    assert v["mack_se"] == pytest.approx(28669.9140326733, rel=REL)
    assert v["tail_sigma"] == pytest.approx(4.55996167022977, rel=REL)
    assert v["tail_se"] == pytest.approx(0.02056950142319735, rel=REL)
    r_se = [736.005081239045, 719.485686468803, 1083.792245999176, 1249.363185119651, 1826.512810694256,
            2232.619053344850, 2425.569440971647, 5691.462185643084, 6683.016785353051, 25804.794883970197]  # fmt: skip
    np.testing.assert_allclose(v["origin_mack_se"], r_se, rtol=REL)
    assert v["origin_ibnr"][0] == pytest.approx(941.700000000001, rel=REL)
    assert list(v["full_triangle"].columns)[-1] == "ultimate"


def test_genins_tail_matches_r(genins):
    # MackChainLadder(GenIns, est.sigma = "Mack", tail = 1.02)
    v = chain_ladder(genins, tail=1.02).values
    assert v["ibnr"] == pytest.approx(19741634.5241628, rel=REL)
    assert v["mack_se"] == pytest.approx(2523961.52511687, rel=REL)
    assert v["process_se"] == pytest.approx(1921566.71510544, rel=REL)
    assert v["parameter_se"] == pytest.approx(1636448.33088894, rel=REL)
    assert v["tail_sigma"] == pytest.approx(20.3238314238381, rel=REL)
    assert v["tail_se"] == pytest.approx(0.00648410400460876, rel=REL)
    assert v["origin_mack_se"][0] == pytest.approx(47449.9112870996, rel=REL)


def test_raa_simple_average_matches_r(raa):
    # MackChainLadder(RAA, est.sigma = "Mack", alpha = 0): plain average of the link ratios
    res = quiet(chain_ladder, raa, method="simple")
    v = res.values
    assert v["ibnr"] == pytest.approx(93643.0313432212, rel=REL)
    assert v["mack_se"] == pytest.approx(92549.2176208999, rel=REL)
    assert v["process_se"] == pytest.approx(87143.1487129962, rel=REL)
    assert v["parameter_se"] == pytest.approx(31167.7608214853, rel=REL)
    assert v["factors"][0] == pytest.approx(8.20609927954135, rel=REL)
    assert v["origin_mack_se"][-1] == pytest.approx(91316.320746093770, rel=REL)
    assert "plain averages" in flat(res.explain())
    assert "rata-rata biasa" in flat(res.explain(language="id"))


def test_chain_ladder_tables_and_text(raa):
    res = quiet(chain_ladder, raa)
    tab = res.tables["by_origin"]
    assert list(tab.columns) == [
        "origin", "latest", "dev_to_date", "ultimate", "ibnr", "mack_se", "cv", "process_se", "parameter_se"
    ]  # fmt: skip
    assert tab["origin"].iloc[-1] == "Total"
    assert tab["ibnr"].iloc[-1] == pytest.approx(52135.2282612101, rel=REL)
    fac = res.tables["factors"]
    assert fac["period"].tolist()[0] == "1-2"
    assert fac["cumulative_factor"].iloc[0] == pytest.approx(18402.4425290003 / 2063, rel=REL)
    en = flat(res.explain())
    assert "IBNR reserve (claims that have happened but are not yet reported or fully paid) is 52,135" in en
    assert "give or take 26,909" in en
    assert "development factor is how much claims grow" in en
    assert "pm.bornhuetter_ferguson" in en and "pm.bootstrap_reserve" in en
    idn = flat(res.explain(language="id"))
    assert "klaim yang sudah terjadi tetapi belum dilaporkan" in idn
    assert "Faktor perkembangan" in idn and "galat_baku_mack" in idn
    md = res.to_markdown()
    assert "| origin |" in md and "52,135" in md
    assert r"periode\_kejadian" in res.to_markdown(language="id")
    html = res._repr_html_()
    assert "<table" in html and "Chain ladder" in html
    d = res.to_dict()
    assert d["values"]["ibnr"] == pytest.approx(52135.2282612101)
    json.dumps(d["figures"])
    assert res.mark == "[=]"


@needs_mpl
def test_chain_ladder_without_se(raa, genins):
    res = quiet(chain_ladder, raa, se=False)
    assert "mack_se" not in res.values
    assert "mack_se" not in res.tables["by_origin"].columns
    assert "sigma" not in res.tables["factors"].columns
    assert res.values["ibnr"] == pytest.approx(52135.2282612101, rel=REL)
    assert "rests on the least data" in flat(res.explain())
    assert "bersandar pada data paling sedikit" in flat(res.explain(language="id"))
    tail = chain_ladder(genins, tail=1.02, se=False)
    assert tail.values["ibnr"] == pytest.approx(19741634.5241628, rel=REL)
    assert tail.tables["factors"]["period"].iloc[-1] == "tail"
    assert "tail" in flat(tail.explain()) and "Faktor ekor" in flat(tail.explain(language="id"))
    ax = tail.plot(kind="ultimate")
    assert ax.get_title() == "Ultimate claims by origin"


def test_chain_ladder_accepts_lists_and_arrays(raa):
    rows = [r + [None] * (10 - len(r)) for r in _RAA_ROWS]
    a = quiet(chain_ladder, rows).values["ibnr"]
    b = quiet(chain_ladder, np.array(rows, dtype=float)).values["ibnr"]
    assert a == pytest.approx(52135.2282612101, rel=REL) and b == pytest.approx(a)


@needs_mpl
def test_chain_ladder_plots(raa):
    res = quiet(chain_ladder, raa)
    axes = res.plot()
    assert len(axes) == 2
    assert axes[0].get_title().startswith("Development by origin")
    fig, pair = plt.subplots(1, 2)
    assert len(res.plot(ax=pair)) == 2
    assert res.plot(kind="development").get_xlabel() == "development period"
    assert res.plot(kind="ultimate").get_ylabel() == "claims"
    with pytest.raises(ValueError, match="kind must be"):
        res.plot(kind="pie")
    _, one = plt.subplots()
    with pytest.raises(ValueError, match="needs two axes"):
        res.plot(ax=one)
    assert res.plot(ax=one, kind="development") is one


@needs_mpl
def test_chain_ladder_plot_large_triangle():
    rng = np.random.default_rng(1)
    m = 20
    rows = []
    for i in range(m):
        inc = rng.uniform(50, 100, size=m - i) * np.linspace(1, 0.2, m)[: m - i]
        rows.append(list(np.cumsum(inc)))
    res = chain_ladder(_wide(rows, range(2000, 2000 + m)))
    axes = res.plot()
    assert axes[0].get_legend() is None  # too many origins for a legend
    assert len(axes[1].get_xticklabels()) == m


# ---------------------------------------------------------------------------------------------------
# Factor and sigma edge cases
# ---------------------------------------------------------------------------------------------------


def test_sigma_rule_with_two_steps():
    # 3 x 3: the last step has one ratio and only one earlier sigma, so sigma_2 = sigma_1 (R's rule).
    v = chain_ladder([[100, 150, 160], [120, 175, None], [130, None, None]]).values
    assert v["sigma"][1] == pytest.approx(v["sigma"][0])
    f1 = (150 + 175) / (100 + 120)
    assert v["factors"][0] == pytest.approx(f1)
    s1 = np.sqrt((100 * (1.5 - f1) ** 2 + 120 * (175 / 120 - f1) ** 2) / 1)
    assert v["sigma"][0] == pytest.approx(s1)


def test_sigma_rule_single_first_ratio():
    # 3 x 2 with one link ratio: no sigma can be estimated, so it is 0 (no uncertainty from that step).
    v = chain_ladder([[100, 150], [120, None], [130, None]]).values
    assert v["sigma"][0] == 0.0
    assert v["mack_se"] == 0.0


def test_sigma_rule_zero_earlier_sigma():
    # The first step's link ratios are identical (sigma 0), so Mack's ratio cannot be formed.
    tri = [[100, 150, 160, 162], [200, 300, 330, None], [300, 450, None, None], [400, None, None, None]]
    v = chain_ladder(tri).values
    assert v["sigma"][0] == pytest.approx(0.0, abs=1e-12)
    assert v["sigma"][2] == pytest.approx(0.0, abs=1e-12)


def test_zero_cells_left_out_with_warning():
    tri = [[0, 150, 160], [120, 175, None], [130, None, None]]
    with pytest.warns(UserWarning, match="left out of the development factors"):
        v = chain_ladder(tri).values
    assert v["factors"][0] == pytest.approx(175 / 120)


def test_all_zero_column_is_an_error():
    with pytest.raises(ValueError, match="no link ratio"):
        chain_ladder([[0, 0, 160], [0, 175, None], [130, None, None]])


def test_tail_se_fallback_warns():
    tri = [[100, 100, 100], [120, 120, None], [130, None, None]]
    with pytest.warns(UserWarning, match="uncertainty of the tail factor"):
        v = chain_ladder(tri, tail=1.1).values
    assert v["tail_se"] == 0.0
    assert v["ibnr"] == pytest.approx(0.1 * (100 + 120 + 130))


def test_method_tail_and_se_errors(raa):
    with pytest.raises(ValueError, match="method must be"):
        chain_ladder(raa, method="mean")
    with pytest.raises(TypeError, match="tail must be a number"):
        chain_ladder(raa, tail="1.05")
    with pytest.raises(TypeError, match="tail must be a number"):
        chain_ladder(raa, tail=True)
    with pytest.raises(ValueError, match="tail must be between 1 and 10"):
        chain_ladder(raa, tail=0.95)
    with pytest.raises(ValueError, match="tail must be between 1 and 10"):
        chain_ladder(raa, tail=float("nan"))
    with pytest.raises(TypeError, match="se must be True or False"):
        chain_ladder(raa, se="yes")


# ---------------------------------------------------------------------------------------------------
# as_triangle
# ---------------------------------------------------------------------------------------------------


def test_raa_drop_warns(raa):
    with pytest.warns(UserWarning, match="goes down for origin 1982 at development period 7"):
        tri = as_triangle(raa)
    assert tri.index.name == "origin" and tri.columns.name == "dev"
    assert tri.shape == (10, 10)


def test_long_incremental_and_cumulative_agree():
    long = pd.DataFrame(
        {
            "accident_year": [2021, 2021, 2021, 2022, 2022, 2023, 2021],
            "lag": [1, 2, 3, 1, 2, 1, 1],
            "paid": [60, 50, 10, 120, 70, 130, 40],  # two payments for 2021 at lag 1
        }
    )
    inc = as_triangle(long, cumulative=False)
    assert inc.loc[2021].tolist() == [100.0, 150.0, 160.0]
    assert np.isnan(inc.loc[2023, 2])
    cum = pd.DataFrame({"origin": [2023, 2021, 2022, 2021, 2022, 2021], "dev": [1, 1, 1, 2, 2, 3],
                        "value": [130, 100, 120, 150, 190, 160]})  # fmt: skip
    out = as_triangle(cum)
    pd.testing.assert_frame_equal(out, inc)
    named = as_triangle(long.rename(columns={"paid": "amt"}), value="amt", cumulative=False)
    pd.testing.assert_frame_equal(named, inc)


def test_long_errors():
    long = pd.DataFrame({"origin": [1, 1, 2], "dev": [1, 1, 1], "value": [1, 2, 3]})
    with pytest.raises(ValueError, match="more than one value"):
        as_triangle(long)
    with pytest.raises(ValueError, match="long data needs a column for 'value'"):
        as_triangle(pd.DataFrame({"origin": [1], "dev": [1], "x": [1]}), origin="origin")
    with pytest.raises(ValueError, match="no column called 'nope'"):
        as_triangle(long, value="nope")
    with pytest.raises(ValueError, match="needs an origin and a development period"):
        as_triangle(pd.DataFrame({"origin": [1, None], "dev": [1, 2], "value": [1, 2]}))
    with pytest.raises(ValueError, match="has no numbers"):
        as_triangle(pd.DataFrame({"origin": [1, 2], "dev": [1, 2], "value": [None, ""]}))
    big = pd.DataFrame({"origin": range(300), "dev": [1] * 300, "value": [1.0] * 300})
    with pytest.raises(ValueError, match="up to 200"):
        as_triangle(big)


def test_long_text_labels_sort():
    long = pd.DataFrame(
        {
            "origin": ["b", "a", "a", "c", "a", "b"],
            "dev": ["x", "x", "y", "x", "z", "y"],
            "value": [5, 1, 2, 9, 3, 6],
        }
    )
    tri = as_triangle(long)
    assert list(tri.index) == ["a", "b", "c"] and list(tri.columns) == ["x", "y", "z"]


def test_wide_reading_variants():
    df = pd.DataFrame(
        {"AY": [2020, 2021, 2022], "12": [10, 11, 12], "24": [15, 16, ""], "36": [17, None, " "]}
    )
    tri = as_triangle(df)
    assert list(tri.index) == [2020, 2021, 2022]
    assert tri.loc[2021].tolist()[:2] == [11.0, 16.0]
    named = pd.DataFrame({"origin": ["2020", "2021", "2022"], "1": [1, 2, 3], "2": [2, 3, "na"]})
    assert as_triangle(named).shape == (3, 2)
    text_index = pd.DataFrame({"name": ["Y1", "Y2", "Y3"], "d1": [1, 2, 3], "d2": [2, 3, None]})
    assert list(as_triangle(text_index).index) == ["Y1", "Y2", "Y3"]
    numeric_text = pd.DataFrame({"a": ["1", "2", "3"], "b": ["2", "3", None]})
    assert as_triangle(numeric_text).iloc[:, 0].tolist() == [1.0, 2.0, 3.0]
    as_dict = as_triangle({"d1": [1, 2, 3], "d2": [2, 3, None]})
    assert as_dict.shape == (3, 2)
    trailing = pd.DataFrame({"d1": [1, 2, 3], "d2": [2, 3, None], "d3": [None, None, None]})
    assert as_triangle(trailing).shape == (3, 2)


def test_wide_incremental():
    tri = as_triangle([[100, 50, 10], [120, 55, None], [130, None, None]], cumulative=False)
    assert tri.iloc[0].tolist() == [100.0, 150.0, 160.0]
    assert np.isnan(tri.iloc[2, 1])


def test_all_empty_table():
    with (
        pytest.warns(UserWarning, match="has no values"),
        pytest.raises(ValueError, match="at least 3 origin"),
    ):
        as_triangle([[None, None], [None, None], [None, None]])


def test_empty_row_dropped_with_warning():
    with pytest.warns(UserWarning, match="has no values and was left out"):
        tri = as_triangle([[1, 2, 3], [1, 2, None], [None, None, None], [1, None, None]])
    assert tri.shape == (3, 3)


@pytest.mark.parametrize(
    ("data", "match"),
    [
        ([[1, 2], [1, None]], "at least 3 origin periods"),
        ([[1], [2], [3]], "at least 2 development periods"),
        ([[1, 2, 3], [None, 2, None], [1, None, None]], "no value in the first development period"),
        ([[1, 2, 3], [1, None, 3], [1, None, None]], "has a blank at development period"),
        ([[1, 2, None], [1, 2, 3], [1, None, None]], "this is not a triangle"),
        ([[1, 2, 3], [1, "abc", None], [1, None, None]], "'abc', which is not a number"),
        ([[1, 2, 3], [1, True, None], [1, None, None]], "claims amounts must be numbers"),
        ([[1, 2, 3], [1, float("inf"), None], [1, None, None]], "infinite value"),
        ([[1, 2, 3], [1, [5], None], [1, None, None]], "which is not a number"),
        ([], "the table is empty"),
    ],
)
def test_triangle_shape_errors(data, match):
    with pytest.raises(ValueError, match=match):
        as_triangle(data)


def test_input_type_errors():
    with pytest.raises(TypeError, match="needs a triangle"):
        as_triangle("claims.csv")
    with pytest.raises(TypeError, match="needs a triangle"):
        as_triangle(42)
    with pytest.raises(ValueError, match="must have 2 dimensions"):
        as_triangle(np.ones(5))
    with pytest.raises(ValueError, match="could not read the rows"):
        as_triangle([{"a": 1}, [1, 2]])
    with pytest.raises(TypeError, match="cumulative must be True or False"):
        as_triangle([[1, 2], [1, None], [1, None]], cumulative="yes")
    with pytest.raises(ValueError, match="appears on more than one row"):
        as_triangle(pd.DataFrame({"origin": [1, 1, 2], "d1": [1, 2, 3], "d2": [1, 2, None]}))
    with pytest.raises(ValueError, match="up to 200"):
        as_triangle(np.ones((5, 201)))


def test_too_many_rows(monkeypatch):
    monkeypatch.setattr(rs, "MAX_ROWS", 10)
    with pytest.raises(ValueError, match="up to 10 rows"):
        as_triangle(np.ones((11, 2)))


def test_negative_drop_in_cumulative_input_still_used():
    with pytest.warns(UserWarning, match="goes down"):
        res = chain_ladder([[100, 90, 95], [120, 110, None], [130, None, None]])
    assert res.values["factors"][0] == pytest.approx(200 / 220)


# ---------------------------------------------------------------------------------------------------
# Bornhuetter-Ferguson
# ---------------------------------------------------------------------------------------------------

_PREM = [2500, 2600, 2800, 3000]


def _hand_cdfs():
    f1 = Fraction(1500 + 1700 + 1900, 1000 + 1100 + 1250)
    f2 = Fraction(1650 + 1850, 1500 + 1700)
    f3 = Fraction(1700, 1650)
    return [Fraction(1), f3, f2 * f3, f1 * f2 * f3]


def test_bf_hand_values(small):
    # Friedland (2010), ch. 9 steps: CDF -> % unreported = 1 - 1/CDF -> IBNR = premium x ELR x % unreported.
    cdf = _hand_cdfs()
    elr = Fraction(65, 100)
    ibnr = [p * elr * (1 - 1 / c) for p, c in zip(_PREM, cdf, strict=True)]
    res = bornhuetter_ferguson(small, premium=_PREM, loss_ratio=0.65)
    v = res.values
    np.testing.assert_allclose(v["origin_ibnr"], [float(x) for x in ibnr], rtol=1e-12, atol=1e-12)
    assert v["ibnr"] == pytest.approx(float(sum(ibnr)), rel=1e-12)
    assert v["ibnr"] == pytest.approx(
        1067.99851705388, rel=REL
    )  # same number from tests/reference/reserving.R
    np.testing.assert_allclose(v["cumulative_factors"], [float(c) for c in cdf], rtol=1e-12)
    latest = [1700, 1850, 1900, 1400]
    np.testing.assert_allclose(
        v["origin_ultimate"], [lat + float(i) for lat, i in zip(latest, ibnr, strict=True)]
    )
    tab = res.tables["by_origin"]
    assert tab["origin"].iloc[-1] == "Total"
    assert tab["premium"].iloc[-1] == sum(_PREM)


def test_bf_equals_chain_ladder_at_cl_loss_ratio(raa):
    cl = quiet(chain_ladder, raa).values
    prem = np.full(10, 30000.0)
    elr = cl["origin_ultimate"] / prem
    bf = quiet(bornhuetter_ferguson, raa, premium=prem, loss_ratio=elr).values
    np.testing.assert_allclose(bf["origin_ultimate"], cl["origin_ultimate"], rtol=1e-12)
    assert bf["ibnr"] == pytest.approx(cl["ibnr"], rel=1e-12)


def test_bf_is_credibility_weighted_mix(small):
    # BF ultimate = Z x chain ladder ultimate + (1 - Z) x expected ultimate, with Z = 1 / CDF.
    v = bornhuetter_ferguson(small, premium=_PREM, loss_ratio=0.7).values
    z = 1 / v["cumulative_factors"]
    mix = z * v["chain_ladder_ultimate"] + (1 - z) * np.array(_PREM) * 0.7
    np.testing.assert_allclose(v["origin_ultimate"], mix, rtol=1e-12)


def test_bf_premium_and_ratio_forms(small):
    a = bornhuetter_ferguson(
        small, premium=dict(zip([2019, 2020, 2021, 2022], _PREM, strict=True)), loss_ratio=0.65
    )
    b = bornhuetter_ferguson(
        small, premium=pd.Series(_PREM, index=["2019", "2020", "2021", "2022"]), loss_ratio=0.65
    )
    c = bornhuetter_ferguson(small, premium=np.array(_PREM), loss_ratio=[0.6, 0.65, 0.7, 0.75])
    assert a.values["ibnr"] == pytest.approx(b.values["ibnr"])
    assert c.values["loss_ratio"] == pytest.approx(0.675)
    assert "60.0% to 75.0%" in flat(c.explain()) and "60.0% sampai 75.0%" in flat(c.explain(language="id"))


@needs_mpl
def test_bf_text_and_outputs(small):
    res = bornhuetter_ferguson(small, premium=_PREM, loss_ratio=0.65)
    en = flat(res.explain())
    assert "expected loss ratio of 65.0%" in en and "IBNR reserve" in en
    assert "the youngest year, 2022, has 58.3% of its claims in" in en
    assert "pm.cape_cod" in en
    idn = flat(res.explain(language="id"))
    assert "rasio klaim harapan 65.0%" in idn and "premi" in idn
    assert r"rasio\_klaim\_harapan" in res.to_markdown(language="id")
    assert "<table" in res._repr_html_()
    assert res.to_dict()["values"]["loss_ratio"] == 0.65
    ax = res.plot()
    assert "BF and chain ladder" in ax.get_title()
    _, ax2 = plt.subplots()
    assert res.plot(ax=ax2) is ax2


@pytest.mark.parametrize(
    ("premium", "ratio", "err", "match"),
    [
        ([1, 2, 3], 0.6, ValueError, "one value per origin year"),
        ({2019: 1, 2020: 2, 2021: 3}, 0.6, ValueError, "no value for origin 2022"),
        ("a lot", 0.6, TypeError, "must be a number, a list"),
        (True, 0.6, TypeError, "must be a number or one number"),
        ([1, 2, 3, -4], 0.6, ValueError, "above 0"),
        (1000, 0.0, ValueError, "above 0"),
        (1000, 65, ValueError, "not believable"),
        ([1, 2, 3, "x"], 0.6, ValueError, "not a number"),
    ],
)
def test_bf_input_errors(small, premium, ratio, err, match):
    with pytest.raises(err, match=match):
        bornhuetter_ferguson(small, premium=premium, loss_ratio=ratio)


# ---------------------------------------------------------------------------------------------------
# Cape Cod
# ---------------------------------------------------------------------------------------------------


def test_cape_cod_hand_values(small):
    # Stanard-Buhlmann: ELR = sum(latest) / sum(premium / CDF) (Friedland 2010, ch. 10).
    cdf = _hand_cdfs()
    latest = [1700, 1850, 1900, 1400]
    used = [Fraction(p) / c for p, c in zip(_PREM, cdf, strict=True)]
    elr = Fraction(sum(latest)) / sum(used)
    ibnr = [p * elr * (1 - 1 / c) for p, c in zip(_PREM, cdf, strict=True)]
    res = cape_cod(small, premium=_PREM)
    v = res.values
    assert v["loss_ratio"] == pytest.approx(float(elr), rel=1e-12)
    assert v["loss_ratio"] == pytest.approx(0.739986521961087, rel=REL)  # tests/reference/reserving.R
    np.testing.assert_allclose(v["origin_ibnr"], [float(x) for x in ibnr], rtol=1e-12, atol=1e-12)
    assert v["ibnr"] == pytest.approx(1215.85308937585, rel=REL)
    np.testing.assert_allclose(v["used_up_premium"], [float(u) for u in used], rtol=1e-12)
    assert "used_up_premium" in res.tables["by_origin"].columns


def test_cape_cod_textbook_style_example():
    # A worked example in the layout of Friedland's Cape Cod exhibit (3 years, easy numbers):
    # CDFs 1.0, 1.25, 2.0 -> used-up premium 1000, 800, 500 -> ELR = (600 + 500 + 250) / 2300.
    tri = [[400, 500, 600], [400, 500, None], [250, None, None]]
    # f2 = 600/500 = 1.2 ; f1 = (500 + 500) / (400 + 400) = 1.25 ; CDFs 1, 1.2, 1.5
    res = cape_cod(tri, premium=1000)
    elr = (600 + 500 + 250) / (1000 / 1 + 1000 / 1.2 + 1000 / 1.5)
    assert res.values["loss_ratio"] == pytest.approx(elr)
    assert res.values["origin_ibnr"].tolist() == pytest.approx(
        [0.0, 1000 * elr * (1 - 1 / 1.2), 1000 * elr * (1 - 1 / 1.5)]
    )


def test_cape_cod_decay_zero_is_chain_ladder(raa):
    cl = quiet(chain_ladder, raa).values
    cc = quiet(cape_cod, raa, premium=40000, decay=0.0).values
    np.testing.assert_allclose(cc["origin_ultimate"], cl["origin_ultimate"], rtol=1e-12)


def test_cape_cod_trend_and_decay_by_hand(small):
    trend, decay = 0.05, 0.5
    cdf = np.array([float(c) for c in _hand_cdfs()])
    latest = np.array([1700.0, 1850, 1900, 1400])
    prem = np.array(_PREM, dtype=float)
    used = prem / cdf
    expected = []
    for i in range(4):
        top = sum(decay ** abs(i - j) * latest[j] * (1 + trend) ** (i - j) for j in range(4))
        bottom = sum(decay ** abs(i - j) * used[j] for j in range(4))
        expected.append(top / bottom)
    res = cape_cod(small, premium=_PREM, trend=trend, decay=decay)
    np.testing.assert_allclose(res.values["origin_loss_ratio"], expected, rtol=1e-12)
    assert res.values["trend"] == 0.05 and res.values["decay"] == 0.5
    assert "With trend 5.0% a year and decay 0.5, each year gets its own loss ratio" in flat(res.explain())
    assert "Dengan tren 5.0% per tahun" in flat(res.explain(language="id"))


@needs_mpl
def test_cape_cod_text_plot_and_errors(small):
    res = cape_cod(small, premium=_PREM)
    en = flat(res.explain())
    assert "Your data point to an expected loss ratio of 74.0%" in en
    assert "used-up premium" in en and "Trend" not in en
    assert "Premi terpakai" in flat(res.explain(language="id"))
    assert r"premi\_terpakai" in res.to_markdown(language="id")
    assert "Cape Cod" in res._repr_html_()
    assert res.to_dict()["values"]["decay"] == 1.0
    assert "Cape Cod and chain ladder" in res.plot().get_title()
    with pytest.raises(TypeError, match="trend must be a number"):
        cape_cod(small, premium=_PREM, trend="3%")
    with pytest.raises(TypeError, match="decay must be a number"):
        cape_cod(small, premium=_PREM, decay=None)
    with pytest.raises(ValueError, match="trend is a yearly share"):
        cape_cod(small, premium=_PREM, trend=3.0)
    with pytest.raises(ValueError, match="decay must be between 0 and 1"):
        cape_cod(small, premium=_PREM, decay=1.5)


def test_cape_cod_negative_loss_ratio_error():
    tri = [[100, 150, 160], [120, 175, None], [-10, None, None]]
    with pytest.raises(ValueError, match="estimated loss ratio is 0 or less"):
        cape_cod(tri, premium=1000, decay=0.0)


# ---------------------------------------------------------------------------------------------------
# Bootstrap against ChainLadder::BootChainLadder
# ---------------------------------------------------------------------------------------------------

# BootChainLadder(RAA, R = 20000, process.distr = "gamma", seed = 1, 2, 3), ChainLadder 0.3.0:
#   mean IBNR 53,699 / 53,808 / 53,917; SD IBNR 18,950 / 18,972 / 18,884;
#   75% 64,941 / 65,269 / 65,033; 95% 87,763 / 87,642 / 87,861; 99.5% 114,570 / 115,230 / 115,303.
R_BOOT_MEAN = 53808.0
R_BOOT_SD = 18935.0
R_BOOT_Q = {"75%": 65081.0, "90%": 78674.0, "95%": 87756.0, "99.5%": 115034.0}


@pytest.fixture(scope="module")
def boot_raa():
    rows = [r + [None] * (10 - len(r)) for r in _RAA_ROWS]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return bootstrap_reserve(rows, n=20000, seed=1)


def test_bootstrap_matches_r_distribution(boot_raa):
    v = boot_raa.values
    # Tolerances: with 20,000 simulations the Monte Carlo error of the mean is about 19,000 / sqrt(20,000)
    # = 135 (0.25%), of the SD about 0.5% and of the 99.5% point about 2%. R's own three seeds above
    # spread by 0.4% (mean), 0.5% (SD) and 0.6% (99.5%). So: mean within 2%, SD within 4%, the 75-95%
    # points within 3% and the 99.5% point within 6% of R's average.
    assert v["mean_ibnr"] == pytest.approx(R_BOOT_MEAN, rel=0.02)
    assert v["prediction_error"] == pytest.approx(R_BOOT_SD, rel=0.04)
    for q in ("75%", "90%", "95%"):
        assert v["quantiles"][q] == pytest.approx(R_BOOT_Q[q], rel=0.03)
    assert v["quantiles"]["99.5%"] == pytest.approx(R_BOOT_Q["99.5%"], rel=0.06)
    # The bootstrap mean sits close to the chain ladder IBNR (52,135), within 5%.
    assert v["mean_ibnr"] == pytest.approx(52135.2282612101, rel=0.05)
    # Pearson scale parameter, deterministic: equals R's sum(residual^2) * 36 / 55 / 36 = 983.635027030873.
    assert v["phi"] == pytest.approx(983.635027030873, rel=REL)


def test_bootstrap_by_origin_close_to_r(boot_raa):
    # BootChainLadder(RAA, R = 20000, "gamma", seed = 1): mean IBNR and SD by origin (1984-1990).
    r_mean = [1669.6, 2792.3, 3712.0, 5549.5, 11111.4, 10880.7, 17171.0]
    r_sd = [1904.6, 2338.1, 2466.5, 3169.6, 5033.6, 6020.5, 13716.7]
    v = boot_raa.values
    np.testing.assert_allclose(v["origin_mean_ibnr"][3:], r_mean, rtol=0.05)
    np.testing.assert_allclose(v["origin_prediction_error"][3:], r_sd, rtol=0.06)
    assert v["origin_mean_ibnr"][0] == 0.0 and v["origin_prediction_error"][0] == 0.0
    assert v["origin_quantiles"].shape == (4, 10)


def test_bootstrap_od_poisson_close_to_r():
    # BootChainLadder(RAA, R = 20000, process.distr = "od.pois", seed = 1): mean 53,790, SD 18,952.
    rows = [r + [None] * (10 - len(r)) for r in _RAA_ROWS]
    v = quiet(bootstrap_reserve, rows, n=20000, seed=1, process="od_poisson").values
    assert v["mean_ibnr"] == pytest.approx(53789.6, rel=0.02)
    assert v["prediction_error"] == pytest.approx(18951.6, rel=0.04)


@needs_mpl
def test_bootstrap_repeats_with_seed_and_outputs(boot_raa):
    rows = [r + [None] * (10 - len(r)) for r in _RAA_ROWS]
    a = quiet(bootstrap_reserve, rows, n=500, seed=7).values["mean_ibnr"]
    b = quiet(bootstrap_reserve, rows, n=500, seed=7).values["mean_ibnr"]
    c = quiet(bootstrap_reserve, rows, n=500, seed=None).values["mean_ibnr"]
    assert a == b and c > 0
    res = boot_raa
    tab = res.tables["by_origin"]
    assert list(tab.columns)[-4:] == ["ibnr_75", "ibnr_90", "ibnr_95", "ibnr_99_5"]
    assert tab["origin"].iloc[-1] == "Total"
    en = flat(res.explain())
    assert "prediction error" in en and "1 future out of 200" in en and "pm.chain_ladder" in en
    idn = flat(res.explain(language="id"))
    assert "galat prediksi" in idn and "99,5%" in idn
    assert r"galat\_prediksi" in res.to_markdown(language="id")
    assert "Bootstrap" in res._repr_html_()
    d = res.to_dict()
    assert len(d["values"]["simulated_ibnr"]) == 20000
    assert set(d["values"]["quantiles"]) == {"75%", "90%", "95%", "99.5%"}
    ax = res.plot(bins=30)
    assert ax.get_xlabel() == "total IBNR"
    _, ax2 = plt.subplots()
    assert res.plot(ax=ax2) is ax2


def test_bootstrap_flat_step_and_small_phi():
    # A flat last step gives fitted increments of 0 (residual 0) and an almost exact fit (phi < 1),
    # so the over-dispersed Poisson falls back to a plain Poisson.
    tri = [[100, 200, 300, 300], [110, 221, 330, None], [120, 240, None, None], [130, None, None, None]]
    res = bootstrap_reserve(tri, n=200, process="od_poisson")
    assert 0 < res.values["phi"] < 1
    assert res.values["origin_mean_ibnr"][1] == 0.0
    cl = chain_ladder(tri).values["ibnr"]
    assert res.values["mean_ibnr"] == pytest.approx(cl, rel=0.05)


def test_bootstrap_exact_fit_has_no_spread():
    # f = 2, 1.5, 1 exactly: every residual is 0, phi = 0, and every simulation gives the chain ladder IBNR
    # (row 3: 240 x 1.5 - 240 = 120; row 4: 130 x 2 x 1.5 - 130 = 260).
    tri = [[100, 200, 300, 300], [110, 220, 330, None], [120, 240, None, None], [130, None, None, None]]
    res = bootstrap_reserve(tri, n=100)
    assert res.values["phi"] == 0.0
    assert res.values["mean_ibnr"] == pytest.approx(380.0)
    assert res.values["prediction_error"] == pytest.approx(0.0, abs=1e-9)


def test_bootstrap_errors(raa):
    rows = [r + [None] * (10 - len(r)) for r in _RAA_ROWS]
    with pytest.raises(TypeError, match="whole number of simulations"):
        bootstrap_reserve(rows, n=100.5)
    with pytest.raises(TypeError, match="whole number of simulations"):
        bootstrap_reserve(rows, n=True)
    with pytest.raises(ValueError, match="between 100 and 100,000"):
        bootstrap_reserve(rows, n=50)
    with pytest.raises(TypeError, match="seed must be a whole number"):
        bootstrap_reserve(rows, seed="abc")
    with pytest.raises(ValueError, match="seed must be 0 or more"):
        bootstrap_reserve(rows, seed=-1)
    with pytest.raises(ValueError, match="process must be"):
        bootstrap_reserve(rows, process="normal")
    with pytest.raises(ValueError, match="too few cells"):
        bootstrap_reserve([[1, 2], [1, None], [1, None]])
    big = np.cumsum(np.ones((30, 30)), axis=1)
    big = np.where(np.add.outer(np.arange(30), np.arange(30)) < 30, big, np.nan)
    with pytest.raises(ValueError, match="random draws"):
        bootstrap_reserve(big, n=100_000)


def test_youngest_year_with_nothing_reported():
    # The newest year has 0 so far: the chain ladder gives it no IBNR, BF still does (premium x ELR x unreported).
    tri = [[100, 150, 160], [120, 175, None], [0, None, None]]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cl = chain_ladder(tri)
        bf = bornhuetter_ferguson(tri, premium=1000, loss_ratio=0.6)
    assert np.isnan(cl.tables["by_origin"]["dev_to_date"].iloc[2])
    assert cl.values["origin_ibnr"][2] == 0.0
    cdf = (325 / 220) * (160 / 150)
    assert bf.values["origin_ibnr"][2] == pytest.approx(1000 * 0.6 * (1 - 1 / cdf))


# ---------------------------------------------------------------------------------------------------
# Checks added after review: non-square triangles, plain labels, limits and text
# ---------------------------------------------------------------------------------------------------


def test_more_origins_than_development_periods_matches_r(raa):
    # MackChainLadder(RAA[, 1:6], est.sigma = "Mack"), ChainLadder 0.3.0: 10 origins, 6 development periods.
    v = quiet(chain_ladder, raa.iloc[:, :6]).values
    assert v["latest"] == 154993
    assert v["ultimate"] == pytest.approx(192885.221119915, rel=REL)
    assert v["ibnr"] == pytest.approx(37892.2211199152, rel=REL)
    assert v["mack_se"] == pytest.approx(23939.7138360520, rel=REL)
    assert v["cv"] == pytest.approx(0.631784390793335, rel=REL)
    r_se = [0, 0, 0, 0, 0, 1485.87838076445, 1743.45219061156, 4703.26960392309, 5657.28106005554,
            22211.07107323960]  # fmt: skip
    np.testing.assert_allclose(v["origin_mack_se"], r_se, rtol=REL, atol=1e-9)
    r_par = [0, 0, 0, 0, 0, 560.791118474182, 617.817059584347, 1759.315898415688, 1690.365350048766,
             6568.499828205890]  # fmt: skip
    np.testing.assert_allclose(v["origin_parameter_se"], r_par, rtol=REL, atol=1e-9)
    assert v["sigma"][-1] == pytest.approx(10.92881759344964, rel=REL)  # estimated, not by Mack's rule
    # The bootstrap uses every cell (R's BootChainLadder refuses this shape); its mean stays near the IBNR.
    boot = quiet(bootstrap_reserve, raa.iloc[:, :6], n=5000, seed=3).values
    assert boot["mean_ibnr"] == pytest.approx(37892.2211199152, rel=0.05)
    assert boot["n_residuals"] == 45


def test_more_development_periods_than_origins_works():
    # R's MackChainLadder refuses this shape; the chain ladder itself is still defined (checked by hand).
    tri = [[100, 150, 160, 165, 166], [120, 175, 185, 190, None], [130, 190, 200, None, None]]
    v = chain_ladder(tri).values
    f = [(150 + 175 + 190) / (100 + 120 + 130), (160 + 185 + 200) / (150 + 175 + 190), (165 + 190) / (160 + 185),
         166 / 165]  # fmt: skip
    np.testing.assert_allclose(v["factors"], f, rtol=1e-12)
    assert v["ibnr"] == pytest.approx(190 * f[3] - 190 + 200 * f[2] * f[3] - 200, rel=1e-12)


def test_plain_lists_get_labels_from_one():
    tri = [[100, 150, 160], [120, 175, None], [130, None, None]]
    t = as_triangle(tri)
    assert list(t.index) == [1, 2, 3] and list(t.columns) == [1, 2, 3]
    assert list(as_triangle(np.array(tri, dtype=float)).index) == [1, 2, 3]
    en = flat(chain_ladder(tri).explain())
    assert "The youngest year, 3, has only" in en
    assert "claims at period 2 are on average" in en and "those at period 1" in en
    with pytest.raises(ValueError, match="origin 2 has a blank at development period 2"):
        as_triangle([[1, 2, 3], [1, None, 3], [1, None, None]])
    # Labels you give are kept as they are.
    df = pd.DataFrame(tri, index=[0, 1, 2], columns=[0, 12, 24])
    assert list(as_triangle(df).columns) == [0, 12, 24]


def test_amount_limits():
    huge = [[1e300, 2e300, 3e300], [1e300, 2e300, None], [1e300, None, None]]
    for func in (as_triangle, chain_ladder, bootstrap_reserve):
        with pytest.raises(ValueError, match="work in thousands or millions"):
            func(huge)
    tri = [[100, 150, 160], [120, 175, None], [130, None, None]]
    with pytest.raises(ValueError, match="premium above 1,000,000,000,000,000 is too large"):
        bornhuetter_ferguson(tri, premium=1e16, loss_ratio=0.6)
    with pytest.raises(ValueError, match="too large"):
        cape_cod(tri, premium=[1, 2, 1e20])


def test_factor_zero_or_below_is_an_error():
    with pytest.raises(ValueError, match="development factor from period 2 to 3 is 0"):
        quiet(chain_ladder, [[100, 50, 0], [120, 60, None], [130, None, None]])
    with pytest.raises(ValueError, match="fall to nothing or below"):
        quiet(
            bootstrap_reserve,
            [[100, 50, -10, -5], [120, 60, -20, None], [130, 70, None, None], [140, None, None, None]],
        )


def test_chain_ladder_text_explains_cv_and_youngest_year(raa):
    res = quiet(chain_ladder, raa)
    en = flat(res.explain())
    assert "give or take 26,909 (Mack standard error), which is 51.6% of the IBNR" in en
    assert "The youngest year, 1990, has only 11.2% of its claims in so far, so 88.8% of its ultimate" in en
    assert "its IBNR is 16,339, give or take 24,566" in en
    assert "CV (SE / IBNR) = 51.6%" in en
    idn = flat(res.explain(language="id"))
    assert "kurang lebih 26,909 (galat baku Mack), yaitu 51.6% dari IBNR" in idn
    assert "88.8% dari klaim akhirnya masih berupa proyeksi" in idn


def test_bootstrap_text_and_residual_pool(boot_raa):
    en = flat(boot_raa.explain())
    assert "In 3 futures out of 4 it stays at or below" in en and "(the 99.5% point)" in en
    assert "of the mean)" in en
    assert "Dalam 3 dari 4 kemungkinan nilainya paling banyak" in flat(boot_raa.explain(language="id"))
    # R: sum(!is.na(BootChainLadder(RAA)$ChainLadder.Residuals)) = 55 (every cell of the triangle).
    assert boot_raa.values["n_residuals"] == 55
    # A flat last step has a fitted increment of 0: R's residual there is 0/0 and leaves the pool.
    flat_tri = [[100, 200, 300, 300], [110, 221, 330, None], [120, 240, None, None], [130, None, None, None]]
    assert bootstrap_reserve(flat_tri, n=100).values["n_residuals"] == 9
