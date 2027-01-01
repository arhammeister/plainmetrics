"""Tests for plainmetrics.life_insurance (0.5.0).

Reference numbers come from tests/reference/life_insurance.R (R 4.3.3, lifecontingencies 1.7.0:
axn, Axn, Exn, AExn, premium, reserve) on the Illustrative Life Table (Makeham A = 0.0007,
B = 0.00005, c = 10^0.04, ages 13 to 140) and on lifecontingencies' soa08Act, the published
Illustrative Life Table of Bowers et al., *Actuarial Mathematics* (1997): at 6%, 1000 A_50 = 249.05
and a-due_50 = 13.2668.
"""

import json
import math

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest

from plainmetrics._calc import CalcResult  # noqa: E402
from plainmetrics.life_insurance import (  # noqa: E402
    annuity,
    life_insurance,
    net_premium,
    pension_value,
    policy_reserve,
)
from plainmetrics.mortality import graduate, life_table  # noqa: E402

try:  # the "oldest" CI job runs without matplotlib; chart tests are skipped there
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: E402

    HAS_MPL = True
except ImportError:  # pragma: no cover - only without matplotlib
    HAS_MPL = False
needs_mpl = pytest.mark.skipif(not HAS_MPL, reason="needs matplotlib")


REL = 1e-9  # the Python and R tables are built with the same formula, so they agree to rounding
SOA_REL = 1e-8  # soa08Act is the published table; it differs from the formula table by about 1e-10


def ilt_frame():
    """Illustrative Life Table: Makeham A = 0.0007, B = 0.00005, c = 10^0.04, ages 13 to 140."""
    a, b, c = 0.0007, 0.00005, 10**0.04
    x = np.arange(13, 141)
    sp = np.exp(-a * x - b / np.log(c) * (c**x - 1))
    return pd.DataFrame({"age": x, "lx": 100000 * sp / sp[0]})


@pytest.fixture(scope="module")
def ilt():
    return life_table(ilt_frame())


SMALL = {"age": [60, 61, 62], "qx": [0.1, 0.2, 1.0]}


def flat(text):
    """The text with every run of spaces and line breaks made one space (explain() wraps lines)."""
    return " ".join(text.split())


def check_outputs(res, plot=True):
    """Every way of showing a result works, in both languages."""
    assert isinstance(res, CalcResult)
    en, idn = res.explain(), res.explain(language="id")
    assert en != idn and len(en) > 100 and len(idn) > 100
    assert "{" not in en and "{" not in idn
    md = res.to_markdown(language="id")
    assert md.startswith("**")
    assert "<div" in res._repr_html_()
    json.dumps(res.to_dict(), default=str)
    assert res.summary()
    if plot and HAS_MPL:
        ax = res.plot()
        assert ax is not None
        _, ax2 = plt.subplots()
        assert res.plot(ax=ax2) is ax2
        plt.close("all")
    return flat(en), flat(idn)


# ---------------------------------------------------------------------------------------------
# Annuities
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "ref"),
    [
        # lifecontingencies 1.7.0 axn(ilt, 50, ...) at 6%
        ({}, 13.266827763073),
        ({"term": 20}, 11.2918397959663),
        ({"timing": "immediate"}, 12.266827763073),
        ({"term": 20, "timing": "immediate"}, 10.5223136237218),
        ({"deferral": 15}, 3.47591543223747),
        ({"deferral": 15, "term": 10}, 2.46218410387234),
        # axn(k = 12): monthly payments, lx linear within the year (= UDD)
        ({"frequency": 12}, 12.8024363039826),
        ({"frequency": 12, "term": 20}, 10.9347826497786),
        ({"frequency": 12, "timing": "immediate"}, 12.7191029706492),
        ({"frequency": 12, "deferral": 15}, 3.31248319905939),
        # axn(woolhouse = TRUE)
        ({"frequency": 12, "method": "woolhouse"}, 12.803200121183),
        ({"frequency": 12, "term": 20, "method": "woolhouse"}, 10.935573249077),
        ({"frequency": 12, "timing": "immediate", "method": "woolhouse"}, 12.7198667878497),
        ({"frequency": 12, "deferral": 15, "method": "woolhouse"}, 3.31265021605869),
    ],
)
def test_annuity_matches_axn(ilt, kwargs, ref):
    assert annuity(ilt, 50, 0.06, **kwargs).values["factor"] == pytest.approx(ref, rel=REL)


def test_annuity_other_ages_and_rates_match_axn(ilt):
    # axn(ilt, 65, n = 10, k = 4, payment = "arrears"); axn(ilt, 13, k = 12, woolhouse = TRUE) (first age:
    # no year below it); axn(ilt, 50, i = 0.04)
    q = annuity(ilt, 65, 0.06, term=10, frequency=4, timing="immediate")
    assert q.values["factor"] == pytest.approx(6.63182334100999, rel=REL)
    assert q.plotter is None and "cash_flows" not in q.tables
    w13 = annuity(ilt, 13, 0.06, frequency=12, method="woolhouse")
    assert w13.values["factor"] == pytest.approx(16.3501722517484, rel=REL)
    assert annuity(ilt, 50, 0.04).values["factor"] == pytest.approx(16.2846056427752, rel=REL)


def test_annuity_textbook_and_soa08(ilt):
    res = annuity(ilt, 50, 0.06, payment=1000)
    # Bowers et al. (1997) Illustrative Life Table: a-due_50 = 13.2668 at 6%
    assert round(res.values["factor"], 4) == 13.2668
    # lifecontingencies axn(soa08Act, 50) and axn(soa08Act, 50, n = 20)
    assert res.values["factor"] == pytest.approx(13.2668277636647, rel=SOA_REL)
    assert annuity(ilt, 50, 0.06, term=20).values["factor"] == pytest.approx(11.2918397964661, rel=SOA_REL)
    assert res.values["apv"] == pytest.approx(1000 * res.values["factor"])
    tab = res.tables["cash_flows"]
    assert tab["expected_pv"].sum() == pytest.approx(res.values["apv"], rel=1e-12)
    assert tab["year"].iloc[0] == 0 and tab["age"].iloc[0] == 50


def test_annuity_identities(ilt):
    """a-due = 1 + a-immediate; a-due = (1 - A) / d; deferred + temporary = whole life."""
    i = 0.06
    d = i / (1 + i)
    due = annuity(ilt, 50, i).values["factor"]
    imm = annuity(ilt, 50, i, timing="immediate").values["factor"]
    a = life_insurance(ilt, 50, i).values["per_unit"]
    assert due == pytest.approx(1 + imm, rel=1e-12)
    assert due == pytest.approx((1 - a) / d, rel=1e-10)
    temp = annuity(ilt, 50, i, term=15).values["factor"]
    deferred = annuity(ilt, 50, i, deferral=15).values["factor"]
    assert temp + deferred == pytest.approx(due, rel=1e-12)
    # Monthly UDD: a(12) = alpha a - beta (Bowers et al. 1997, 5.4)
    im = 12 * ((1 + i) ** (1 / 12) - 1)
    dm = 12 * (1 - (1 + i) ** (-1 / 12))
    alpha, beta = i * d / (im * dm), (i - im) / (im * dm)
    assert annuity(ilt, 50, i, frequency=12).values["factor"] == pytest.approx(alpha * due - beta, rel=1e-12)


def test_annuity_zero_and_negative_interest():
    t = life_table(SMALL)
    # 0%: a-due = 1 + p + 2p = 1 + 0.9 + 0.72 = 2.62 (curtate life expectancy + 1)
    zero = annuity(t, 60, 0)
    assert zero.values["factor"] == pytest.approx(2.62, rel=1e-12)
    # UDD monthly at 0%: a(12) = a - 11/24 (beta = (m - 1) / (2m), alpha = 1)
    assert annuity(t, 60, 0, frequency=12).values["factor"] == pytest.approx(2.62 - 11 / 24, rel=1e-12)
    wh = annuity(t, 60, 0, frequency=12, method="woolhouse").values["factor"]
    assert 2.0 < wh < 2.62
    neg = annuity(t, 60, -0.01).values["factor"]
    assert neg == pytest.approx(1 + 0.9 / 0.99 + 0.72 / 0.99**2, rel=1e-12)


def test_annuity_text_and_outputs(ilt):
    res = annuity(ilt, 65, 0.05, term=20, payment=12000)
    en, idn = check_outputs(res)
    assert "for up to 20 years" in en and "Paid for sure for 20 years" in en
    assert "paling lama 20 tahun" in idn and "dibayar pasti" in idn
    life = annuity(ilt, 65, 0.05, deferral=2)
    en, idn = check_outputs(life)
    assert "for life, starting in 2 years" in en and "seumur hidup, mulai 2 tahun lagi" in idn
    assert "Paid for sure" not in en
    for m, words in ((2, "twice a year"), (4, "every quarter"), (12, "every month"), (52, "52 times a year")):
        assert words in flat(annuity(ilt, 65, 0.05, frequency=m).explain())
    imm = annuity(ilt, 65, 0.05, timing="immediate")
    assert "at the end of each period" in flat(imm.explain())
    assert "di akhir tiap periode" in flat(imm.explain(language="id"))
    assert annuity(ilt, 65, 0.05, frequency=12).values["method"] == "udd"


def test_annuity_at_the_end_of_a_table():
    t = life_table(SMALL)
    last = annuity(t, 62, 0.05)
    assert last.values["factor"] == pytest.approx(1.0)
    # A table of one age only: UDD still works, Woolhouse cannot estimate the force of mortality.
    one = life_table({"age": [60], "qx": [1.0]})
    m12 = annuity(one, 60, 0.05, frequency=12).values["factor"]
    v = 1.05 ** (-np.arange(12) / 12)
    assert m12 == pytest.approx(np.sum(v * (1 - np.arange(12) / 12)) / 12, rel=1e-12)
    with pytest.raises(ValueError, match="Woolhouse formula needs"):
        annuity(one, 60, 0.05, frequency=12, method="woolhouse")
    # Woolhouse at the last age of a longer table uses the year below it.
    assert math.isfinite(annuity(t, 62, 0.05, frequency=12, method="woolhouse").values["factor"])


def test_annuity_accepts_plain_tables(ilt):
    by_lx = annuity(ilt_frame(), 50, 0.06).values["factor"]
    assert by_lx == pytest.approx(13.266827763073, rel=REL)
    qx = ilt.tables["life_table"][["age", "qx"]]
    assert annuity(qx, 50, 0.06).values["factor"] == pytest.approx(13.266827763073, rel=REL)
    rows = [{"umur": 61, "qx": 0.2}, {"umur": 60, "qx": 0.1}, {"umur": 62, "qx": 1.0}]
    assert annuity(rows, 60, 0.05).values["factor"] == pytest.approx(
        annuity(life_table(SMALL), 60, 0.05).values["factor"]
    )


@pytest.mark.parametrize(
    ("args", "kwargs", "error", "match"),
    [
        ((60, "6%"), {}, TypeError, "rate must be a number"),
        ((60, True), {}, TypeError, "rate must be a number"),
        ((60, float("nan")), {}, ValueError, "finite number"),
        ((60, 6), {}, ValueError, "write 0.06"),
        ((60, -0.6), {}, ValueError, "above -0.5"),
        ((59, 0.05), {}, ValueError, "age must be between 60 and 62"),
        ((60.5, 0.05), {}, ValueError, "whole number"),
        (("60", 0.05), {}, TypeError, "whole number"),
        ((60, 0.05), {"deferral": -1}, ValueError, "deferral"),
        ((60, 0.05), {"deferral": 3}, ValueError, "after the end of the table"),
        ((60, 0.05), {"timing": "start"}, ValueError, "'due'"),
        ((60, 0.05), {"frequency": 0}, ValueError, "frequency"),
        ((60, 0.05), {"frequency": 1000}, ValueError, "frequency"),
        ((60, 0.05), {"method": "exact"}, ValueError, "'udd' or 'woolhouse'"),
        ((60, 0.05), {"payment": 0}, ValueError, "positive amount"),
        ((60, 0.05), {"payment": "100"}, TypeError, "payment must be a number"),
        ((60, 0.05), {"term": 0}, ValueError, "term"),
    ],
)
def test_annuity_errors(args, kwargs, error, match):
    with pytest.raises(error, match=match):
        annuity(life_table(SMALL), *args, **kwargs)


def test_table_errors():
    with pytest.raises(TypeError, match="give a table"):
        annuity(42, 60, 0.05)
    with pytest.raises(ValueError, match="result of pm.life_table"):
        annuity(graduate({"age": range(40, 46), "rate": [0.01, 0.011, 0.012, 0.014, 0.015, 0.017]}), 40, 0.05)
    with pytest.raises(ValueError, match="qx \\(or lx\\) column"):
        life_insurance({"age": [1, 2], "z": [0.1, 1.0]}, 1, 0.05)
    with pytest.raises(ValueError, match="cannot be above 1"):
        net_premium({"age": [1, 2], "qx": [0.1, 1.5]}, 1, 0.05)


# ---------------------------------------------------------------------------------------------
# Life insurance
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kind", "term", "timing", "ref"),
    [
        # lifecontingencies 1.7.0 at 6%: Axn(ilt, 50), Axn(n = 20), Exn(n = 20), AExn(n = 20),
        # Axn(k = Inf) and Axn(n = 20, k = Inf) (continuous, UDD: i / delta x A)
        ("whole", None, "year_end", 0.249047485109075),
        ("term", 20, "year_end", 0.130365429076643),
        ("pure_endowment", 20, "year_end", 0.230473827755452),
        ("endowment", 20, "year_end", 0.360839256832095),
        ("whole", None, "continuous", 0.256446355142804),
        ("term", 20, "continuous", 0.134238412841996),
    ],
)
def test_life_insurance_matches_lifecontingencies(ilt, kind, term, timing, ref):
    res = life_insurance(ilt, 50, 0.06, kind, term, timing=timing)
    assert res.values["per_unit"] == pytest.approx(ref, rel=REL)
    assert res.tables["cash_flows"]["expected_pv"].sum() == pytest.approx(ref, rel=1e-12)


def test_life_insurance_textbook_and_soa08(ilt):
    res = life_insurance(ilt, 50, 0.06, benefit=1000)
    # Bowers et al. (1997): 1000 A_50 = 249.05 at 6%; lifecontingencies Axn(soa08Act, 50) = 0.249047485075585
    assert round(res.values["apv"], 2) == 249.05
    assert res.values["per_unit"] == pytest.approx(0.249047485075585, rel=SOA_REL)
    # Axn, Exn and AExn(soa08Act, 50, n = 20)
    assert life_insurance(ilt, 50, 0.06, "term", 20).values["per_unit"] == pytest.approx(
        0.130365429023464, rel=SOA_REL
    )
    assert life_insurance(ilt, 50, 0.06, "pure_endowment", 20).values["per_unit"] == pytest.approx(
        0.230473827780342, rel=SOA_REL
    )
    assert life_insurance(ilt, 50, 0.06, "endowment", 20).values["per_unit"] == pytest.approx(
        0.360839256803806, rel=SOA_REL
    )
    # Axn(ilt, 30, i = 0.05)
    assert life_insurance(ilt, 30, 0.05).values["per_unit"] == pytest.approx(0.140082229202019, rel=REL)


def test_life_insurance_parts_and_text(ilt):
    endow = life_insurance(ilt, 40, 0.06, "endowment", 20, benefit=100000)
    v = endow.values
    assert v["death_part"] + v["survival_part"] == pytest.approx(v["per_unit"])
    assert v["apv"] == pytest.approx(100000 * v["per_unit"])
    en, idn = check_outputs(endow)
    assert "20-year endowment policy" in en and "or at age 60 if alive" in en and "Of this" in en
    assert "polis dwiguna 20 tahun" in idn and "Dari jumlah ini" in idn
    flows = endow.tables["cash_flows"]
    assert flows["maturity_probability"].iloc[-1] > 0 and (flows["maturity_probability"].iloc[:-1] == 0).all()
    cases = [
        (("whole", None), "whole-life policy", "polis seumur hidup"),
        (("term", 10), "if death comes within 10 years", "jika meninggal dalam 10 tahun"),
        (("pure_endowment", 10), "at age 50 if alive", "pada umur 50 jika masih hidup"),
    ]
    for (kind, term), words_en, words_id in cases:
        en, idn = check_outputs(life_insurance(ilt, 40, 0.06, kind, term), plot=False)
        assert words_en in en and words_id in idn
    cont = life_insurance(ilt, 40, 0.06, timing="continuous")
    assert "at the moment of death" in flat(cont.explain())
    pure = life_insurance(ilt, 40, 0.06, "pure_endowment", 10)
    assert pure.values["death_part"] == 0 and (pure.tables["cash_flows"]["death_probability"] == 0).all()


def test_life_insurance_zero_interest_is_the_chance_of_payment():
    t = life_table(SMALL)
    assert life_insurance(t, 60, 0).values["per_unit"] == pytest.approx(1.0)
    assert life_insurance(t, 60, 0, "term", 1).values["per_unit"] == pytest.approx(0.1)
    assert life_insurance(t, 60, 0, "pure_endowment", 2).values["per_unit"] == pytest.approx(0.72)
    assert life_insurance(t, 60, 0, timing="continuous").values["per_unit"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("args", "kwargs", "error", "match"),
    [
        ((60, 0.05, "car"), {}, ValueError, "kind must be one of"),
        ((60, 0.05, 3), {}, ValueError, "kind must be one of"),
        ((60, 0.05), {"timing": "monthly"}, ValueError, "timing must be 'year_end'"),
        ((60, 0.05), {"benefit": -5}, ValueError, "positive amount"),
        ((60, 0.05, "whole", 10), {}, ValueError, "has no term"),
        ((60, 0.05, "term"), {}, ValueError, "needs a term"),
        ((60, 0.05, "endowment", 3), {}, ValueError, "after the end of the table"),
        ((60, 0.05, "term", 2.5), {}, ValueError, "whole number"),
        ((62, 0.05, "term", 1), {}, ValueError, "only kind='whole'"),
    ],
)
def test_life_insurance_errors(args, kwargs, error, match):
    with pytest.raises(error, match=match):
        life_insurance(life_table(SMALL), *args, **kwargs)


# ---------------------------------------------------------------------------------------------
# Premiums
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("args", "kwargs", "ref"),
    [
        # lifecontingencies 1.7.0 premium(ilt, ..., x = 50) at 6%
        (("whole",), {}, 0.0187721955509422),
        (("term", 20), {}, 0.011545100836731),
        (("endowment", 20), {}, 0.0319557541863988),
        (("pure_endowment", 20), {}, 0.0204106533496678),
        (("whole",), {"premium_term": 20}, 0.0220555276738907),
    ],
)
def test_net_premium_matches_premium(ilt, args, kwargs, ref):
    res = net_premium(ilt, 50, 0.06, *args, **kwargs)
    assert res.values["premium"] == pytest.approx(ref, rel=REL)
    assert res.values["premium"] * res.values["premium_annuity"] == pytest.approx(
        res.values["single_premium"]
    )


def test_net_premium_limited_payments_and_text(ilt):
    # premium(ilt, "endowment", x = 40, n = 25, premiumTerm = 10, benefit = 1e5)
    res = net_premium(ilt, 40, 0.06, "endowment", 25, premium_term=10, benefit=1e5)
    assert res.values["premium"] == pytest.approx(3467.9393237124, rel=REL)
    assert res.values["premium_term"] == 10
    en, idn = check_outputs(res, plot=False)
    assert "for up to 10 years" in en and "paling lama 10 tahun" in idn
    assert res.plotter is None
    whole = net_premium(ilt, 40, 0.06, benefit=1e5)
    en, idn = check_outputs(whole, plot=False)
    assert "start of each year for life" in en and "seumur hidup" in idn
    # P = A / a-due, and P = d A / (1 - A) for whole life (Bowers et al. 1997, 6.2)
    a = life_insurance(ilt, 40, 0.06).values["per_unit"]
    assert whole.values["premium"] == pytest.approx(1e5 * (0.06 / 1.06) * a / (1 - a), rel=1e-10)


def test_net_premium_errors():
    t = life_table(SMALL)
    with pytest.raises(ValueError, match="cannot be longer than the cover"):
        net_premium(t, 60, 0.05, "term", 2, premium_term=3)
    with pytest.raises(ValueError, match="premium_term must be between"):
        net_premium(t, 60, 0.05, premium_term=0)
    with pytest.raises(TypeError, match="rate must be a number"):
        net_premium(t, 60, None)


# ---------------------------------------------------------------------------------------------
# Reserves
# ---------------------------------------------------------------------------------------------


def test_policy_reserve_matches_reserve(ilt):
    res = policy_reserve(ilt, 50, 0.06)
    tab = res.tables["reserves"].set_index("policy_year")
    # lifecontingencies 1.7.0 reserve(ilt, "wholeLife", x = 50, t = c(0, 1, 5, 10, 20, 40))
    ref = [
        0.0,
        0.014061870726575,
        0.0746992225063632,
        0.159908325026266,
        0.354084437690417,
        0.724967385418431,
    ]
    got = tab.loc[[0, 1, 5, 10, 20, 40], "reserve"].to_numpy()
    assert got == pytest.approx(ref, rel=REL, abs=1e-14)
    # method = "retrospective" gives the same numbers
    retro = tab.loc[[0, 1, 5, 10, 20, 40], "retrospective"].to_numpy()
    assert retro == pytest.approx(ref, rel=1e-8, abs=1e-14)
    shown = tab["retrospective"].notna()
    assert tab.loc[shown, "reserve"].to_numpy() == pytest.approx(
        tab.loc[shown, "retrospective"].to_numpy(), rel=1e-7, abs=1e-12
    )
    # The retrospective check is blank where fewer than 1 in a million of the age-50 group are alive.
    surv = ilt.tables["life_table"].set_index("age")["lx"]
    tpx = surv[tab["age"]].to_numpy() / surv[50]
    assert (shown.to_numpy() == (tpx >= 1e-6)).all() and not shown.all()
    assert "left blank" in flat(res.explain()) and "dikosongkan" in flat(res.explain(language="id"))
    assert res.values["premium"] == pytest.approx(0.0187721955509422, rel=REL)
    assert tab.index[-1] == 140 - 50  # whole life: up to the last age of the table


@pytest.mark.parametrize(
    ("args", "kwargs", "years", "ref"),
    [
        # reserve(ilt, "endowment" / "term", x = 50, n = 20, t = c(0, 5, 10, 19, 20))
        (
            ("endowment", 20),
            {},
            [0, 5, 10, 19, 20],
            [0, 0.155319696013722, 0.355380527404891, 0.911440472228696, 1],
        ),
        (
            ("term", 20),
            {},
            [0, 5, 10, 19, 20],
            [0, 0.0305038869332191, 0.0527524227658256, 0.0171039270013466, 0],
        ),
        # reserve(ilt, "wholeLife", x = 50, premiumTerm = 20, t = c(10, 20, 30))
        (
            ("whole",),
            {"premium_term": 20},
            [10, 20, 30],
            [0.208590185437395, 0.514948084076433, 0.665752840595289],
        ),
        # reserve(ilt, "pureEndowment", x = 50, n = 20, t = 10)
        (("pure_endowment", 20), {}, [10], [0.302628104639066]),
    ],
)
def test_policy_reserve_other_kinds(ilt, args, kwargs, years, ref):
    res = policy_reserve(ilt, 50, 0.06, *args, **kwargs)
    tab = res.tables["reserves"].set_index("policy_year")
    assert tab.loc[years, "reserve"].to_numpy() == pytest.approx(ref, rel=REL, abs=1e-13)
    assert tab.loc[years, "retrospective"].to_numpy() == pytest.approx(ref, rel=1e-8, abs=1e-13)


def test_policy_reserve_text_plot_and_continuous(ilt):
    endow = policy_reserve(ilt, 40, 0.06, "endowment", 20, benefit=100000)
    en, idn = check_outputs(endow)
    assert "grows to 100,000 at year 20" in en and "After 10 years it is" in en
    assert "tumbuh menjadi 100,000 pada tahun 20" in idn and "Setelah 10 tahun" in idn
    term = policy_reserve(ilt, 40, 0.06, "term", 20, benefit=100000)
    en, idn = check_outputs(term)
    assert "is largest in year" in en and "terbesar pada tahun" in idn
    short = policy_reserve(ilt, 40, 0.06, "term", 5)
    assert "After 10 years" not in flat(short.explain())
    cont = policy_reserve(ilt, 50, 0.06, timing="continuous")
    tab = cont.tables["reserves"].dropna()
    assert tab["reserve"].to_numpy() == pytest.approx(tab["retrospective"].to_numpy(), rel=1e-7, abs=1e-12)
    assert "left blank" not in flat(term.explain())
    # continuous premium = (i / delta) x year-end premium, since only the benefit side changes
    ratio = 0.06 / math.log(1.06)
    assert cont.values["premium"] == pytest.approx(ratio * 0.0187721955509422, rel=REL)


def test_policy_reserve_small_tables():
    t = life_table(SMALL)
    endow = policy_reserve(t, 60, 0.05, "endowment", 2)
    assert endow.tables["reserves"]["reserve"].iloc[-1] == pytest.approx(1.0)
    last = policy_reserve(t, 62, 0.05, benefit=1000)
    assert len(last.tables["reserves"]) == 1
    # One premium at 62 pays 1000 at the end of the year: P = 1000 / 1.05
    assert last.values["premium"] == pytest.approx(1000 / 1.05)
    with pytest.raises(ValueError, match="after the end of the table"):
        policy_reserve(t, 60, 0.05, "term", 3)


# ---------------------------------------------------------------------------------------------
# Pensions
# ---------------------------------------------------------------------------------------------


def test_pension_value_matches_lifecontingencies(ilt):
    # 12000 * axn(ilt, 40, m = 25) and premium(ilt, "annuity", x = 40, m = 25, benefit = 12000)
    yearly = pension_value(ilt, 40, 65, 0.06, 12000, frequency=1)
    assert yearly.values["value_now"] == pytest.approx(22385.2129517828, rel=REL)
    assert yearly.values["yearly_contribution"] == pytest.approx(1728.43152436455, rel=REL)
    # The same with k = 12; the lump sum is 12000 * axn(ilt, 65, k = 12)
    monthly = pension_value(ilt, 40, 65, 0.06, 12000)
    assert monthly.values["value_now"] == pytest.approx(21332.6944385455, rel=REL)
    assert monthly.values["yearly_contribution"] == pytest.approx(1647.16331475783, rel=REL)
    assert monthly.values["lump_sum_at_retirement"] == pytest.approx(12000 * 9.43158926350897, rel=REL)
    surv = ilt.tables["life_table"].set_index("age")["lx"]
    assert monthly.values["chance_to_retire"] == pytest.approx(surv[65] / surv[40])


def test_pension_value_woolhouse_and_text(ilt):
    w = pension_value(ilt, 40, 65, 0.06, 12000, method="woolhouse")
    direct = annuity(ilt, 40, 0.06, deferral=25, frequency=12, method="woolhouse", payment=12000)
    assert w.values["value_now"] == pytest.approx(direct.values["apv"], rel=1e-12)
    en, idn = check_outputs(w, plot=False)
    assert "from age 65 for life" in en and "The chance of reaching age 65" in en
    assert "sejak umur 65 seumur hidup" in idn
    t = life_table(SMALL)
    edge = pension_value(t, 60, 62, 0.05, 1000, frequency=1)
    # Retiring at the last age: one payment at 62, worth 0.72 / 1.05^2 today
    assert edge.values["value_now"] == pytest.approx(1000 * 0.72 / 1.05**2)
    assert edge.values["lump_sum_at_retirement"] == pytest.approx(1000.0)


@pytest.mark.parametrize(
    ("args", "kwargs", "error", "match"),
    [
        ((60, 60, 0.05, 1000), {}, ValueError, "after the age now"),
        ((60, 63, 0.05, 1000), {}, ValueError, "at most 62"),
        ((60, 62, 0.05, 0), {}, ValueError, "positive amount"),
        ((60, 62, 0.05, 1000), {"frequency": 0}, ValueError, "frequency"),
        ((60, 62, 0.05, 1000), {"method": "exact"}, ValueError, "'udd' or 'woolhouse'"),
        ((60, "62", 0.05, 1000), {}, TypeError, "retirement_age"),
    ],
)
def test_pension_value_errors(args, kwargs, error, match):
    with pytest.raises(error, match=match):
        pension_value(life_table(SMALL), *args, **kwargs)
