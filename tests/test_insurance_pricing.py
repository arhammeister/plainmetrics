"""Tests for plainmetrics.insurance_pricing (0.5.0, part m: pricing and credibility).

Reference numbers come from tests/reference/insurance_pricing.R, run with R 4.3.3, actuar 3.3.4,
statmod 1.5.0 and tweedie 3.3.2 (glm.control(epsilon = 1e-15) so both programs reach the same optimum).
The policy data in tests/data/motor_policies.csv is made by make_policies() below (fixed seed).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from plainmetrics.insurance_pricing import credibility, pricing_glm, rate_indication

try:  # the "oldest" CI job runs without matplotlib; chart tests are skipped there
    import matplotlib

    matplotlib.use("Agg")
    HAS_MPL = True
except ImportError:  # pragma: no cover - only without matplotlib
    HAS_MPL = False
needs_mpl = pytest.mark.skipif(not HAS_MPL, reason="needs matplotlib")


DATA = Path(__file__).parent / "data" / "motor_policies.csv"
FACTORS = ["age_group", "region", "use"]


def make_policies() -> pd.DataFrame:
    """The simulated motor portfolio written to tests/data/motor_policies.csv (seed 20270101)."""
    rng = np.random.default_rng(20270101)
    n = 5000
    age = rng.choice(["under_25", "25_39", "40_59", "60_plus"], size=n, p=[0.15, 0.35, 0.35, 0.15])
    region = rng.choice(["urban", "suburban", "rural"], size=n, p=[0.4, 0.35, 0.25])
    use = rng.choice(["private", "business"], size=n, p=[0.8, 0.2])
    exposure = np.round(rng.uniform(0.2, 1.0, size=n), 3)
    f_age = {"under_25": 1.8, "25_39": 1.0, "40_59": 0.85, "60_plus": 1.1}
    f_reg = {"urban": 1.3, "suburban": 1.0, "rural": 0.8}
    f_use = {"private": 1.0, "business": 1.25}
    s_age = {"under_25": 1.2, "25_39": 1.0, "40_59": 0.95, "60_plus": 1.05}
    s_reg = {"urban": 1.15, "suburban": 1.0, "rural": 0.9}
    s_use = {"private": 1.0, "business": 1.1}
    lam = 0.15 * np.array([f_age[a] * f_reg[r] * f_use[u] for a, r, u in zip(age, region, use, strict=True)])
    claims = rng.poisson(exposure * lam)
    mu = 2500 * np.array([s_age[a] * s_reg[r] * s_use[u] for a, r, u in zip(age, region, use, strict=True)])
    amount = np.where(claims > 0, rng.gamma(2.0 * np.maximum(claims, 1), mu / 2.0), 0.0)
    return pd.DataFrame(
        {
            "policy_id": np.arange(1, n + 1),
            "age_group": age,
            "region": region,
            "use": use,
            "exposure": exposure,
            "claims": claims,
            "amount": np.round(amount, 2),
        }
    )


@pytest.fixture(scope="module")
def policies() -> pd.DataFrame:
    return pd.read_csv(DATA)


def test_shipped_data_matches_generator(policies):
    fresh = make_policies()
    pd.testing.assert_frame_equal(policies, fresh, check_exact=False, rtol=1e-12)


# ---------------------------------------------------------------- pricing_glm vs R glm()

# R: glm(claims ~ age_group + region + use + offset(log(exposure)), family = poisson)
R_FREQ_COEF = [-1.571813767916413, -0.305608766739502, -0.228465146863561, 0.598884262659530,
               -0.493911717814148, -0.159368710586322, 0.308220938961104]  # fmt: skip
R_FREQ_SE = [0.1082325650691649, 0.1413836828910866, 0.1059578663762135, 0.1149996045914532,
             0.0933961538195938, 0.0958544826655409]  # fmt: skip
R_FREQ_LO = [0.595865268980510, 0.603160424716964, 1.478769999301790, 0.487089789088127, 0.710048637077251,
             1.127891099230532]  # fmt: skip
R_FREQ_HI = [0.910759112867934, 1.049844207765794, 2.240183684772676, 0.764512705357426, 1.023967089760046,
             1.642291089529933]  # fmt: skip
# R: glm(sev ~ ..., family = Gamma(link = "log"), weights = claims), rows with claims > 0
R_SEV_COEF = [7.919171510431763039, -0.037387289123549536, -0.000310400967635986, 0.172743603692704972,
              -0.299204562099554539, -0.125948012472646614, 0.058126472836576036]  # fmt: skip
R_SEV_SE = [0.0791439585369323, 0.1035561019103880, 0.0775098407989860, 0.0843568609959043, 0.0684008207267779,
            0.0702931992012834]  # fmt: skip
R_SEV_LO = [0.824888876022645, 0.816052464714703, 1.021045505040791, 0.628423503290946, 0.771042982758590,
            0.923443495891378]  # fmt: skip
# R: glm(pp ~ ..., family = statmod::tweedie(var.power = 1.5, link.power = 0), weights = exposure)
R_TW_COEF = [6.357161760386905, -0.347584045098677, -0.232293825898998, 0.760350655971039, -0.777513356240533,
             -0.297347428449767, 0.348970808956899]  # fmt: skip
R_TW_SE = [0.135507993098581, 0.175860281449397, 0.146988884317278, 0.145991669422933, 0.122666254317686,
           0.129175967080855]  # fmt: skip
R_TW_HI = [0.921278169004039, 1.118944681054580, 2.853206858926662, 0.611784647155228, 0.944663983374047,
           1.826042491387898]  # fmt: skip
R_TW17_COEF = [6.364894922082673, -0.351835934040808, -0.237182591094756, 0.751538270467405, -0.768747032955275,
               -0.303972988501689, 0.332970735775423]  # fmt: skip


def _nonbase(res):
    t = res.tables["relativities"]
    return t.loc[~t["base"]]


def test_frequency_matches_r(policies):
    res = pricing_glm(policies, FACTORS, "frequency")
    assert res.values["base_levels"] == {"age_group": "25_39", "region": "urban", "use": "private"}
    np.testing.assert_allclose(list(res.values["coefficients"].values()), R_FREQ_COEF, rtol=1e-8, atol=1e-10)
    nb = _nonbase(res)
    np.testing.assert_allclose(nb["se"], R_FREQ_SE, rtol=1e-6)
    np.testing.assert_allclose(nb["lower"], R_FREQ_LO, rtol=1e-6)
    np.testing.assert_allclose(nb["upper"], R_FREQ_HI, rtol=1e-6)
    np.testing.assert_allclose(nb["relativity"], np.exp(R_FREQ_COEF[1:]), rtol=1e-8)
    assert res.values["deviance"] == pytest.approx(2447.1227470256, rel=1e-9)
    assert res.values["null_deviance"] == pytest.approx(2541.65573249072, rel=1e-9)
    assert res.values["aic"] == pytest.approx(3555.43540650949, rel=1e-9)
    assert res.values["dispersion"] == 1.0
    assert res.values["base_value"] == pytest.approx(np.exp(R_FREQ_COEF[0]), rel=1e-8)
    assert res.values["n"] == 5000
    base_rows = res.tables["relativities"].loc[lambda t: t["base"]]
    assert (base_rows["relativity"] == 1).all()
    assert res.values["relativities"]["age_group"]["under_25"] == pytest.approx(
        np.exp(0.598884262659530), rel=1e-8
    )
    text = res.explain()
    assert "under_25 claim 1.82 times as often as the base group" in res.values["readings"]["en"][2]
    assert "82% more" in res.values["readings"]["en"][2]
    assert "offset" in text and "Rating GLM" in text and "AIC" in text
    assert "interval that includes 1" in text
    assert "frekuensi klaimnya 1.82 kali kelompok dasar" in res.values["readings"]["id"][2]
    idn = res.explain(language="id")
    assert "Relativitas" in idn and "eksposur" in idn.lower()
    assert "pricing_glm(..., kind='severity')" in res.text("next_step", "id")


def test_severity_matches_r(policies):
    res = pricing_glm(policies, FACTORS, kind="severity")
    np.testing.assert_allclose(list(res.values["coefficients"].values()), R_SEV_COEF, rtol=1e-7, atol=1e-9)
    nb = _nonbase(res)
    np.testing.assert_allclose(nb["se"], R_SEV_SE, rtol=1e-6)
    np.testing.assert_allclose(nb["lower"], R_SEV_LO, rtol=1e-6)
    assert res.values["deviance"] == pytest.approx(293.555058081892, rel=1e-9)
    assert res.values["null_deviance"] == pytest.approx(305.259347371913, rel=1e-9)
    assert res.values["aic"] == pytest.approx(10070.2493433612, rel=1e-9)  # R's Gamma()$aic
    assert res.values["dispersion"] == pytest.approx(0.535043433242114, rel=1e-6)
    assert res.values["n"] == 535
    assert "claims" in res.tables["relativities"].columns
    assert "cost" in res.text("verdict", "en") and "535 rows with claims" in res.text("meaning", "en")
    assert "biaya per klaimnya" in res.text("verdict", "id")
    assert "frequency" in res.text("next_step", "en")


def test_pure_premium_matches_r(policies):
    res = pricing_glm(policies, FACTORS, kind="pure_premium")
    np.testing.assert_allclose(list(res.values["coefficients"].values()), R_TW_COEF, rtol=1e-7, atol=1e-9)
    nb = _nonbase(res)
    np.testing.assert_allclose(nb["se"], R_TW_SE, rtol=1e-6)
    np.testing.assert_allclose(nb["upper"], R_TW_HI, rtol=1e-6)
    assert res.values["deviance"] == pytest.approx(352423.943833668, rel=1e-9)
    assert res.values["null_deviance"] == pytest.approx(371106.43050929, rel=1e-9)
    assert res.values["dispersion"] == pytest.approx(193.562196384904, rel=1e-6)
    assert res.values["aic"] is None  # not defined for Tweedie, as in R
    assert "AIC" not in res.numbers_line()
    assert "per unit of exposure" in res.text("meaning", "en")
    res17 = pricing_glm(policies, FACTORS, kind="pure_premium", var_power=1.7)
    np.testing.assert_allclose(list(res17.values["coefficients"].values()), R_TW17_COEF, rtol=1e-7, atol=1e-9)
    assert res17.values["var_power"] == 1.7
    assert "premi murni" in res17.explain(language="id")


@needs_mpl
def test_pricing_glm_base_choice_and_output_formats(policies):
    res = pricing_glm(policies, "region", base={"region": "rural"}, claims="claims", exposure="exposure")
    assert res.values["base_levels"] == {"region": "rural"}
    assert res.values["relativities"]["region"]["urban"] > 1
    d = res.to_dict()
    json.dumps(d)
    assert d["values"]["kind"] == "frequency"
    md = res.to_markdown()
    assert "| factor |" in md or "factor" in md
    assert "faktor" in res.to_markdown(language="id")
    html = res._repr_html_()
    assert "<table" in html and "Relativities" in html
    ax = res.plot()
    assert ax.get_xlabel().startswith("relativity")
    import matplotlib.pyplot as plt

    fig, ax2 = plt.subplots()
    assert res.plot(ax=ax2) is ax2
    if HAS_MPL:
        plt.close("all")


def test_pricing_glm_clear_effects_message_and_input_forms():
    rng = np.random.default_rng(1)
    n = 4000
    grp = rng.choice(["a", "b"], size=n)
    expo = np.ones(n)
    claims = rng.poisson(np.where(grp == "a", 0.1, 0.4))
    rows = [{"grp": g, "exposure": e, "klaim": c} for g, e, c in zip(grp, expo, claims, strict=True)]
    res = pricing_glm(rows, ["grp"])  # list of dicts, Indonesian claims column found by itself
    assert "clearly differs" in res.text("meaning", "en")
    assert "jelas berbeda" in res.text("meaning", "id")
    res2 = pricing_glm({"grp": list(grp), "exposure": list(expo), "claims": list(claims)}, "grp")
    assert res2.values["coefficients"] == pytest.approx(res.values["coefficients"])
    one = pricing_glm(pd.DataFrame({"g": ["x", "y"] * 20, "exposure": 1.0, "claims": [1, 0, 0, 1] * 10}), "g")
    assert "about the same" in one.values["readings"]["en"][0]


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"kind": "loss"}, ValueError, "kind must be"),
        ({"level": 0.2}, ValueError, "level must be between"),
        ({"level": "high"}, TypeError, "level must be a number"),
        ({"level": float("nan")}, ValueError, "finite"),
        ({"kind": "pure_premium", "var_power": 2.5}, ValueError, "var_power must be between 1 and 2"),
        ({"claims": "nope"}, ValueError, "no column called 'nope'"),
        ({"claims": 3}, TypeError, "must be a column name"),
        ({"base": "25_39"}, TypeError, "base must be a dictionary"),
        ({"base": {"colour": "red"}}, ValueError, "not rating factors"),
        ({"base": {"region": "moon"}}, ValueError, "is not a level of 'region'"),
    ],
)
def test_pricing_glm_argument_errors(policies, kwargs, error, match):
    with pytest.raises(error, match=match):
        pricing_glm(policies, FACTORS, **kwargs)


def test_pricing_glm_data_errors(policies):
    with pytest.raises(TypeError, match="needs a table"):
        pricing_glm(42, "region")
    with pytest.raises(ValueError, match="empty"):
        pricing_glm(pd.DataFrame(), "region")
    with pytest.raises(TypeError, match="rating_factors must be"):
        pricing_glm(policies, 5)
    with pytest.raises(ValueError, match="at least one rating factor"):
        pricing_glm(policies, [])
    with pytest.raises(ValueError, match="up to 10 rating factors"):
        pricing_glm(policies, [f"f{i}" for i in range(11)])
    with pytest.raises(TypeError, match="each rating factor must be a column name"):
        pricing_glm(policies, [1])
    with pytest.raises(ValueError, match="no column called 'colour'"):
        pricing_glm(policies, ["colour"])
    with pytest.raises(ValueError, match="listed twice"):
        pricing_glm(policies, ["region", "region"])
    df = policies.copy()
    df.loc[3, "region"] = None
    with pytest.raises(ValueError, match="missing in row"):
        pricing_glm(df, "region")
    df = policies.assign(pid=policies["policy_id"].astype(str))
    with pytest.raises(ValueError, match="Group a number column into bands"):
        pricing_glm(df, "pid")
    with pytest.raises(ValueError, match="only one level"):
        pricing_glm(policies.assign(k="same"), "k")
    with pytest.raises(ValueError, match="same information"):
        pricing_glm(policies.assign(copy=policies["use"]), ["use", "copy"])
    with pytest.raises(ValueError, match="could not find the exposure column"):
        pricing_glm(policies.drop(columns="exposure"), "region")
    with pytest.raises(ValueError, match="could not find the claims column"):
        pricing_glm(policies.drop(columns="claims"), "region", kind="severity")
    with pytest.raises(ValueError, match="could not find the amount column"):
        pricing_glm(policies.drop(columns="amount"), "region", kind="pure_premium")
    with pytest.raises(ValueError, match="whole numbers"):
        pricing_glm(policies.assign(claims=policies["claims"] + 0.5), "region")
    with pytest.raises(ValueError, match="must hold numbers"):
        pricing_glm(policies.assign(exposure="x"), "region")
    with pytest.raises(ValueError, match="must be above 0"):
        pricing_glm(policies.assign(exposure=0.0), "region")
    with pytest.raises(ValueError, match="0 or more"):
        pricing_glm(policies.assign(claims=-1), "region")
    with pytest.raises(ValueError, match="no row has a claim"):
        pricing_glm(policies.assign(claims=0), "region", kind="severity")
    with pytest.raises(ValueError, match="claim amount above 0"):
        pricing_glm(policies.assign(amount=0.0), "region", kind="severity")
    with pytest.raises(ValueError, match="every claim amount is 0"):
        pricing_glm(policies.assign(amount=0.0), "region", kind="pure_premium")
    with pytest.raises(ValueError, match="'region' = 'rural' has no claims"):
        pricing_glm(
            policies.assign(claims=np.where(policies["region"] == "rural", 0, policies["claims"])), "region"
        )
    tiny = pd.DataFrame({"g": ["a", "b"], "exposure": [1.0, 1.0], "claims": [1, 2]})
    with pytest.raises(ValueError, match="too few"):
        pricing_glm(tiny, "g")


def test_pricing_glm_row_cap(monkeypatch, policies):
    import plainmetrics.insurance_pricing as ip

    monkeypatch.setattr(ip, "MAX_ROWS", 10)
    with pytest.raises(ValueError, match="up to 10 rows"):
        pricing_glm(policies, "region")


# ---------------------------------------------------------------- rate_indication


def test_loss_ratio_method_werner_modlin_example():
    # Werner & Modlin, Basic Ratemaking, ch. 8 loss ratio example (numbers as used here): projected
    # ultimate loss & LAE ratio 65.0%, fixed expense ratio 6.5%, variable expense 25.0%, profit 5.0%.
    # By hand: (0.65 + 0.065) / (1 - 0.25 - 0.05) - 1 = 0.715 / 0.70 - 1 = 0.0214285714...
    res = rate_indication(1000.0, 650.0, fixed_expense_ratio=0.065, variable_expense_ratio=0.25, profit=0.05)
    assert res.values["indicated_change"] == pytest.approx(0.715 / 0.70 - 1, rel=1e-12)
    assert res.values["credibility_weighted_change"] == pytest.approx(0.0214285714285714, rel=1e-12)
    assert res.values["permissible_loss_ratio"] == pytest.approx(0.70)
    assert res.values["projected_loss_ratio"] == pytest.approx(0.65)
    assert "Raise rates by 2.1%" in res.text("verdict", "en")
    assert "Naikkan tarif sebesar 2.1%" in res.text("verdict", "id")
    assert "LAE (loss adjustment expense)" in res.text("meaning", "en")


def test_pure_premium_method_matches_loss_ratio_method():
    # Same example in pure premium form: pure premium 65.00, fixed expense 6.50 per exposure, current
    # average premium 100.00. By hand: (65 + 6.5) / 0.70 = 102.142857...; change = 2.142857%.
    res = rate_indication(
        10000.0,
        6500.0,
        method="pure_premium",
        exposures=100.0,
        fixed_expense_per_exposure=6.5,
        variable_expense_ratio=0.25,
        profit=0.05,
    )
    assert res.values["indicated_average_rate"] == pytest.approx(71.5 / 0.7, rel=1e-12)
    assert res.values["current_average_premium"] == pytest.approx(100.0)
    assert res.values["indicated_change"] == pytest.approx(0.0214285714285714, rel=1e-12)
    assert "pure premium is the expected claim cost" in res.text("meaning", "en")
    no_prem = rate_indication(
        None, 6500.0, method="pure_premium", exposures=100.0, fixed_expense_per_exposure=6.5,
        variable_expense_ratio=0.25, profit=0.05,
    )  # fmt: skip
    assert no_prem.values["indicated_change"] is None
    assert no_prem.values["indicated_average_rate"] == pytest.approx(102.142857142857, rel=1e-12)
    assert "per exposure" in no_prem.text("verdict", "en") and "per eksposur" in no_prem.text("verdict", "id")


def test_rate_indication_full_pipeline_by_hand():
    prem = np.array([1000.0, 1100.0, 1200.0])
    loss = np.array([600.0, 700.0, 650.0])
    dev = np.array([1.0, 1.05, 1.2])
    trend = np.array([1.1, 1.07, 1.05])
    res = rate_indication(
        prem,
        list(loss),
        development_factors=dev,
        loss_trend=trend,
        premium_trend=1.02,
        lae_factor=1.1,
        fixed_expense_ratio=0.06,
        variable_expense_ratio=0.2,
        profit=0.05,
        credibility=0.6,
        complement=0.02,
        years=[2023, 2024, 2025],
    )
    proj = loss * dev * 1.1 * trend
    lr = proj.sum() / (prem * 1.02).sum()
    ind = (lr + 0.06) / 0.75 - 1
    assert res.values["projected_loss_ratio"] == pytest.approx(lr, rel=1e-12)
    assert res.values["indicated_change"] == pytest.approx(ind, rel=1e-12)
    assert res.values["credibility_weighted_change"] == pytest.approx(0.6 * ind + 0.4 * 0.02, rel=1e-12)
    np.testing.assert_allclose(res.tables["years"]["projected_losses"], proj)
    assert list(res.tables["years"]["year"]) == ["2023", "2024", "2025"]
    assert "blended with the complement" in res.text("verdict", "en")
    assert "dicampur dengan pelengkap" in res.text("verdict", "id")
    # Weighted years: weighted average of the yearly loss ratios.
    w = rate_indication(prem, loss, year_weights=[1, 1, 2], variable_expense_ratio=0.25)
    lr_years = loss / prem
    assert w.values["projected_loss_ratio"] == pytest.approx(lr_years @ np.array([0.25, 0.25, 0.5]))
    # A rate decrease and a no-change answer.
    down = rate_indication(1000, 500, variable_expense_ratio=0.25, profit=0.05)
    assert "Lower rates by 28.6%" in down.text("verdict", "en") and "Turunkan" in down.text("verdict", "id")
    flat = rate_indication(1000, 700, variable_expense_ratio=0.25, profit=0.05)
    assert "Keep rates as they are" in flat.text("verdict", "en")
    pp = rate_indication(
        [5000, 6000], [3000, 3500], method="pure_premium", exposures=[50, 60], year_weights=[0.4, 0.6],
        credibility=0.5,
    )  # fmt: skip
    assert pp.values["projected_pure_premium"] == pytest.approx(0.4 * 60 + 0.6 * 3500 / 60)


@needs_mpl
def test_rate_indication_outputs():
    res = rate_indication([1000, 1200], [700, 900], variable_expense_ratio=0.2, profit=0.05)
    json.dumps(res.to_dict())
    assert "earned\\_premium" in res.to_markdown()
    assert "premi\\_diperoleh" in res.to_markdown(language="id")
    assert "<table" in res._repr_html_()
    assert "rasio kerugian" in res.explain(language="id")
    ax = res.plot()
    assert ax.get_ylabel() == "loss ratio"
    pp = rate_indication(None, [700, 900], method="pure_premium", exposures=[10, 12])
    assert pp.plot().get_ylabel() == "pure premium"
    import matplotlib.pyplot as plt

    _, ax2 = plt.subplots()
    assert res.plot(ax=ax2) is ax2

    if HAS_MPL:
        plt.close("all")


@pytest.mark.parametrize(
    ("args", "kwargs", "error", "match"),
    [
        ((1000, 600), {"method": "chain"}, ValueError, "method must be"),
        ((1000, -5), {}, ValueError, "cannot be negative"),
        ((1000, "600"), {}, TypeError, "losses must be a number"),
        ((1000, pd.DataFrame({"a": [1]})), {}, TypeError, "not a table"),
        ((1000, [[1, 2]]), {}, ValueError, "flat list"),
        ((1000, ["a"]), {}, TypeError, "losses must be a number or a list"),
        ((1000, [1.0, float("nan")]), {}, ValueError, "missing or infinite"),
        ((1000, list(range(101))), {}, ValueError, "at most 100"),
        (([1000, 1000, 1000], [600, 600]), {}, ValueError, "there are 2 years"),
        ((1000, 600), {"development_factors": 0}, ValueError, "must be above 0"),
        ((1000, 600), {"lae_factor": 0.5}, ValueError, "lae_factor must be between"),
        ((1000, 600), {"profit": True}, TypeError, "profit must be a number"),
        ((1000, 600), {"variable_expense_ratio": 0.6, "profit": 0.45}, ValueError, "must be below 1"),
        ((1000, 600), {"years": "2024"}, TypeError, "years must be a list"),
        ((1000, 600), {"years": [1, 2]}, ValueError, "2 labels"),
        ((1000, [600, 700]), {"year_weights": [1]}, ValueError, "one weight per year"),
        ((1000, [600, 700]), {"year_weights": [0, 0]}, ValueError, "not all 0"),
        ((0, 600), {}, ValueError, "earned_premium must be above 0"),
        ((None, 600), {}, ValueError, "needs earned_premium"),
        ((1000, 600), {"method": "pure_premium"}, ValueError, "needs exposures"),
        ((1000, 600), {"method": "pure_premium", "exposures": 0}, ValueError, "exposures must be above 0"),
        (
            (None, 600),
            {"method": "pure_premium", "exposures": 5, "credibility": 0.5},
            ValueError,
            "give earned",
        ),
        ((1000, 600), {"credibility": 1.5}, ValueError, "credibility must be between"),
    ],
)
def test_rate_indication_errors(args, kwargs, error, match):
    with pytest.raises(error, match=match):
        rate_indication(*args, **kwargs)


# ---------------------------------------------------------------- credibility vs actuar::cm()

HACHEMEISTER_RATIOS = np.array(
    [
        [1738, 1642, 1794, 2051, 2079, 2234, 2032, 2035, 2115, 2262, 2267, 2517],
        [1364, 1408, 1597, 1444, 1342, 1675, 1470, 1448, 1464, 1831, 1612, 1471],
        [1759, 1685, 1479, 1763, 1674, 2103, 1502, 1622, 1828, 2155, 2233, 2059],
        [1223, 1146, 1010, 1257, 1426, 1532, 1953, 1123, 1343, 1243, 1762, 1306],
        [1456, 1499, 1609, 1741, 1482, 1572, 1606, 1735, 1607, 1573, 1613, 1690],
    ],
    dtype=float,
)
HACHEMEISTER_WEIGHTS = np.array(
    [
        [7861, 9251, 8706, 8575, 7917, 8263, 9456, 8003, 7365, 7832, 7849, 9077],
        [1622, 1742, 1523, 1515, 1622, 1602, 1964, 1515, 1527, 1748, 1654, 1861],
        [1147, 1357, 1329, 1204, 998, 1077, 1277, 1218, 896, 1003, 1108, 1121],
        [407, 396, 348, 341, 315, 328, 352, 331, 287, 384, 321, 342],
        [2902, 3172, 3046, 3068, 2693, 2910, 3275, 2697, 2663, 3017, 3242, 3425],
    ],
    dtype=float,
)
# actuar 3.3.4: cm(~state, hachemeister, ratios = ratio.1:ratio.12, weights = weight.1:weight.12)
R_BS_PREMIUM = [2055.16535006492, 1523.70627801246, 1793.44360368128, 1442.96654901600, 1603.28540446174]
R_BS_Z = [0.984740401933337, 0.927635217974918, 0.898475355206511, 0.727909209400669, 0.958791149399359]
R_BS_MEANS = [2060.92139184264, 1511.22412666499, 1805.84273753185, 1352.97591522158, 1599.82860703406]
# ... with method = "iterative"
R_BSI_PREMIUM = [2053.06255348052, 1528.63464793239, 1789.94176815151, 1467.97725574607, 1604.85862321033]
R_BSI_Z = [0.978875590833175, 0.902006874231149, 0.864033579471384, 0.657651630683398, 0.943525074725490]
# cm(~state, hachemeister, ratios = ratio.1:ratio.12) (Buhlmann, no weights)
R_BU_PREMIUM = [2044.04099261019, 1518.58774379501, 1814.23433077897, 1375.98732898101, 1602.23293716815]


def _hachemeister_wide() -> pd.DataFrame:
    df = pd.DataFrame(HACHEMEISTER_RATIOS, columns=[f"ratio.{j}" for j in range(1, 13)])
    for j in range(12):
        df[f"weight.{j + 1}"] = HACHEMEISTER_WEIGHTS[:, j]
    df.insert(0, "state", [1, 2, 3, 4, 5])
    return df


def test_buhlmann_straub_matches_actuar_hachemeister():
    wide = _hachemeister_wide()
    res = credibility(
        wide,
        "buhlmann_straub",
        ratios=[f"ratio.{j}" for j in range(1, 13)],
        weights=[f"weight.{j}" for j in range(1, 13)],
    )
    np.testing.assert_allclose(res.values["credibility_premium"], R_BS_PREMIUM, rtol=1e-12)
    np.testing.assert_allclose(res.values["credibility_factor"], R_BS_Z, rtol=1e-12)
    np.testing.assert_allclose(res.values["individual_mean"], R_BS_MEANS, rtol=1e-12)
    assert res.values["collective_mean"] == pytest.approx(1683.71343704728, rel=1e-12)
    assert res.values["between_variance"] == pytest.approx(89638.7262327551, rel=1e-10)
    assert res.values["within_variance"] == pytest.approx(139120025.925285, rel=1e-12)
    np.testing.assert_allclose(res.values["weights"], [100155, 19895, 13735, 4152, 36110])
    assert res.values["groups"] == ["1", "2", "3", "4", "5"]
    assert res.values["k"] == pytest.approx(139120025.925285 / 89638.7262327551, rel=1e-10)
    text = res.explain()
    assert "Buhlmann-Straub" in text and "0.728 (group 4)" in text and "weight (for example exposure)" in text
    assert "Kredibilitas Buhlmann-Straub" in res.explain(language="id")
    # Long format gives the same answer.
    long = pd.DataFrame(
        {
            "state": np.repeat([1, 2, 3, 4, 5], 12),
            "ratio": HACHEMEISTER_RATIOS.ravel(),
            "exposure": HACHEMEISTER_WEIGHTS.ravel(),
        }
    )
    res_long = credibility(long, method="buhlmann_straub")
    np.testing.assert_allclose(res_long.values["credibility_premium"], R_BS_PREMIUM, rtol=1e-12)
    # And so does a pair of arrays.
    res_arr = credibility(HACHEMEISTER_RATIOS, "buhlmann_straub", weights=HACHEMEISTER_WEIGHTS)
    np.testing.assert_allclose(res_arr.values["credibility_factor"], R_BS_Z, rtol=1e-12)


def test_buhlmann_straub_iterative_matches_actuar():
    res = credibility(
        HACHEMEISTER_RATIOS, "buhlmann_straub", weights=HACHEMEISTER_WEIGHTS, estimator="iterative"
    )
    np.testing.assert_allclose(res.values["credibility_premium"], R_BSI_PREMIUM, rtol=1e-9)
    np.testing.assert_allclose(res.values["credibility_factor"], R_BSI_Z, rtol=1e-9)
    assert res.values["between_variance"] == pytest.approx(64366.5071592268, rel=1e-9)
    assert res.values["estimator"] == "iterative" and res.values["iterations"] > 1
    # Equal weights: actuar keeps the unbiased estimator, and so do we.
    same = credibility(
        HACHEMEISTER_RATIOS, "buhlmann_straub", weights=np.ones((5, 12)), estimator="iterative"
    )
    assert same.values["iterations"] == 0
    assert same.values["between_variance"] == pytest.approx(72310.0246212122, rel=1e-10)


def test_buhlmann_matches_actuar_and_hand_example():
    res = credibility(HACHEMEISTER_RATIOS)
    np.testing.assert_allclose(res.values["credibility_premium"], R_BU_PREMIUM, rtol=1e-12)
    np.testing.assert_allclose(res.values["credibility_factor"], 0.949614305087673, rtol=1e-12)
    assert res.values["collective_mean"] == pytest.approx(1671.01666666667, rel=1e-12)
    assert res.values["between_variance"] == pytest.approx(72310.0246212122, rel=1e-12)
    assert res.values["within_variance"] == pytest.approx(46040.4712121212, rel=1e-12)
    assert "number of years" in res.text("meaning", "en")
    # 3 groups x 4 years. By hand: means 4, 5, 8; overall 17/3; s^2 = 2/3 (each group's variance);
    # a = var(means) - s^2 / 4 = 13/3 - 1/6 = 25/6; Z = 4 / (4 + (2/3) / (25/6)) = 25/26.
    # actuar's cm() gives the same (collective 5.6667, a 4.1667, s2 0.6667, Z 0.961538).
    small = pd.DataFrame(
        {"group": ["A", "B", "C"], "y1": [3, 5, 8], "y2": [5, 4, 9], "y3": [4, 6, 7], "y4": [4, 5, 8]}
    )
    sm = credibility(small, ratios=["y1", "y2", "y3", "y4"])
    assert sm.values["groups"] == ["A", "B", "C"]
    assert sm.values["within_variance"] == pytest.approx(2 / 3)
    assert sm.values["between_variance"] == pytest.approx(25 / 6)
    np.testing.assert_allclose(sm.values["credibility_factor"], 25 / 26)
    np.testing.assert_allclose(
        sm.values["credibility_premium"], [4.06410256410256, 5.02564102564103, 7.91025641025641]
    )
    long = pd.DataFrame(
        {
            "kelompok": np.repeat(["A", "B", "C"], 4),
            "nilai": small[["y1", "y2", "y3", "y4"]].to_numpy().ravel(),
        }
    )
    assert credibility(long).values["collective_mean"] == pytest.approx(17 / 3)


def test_buhlmann_negative_between_variance_and_missing_values():
    flat = np.array([[5, 6, 4], [6, 4, 5], [4, 5, 6]], dtype=float)
    res = credibility(flat)
    # actuar: a = -0.3333, Z = 0, premiums 5 5 5
    assert res.values["between_variance"] == pytest.approx(-1 / 3)
    np.testing.assert_allclose(res.values["credibility_factor"], 0.0)
    np.testing.assert_allclose(res.values["credibility_premium"], 5.0)
    assert res.problem is True
    assert "do not differ more than chance" in res.text("verdict", "en")
    assert "kebetulan" in res.text("verdict", "id") and "naik-turun" in res.text("meaning", "id")
    # Iterative estimator with a negative start: a = 0 (actuar does the same), weighted mean as collective.
    w = np.array([[1, 2, 3], [2, 2, 2], [3, 1, 1]], dtype=float)
    it = credibility(flat, "buhlmann_straub", weights=w, estimator="iterative")
    assert it.values["between_variance"] == 0.0
    # actuar: cm(~group, flw, ratios = y1:y3, weights = w1:w3, method = "iterative")
    assert it.values["collective_mean"] == pytest.approx(4.82352941176471, rel=1e-12)
    assert it.values["within_variance"] == pytest.approx(2.00555555555556, rel=1e-12)
    # Unbalanced data: a missing ratio with a missing weight is skipped, as in actuar.
    r = HACHEMEISTER_RATIOS.copy()
    w = HACHEMEISTER_WEIGHTS.copy()
    r[0, 0] = np.nan
    w[0, 0] = np.nan
    res2 = credibility(r, "buhlmann_straub", weights=w)
    assert res2.tables["groups"]["periods"].tolist() == [11, 12, 12, 12, 12]


@needs_mpl
def test_credibility_outputs():
    res = credibility(HACHEMEISTER_RATIOS, "buhlmann_straub", weights=HACHEMEISTER_WEIGHTS)
    json.dumps(res.to_dict())
    assert "credibility\\_premium" in res.to_markdown()
    assert "premi\\_kredibilitas" in res.to_markdown(language="id")
    assert "<table" in res._repr_html_()
    ax = res.plot()
    assert ax.get_title() == "Buhlmann-Straub credibility"
    import matplotlib.pyplot as plt

    _, ax2 = plt.subplots()
    assert res.plot(ax=ax2) is ax2

    if HAS_MPL:
        plt.close("all")


@pytest.mark.parametrize(
    ("data", "kwargs", "error", "match"),
    [
        (HACHEMEISTER_RATIOS, {"method": "bayes"}, ValueError, "method must be"),
        (HACHEMEISTER_RATIOS, {"estimator": "ml"}, ValueError, "estimator must be"),
        (
            HACHEMEISTER_RATIOS,
            {"weights": HACHEMEISTER_WEIGHTS},
            ValueError,
            "plain Buhlmann uses no weights",
        ),
        (np.ones(5), {}, ValueError, "must be 2-D"),
        (
            HACHEMEISTER_RATIOS,
            {"method": "buhlmann_straub", "weights": np.ones((2, 2))},
            ValueError,
            "same shape",
        ),
        (HACHEMEISTER_RATIOS, {"method": "buhlmann_straub"}, ValueError, "needs weights"),
        (HACHEMEISTER_RATIOS[:1], {}, ValueError, "at least 2 groups"),
        (HACHEMEISTER_RATIOS[:, :1], {}, ValueError, "two or more periods"),
        (
            HACHEMEISTER_RATIOS,
            {"method": "buhlmann_straub", "weights": -HACHEMEISTER_WEIGHTS},
            ValueError,
            "0 or more",
        ),
        (
            HACHEMEISTER_RATIOS,
            {"method": "buhlmann_straub", "weights": np.vstack([np.zeros(12), HACHEMEISTER_WEIGHTS[1:]])},
            ValueError,
            "some weight above 0",
        ),
        (
            np.where(np.eye(5, 12) > 0, np.nan, HACHEMEISTER_RATIOS),
            {"method": "buhlmann_straub", "weights": HACHEMEISTER_WEIGHTS},
            ValueError,
            "a ratio is missing",
        ),
        ("data", {}, TypeError, "needs a table"),
    ],
)
def test_credibility_errors(data, kwargs, error, match):
    with pytest.raises(error, match=match):
        credibility(data, **kwargs)


def test_credibility_table_errors(monkeypatch):
    wide = _hachemeister_wide()
    with pytest.raises(TypeError, match="ratios must be a list"):
        credibility(wide, ratios="ratio.1")
    with pytest.raises(TypeError, match="weights must be a list of column names"):
        credibility(wide, "buhlmann_straub", ratios=["ratio.1", "ratio.2"], weights="weight.1")
    with pytest.raises(ValueError, match="needs weights="):
        credibility(wide, "buhlmann_straub", ratios=["ratio.1", "ratio.2"])
    with pytest.raises(ValueError, match="no column called 'ratio.99'"):
        credibility(wide, ratios=["ratio.1", "ratio.99"])
    with pytest.raises(ValueError, match="one weight column for each"):
        credibility(wide, "buhlmann_straub", ratios=["ratio.1", "ratio.2"], weights=["weight.1"])
    long = pd.DataFrame({"group": ["a", "a", "b", "b"], "value": [1.0, 2.0, 3.0, None]})
    with pytest.raises(ValueError, match="must hold numbers in every row"):
        credibility(long)
    with pytest.raises(ValueError, match="could not find the group column"):
        credibility(pd.DataFrame({"x": [1, 2], "value": [1, 2]}))
    with pytest.raises(ValueError, match="could not find the weight column"):
        credibility(pd.DataFrame({"group": ["a", "a", "b", "b"], "value": [1, 2, 3, 4]}), "buhlmann_straub")
    inf = HACHEMEISTER_RATIOS.copy()
    inf[0, 0] = np.inf
    with pytest.raises(ValueError, match="values must be numbers"):
        credibility(inf)
    import plainmetrics.insurance_pricing as ip

    monkeypatch.setattr(ip, "MAX_PERIODS", 5)
    with pytest.raises(ValueError, match="periods per group"):
        credibility(HACHEMEISTER_RATIOS)


# ---------------------------------------------------------------- limited fluctuation


def test_limited_fluctuation_standard_1082():
    # qnorm(0.95) = 1.64485362695147; (z / 0.05)^2 = 1082.21738163816 (R); textbooks: 1,082 claims.
    res = credibility(1082, method="limited_fluctuation")
    assert res.values["z"] == pytest.approx(1.64485362695147, rel=1e-12)
    assert res.values["full_standard"] == pytest.approx(1082.21738163816, rel=1e-12)
    assert res.values["full_standard_rounded"] == 1082
    assert res.values["credibility_factor"] == pytest.approx(np.sqrt(1082 / 1082.21738163816))
    assert "1,082 claims" in res.text("verdict", "en") and "1,082 klaim" in res.text("verdict", "id")
    p95 = credibility(400, method="limited_fluctuation", p=0.95)
    assert p95.values["full_standard"] == pytest.approx(1536.58352827765, rel=1e-12)
    sev = credibility(2000, method="limited_fluctuation", target="severity", cv=2)
    assert sev.values["full_standard"] == pytest.approx(4328.86952655266, rel=1e-12)
    pure = credibility(6000, method="limited_fluctuation", target="pure_premium", cv=2)
    assert pure.values["full_standard"] == pytest.approx(5411.08690819082, rel=1e-12)
    assert pure.values["credibility_factor"] == 1.0
    assert "(1 + CV^2)" in pure.text("checks", "en")


@needs_mpl
def test_limited_fluctuation_groups_and_blend():
    res = credibility(
        {"A": 500, "B": 2000, "C": 100},
        method="limited_fluctuation",
        observed=[0.7, 0.6, 0.9],
        complement=0.65,
    )
    n_full = 1082.21738163816
    z = np.minimum(1, np.sqrt(np.array([500, 2000, 100]) / n_full))
    np.testing.assert_allclose(res.values["credibility_factor"], z, rtol=1e-12)
    np.testing.assert_allclose(
        res.values["credibility_premium"], z * [0.7, 0.6, 0.9] + (1 - z) * 0.65, rtol=1e-12
    )
    assert "1 of 3 groups reaches it" in res.text("verdict", "en")
    assert "1 dari 3 kelompok" in res.text("verdict", "id")
    table = pd.DataFrame({"kelas": ["x", "y"], "claims": [300, 3000]})
    t = credibility(table, method="limited_fluctuation", group="kelas")
    assert t.tables["groups"]["group"].tolist() == ["x", "y"]
    assert "1 of 2 groups reaches it" in t.text("verdict", "en")
    none = credibility([10, 20], method="limited_fluctuation")
    assert "0 of 2 groups reach it" in none.text("verdict", "en")
    s = credibility(
        pd.Series([10, 2000], index=["p", "q"]), method="limited_fluctuation", observed=1, complement=2
    )
    assert s.tables["groups"]["group"].tolist() == ["p", "q"]
    assert credibility([0, 4000], method="limited_fluctuation").tables["groups"]["group"].tolist() == [
        "1",
        "2",
    ]
    one = credibility(100, method="limited_fluctuation", observed=10, complement=20)
    assert one.values["credibility_premium"] == pytest.approx(
        10 * np.sqrt(100 / n_full) + 20 * (1 - np.sqrt(100 / n_full))
    )
    json.dumps(res.to_dict())
    assert "faktor\\_kredibilitas" in res.to_markdown(language="id")
    assert "<table" in res._repr_html_()
    assert res.plot().get_ylabel() == "credibility factor Z"
    assert "fluktuasi terbatas" in res.explain(language="id")
    import matplotlib.pyplot as plt

    if HAS_MPL:
        plt.close("all")


@pytest.mark.parametrize(
    ("data", "kwargs", "error", "match"),
    [
        (100, {"target": "loss"}, ValueError, "target must be"),
        (100, {"target": "severity"}, ValueError, "needs cv"),
        (100, {"p": 1.2}, ValueError, "p must be between"),
        (100, {"k": 0}, ValueError, "k must be between"),
        (100, {"observed": 1}, ValueError, "give both observed and complement"),
        (100, {"observed": [1, 2], "complement": 1}, ValueError, "one number per group"),
        (100, {"observed": "x", "complement": 1}, ValueError, "one number per group"),
        ("many", {}, TypeError, "give the number of claims"),
        (None, {}, TypeError, "give the number of claims"),
        (["a"], {}, TypeError, "must be numbers"),
        ({"a": "x"}, {}, TypeError, "must be numbers"),
        ([], {}, ValueError, "between 1 and"),
        ([-5], {}, ValueError, "0 or more"),
        (pd.DataFrame({"claims": [1, -2]}), {}, ValueError, "0 or more"),
    ],
)
def test_limited_fluctuation_errors(data, kwargs, error, match):
    with pytest.raises(error, match=match):
        credibility(data, method="limited_fluctuation", **kwargs)


def test_docstring_examples_run():
    import doctest

    import plainmetrics.insurance_pricing as ip

    failures, _ = doctest.testmod(ip, verbose=False)
    assert failures == 0


def test_docs_example_matches_actuar():
    # actuar: cm(~group, dx, ratios = v1:v4, weights = w1:w4) and cm(~group, dx, ratios = v1:v4)
    long = pd.DataFrame(
        {
            "group": ["A"] * 4 + ["B"] * 4 + ["C"] * 4,
            "value": [0.62, 0.70, 0.66, 0.74, 0.55, 0.52, 0.60, 0.57, 0.81, 0.95, 0.70, 0.88],
            "weight": [120, 130, 125, 140, 900, 950, 980, 1000, 40, 35, 45, 50],
        }
    )
    bs = credibility(long, method="buhlmann_straub")
    assert bs.values["collective_mean"] == pytest.approx(0.680723050747919, rel=1e-12)
    np.testing.assert_allclose(
        bs.values["credibility_factor"], [0.915943358027358, 0.987810510535242, 0.782465978093025], rtol=1e-12
    )
    np.testing.assert_allclose(
        bs.values["credibility_premium"],
        [0.682372867247818, 0.562038963092367, 0.797757321903572],
        rtol=1e-12,
    )
    bu = credibility(long.drop(columns="weight"))
    np.testing.assert_allclose(bu.values["credibility_factor"], 0.933508695016805, rtol=1e-12)
    np.testing.assert_allclose(
        bu.values["credibility_premium"],
        [0.680775731891471, 0.568754688489454, 0.825469579619075],
        rtol=1e-12,
    )
    assert "Every group gets the same credibility Z = 0.934" in bu.text("verdict", "en")
    assert "kredibilitas yang sama" in bu.text("verdict", "id")


def test_more_input_checks(policies):
    rows = HACHEMEISTER_RATIOS.tolist()
    res = credibility(rows)  # a list of rows works like an array
    np.testing.assert_allclose(res.values["credibility_premium"], R_BU_PREMIUM, rtol=1e-12)
    with pytest.raises(ValueError, match="same number of years"):
        credibility([[1, 2], [3]])
    with pytest.raises(TypeError, match="must hold numbers"):
        credibility(np.array([["a", "b"], ["c", "d"]]))
    with pytest.raises(TypeError, match="weights must be numbers"):
        credibility(HACHEMEISTER_RATIOS, "buhlmann_straub", weights=[["x"] * 12] * 5)
    with pytest.raises(ValueError, match="one number per group"):
        credibility([10, 20], method="limited_fluctuation", observed=["a", "b"], complement=1)
    with pytest.raises(ValueError, match="no claims at all"):
        pricing_glm(policies.assign(claims=0), "region")
