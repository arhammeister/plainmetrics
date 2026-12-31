"""Collinearity diagnostics added in 0.4.0, each checked against R.

Reference numbers come from tests/reference/collinearity.R (R 4.3.3 with car
and psych; Belsley's diagnostics written out in base R as perturb::colldiag).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
import statsmodels.formula.api as smf

import plainmetrics as pm

REF = Path(__file__).parent / "reference"
MTCARS = pd.read_csv(REF / "mtcars.csv", index_col=0)
LONGLEY = pd.read_csv(REF / "longley.csv")

# fmt: off
R = {
    "mtcars": {
        "vif": [7.98543902499801, 5.16675830821573, 6.91694157126436, 3.13311910933709],
        "eigen": [4.72148718662197, 0.216562202719997, 0.0504168366595818, 0.0101047570737788, 0.00142901692467966],
        "ci": [1, 4.66926021581242, 9.67724221383216, 21.616056613036, 57.4805243878699],
        "last_pi": [0.969796789878948, 0.0639145711175369, 0.518874830681589, 0.259809415729217, 0.992540305567622],
        "chisq": 106.750427697046, "p": 9.75793626821059e-21, "df": 6, "det": 0.0246660623973254,
        "partial": [0.21767016397209, 0.796346278643164, -0.287690594762793, 0.281016110589109,
                 -0.685812329351973, 0.547358390149381],
        "aux": [0.874772069905042, 0.806455045824403, 0.855427432818807, 0.680829242329194],
        "r2": 0.835144275476671, "theil": 0.736783405829205,
    },
    "longley": {
        "vif": [135.532438279985, 1788.51348271794, 33.6188905960496, 3.58893019344532, 399.151022312593,
             758.980597406793],
        "eigen": [6.86139276815435, 0.0821025036126426, 0.045680784457885, 0.0106884656761888,
               0.000129228130384125, 6.24630470795621e-06, 3.66384635036723e-09],
        "ci": [1, 9.14172051987046, 12.2557350492715, 25.336607098623, 230.423946001875, 1048.0802980036,
            43275.0435871798],
        "last_pi": [0.999850300858573, 0.0383314109553319, 0.654627953365335, 0.68925676873165, 0.302045375557209,
                 0.159727348617995, 0.999839123382137],
        "chisq": 218.55590802426, "p": 3.51469110035537e-38, "df": 15, "det": 1.57961548624813e-08,
        "partial": [0.64941859570529, 0.554999908785298, 0.348814762498753, -0.659178411533773, -0.186284535543873,
                 -0.945607367806206, -0.468604956185403, 0.833205755084787, 0.801680873328717,
                 -0.618565601960537, 0.758256320552882, 0.824101295509433, 0.18891449301263,
                 0.549367228274304, -0.388159901528423],
        "aux": [0.992621692543197, 0.999440876454294, 0.97025481857758, 0.721365435910038, 0.997494682603577,
             0.998682443262164],
        "r2": 0.995479004577296, "theil": 0.966486679170807,
    },
}
# car::vif(lm(mpg ~ disp + hp + wt + factor(cyl) + factor(gear), mtcars))
GVIF = {
    "disp": (14.73095062788633, 1, 3.83809205568162),
    "hp": (7.47193103693296, 1, 2.73348331564928),
    "wt": (6.73821825127219, 1, 2.59580782248459),
    "C(cyl)": (11.46939576970816, 2, 1.84028520557913),
    "C(gear)": (6.47581419408377, 2, 1.59523105208208),
}
# fmt: on


def fitted(name):
    if name == "mtcars":
        df, y, xs = MTCARS, "mpg", ["disp", "hp", "wt", "qsec"]
    else:
        df, y, xs = LONGLEY, "Employed", list(LONGLEY.columns[:6])
    return sm.OLS(df[y], sm.add_constant(df[xs])).fit(), df[xs]


def approx(values, rel=1e-9):
    return pytest.approx(values, rel=rel, abs=1e-14)


@pytest.mark.parametrize("name", list(R))
def test_tolerance_matches_car(name):
    m, X = fitted(name)
    res = pm.tolerance(m)
    tol = [res.details["tolerance"][c] for c in X.columns]
    assert tol == approx([1 / v for v in R[name]["vif"]])
    assert pm.tolerance(X).details["tolerance"] == res.details["tolerance"]  # a DataFrame works too


@pytest.mark.parametrize("name", list(R))
def test_condition_indices_match_colldiag(name):
    m, _ = fitted(name)
    res = pm.condition_index(m)
    assert res.details["eigenvalues"] == approx(R[name]["eigen"], rel=1e-7)
    assert res.details["condition_indices"] == approx(R[name]["ci"], rel=1e-7)
    assert list(res.details["proportions"][-1].values()) == approx(R[name]["last_pi"], rel=1e-7)
    assert res.statistic == approx(R[name]["ci"][-1], rel=1e-7)  # base R: kappa(X, exact = TRUE)
    for dim in res.details["proportions"]:
        assert all(0 <= v <= 1 for v in dim.values())
    assert res.problem is True


@pytest.mark.parametrize("name", list(R))
def test_farrar_glauber_matches_bartlett_and_partial_correlations(name):
    m, X = fitted(name)
    res = pm.farrar_glauber(m)
    r = R[name]
    assert res.statistic == approx(r["chisq"]) and res.p_value == approx(r["p"])
    assert res.details["df"] == r["df"] and res.details["determinant"] == approx(r["det"], rel=1e-7)
    partial = [v["partial_r"] for v in res.details["t_tests"].values()]
    assert partial == approx(r["partial"], rel=1e-7)
    n, k = X.shape
    for c, vif in zip(X.columns, r["vif"], strict=False):
        assert res.details["f_tests"][c]["F"] == approx((vif - 1) * (n - k) / (k - 1), rel=1e-8)
    first = next(iter(res.details["t_tests"].values()))
    assert first["t"] == approx(first["partial_r"] * np.sqrt(n - k) / np.sqrt(1 - first["partial_r"] ** 2))


@pytest.mark.parametrize("name", list(R))
def test_klein_and_theil_match_r(name):
    m, X = fitted(name)
    res = pm.klein(m)
    assert [res.details["aux_r_squared"][c] for c in X.columns] == approx(R[name]["aux"], rel=1e-8)
    assert res.details["r_squared"] == approx(R[name]["r2"])
    assert pm.collinearity_indicators(m)["theil"] == approx(R[name]["theil"], rel=1e-8)


def test_gvif_matches_car():
    m = smf.ols("mpg ~ disp + hp + wt + C(cyl) + C(gear)", MTCARS).fit()
    res = pm.gvif(m)
    for term, (g, df, adj) in GVIF.items():
        got = res.details["gvif"][term]
        assert (got["GVIF"], got["df"], got["GVIF^(1/(2*df))"]) == (approx(g), df, approx(adj))
    assert res.problem is True and "disp" in res.verdict


def test_indicators_by_definition():
    m, X = fitted("mtcars")
    ind = pm.collinearity_indicators(m)
    r = np.corrcoef(X.to_numpy(), rowvar=False)
    assert ind["determinant"] == approx(np.linalg.det(r))
    assert ind["sum_inverse_eigenvalues"] == approx(sum(R["mtcars"]["vif"]))
    off = r[~np.eye(4, dtype=bool)]
    assert ind["red"] == approx(np.sqrt(np.mean(off**2)))
    assert list(ind["leamer"].values()) == approx([np.sqrt(1 / v) for v in R["mtcars"]["vif"]])
    assert "theil" not in pm.collinearity_indicators(X)


def test_collinearity_report_on_a_formula_model():
    m = smf.ols("mpg ~ disp + hp + wt + C(cyl) + C(gear)", MTCARS).fit()
    rep = pm.collinearity(m)
    assert [r.key for r in rep.results] == [
        "vif",
        "tolerance",
        "condition_index",
        "farrar_glauber",
        "klein",
        "gvif",
    ]
    assert rep.notes[0].startswith("Overall: 4 of the size checks")
    assert rep.notes[-1].startswith("Overall indicators")
    text = " ".join(rep.summary(language="id").split())
    assert "Pemeriksaan kolinearitas (32 baris, 7 prediktor)" in text
    assert "Indikator keseluruhan" in text and "ukuran Theil" in text
    assert "Pasangan terdekat" in text


def test_collinearity_report_calm_and_mild_cases():
    rng = np.random.default_rng(3)
    calm = pd.DataFrame(rng.normal(size=(300, 3)), columns=["a", "b", "c"])
    rep = pm.collinearity(calm)
    assert rep.notes[0] == "Overall: no check finds worrying overlap between predictors."
    assert [r.key for r in rep.results] == ["vif", "tolerance", "condition_index", "farrar_glauber"]
    assert all(r.problem is False for r in rep.results)
    assert "tidak ada pemeriksaan yang menemukan" in " ".join(rep.summary(language="id").split())
    mild = calm.assign(b=calm.a + rng.normal(scale=1.5, size=300))
    rep = pm.collinearity(mild)
    assert rep.notes[0].startswith("Overall: the predictors are linked, but not strongly")
    assert "tidak cukup kuat" in " ".join(rep.summary(language="id").split())
    assert "Theil" not in rep.notes[-1]


def test_watch_levels_and_texts():
    rng = np.random.default_rng(8)
    a = rng.normal(size=400)
    X = pd.DataFrame({"a": a, "b": a + rng.normal(scale=0.45, size=400), "c": rng.normal(size=400)})
    tol = pm.tolerance(X)
    assert tol.outcome == "watch" and "worth a look" in tol.verdict
    assert "perlu diperhatikan" in tol.text("verdict", "id")
    ci = pm.condition_index(X.assign(c=X.c + 8))
    assert ci.outcome == "watch" and ci.problem is False
    assert "condition number" in ci.text("verdict", "id")
    ok = pm.condition_index(pd.DataFrame(rng.normal(size=(200, 2)), columns=["u", "v"]))
    assert ok.outcome == "ok" and "No hidden overlap" in ok.verdict
    assert ok.text("verdict", "id").startswith("Tidak ada tumpang tindih tersembunyi")
    assert (
        pm.condition_index(fitted("mtcars")[0])
        .text("verdict", "id")
        .startswith("Tumpang tindih tersembunyi yang kuat")
    )
    d = X.assign(g=rng.choice(list("pqr"), 400), y=2 * X.c + rng.normal(size=400))
    g = pm.gvif(smf.ols("y ~ a + b + c + C(g)", d).fit())
    assert g.outcome == "watch" and g.text("verdict", "id").startswith("Ada tumpang tindih")
    g2 = pm.gvif(smf.ols("y ~ c + C(g)", d).fit())
    assert g2.outcome == "ok" and "GVIF tersesuaikan tertinggi" in g2.text("verdict", "id")
    k = pm.klein(smf.ols("y ~ c + C(g)", d).fit())
    assert k.problem is False and k.text("verdict", "id").startswith("Tidak ada prediktor")
    fg = pm.farrar_glauber(pd.DataFrame(rng.normal(size=(100, 3))))
    assert fg.problem is False and "Tidak ada tanda jelas" in fg.text("verdict", "id")


def test_bad_inputs_get_clear_messages():
    rng = np.random.default_rng(2)
    x = rng.normal(size=50)
    with pytest.raises(ValueError, match="at least two predictors"):
        pm.tolerance(pd.DataFrame({"a": x}))
    with pytest.raises(ValueError, match="more rows"):
        pm.farrar_glauber(pd.DataFrame(rng.normal(size=(4, 3))))
    exact = pd.DataFrame({"a": x, "b": 2 * x, "c": rng.normal(size=50)})
    assert pm.tolerance(exact).details["tolerance"]["a"] == 0.0
    for fn in (pm.condition_index, pm.farrar_glauber):
        with pytest.raises(ValueError, match="exact mix"):
            fn(exact)
    with pytest.raises(TypeError, match="fitted regression"):
        pm.klein(exact)
    with pytest.raises(ValueError, match="formula"):
        pm.gvif(sm.OLS(rng.normal(size=50), sm.add_constant(exact[["a", "c"]])).fit())
    d = pd.DataFrame({"y": rng.normal(size=50), "a": x})
    with pytest.raises(ValueError, match="two terms"):
        pm.gvif(smf.ols("y ~ a", d).fit())
    with pytest.raises(ValueError, match="alpha"):
        pm.farrar_glauber(exact, alpha=1.5)
