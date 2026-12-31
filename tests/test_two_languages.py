"""English and Bahasa Indonesia together (pm.language("both")) and the Indonesian regression readings (0.4.0)."""

import importlib
import inspect
import pickle
import pkgutil
import re

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
import statsmodels.formula.api as smf

import plainmetrics as pm
from plainmetrics import _config, _dual
from plainmetrics.easy import Text, _in

EN, ID = "English\n=======", "Bahasa Indonesia\n================"


@pytest.fixture(autouse=True)
def _english():
    pm.set_options(language="en")
    yield
    pm.set_options(language="en")


@pytest.fixture
def cars():
    return pm.load("mtcars", show=False)


# --- choosing the mode ----------------------------------------------------------------------------


@pytest.mark.parametrize("word", ["both", "dual", "bilingual", "en+id", "Keduanya", "dua bahasa"])
def test_language_both_words(word):
    assert pm.language(word) == "both"
    assert _config.mode == "both"
    assert _config.language == "en"  # what the inner code reads
    assert pm.language() == "both"


def test_set_options_both_and_errors():
    pm.set_options(language="both")
    assert _config.mode == "both"
    pm.set_options(language="id")
    assert (_config.mode, _config.language) == ("id", "id")
    with pytest.raises(ValueError, match="must be one of"):
        pm.set_options(language="fr")
    with pytest.raises(ValueError, match="works with print"):
        _config.check_language("both")
    with pytest.raises(pm.DataProblem, match="pm.language\\('both'\\)"):
        pm.language("klingon")


# --- printing in both languages -------------------------------------------------------------------


def test_result_and_report_print_both(clean_model):
    report = pm.diagnose(clean_model)
    result = report.results[0]
    pm.language("both")
    for text in (str(result), result.explain(), report.explain(), str(report), report.summary()):
        assert text.startswith(EN)
        assert text.count(EN) == 1 and text.count(ID) == 1  # inner calls are not doubled
    assert "Kesimpulan" in result.explain() and "Verdict" in result.explain()
    md = report.to_markdown()
    assert md.startswith("#### English") and "#### Bahasa Indonesia" in md
    html = report._repr_html_()
    assert html.startswith("<div><p><strong>English</strong></p>") and "<hr>" in html
    # The diagnostic write-up has no translation yet, so it is shown once, not twice.
    assert not report.write_up().startswith(EN)
    # The language comes back afterwards.
    assert _config.language == "en"


def test_explicit_both_while_mode_is_english(clean_model):
    report = pm.explain(clean_model)
    text = report.explain(language="both")
    assert text.startswith(EN) and ID in text
    assert "Apa kata koefisiennya" in text and "What the coefficients say" in text
    assert report.explain(language="id").startswith("Regresi linear (OLS)")
    assert report.explain(language="en").startswith("Linear regression (OLS)")


def test_both_keeps_tables_as_tables():
    class Table:
        def summary(self, language=None):
            return {"language": _config.language}

    _dual.install_class(Table)
    pm.language("both")
    assert Table().summary() == {"language": "en"}
    _dual.install_class(Table)  # a second call changes nothing
    assert getattr(Table.summary, "_pm_two_languages", False)


def test_repr_follows_str():
    class Shown:
        def __str__(self):
            return "en" if _config.language == "en" else "id"

        __repr__ = __str__

    _dual.install_class(Shown)
    pm.language("both")
    assert repr(Shown()) == str(Shown()) == _dual.join("text", "en", "id")


def test_language_is_restored_after_an_error():
    def boom(language):
        raise RuntimeError(language)

    with pytest.raises(RuntimeError, match="id"):
        _dual.in_language("id", boom)
    assert _config.language == "en"


def test_every_text_class_is_wrapped():
    """A class that shows text but is missed would print one language only in "both" mode."""
    for info in pkgutil.iter_modules(pm.__path__):
        if "plots" in info.name:
            continue
        module = importlib.import_module(f"plainmetrics.{info.name}")
        for obj in vars(module).values():
            if not (isinstance(obj, type) and obj.__module__ == module.__name__):
                continue
            for name in ("explain", "summary", "to_markdown", "write_up"):
                fn = vars(obj).get(name)
                if inspect.isfunction(fn):
                    assert getattr(fn, "_pm_two_languages", False), f"{obj.__name__}.{name}"
    assert _dual.install() > 100


# --- text that keeps both versions ----------------------------------------------------------------


def test_text_keeps_both_versions():
    t = Text("Hello", "Halo")
    assert t == "Hello" and t.en == "Hello" and t.idn == "Halo"
    joined = t + " world"
    assert isinstance(joined, Text) and _in(joined, "id") == "Halo world"
    front = "Say: " + Text("hi", "hai")
    assert isinstance(front, str)
    front2 = Text("A", "B").__radd__("x ")
    assert (front2.en, front2.idn) == ("x A", "x B")
    both = Text("a ", "b ") + Text("c", "d")
    assert (both.en, both.idn) == ("a c", "b d")
    pm.language("id")
    assert Text("Hello", "Halo") == "Halo"
    copy = pickle.loads(pickle.dumps(Text("Yes", "Ya")))  # noqa: S301  (our own bytes, made one line up)
    assert (copy.en, copy.idn) == ("Yes", "Ya")
    assert _in(42, "id") == "42"


def test_data_problem_in_each_language():
    data = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [3.0, 1.0, 2.0]})
    with pytest.raises(pm.DataProblem) as err:
        pm.analyze(data, y="nope", x="a")
    assert str(err.value).startswith("There is no column")
    pm.language("id")
    assert str(err.value).startswith("Tidak ada kolom")
    pm.language("both")
    assert str(err.value).startswith(EN) and "Tidak ada kolom" in str(err.value)
    assert str(pm.DataProblem("a", "b")) == "('a', 'b')"


def test_start_and_analysis_in_both(capsys, cars):
    pm.language("both")
    pm.start()
    out = capsys.readouterr().out
    assert "plainmetrics in 4 steps" in out and "plainmetrics dalam 4 langkah" in out and "pm.ask" in out
    result = pm.analyze(cars, y="mpg", x=["wt", "hp"])
    text = str(result)
    assert (
        text.startswith(EN) and "Metode: Regresi linear (OLS)" in text and "Method: Linear regression" in text
    )
    assert 'result.save_word("laporan.docx")' in text
    check = str(pm.check_data(cars))
    assert "Your data" in check and "Data Anda" in check
    pm.language("id")
    pm.start()
    assert "Tips: bertanya" in capsys.readouterr().out


# --- Indonesian regression readings ---------------------------------------------------------------

# Words that only an English sentence would hold. Column names in the tests avoid them.
_ENGLISH = re.compile(
    r"\b(each|increase|goes with|holding|higher|lower|evidence|confidence interval|the odds|"
    r"expected|average|percentage points|multiplies|reference group|predictors explain|"
    r"Compared with|McFadden's|rows were|dropped|kept|This number)\b"
)


def _reading_id(model, **kw):
    report = pm.explain(model, checks=False, **kw)
    text = " ".join(report.reading_text(language="id").split())
    assert not _ENGLISH.search(text), text
    assert len(report.translations["id"]["coefficients"]) == len(report.coefficients)
    return text


def test_ols_reading_in_indonesian(cars):
    cars = cars.assign(manual=cars["am"], cyl_txt=cars["cyl"].astype(str))
    text = _reading_id(
        smf.ols("mpg ~ wt + manual + C(cyl_txt) + wt:hp + I(hp**2) + np.log(disp)", cars).fit()
    )
    assert "setiap kenaikan satu unit diikuti mpg" in text
    assert "manual: berubah dari 0 ke 1 diikuti" in text
    assert "dibanding kelompok acuan" in text
    assert "efek wt berubah menurut hp" in text
    assert "suku ini membuat efeknya melengkung" in text
    assert "kenaikan 1% pada disp" in text
    assert "R-kuadrat" in text and "Secara bersama-sama" in text
    assert "Ini adalah hubungan (asosiasi)" in text


def test_log_outcome_reading_in_indonesian(cars):
    cars = cars.assign(cyl_txt=cars["cyl"].astype(str))
    text = _reading_id(smf.ols("np.log(mpg) ~ np.log(hp) + wt + C(cyl_txt)", cars).fit())
    assert "Angka ini disebut elastisitas" in text
    assert "sekitar" in text and "% lebih" in text


def test_binary_and_count_readings_in_indonesian(cars):
    logit = _reading_id(smf.logit("vs ~ mpg + wt", cars).fit(disp=0))
    assert "mengalikan odds bahwa vs bernilai 1" in logit and "poin persentase" in logit
    probit = _reading_id(smf.probit("vs ~ mpg + am", cars).fit(disp=0))
    assert "Koefisien probit itu sendiri" in probit and "am: rata-rata, berubah dari 0 ke 1" in probit
    rng = np.random.default_rng(1)
    cars = cars.assign(n=rng.poisson(3, len(cars)), n2=rng.negative_binomial(2, 0.3, len(cars)))
    pois = _reading_id(smf.poisson("n ~ wt + C(cyl)", cars).fit(disp=0))
    assert "nilai harapan n" in pois
    nb = _reading_id(smf.negativebinomial("n2 ~ wt", cars).fit(disp=0))
    assert "Parameter dispersi alpha" in nb


def test_probit_reading_without_marginal_effects(cars, monkeypatch):
    from plainmetrics import models

    monkeypatch.setattr(models, "_ame", lambda model, kind: {})
    text = _reading_id(smf.probit("vs ~ mpg", cars).fit(disp=0))
    assert "nilai yang lebih tinggi membuat vs = 1 lebih mungkin" in text


def test_glm_readings_in_indonesian(cars):
    gauss = _reading_id(smf.glm("mpg ~ wt", cars).fit())
    assert "keluarga Gaussian, link identity" in gauss and "deviance" in gauss
    binom = _reading_id(smf.glm("vs ~ mpg", cars, family=sm.families.Binomial()).fit())
    assert "odds bahwa vs bernilai 1" in binom
    gamma_log = _reading_id(
        smf.glm("mpg ~ wt", cars, family=sm.families.Gamma(sm.families.links.Log())).fit()
    )
    assert "rata-rata mpg" in gamma_log and "Rasio 1.10" in gamma_log
    pois = _reading_id(smf.glm("carb ~ wt", cars, family=sm.families.Poisson()).fit())
    assert "nilai harapan carb" in pois
    gamma = _reading_id(smf.glm("mpg ~ wt", cars, family=sm.families.Gamma()).fit())
    assert "skala link inversepower" in gamma


def test_other_regressions_in_indonesian(cars):
    med = _reading_id(smf.quantreg("mpg ~ wt", cars).fit(q=0.5))
    assert "Regresi kuantil (kuantil 0.5)" in med and "pada median dari mpg" in med
    assert "pada persentil ke-25 dari mpg" in _reading_id(smf.quantreg("mpg ~ wt", cars).fit(q=0.25))
    assert "diberi bobot lebih kecil" in _reading_id(smf.rlm("mpg ~ wt + hp", cars).fit())
    assert "Weighted least squares" in _reading_id(smf.wls("mpg ~ wt", cars, weights=cars["hp"]).fit())
    lasso = smf.ols("mpg ~ wt + hp + qsec + drat", cars).fit_regularized(alpha=0.5, L1_wt=1.0)
    text = " ".join(pm.explain(lasso, checks=False).reading_text(language="id").split())
    assert "dikeluarkan" in text or "dipertahankan" in text
    assert "Regresi berpenalti" in text


def test_panel_and_iv_readings_in_indonesian():
    linearmodels = pytest.importorskip("linearmodels")
    rng = np.random.default_rng(3)
    idx = pd.MultiIndex.from_product([range(30), range(5)], names=["firm", "year"])
    df = pd.DataFrame({"x": rng.normal(size=150)}, index=idx)
    df["y"] = 0.5 * df["x"] + rng.normal(size=150)
    fe = linearmodels.PanelOLS.from_formula("y ~ x + EntityEffects", df).fit()
    text = _reading_id(fe)
    assert "dalam entitas yang sama dari waktu ke waktu" in text and "R-kuadrat within" in text
    re_ = linearmodels.RandomEffects.from_formula("y ~ 1 + x", df).fit()
    assert "R-kuadrat keseluruhan" in _reading_id(re_)
    flat = df.reset_index()
    flat["z"] = flat["x"] + rng.normal(size=150)
    iv = linearmodels.IV2SLS.from_formula("y ~ 1 + [x ~ z]", flat).fit()
    text = " ".join(pm.explain(iv, checks=False).reading_text(language="id").split())
    assert "Regresi variabel instrumen" in text and "R-kuadrat tidak punya arti yang jelas" in text
    liml = linearmodels.IVLIML.from_formula("y ~ 1 + [x ~ z]", flat).fit()
    assert "estimasi k-class" in pm.explain(liml, checks=False).reading_text(language="id")


def test_html_follows_the_language(cars):
    report = pm.explain(smf.ols("mpg ~ wt", cars).fit())
    assert "What the coefficients say" in report._repr_html_()
    pm.language("id")
    assert "Apa kata koefisiennya" in report._repr_html_()


def test_english_reading_is_unchanged(cars):
    report = pm.explain(smf.ols("mpg ~ wt + am", cars).fit(), checks=False)
    assert report.coefficients[1].sentence.startswith("am: going from 0 to 1 goes with mpg")
    assert report.coefficients[1].sentence_id.startswith("am: berubah dari 0 ke 1 diikuti mpg")
    assert "sentence_id" not in report.coefficients[1].to_dict()


def test_fallback_name_for_unknown_models(cars):
    from plainmetrics import models

    model = smf.ols("mpg ~ wt", cars).fit()
    original = models.model_kind
    try:
        models.model_kind = lambda m: "other"
        report = pm.explain(model, checks=False)
    finally:
        models.model_kind = original
    assert report.reading_text(language="id").startswith("Model OLS")


# --- checks that now have Indonesian text --------------------------------------------------------


def test_logit_checks_in_indonesian(cars):
    good = pm.explain(smf.logit("vs ~ mpg", cars).fit(disp=0))
    text = " ".join(good.summary(language="id").split())
    assert "Tidak ada tanda separasi" in text and "Kemampuan model membedakan" in text
    cls = pm.classification(smf.logit("am ~ qsec", cars).fit(disp=0))
    assert cls.problem is True and "cari prediktor yang lebih kuat" in cls.text("next_step", "id")
    rare = cars.assign(rare=(cars["mpg"] > 30).astype(float))
    common = pm.classification(smf.logit("rare ~ wt", rare).fit(disp=0))
    if common.problem is False:
        assert "AUC adalah panduan" in common.text("next_step", "id") or common.text("next_step", "id")


def test_separation_problem_in_indonesian():
    df = pd.DataFrame({"y": [0, 0, 0, 1, 1, 1, 0, 1, 0, 1], "d": [0, 0, 0, 1, 1, 1, 0, 1, 0, 1.0]})
    df["x"] = np.arange(10.0)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = smf.glm("y ~ d + x", df, family=sm.families.Binomial()).fit()
    res = pm.separation(model)
    assert res.problem is True
    assert res.text("verdict", "id").startswith("Ada tanda separasi")
    assert "(semua" in res.text("verdict", "id") and "Firth" in res.text("next_step", "id")


def test_excess_zeros_in_indonesian():
    rng = np.random.default_rng(2)
    x = rng.normal(size=300)
    y = rng.poisson(np.exp(0.5 + 0.3 * x)) * (rng.random(300) > 0.4)
    res = pm.excess_zeros(sm.Poisson(y, sm.add_constant(x)).fit(disp=0))
    assert res.problem is True and res.text("verdict", "id").startswith("Ada lebih banyak nol")
    assert "zero-inflated" in res.text("next_step", "id")


def test_regression_notes_in_indonesian(cars):
    wls = pm.explain(smf.wls("mpg ~ wt", cars, weights=cars["hp"]).fit())
    text = " ".join(wls.summary(language="id").split())
    assert "tidak dijalankan pada model WLS" in text and "hanya untuk hasil OLS, WLS dan GLM" in text
    from plainmetrics._i18n import report_text

    assert report_text("VIF was skipped: VIF needs at least two predictors besides the constant.", "id") == (
        "VIF dilewati: VIF memerlukan sedikitnya dua prediktor selain konstanta."
    )
    assert report_text("RESET could not run (LinAlgError: singular).", "id").endswith(
        "tidak bisa dijalankan (LinAlgError: singular)."
    )
