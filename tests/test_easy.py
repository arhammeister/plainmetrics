"""The beginner entry points added in 0.4.0: pm.start, pm.load, pm.check_data, pm.analyze, pm.language."""

import sys
import types

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf

import plainmetrics as pm
from plainmetrics import easy
from plainmetrics._hints import closest, did_you_mean


@pytest.fixture(autouse=True)
def _english():
    pm.set_options(language="en")
    yield
    pm.set_options(language="en")


@pytest.fixture
def survey():
    rng = np.random.default_rng(7)
    n = 80
    price = rng.normal(10, 2, n)
    trust = 0.5 * price + rng.normal(0, 1, n)
    gender = rng.choice(["Male", "Female"], n)
    loyalty = 1 + 0.3 * price + 0.6 * trust + (gender == "Female") * 0.4 + rng.normal(0, 1, n)
    buy = np.where(loyalty + rng.normal(0, 1, n) > np.median(loyalty), "Yes", "No")
    level = rng.choice(["low", "mid", "high"], n)
    return pd.DataFrame(
        {"price": price, "trust": trust, "gender": gender, "loyalty": loyalty, "buy": buy, "level": level}
    )


# --- language and start ------------------------------------------------------------------------


def test_language_switches_and_accepts_words():
    assert pm.language() == "en"
    assert pm.language("Bahasa Indonesia") == "id"
    assert pm.language() == "id"
    assert pm.language("english") == "en"
    with pytest.raises(pm.DataProblem, match="Unknown language"):
        pm.language("fr")


def test_start_prints_guide_in_both_languages(capsys):
    pm.start()
    assert "pm.load" in capsys.readouterr().out
    pm.language("id")
    pm.start()
    out = capsys.readouterr().out
    assert "langkah" in out and "pm.analyze" in out


# --- hints -------------------------------------------------------------------------------------


def test_closest_and_did_you_mean():
    assert closest("Price", ["price", "trust"]) == "price"
    assert closest("trsut", ["price", "trust"]) == "trust"
    assert closest("zzz", ["price", "trust"]) is None
    assert did_you_mean("pric", ["price"]) == " Did you mean 'price'?"
    assert did_you_mean("price", ["price"]) == ""


def test_existing_functions_suggest_the_closest_column(survey):
    with pytest.raises(KeyError, match="Did you mean 'gender'"):
        pm.make_dummies(survey, "gendr")
    with pytest.raises(KeyError, match="Did you mean 'trust'"):
        pm.mediation(survey, x="price", m="trst", y="loyalty")
    with pytest.raises(KeyError, match="Did you mean 'loyalty'"):
        pm.compare(survey, "loyalti", "gender")


# --- load --------------------------------------------------------------------------------------


def test_load_sample_and_dataset(capsys):
    data = pm.load("sample")
    out = capsys.readouterr().out
    assert list(data.columns) == ["card_spending", "age", "income", "owns_home"]
    assert "72 rows" in out and "Practice data" in out and "pm.analyze(data" in out
    assert "Read as numbers" not in out
    cars = pm.load("mtcars", show=False)
    assert "mpg" in cars.columns


def test_load_csv_with_semicolons_decimal_commas_and_messy_names(tmp_path, capsys):
    f = tmp_path / "survey.csv"
    f.write_text(
        "Customer Satisfaction;Price;Gender;class\n3,5;10;M;a\n4,0;12;F;b\n2,5;;M;a\n;;;\n",
        encoding="utf-8",
    )
    data = pm.load(f)
    out = capsys.readouterr().out
    assert list(data.columns) == ["customer_satisfaction", "price", "gender", "class_"]
    assert data["customer_satisfaction"].tolist() == [3.5, 4.0, 2.5]
    assert "Tidied column names" in out and "Read as numbers" in out and "empty row" in out
    assert "1 empty cell" in out


def test_load_keeps_names_when_asked_and_reads_tsv_and_latin1(tmp_path):
    f = tmp_path / "d.tsv"
    f.write_bytes("Größe\tB\n1\t2\n3\t4\n".encode("cp1252"))
    data = pm.load(f, clean_names=False, show=False)
    assert list(data.columns) == ["Größe", "B"]


def test_load_excel_sheets(tmp_path, capsys):
    pytest.importorskip("openpyxl")
    f = tmp_path / "book.xlsx"
    with pd.ExcelWriter(f) as book:
        pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]}).to_excel(book, sheet_name="Data", index=False)
        pd.DataFrame({"c": [1, 2]}).to_excel(book, sheet_name="Notes", index=False)
    assert list(pm.load(f).columns) == ["a", "b"]
    assert "2 sheets" in capsys.readouterr().out
    assert list(pm.load(f, sheet="Notes", show=False).columns) == ["c"]
    with pytest.raises(pm.DataProblem, match="Did you mean 'Notes'"):
        pm.load(f, sheet="notes")
    with pytest.raises(pm.DataProblem, match="sheet=4 does not exist"):
        pm.load(f, sheet=4)
    bad = tmp_path / "bad.xlsx"
    bad.write_text("not a workbook")
    with pytest.raises(pm.DataProblem, match="could not be read as an Excel file"):
        pm.load(bad)


def test_load_excel_without_reader(tmp_path, monkeypatch):
    f = tmp_path / "old.xls"
    f.write_bytes(b"xx")

    def no_reader(*args, **kwargs):
        raise ImportError("missing")

    monkeypatch.setattr(pd, "ExcelFile", no_reader)
    with pytest.raises(pm.DataProblem, match="xlrd"):
        pm.load(f)


def test_load_problems(tmp_path):
    (tmp_path / "survey.csv").write_text("a,b\n1,2\n")
    with pytest.raises(pm.DataProblem, match="Did you mean 'survey.csv'"):
        pm.load(tmp_path / "survy.csv")
    with pytest.raises(pm.DataProblem, match="not a CSV or Excel"):
        pm.load(tmp_path / "notes.pdf")
    (tmp_path / "folder.csv").mkdir()
    with pytest.raises(pm.DataProblem, match="folder"):
        pm.load(tmp_path / "folder.csv")
    (tmp_path / "empty.csv").write_text("a,b\n,\n")
    with pytest.raises(pm.DataProblem, match="no data"):
        pm.load(tmp_path / "empty.csv")
    (tmp_path / "broken.csv").write_bytes(b"")
    with pytest.raises(pm.DataProblem, match="could not be read as a table"):
        pm.load(tmp_path / "broken.csv")


def test_load_refuses_large_files(tmp_path, monkeypatch):
    f = tmp_path / "big.csv"
    f.write_text("a\n" + "1\n" * 1000)
    monkeypatch.setattr(easy, "MAX_FILE_MB", 0)
    with pytest.raises(pm.DataProblem, match="larger than"):
        pm.load(f)


def test_load_dataframe_is_copied():
    df = pd.DataFrame({"A b": [1, 2, 3]})
    out = pm.load(df, show=False)
    assert list(out.columns) == ["a_b"] and list(df.columns) == ["A b"]


def test_load_upload_needs_colab(monkeypatch):
    monkeypatch.setitem(sys.modules, "google.colab", None)
    with pytest.raises(pm.DataProblem, match="only works in Google Colab"):
        pm.load()


def _fake_colab(monkeypatch, uploaded):
    files = types.SimpleNamespace(upload=lambda: uploaded)
    colab = types.ModuleType("google.colab")
    colab.files = files
    google = types.ModuleType("google")
    google.colab = colab
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.colab", colab)


def test_load_upload_in_colab(monkeypatch):
    _fake_colab(monkeypatch, {"my data.csv": b"x,y\n1,2\n3,4\n"})
    assert list(pm.load(show=False).columns) == ["x", "y"]
    _fake_colab(monkeypatch, {})
    with pytest.raises(pm.DataProblem, match="No file was chosen"):
        pm.load()


# --- check_data --------------------------------------------------------------------------------


def test_check_data_kinds_and_text():
    df = pd.DataFrame(
        {
            "score": [1.5, 2.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0],
            "flag": [0, 1, 0, 1, 0, 1, 0, 1],
            "ok": [True, False] * 4,
            "town": ["a", "b", "a", "b", "c", "a", "b", "c"],
            "name": list("abcdefgh"),
            "when": pd.date_range("2024-01-01", periods=8),
            "same": [1] * 8,
            "same_text": ["x"] * 8,
            "blank": [np.nan] * 8,
        }
    )
    check = pm.check_data(df)
    assert check.kinds() == {
        "score": "number",
        "flag": "yes_no",
        "ok": "yes_no",
        "town": "text",
        "name": "id",
        "when": "date",
        "same": "constant",
        "same_text": "constant",
        "blank": "empty",
    }
    text = str(check)
    assert "8 empty cell" in text and 'y="score"' in text and repr(check) == text
    pm.language("id")
    assert "Data Anda" in str(pm.check_data(df))
    with pytest.raises(pm.DataProblem, match="pandas DataFrame"):
        pm.check_data([1, 2])


def test_check_data_example_without_numbers():
    check = pm.check_data(pd.DataFrame({"t": ["a", "b"]}))
    assert 'y="..."' in str(check)


# --- analyze: regression -----------------------------------------------------------------------


def test_analyze_ols_matches_statsmodels(survey, tmp_path):
    result = pm.analyze(survey, y="loyalty", x=["price", "trust"])
    ref = smf.ols("loyalty ~ price + trust", data=survey).fit()
    assert result.method == "Linear regression (OLS)"
    np.testing.assert_allclose(result.model.params.values, ref.params.values)
    text = str(result)
    assert "Why:" in text and "What next" in text and "pm.plot(result.model)" in text
    assert repr(result) == text
    assert result.choice.recommended == "A"
    assert 'smf.ols("loyalty ~ price + trust"' in result.code
    pytest.importorskip("openpyxl")
    path = result.save(tmp_path / "out.xlsx")
    assert set(pd.read_excel(path, sheet_name=None)) == {"coefficients", "checks"}
    with pytest.raises(pm.DataProblem, match=".xlsx"):
        result.save(tmp_path / "out.csv")


def test_analyze_text_predictor_becomes_groups(survey):
    result = pm.analyze(survey, y="loyalty", x=["price", "gender"])
    ref = smf.ols("loyalty ~ price + C(gender)", data=survey).fit()
    np.testing.assert_allclose(sorted(result.model.params.values), sorted(ref.params.values))
    assert any("compared with 'Female'" in n for n in result.notes)


def test_analyze_yes_no_outcome_matches_logit(survey):
    result = pm.analyze(survey, y="buy", x="price")
    y01 = (survey["buy"] == "Yes").astype(float)
    ref = smf.logit("y ~ price", data=survey.assign(y=y01)).fit(disp=0)
    np.testing.assert_allclose(result.model.params.values, ref.params.values, rtol=1e-6)
    assert result.method == "Logistic regression (logit)"
    assert any("1 = 'Yes'" in n for n in result.notes)
    assert "data['buy'] = (data['buy'] == 'Yes')" in result.code


def test_analyze_two_number_outcome_and_zero_one(survey):
    coded = survey.assign(buy12=np.where(survey["buy"] == "Yes", 2, 1), buy01=(survey["buy"] == "Yes") * 1)
    r12 = pm.analyze(coded, y="buy12", x="price")
    assert any("1 = 2" in n for n in r12.notes)
    r01 = pm.analyze(coded, y="buy01", x="price")
    assert not any("two values" in n for n in r01.notes)
    np.testing.assert_allclose(r12.model.params.values, r01.model.params.values)


def test_analyze_text_outcome_with_many_groups_offers_a_choice(survey):
    result = pm.analyze(survey, y="level", x="price")
    assert result.model is None and result.choice is not None
    assert "choice to make" in result.method
    assert "pm.plot" not in str(result)


def test_analyze_tidies_unsafe_names(survey):
    df = survey.rename(columns={"price": "unit price", "loyalty": "class"})
    result = pm.analyze(df, y="class", x=["unit price", "trust"])
    assert any("'unit price' -> unit_price" in n for n in result.notes)
    assert result.code.startswith("data = data.rename(columns=")
    assert "class_" in result.code


def test_analyze_left_out_rows_and_language(survey):
    df = survey.copy()
    df.loc[:4, "price"] = np.nan
    pm.language("id")
    result = pm.analyze(df, y="loyalty", x="price")
    assert int(result.model.nobs) == 75
    text = str(result)
    assert "5 dari 80 baris" in text and "Metode:" in text


def test_analyze_problems(survey):
    with pytest.raises(pm.DataProblem, match="Did you mean 'loyalty'"):
        pm.analyze(survey, y="Loyality", x="price")
    with pytest.raises(pm.DataProblem, match="used twice"):
        pm.analyze(survey, y="loyalty", x=["price", "loyalty"])
    with pytest.raises(pm.DataProblem, match="Name what you think explains"):
        pm.analyze(survey, y="loyalty")
    with pytest.raises(pm.DataProblem, match="must be your table"):
        pm.analyze([1, 2], y="loyalty")
    with pytest.raises(pm.DataProblem, match="one column name in quotes"):
        pm.analyze(survey, y=["loyalty"], x="price")
    with pytest.raises(pm.DataProblem, match="alpha"):
        pm.analyze(survey, y="loyalty", x="price", alpha=5)
    with pytest.raises(pm.DataProblem, match="column name in quotes"):
        pm.analyze(survey, y="loyalty", x=3)
    with pytest.raises(pm.DataProblem, match="same value in every row"):
        pm.analyze(survey.assign(c=1.0), y="c", x="price")
    with pytest.raises(pm.DataProblem, match="same value in every row used"):
        pm.analyze(survey.assign(c=1.0), y="loyalty", x=["price", "c"])
    with pytest.raises(pm.DataProblem, match="names or IDs"):
        pm.analyze(survey.assign(id=[f"p{i}" for i in range(80)]), y="loyalty", x="id")
    with pytest.raises(pm.DataProblem, match="too few"):
        pm.analyze(survey.head(4), y="loyalty", x=["price", "trust"])
    with pytest.raises(pm.DataProblem, match="predicts win perfectly|could not be fitted"):
        sep = survey.assign(win=(survey["price"] > 10).astype(int))
        pm.analyze(sep, y="win", x="price")


# --- analyze: groups, mediation, moderation ----------------------------------------------------


def test_analyze_compare_groups(survey):
    result = pm.analyze(survey, y="loyalty", group="level")
    ref = pm.compare(survey, "loyalty", "level")
    assert result.method == "Comparing groups"
    assert str(result.report) == str(ref)
    with pytest.raises(pm.DataProblem, match="holds text"):
        pm.analyze(survey, y="gender", group="level")
    with pytest.raises(pm.DataProblem, match="only one group"):
        pm.analyze(survey.assign(g="a"), y="loyalty", group="g")
    with pytest.raises(pm.DataProblem, match="looks like a number or an ID"):
        pm.analyze(survey, y="loyalty", group="price")
    with pytest.raises(pm.DataProblem, match="on its own"):
        pm.analyze(survey, y="loyalty", x="price", group="level")
    with pytest.raises(pm.DataProblem, match="one column name"):
        pm.analyze(survey, y="loyalty", group=["level", "gender"])


def test_analyze_mediation_moderation(survey):
    med = pm.analyze(survey, y="loyalty", x="price", mediator="trust")
    ref = pm.mediation(survey, x="price", m="trust", y="loyalty")
    assert "Mediation" in med.method and str(med.report) == str(ref)
    two = pm.analyze(survey, y="loyalty", x="price", mediator=["trust"])
    assert "Mediation" in two.method
    mod = pm.analyze(survey, y="loyalty", x="price", moderator="trust")
    assert "Moderation" in mod.method and "pm.moderation" in mod.code
    both = pm.analyze(
        survey.assign(w=survey["trust"] ** 2), y="loyalty", x="price", mediator="trust", moderator="w"
    )
    assert "model 7" in both.method
    z = survey.assign(w=survey["trust"] ** 2)
    two_w = pm.analyze(z, y="loyalty", x="price", moderator=["trust", "w"])
    assert "Moderation" in two_w.method
    with pytest.raises(pm.DataProblem, match="one X"):
        pm.analyze(survey, y="loyalty", x=["price", "gender"], mediator="trust")
    with pytest.raises(pm.DataProblem, match="make_dummies"):
        pm.analyze(survey, y="loyalty", x="gender", mediator="trust")
    with pytest.raises(pm.DataProblem, match="at most two moderators"):
        pm.analyze(z.assign(a=z["w"], b=z["w"] * 2), y="loyalty", x="price", moderator=["trust", "a", "b"])


def test_save_without_tables(survey):
    result = pm.analyze(survey, y="level", x="price")
    with pytest.raises(pm.DataProblem, match="no tables"):
        result.save("x.xlsx")


def test_save_needs_openpyxl(survey, tmp_path, monkeypatch):
    result = pm.analyze(survey, y="loyalty", x="price")

    def no_writer(*args, **kwargs):
        raise ImportError("missing")

    monkeypatch.setattr(pd, "ExcelWriter", no_writer)
    with pytest.raises(pm.DataProblem, match="openpyxl"):
        result.save(tmp_path / "x.xlsx")


def test_analyze_reports_fit_failures(survey, monkeypatch):
    def broken(*args, **kwargs):
        raise np.linalg.LinAlgError("singular")

    monkeypatch.setattr(smf, "ols", broken)
    with pytest.raises(pm.DataProblem, match="could not be fitted"):
        pm.analyze(survey, y="loyalty", x="price")


def test_explain_survives_perfect_prediction():
    df = pd.DataFrame({"x": np.arange(20.0), "y": [0] * 10 + [1] * 10})
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = smf.logit("y ~ x", data=df).fit(disp=0, maxiter=200)
        text = str(pm.explain(model, checks=False))
    assert "x:" in text


def test_exp_helper_caps_overflow_and_keeps_nan():
    import math

    from plainmetrics.models import _exp

    assert _exp(1000.0) == math.inf
    assert _exp(0.0) == 1.0
    assert math.isnan(_exp(float("nan")))


def test_load_single_column_csv(tmp_path):
    f = tmp_path / "one.csv"
    f.write_text("score\n1\n2\n3\n")
    assert pm.load(f, show=False)["score"].tolist() == [1, 2, 3]
