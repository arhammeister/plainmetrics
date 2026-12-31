"""pm.advise() for the time series, system, dynamic panel, frontier and curve-fitting checks (0.4.0)."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import plainmetrics as pm
from plainmetrics._advice_core import Msg
from plainmetrics._ext import make_result

DATA = Path(__file__).parent / "data"


def _r(key, problem, statistic=None, **details):
    return make_result(
        test=f"check {key}",
        key=key,
        checks=Msg("What it checks.", "Apa yang diperiksa."),
        verdict=Msg("Verdict.", "Hasil."),
        meaning=Msg("Meaning.", "Makna."),
        next_step=Msg("Next.", "Berikutnya."),
        statistic=statistic,
        p_value=None,
        alpha=None,
        problem=problem,
        details=details,
    )


CASES = [
    ([_r("ts_stability", True, model="arima")], "ts_stability", "A"),
    ([_r("ts_stability", None, model="var")], "ts_stability", "B"),
    ([_r("coint_rank", True, rank_found=1, rank_used=2)], "ts_rank", "A"),
    ([_r("portmanteau", True), _r("var_normality", False)], "ts_residuals", "A"),
    ([_r("portmanteau", False), _r("var_normality", True)], "ts_residuals", "C"),
    ([_r("arch_lm", True)], "volatility", "A"),
    ([_r("mcleod_li", False), _r("sign_bias", True)], "volatility", "B"),
    ([_r("garch_persistence", True, 1.01)], "volatility", "C"),
    ([_r("bounds_test", True)], "long_run", "A"),
    ([_r("bounds_test", None)], "long_run", "B"),
    ([_r("regime_clarity", True, 62.0)], "regimes", "A"),
    ([_r("equation_independence", True)], "system_link", "A"),
    ([_r("fd_serial", True, p_value_fe=0.5)], "fd_panel", "A"),
    ([_r("fd_serial", True, p_value_fe=0.001)], "fd_panel", "B"),
    ([_r("ab_ar", False, -3.9, order=1), _r("ab_ar", True, 2.4, order=2)], "dynamic_panel", "A"),
    ([_r("gmm_overid", True)], "dynamic_panel", "A"),
    ([_r("instrument_count", True), _r("gmm_overid", None)], "dynamic_panel", "B"),
    ([_r("sfa_skewness", True), _r("sfa_inefficiency", False)], "frontier", "B"),
    ([_r("sfa_inefficiency", True)], "frontier", "A"),
    ([_r("runs_test", True)], "nls_fit", "A"),
]


@pytest.mark.parametrize(("results", "family", "pick"), CASES)
def test_each_family_picks(results, family, pick):
    rep = pm.advise(results)
    d = rep.decision(family)
    assert d is not None
    assert d.recommended == pick
    assert d.options[0].letter == "A"
    assert d.references
    text = str(rep)
    assert "Option" in text or "A." in text or "A " in text
    # Every option has words in both languages.
    for o in d.options:
        for part in ("when", "gains", "costs"):
            assert o.text(part)
            assert o.text(part, "id")
            assert o.text(part) != o.text(part, "id")


@pytest.mark.parametrize(
    "results",
    [
        [_r("ts_stability", False)],
        [_r("coint_rank", False)],
        [_r("portmanteau", False), _r("var_normality", False)],
        [_r("arch_lm", False), _r("garch_persistence", False, 0.9)],
        [_r("bounds_test", False)],
        [_r("regime_clarity", False, 10.0)],
        [_r("equation_independence", False)],
        [_r("fd_serial", False)],
        [_r("ab_ar", False, order=2), _r("gmm_overid", False), _r("instrument_count", False)],
        [_r("sfa_skewness", False), _r("sfa_inefficiency", False)],
        [_r("runs_test", False)],
    ],
)
def test_clear_families_need_no_decision(results):
    rep = pm.advise(results)
    assert rep.decisions == []
    assert rep.clear


def test_status_mixed_when_checks_disagree():
    rep = pm.advise([_r("arch_lm", True), _r("mcleod_li", False)])
    assert rep.decision("volatility").status == "mixed"


def test_indonesian_summary_and_dict():
    rep = pm.advise([_r("bounds_test", None), _r("ab_ar", True, order=2)])
    out = rep.summary("id")
    assert "Hubungan jangka panjang" in out
    assert "GMM panel dinamis" in out
    assert rep.decision("long_run").text("why", "id").count("Pesaran dkk., 2001") == 1
    d = rep.to_dict()
    assert {x["issue"] for x in d["decisions"]} == {"long_run", "dynamic_panel"}


def test_advise_on_real_dynamic_panel():
    d = pd.read_csv(DATA / "emplUK.csv")
    d["lw"], d["lk"] = np.log(d["wage"]), np.log(d["capital"])
    d["le"] = np.log(d["emp"])
    m = pm.arellano_bond(d, "le", {"lw": [0, 1], "lk": [0]}, entity="firm", time="year", y_lags=2)
    rep = pm.advise(m)
    # The order-2 test passes in this classic example; only the instrument count can call for a decision.
    fams = {x.issue for x in rep.decisions}
    assert fams <= {"dynamic_panel"}
    assert "dynamic_panel" in fams or "dynamic_panel" in rep.clear


def test_advise_on_numpy_fits():
    """Models fitted on plain arrays (no names) are read and advised on too."""
    from statsmodels.tsa.ardl import ARDL
    from statsmodels.tsa.vector_ar.vecm import VECM

    mg = pd.read_csv(DATA / "macro_growth.csv").select_dtypes("number").to_numpy()[:, :2]
    den = pd.read_csv(DATA / "denmark.csv").select_dtypes("number").to_numpy()[:, :2]
    ardl = ARDL(mg[:, 0], 2, mg[:, 1:], 2).fit()
    rep = pm.explain(ardl)
    assert any("Long-run" in str(h) for h, _ in rep.sections)
    assert not any("could not" in n for n in rep.notes)
    assert pm.advise(ardl).decision("volatility").recommended == "A"
    adv = pm.advise(VECM(den, k_ar_diff=1, coint_rank=1).fit())
    assert "ts_rank" in {d.issue for d in adv.decisions} | set(adv.clear)


def test_advise_on_garch_and_arima():
    arch = pytest.importorskip("arch")
    r = pd.read_csv(DATA / "dem2gbp.csv").iloc[:, -1].to_numpy()
    from statsmodels.tsa.arima.model import ARIMA

    ar = ARIMA(r, order=(1, 0, 0)).fit()
    rep = pm.advise(ar)
    vol = rep.decision("volatility")
    assert vol is not None and vol.recommended == "A"
    g = arch.arch_model(r, mean="Constant", vol="GARCH", p=1, q=1).fit(disp="off")
    rep2 = pm.advise(g)
    issues = {d.issue: d for d in rep2.decisions}
    assert "volatility" not in issues or issues["volatility"].recommended in {"B", "C"}
    assert "volatility" in issues or "volatility" in rep2.clear


def _syllables(word: str) -> int:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    w = re.sub(r"e$", "", w)
    return max(1, len(re.findall(r"[aeiouy]+", w)))


def _fk_grade(text: str) -> float:
    text = re.sub(r"\([^)]*\)", "", text)
    sentences = [s for s in re.split(r"[.!?]+\s", text) if s.strip()]
    words = re.findall(r"[A-Za-z][A-Za-z'-]*", text)
    return (
        0.39 * len(words) / max(1, len(sentences))
        + 11.8 * sum(map(_syllables, words)) / max(1, len(words))
        - 15.59
    )


def test_advice_reads_at_grade_8():
    texts = []
    for results, family, _ in CASES:
        d = pm.advise(results).decision(family)
        texts += [d.situation, d.why]
        for o in d.options:
            texts += [o.when, o.gains, o.costs]
    assert np.mean([_fk_grade(t) for t in texts]) <= 8.0
