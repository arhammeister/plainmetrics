"""Checks, readable sections, write-up and advice for :mod:`plainmetrics.sem`.

Every sentence a user reads is given in English and Bahasa Indonesia.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ._advice_core import CITE, ISSUES, SOURCES, Decision, Msg, join
from ._methods_core import BiResult, Section, bi_result, register_advice
from ._result import Result, format_number, format_p, p_phrase

if TYPE_CHECKING:
    from .sem import SEMResult

Text = tuple[str, str]

# ---------------------------------------------------------------------------------------------------
# Thresholds (with their sources)
# ---------------------------------------------------------------------------------------------------

CFI_GOOD, CFI_OK = 0.95, 0.90  # Hu & Bentler (1999); Bentler & Bonett (1980)
RMSEA_GOOD, RMSEA_OK, RMSEA_POOR = 0.06, 0.08, 0.10  # Hu & Bentler (1999); Browne & Cudeck (1993)
SRMR_GOOD, SRMR_POOR = 0.08, 0.10  # Hu & Bentler (1999)
LOAD_MIN, LOAD_GOOD = 0.50, 0.70  # Hair et al. (2019)
OMEGA_MIN = 0.70  # Hair et al. (2019)
AVE_MIN = 0.50  # Fornell & Larcker (1981)
HTMT_MAX = 0.85  # Henseler et al. (2015)
R_MAX = 0.85  # Brown (2015); Kline (2016)
N_SMALL, N_TYPICAL = 100, 200  # Kline (2016)
MI_BIG = 10.0
RES_BIG = 0.10  # Kline (2016)

_SOURCES = {
    "hu_bentler": (
        "Hu, L., & Bentler, P. M. (1999). Cutoff criteria for fit indexes in covariance structure analysis: "
        "Conventional criteria versus new alternatives. Structural Equation Modeling, 6(1), 1-55."
    ),
    "marsh2004": (
        "Marsh, H. W., Hau, K.-T., & Wen, Z. (2004). In search of golden rules: Comment on hypothesis-testing "
        "approaches to setting cutoff values for fit indexes and dangers in overgeneralizing Hu and Bentler's "
        "(1999) findings. Structural Equation Modeling, 11(3), 320-341."
    ),
    "kline2016": "Kline, R. B. (2016). Principles and Practice of Structural Equation Modeling (4th ed.). Guilford Press.",
    "brown2015": "Brown, T. A. (2015). Confirmatory Factor Analysis for Applied Research (2nd ed.). Guilford Press.",
    "bollen1989": "Bollen, K. A. (1989). Structural Equations with Latent Variables. Wiley.",
    "browne_cudeck": (
        "Browne, M. W., & Cudeck, R. (1993). Alternative ways of assessing model fit. In K. A. Bollen & "
        "J. S. Long (Eds.), Testing Structural Equation Models (pp. 136-162). Sage."
    ),
    "bentler_bonett": (
        "Bentler, P. M., & Bonett, D. G. (1980). Significance tests and goodness of fit in the analysis of "
        "covariance structures. Psychological Bulletin, 88(3), 588-606."
    ),
    "maccallum1992": (
        "MacCallum, R. C., Roznowski, M., & Necowitz, L. B. (1992). Model modifications in covariance structure "
        "analysis: The problem of capitalization on chance. Psychological Bulletin, 111(3), 490-504."
    ),
    "henseler2015": (
        "Henseler, J., Ringle, C. M., & Sarstedt, M. (2015). A new criterion for assessing discriminant validity "
        "in variance-based structural equation modeling. Journal of the Academy of Marketing Science, 43(1), "
        "115-135."
    ),
    "roemer2021": (
        "Roemer, E., Schuberth, F., & Henseler, J. (2021). HTMT2-an improved criterion for assessing "
        "discriminant validity in structural equation modeling. Industrial Management & Data Systems, 121(12), "
        "2637-2650."
    ),
    "fornell_larcker": (
        "Fornell, C., & Larcker, D. F. (1981). Evaluating structural equation models with unobservable variables "
        "and measurement error. Journal of Marketing Research, 18(1), 39-50."
    ),
    "mardia1970": (
        "Mardia, K. V. (1970). Measures of multivariate skewness and kurtosis with applications. Biometrika, "
        "57(3), 519-530."
    ),
    "curran1996": (
        "Curran, P. J., West, S. G., & Finch, J. F. (1996). The robustness of test statistics to nonnormality and "
        "specification error in confirmatory factor analysis. Psychological Methods, 1(1), 16-29."
    ),
    "kolenikov_bollen": (
        "Kolenikov, S., & Bollen, K. A. (2012). Testing negative error variances: Is a Heywood case a symptom of "
        "misspecification? Sociological Methods & Research, 41(1), 124-167."
    ),
    "sobel1982": (
        "Sobel, M. E. (1982). Asymptotic confidence intervals for indirect effects in structural equation models. "
        "Sociological Methodology, 13, 290-312."
    ),
    "preacher_hayes2008": (
        "Preacher, K. J., & Hayes, A. F. (2008). Asymptotic and resampling strategies for assessing and comparing "
        "indirect effects in multiple mediator models. Behavior Research Methods, 40(3), 879-891."
    ),
    "rosseel2012": (
        "Rosseel, Y. (2012). lavaan: An R package for structural equation modeling. Journal of Statistical "
        "Software, 48(2), 1-36."
    ),
    "yuan_bentler2000": (
        "Yuan, K.-H., & Bentler, P. M. (2000). Three likelihood-based methods for mean and covariance structure "
        "analysis with nonnormal missing data. Sociological Methodology, 30(1), 165-200."
    ),
    "mcdonald1999": "McDonald, R. P. (1999). Test Theory: A Unified Treatment. Lawrence Erlbaum.",
    "brosseau_savalei2014": (
        "Brosseau-Liard, P. E., & Savalei, V. (2014). Adjusting incremental fit indices for nonnormality. "
        "Multivariate Behavioral Research, 49(5), 460-470."
    ),
    "bollen_stine1992": (
        "Bollen, K. A., & Stine, R. A. (1992). Bootstrapping goodness-of-fit measures in structural equation "
        "models. Sociological Methods & Research, 21(2), 205-229."
    ),
    "satorra_bentler1994": (
        "Satorra, A., & Bentler, P. M. (1994). Corrections to test statistics and standard errors in covariance "
        "structure analysis. In A. von Eye & C. C. Clogg (Eds.), Latent Variables Analysis: Applications for "
        "Developmental Research (pp. 399-419). Sage."
    ),
    "satorra_bentler2001": (
        "Satorra, A., & Bentler, P. M. (2001). A scaled difference chi-square test statistic for moment structure "
        "analysis. Psychometrika, 66(4), 507-514."
    ),
    "brosseau2012": (
        "Brosseau-Liard, P. E., Savalei, V., & Li, L. (2012). An investigation of the sample performance of two "
        "nonnormality corrections for RMSEA. Multivariate Behavioral Research, 47(6), 904-930."
    ),
}
_CITES = {
    "hu_bentler": "Hu & Bentler, 1999",
    "marsh2004": "Marsh et al., 2004",
    "kline2016": "Kline, 2016",
    "brown2015": "Brown, 2015",
    "bollen1989": "Bollen, 1989",
    "browne_cudeck": "Browne & Cudeck, 1993",
    "bentler_bonett": "Bentler & Bonett, 1980",
    "maccallum1992": "MacCallum et al., 1992",
    "henseler2015": "Henseler et al., 2015",
    "roemer2021": "Roemer et al., 2021",
    "fornell_larcker": "Fornell & Larcker, 1981",
    "mardia1970": "Mardia, 1970",
    "curran1996": "Curran et al., 1996",
    "kolenikov_bollen": "Kolenikov & Bollen, 2012",
    "sobel1982": "Sobel, 1982",
    "preacher_hayes2008": "Preacher & Hayes, 2008",
    "rosseel2012": "Rosseel, 2012",
    "yuan_bentler2000": "Yuan & Bentler, 2000",
    "mcdonald1999": "McDonald, 1999",
    "brosseau_savalei2014": "Brosseau-Liard & Savalei, 2014",
    "brosseau2012": "Brosseau-Liard et al., 2012",
    "satorra_bentler2001": "Satorra & Bentler, 2001",
    "satorra_bentler1994": "Satorra & Bentler, 1994",
    "bollen_stine1992": "Bollen & Stine, 1992",
}
for _k, _v in _SOURCES.items():
    SOURCES.setdefault(_k, _v)
    CITE.setdefault(_k, _CITES[_k])
ISSUES.setdefault("sem", ("Structural equation model (SEM/CFA)", "Model persamaan struktural (SEM/CFA)"))

KEYS = [
    "sem_convergence",
    "sem_identification",
    "sem_heywood",
    "sem_chisq",
    "sem_cfi",
    "sem_tli",
    "sem_rmsea",
    "sem_srmr",
    "sem_loadings",
    "sem_reliability",
    "sem_ave",
    "sem_discriminant",
    "sem_residuals",
    "sem_modindices",
    "sem_sample_size",
    "sem_normality",
    # measurement invariance (plainmetrics.sem.measurement_invariance)
    "sem_inv_configural",
    "sem_inv_metric",
    "sem_inv_scalar",
    "sem_inv_strict",
]


def _recs(df: pd.DataFrame) -> list[Any]:
    """Rows as objects with attribute names (dots become underscores: ci.lower -> ci_lower)."""
    from types import SimpleNamespace

    return [
        SimpleNamespace(**{str(k).replace(".", "_"): v for k, v in row.items()})
        for row in df.to_dict("records")
    ]


def f3(x: float | None) -> str:
    return format_number(x, 3)


def f2(x: float | None) -> str:
    return format_number(x, 2)


def _names(items: list[str], language: str = "en") -> str:
    items = [str(i) for i in items]
    if len(items) <= 1:
        return "".join(items)
    word = " dan " if language == "id" else " and "
    return ", ".join(items[:-1]) + word + items[-1]


def _both(items: list[str]) -> Text:
    return _names(items, "en"), _names(items, "id")


def _rmsea_status(x: float) -> str:
    if x <= RMSEA_GOOD:
        return "good"
    if x <= RMSEA_OK:
        return "ok"
    if x < RMSEA_POOR:
        return "mediocre"
    return "poor"


# ---------------------------------------------------------------------------------------------------
# Facts used by several checks
# ---------------------------------------------------------------------------------------------------


_ROBUST_KEYS = {
    "chisq": "chisq.scaled",
    "pvalue": "pvalue.scaled",
    "cfi": "cfi.robust",
    "tli": "tli.robust",
    "rmsea": "rmsea.robust",
    "rmsea.ci.lower": "rmsea.ci.lower.robust",
    "rmsea.ci.upper": "rmsea.ci.upper.robust",
    "rmsea.pvalue": "rmsea.pvalue.robust",
}


def is_robust(fit: Any) -> bool:
    """True for the robust estimators (MLR and MLM), whose scaled and robust fit measures are read."""
    return fit.estimator in ("MLR", "MLM")


def scaled_name(fit: Any) -> str:
    """The name of the scaled chi-square of the fit's estimator."""
    return "Satorra-Bentler" if fit.estimator == "MLM" else "Yuan-Bentler"


def shown_fit(fit: SEMResult) -> pd.Series:
    """The fit measures to read: with MLR or MLM, the scaled chi-square and the robust CFI, TLI and RMSEA."""
    fm = fit.fit_measures.copy()
    if is_robust(fit):
        for plain, robust in _ROBUST_KEYS.items():
            if robust in fm.index:
                fm[plain] = fm[robust]
    return fm


def heywood_cases(fit: SEMResult) -> dict[str, Any]:
    est = fit.estimates
    var = est[(est["op"] == "~~") & (est["lhs"] == est["rhs"]) & est["free"]]
    neg = var[var["est"] < 0]
    load = fit.loadings()
    over = load[load["std.all"].abs() > 1]
    lv = fit.factor_correlations
    lat_cov = fit._model.matrices(fit._theta).C[len(fit.observed) :, len(fit.observed) :]
    npd = bool(len(lat_cov) and np.linalg.eigvalsh(lat_cov).min() < -1e-10)
    big_r = []
    names = list(lv.index)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            if abs(lv.loc[a, b]) > 1:
                big_r.append((a, b, float(lv.loc[a, b])))
    return {"negative": neg, "over_one": over, "not_pd": npd, "r_over_one": big_r}


def identification_issues(fit: SEMResult) -> dict[str, Any]:
    spec = fit._spec
    one: list[str] = []
    two_alone: list[str] = []
    struct_vars = set()
    for p in spec.params:
        if p.op == "~":
            struct_vars.update([p.lhs, p.rhs])
    for f, ind in spec.indicators.items():
        if len(ind) == 1:
            v = ind[0]
            fixed = any(p.op == "~~" and p.lhs == v and p.rhs == v and p.free < 0 for p in spec.params)
            if not fixed:
                one.append(f)
        elif len(ind) == 2:
            corr_free = any(
                p.op == "~~" and p.lhs != p.rhs and f in (p.lhs, p.rhs) and p.free >= 0 for p in spec.params
            )
            if not corr_free and f not in struct_vars and not any(f in v for v in spec.indicators.values()):
                two_alone.append(f)
    return {"df": fit.df, "one": one, "two_alone": two_alone, "info_ok": fit._info_ok}


# ---------------------------------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------------------------------


def _hint(en: str, id_: str) -> Text:
    return (en, id_)


def build_checks(fit: SEMResult, alpha: float = 0.05) -> list[Result]:
    out: list[Result] = [_check_convergence(fit), _check_identification(fit)]
    if out[0].problem is True or out[1].problem is True:
        # the estimates cannot be read, so checks of fit, loadings and validity would mislead
        out += [_check_sample_size(fit), _check_normality(fit, alpha)]
    else:
        out.append(_check_heywood(fit))
        if fit.df > 0:
            out += [
                _check_chisq(fit, alpha),
                _check_cfi(fit, "cfi"),
                _check_cfi(fit, "tli"),
                _check_rmsea(fit),
                _check_srmr(fit),
            ]
        else:
            out.append(_check_saturated(fit))
        if fit.latent:
            out.append(_check_loadings(fit))
        if len(fit.reliability):
            out += [_check_reliability(fit), _check_ave(fit)]
        disc = _check_discriminant(fit)
        if disc is not None:
            out.append(disc)
        if fit.df > 0:
            out += [_check_residuals(fit), _check_modindices(fit)]
        out += [_check_sample_size(fit), _check_normality(fit, alpha)]
    for r in out:
        r.details.setdefault("series", r.key)
        r.details.setdefault("nobs", fit.nobs)
        r.details.setdefault("kind", fit.kind)
    return out


def _check_convergence(fit: SEMResult) -> BiResult:
    ok = fit.converged
    return bi_result(
        key="sem_convergence",
        outcome="converged" if ok else "not_converged",
        test=("Estimation converged", "Estimasi konvergen"),
        checks=(
            "Did the computer find a stable best solution for the model?",
            "Apakah komputer menemukan solusi terbaik yang stabil untuk model?",
        ),
        verdict=(
            f"Yes: the estimation settled on a solution after {fit.iterations} steps.",
            f"Ya: estimasi mencapai solusi setelah {fit.iterations} langkah.",
        )
        if ok
        else (
            "No: the estimation did not settle on a stable solution.",
            "Tidak: estimasi tidak mencapai solusi yang stabil.",
        ),
        meaning=(
            "The numbers below are the model's best estimates and can be read.",
            "Angka-angka di bawah adalah estimasi terbaik model dan dapat dibaca.",
        )
        if ok
        else (
            "None of the numbers can be trusted: they may be far from the best solution.",
            "Tidak ada angka yang bisa dipercaya: angka-angka itu mungkin jauh dari solusi terbaik.",
        ),
        next_step=("Read the fit and the loadings.", "Baca kecocokan model dan loading-nya.")
        if ok
        else (
            "Check the model text for mistakes, make sure each factor has at least three items, look for items "
            "on very different scales, and consider a simpler model first.",
            "Periksa teks model dari kesalahan, pastikan tiap faktor punya minimal tiga butir, cari butir dengan "
            "skala yang sangat berbeda, dan pertimbangkan model yang lebih sederhana dulu.",
        ),
        problem=not ok,
        details={"iterations": fit.iterations},
    )


def _check_identification(fit: SEMResult) -> BiResult:
    info = identification_issues(fit)
    df = info["df"]
    problems_en: list[str] = []
    problems_id: list[str] = []
    if df < 0:
        problems_en.append(
            f"the model has more free parameters than the data has variances and covariances (df = {df})"
        )
        problems_id.append(
            f"model punya lebih banyak parameter bebas daripada varians dan kovarians dalam data (df = {df})"
        )
    if info["one"]:
        problems_en.append(f"{_names(info['one'])} has only one item and its error variance is not fixed")
        problems_id.append(
            f"{_names(info['one'], 'id')} hanya punya satu butir dan varians galatnya tidak ditetapkan"
        )
    if info["two_alone"]:
        problems_en.append(
            f"{_names(info['two_alone'])} has only two items and is not linked to another factor"
        )
        problems_id.append(
            f"{_names(info['two_alone'], 'id')} hanya punya dua butir dan tidak terhubung dengan faktor lain"
        )
    if not info["info_ok"]:
        problems_en.append("the information matrix is singular, so some parameters cannot be pinned down")
        problems_id.append("matriks informasi singular, sehingga sebagian parameter tidak dapat ditentukan")
    two_items = [f for f, ind in fit.indicators.items() if len(ind) == 2 and f not in info["two_alone"]]
    if problems_en:
        verdict = (
            "The model is not identified: " + "; ".join(problems_en) + ".",
            "Model tidak teridentifikasi: " + "; ".join(problems_id) + ".",
        )
        meaning = (
            "An unidentified model has many equally good answers, so its estimates and standard errors are "
            "meaningless (Kline, 2016, Ch. 6).",
            "Model yang tidak teridentifikasi punya banyak jawaban yang sama baiknya, sehingga estimasi dan "
            "standard error-nya tidak bermakna (Kline, 2016, Bab 6).",
        )
        nxt = (
            "Give every factor at least three items (or fix the scale of single items), remove parameters, or "
            "add constraints until df is 0 or more.",
            "Beri setiap faktor minimal tiga butir (atau tetapkan skala butir tunggal), kurangi parameter, atau "
            "tambahkan batasan sampai df bernilai 0 atau lebih.",
        )
        problem: bool | None = True
    elif two_items:
        verdict = (
            f"The model is identified (df = {df}), but {_names(two_items)} has only two items.",
            f"Model teridentifikasi (df = {df}), tetapi {_names(two_items, 'id')} hanya punya dua butir.",
        )
        meaning = (
            "A two-item factor is identified only through its links with other factors, which makes it fragile "
            "(Brown, 2015, Ch. 3; Kline, 2016).",
            "Faktor dengan dua butir hanya teridentifikasi lewat hubungannya dengan faktor lain, sehingga rapuh "
            "(Brown, 2015, Bab 3; Kline, 2016).",
        )
        nxt = (
            "Report it, and use three or more items per construct in future questionnaires.",
            "Laporkan hal ini, dan gunakan tiga butir atau lebih per konstruk pada kuesioner berikutnya.",
        )
        problem = None
    else:
        verdict = (
            (
                f"The model is identified: df = {df}, and every factor has three or more items or a fixed scale.",
                f"Model teridentifikasi: df = {df}, dan setiap faktor punya tiga butir atau lebih atau skala yang "
                "ditetapkan.",
            )
            if fit.latent
            else (f"The model is identified: df = {df}.", f"Model teridentifikasi: df = {df}.")
        )
        meaning = (
            "The data contain enough information to estimate every parameter once.",
            "Data memuat cukup informasi untuk mengestimasi setiap parameter secara unik.",
        )
        nxt = ("Nothing to do.", "Tidak ada yang perlu dilakukan.")
        problem = False
    return bi_result(
        key="sem_identification",
        outcome="ok" if problem is False else ("two_items" if problem is None else "not_identified"),
        test=("Model identification", "Identifikasi model"),
        checks=(
            "Is there enough information in the data to estimate every parameter? Degrees of freedom (df) count "
            "the variances and covariances in the data minus the free parameters.",
            "Apakah informasi dalam data cukup untuk mengestimasi setiap parameter? Derajat bebas (df) adalah "
            "jumlah varians dan kovarians dalam data dikurangi jumlah parameter bebas.",
        ),
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        problem=problem,
        details=info | {"two_items": two_items},
    )


def _check_heywood(fit: SEMResult) -> BiResult:
    h = heywood_cases(fit)
    neg = h["negative"]
    parts_en: list[str] = []
    parts_id: list[str] = []
    for r in _recs(neg):
        lev = int(round(fit.level * 100))
        ci = f" ({lev}% CI {f3(r.ci_lower)} to {f3(r.ci_upper)})" if np.isfinite(r.se) else ""
        parts_en.append(f"the variance of {r.lhs} is negative ({f3(r.est)}{ci})")
        parts_id.append(f"varians {r.lhs} bernilai negatif ({f3(r.est)}{ci.replace('to', 's.d.')})")
    for r in _recs(h["over_one"]):
        parts_en.append(f"the standardised loading of {r.rhs} on {r.lhs} is {f3(r.std_all)}, above 1")
        parts_id.append(f"loading terstandar {r.rhs} pada {r.lhs} sebesar {f3(r.std_all)}, lebih dari 1")
    for a, b, r in h["r_over_one"]:
        parts_en.append(f"the correlation of {a} and {b} is {f3(r)}, beyond +/-1")
        parts_id.append(f"korelasi {a} dan {b} sebesar {f3(r)}, melewati +/-1")
    if h["not_pd"] and not h["r_over_one"]:
        parts_en.append("the covariance matrix of the latent variables is not positive definite")
        parts_id.append("matriks kovarians variabel laten tidak definit positif")
    if parts_en:
        includes_zero = bool(len(neg)) and bool((neg["ci.upper"] >= 0).all())
        verdict = (
            "There is an impossible estimate (a Heywood case): " + "; ".join(parts_en) + ".",
            "Ada estimasi yang mustahil (kasus Heywood): " + "; ".join(parts_id) + ".",
        )
        meaning = (
            "Variances cannot be below zero and correlations cannot pass 1. Such a result comes from a small "
            "sample, an outlier, a factor with too few items, or a wrong model (Kolenikov & Bollen, 2012)."
            + (
                " Here the confidence interval includes zero, so it may be just sampling noise."
                if includes_zero
                else ""
            ),
            "Varians tidak mungkin di bawah nol dan korelasi tidak mungkin melewati 1. Hasil seperti ini muncul "
            "karena sampel kecil, pencilan, faktor dengan terlalu sedikit butir, atau model yang keliru "
            "(Kolenikov & Bollen, 2012)."
            + (
                " Di sini selang kepercayaannya mencakup nol, jadi mungkin hanya gejolak sampel."
                if includes_zero
                else ""
            ),
        )
        nxt = (
            "Do not interpret the model as it is. Run pm.advise(fit) to weigh fixing the variance at a small "
            "value against changing the model.",
            "Jangan menafsirkan model apa adanya. Jalankan pm.advise(fit) untuk menimbang antara menetapkan "
            "varians pada nilai kecil atau mengubah model.",
        )
        problem: bool | None = True
    else:
        includes_zero = False
        verdict = (
            (
                "All variances are positive, all standardised loadings are within +/-1 and the factor correlations "
                "are possible values.",
                "Semua varians positif, semua loading terstandar berada dalam +/-1, dan korelasi antarfaktor bernilai "
                "wajar.",
            )
            if fit.latent
            else ("All variances are positive.", "Semua varians positif.")
        )
        meaning = (
            "The solution is admissible (no Heywood case).",
            "Solusinya dapat diterima (tidak ada kasus Heywood).",
        )
        nxt = ("Nothing to do.", "Tidak ada yang perlu dilakukan.")
        problem = False
    return bi_result(
        key="sem_heywood",
        outcome="heywood" if problem else "ok",
        test=("Impossible estimates (Heywood case)", "Estimasi mustahil (kasus Heywood)"),
        checks=(
            "Are all estimated variances positive and all correlations between -1 and 1?",
            "Apakah semua varians yang diestimasi positif dan semua korelasi antara -1 dan 1?",
        ),
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        problem=problem,
        details={
            "negative_variances": list(neg["lhs"]),
            "ci_includes_zero": includes_zero,
            "loadings_over_one": [(r.lhs, r.rhs) for r in _recs(h["over_one"])],
            "not_positive_definite": h["not_pd"],
        },
    )


def _check_saturated(fit: SEMResult) -> BiResult:
    return bi_result(
        key="sem_chisq",
        outcome="saturated",
        test=("Model fit (saturated model)", "Kecocokan model (model jenuh)"),
        checks=("Can the model's fit be tested?", "Apakah kecocokan model dapat diuji?"),
        verdict=(
            "No: with df = 0 the model reproduces the data perfectly by construction (a saturated, "
            "just-identified model).",
            "Tidak: dengan df = 0 model pasti mereproduksi data secara sempurna (model jenuh, tepat teridentifikasi).",
        ),
        meaning=(
            "Perfect fit here says nothing about whether the theory is right. A factor with three items, for "
            "example, always fits perfectly.",
            "Kecocokan sempurna di sini tidak membuktikan teorinya benar. Faktor dengan tiga butir, misalnya, "
            "selalu cocok sempurna.",
        ),
        next_step=(
            "Judge the model by its loadings and reliability, or test it as part of a larger model.",
            "Nilai model dari loading dan reliabilitasnya, atau uji sebagai bagian dari model yang lebih besar.",
        ),
        problem=None,
        statistic=0.0,
        statistic_name="df",
    )


def _check_chisq(fit: SEMResult, alpha: float) -> BiResult:
    fm = shown_fit(fit)
    chi, df, p = float(fm["chisq"]), int(fm["df"]), float(fm["pvalue"])
    bad = p < alpha
    large = fit.nobs >= 400
    if bad:
        verdict = (
            f"Chi-square = {f2(chi)} with df = {df}, {p_phrase(p)}: the model does not reproduce the data exactly.",
            f"Chi-square = {f2(chi)} dengan df = {df}, {p_phrase(p)}: model tidak mereproduksi data secara persis.",
        )
        meaning = (
            "Some correlations in the data differ from what the model implies by more than chance."
            + (
                f" With {fit.nobs} cases, the test notices even tiny differences, so judge the size of the misfit "
                "with CFI, RMSEA and SRMR (Kline, 2016)."
                if large
                else " Look at CFI, RMSEA and SRMR to judge how big the misfit is (Kline, 2016)."
            ),
            "Sebagian korelasi dalam data berbeda dari yang diimplikasikan model, lebih dari sekadar kebetulan."
            + (
                f" Dengan {fit.nobs} kasus, uji ini peka terhadap perbedaan yang sangat kecil, jadi nilai besarnya "
                "ketidakcocokan dengan CFI, RMSEA dan SRMR (Kline, 2016)."
                if large
                else " Lihat CFI, RMSEA dan SRMR untuk menilai seberapa besar ketidakcocokannya (Kline, 2016)."
            ),
        )
        nxt = (
            "Report the chi-square honestly, then look at the residual correlations and the other fit indices.",
            "Laporkan chi-square apa adanya, lalu lihat korelasi residual dan indeks kecocokan lainnya.",
        )
    else:
        verdict = (
            f"Chi-square = {f2(chi)} with df = {df}, {p_phrase(p)}: the data do not contradict the model.",
            f"Chi-square = {f2(chi)} dengan df = {df}, {p_phrase(p)}: data tidak bertentangan dengan model.",
        )
        meaning = (
            "The differences between the data and the model are small enough to be chance."
            + (
                " With a small sample the test has little power, so check the other indices too."
                if fit.nobs < N_TYPICAL
                else ""
            ),
            "Perbedaan antara data dan model cukup kecil untuk dianggap kebetulan."
            + (
                " Dengan sampel kecil daya uji ini rendah, jadi periksa juga indeks lainnya."
                if fit.nobs < N_TYPICAL
                else ""
            ),
        )
        nxt = ("Report it with CFI, TLI, RMSEA and SRMR.", "Laporkan bersama CFI, TLI, RMSEA dan SRMR.")
    bs = getattr(fit, "_bollen_stine", None)
    details: dict[str, Any] = {"df": df, "nobs": fit.nobs}
    if bs is not None:
        bs_p = float(bs["pvalue"])
        details["bollen_stine_p"] = bs_p
        verdict = (
            verdict[0]
            + f" The Bollen-Stine bootstrap ({int(bs['n_ok'])} resamples), which does not assume normal data, gives "
            f"p = {format_number(bs_p, 3)}"
            + (
                " and agrees."
                if (bs_p < alpha) == bad
                else ", which disagrees; with non-normal data it is the safer one."
            ),
            verdict[1]
            + f" Bootstrap Bollen-Stine ({int(bs['n_ok'])} sampel ulang), yang tidak mengasumsikan data normal, memberi "
            f"p = {format_number(bs_p, 3)}"
            + (
                " dan sejalan."
                if (bs_p < alpha) == bad
                else ", yang tidak sejalan; pada data tidak normal uji inilah yang lebih aman."
            ),
        )
    return bi_result(
        key="sem_chisq",
        outcome="misfit" if bad else "fit",
        test=(
            "Chi-square test of exact fit" + (f" (scaled, {fit.estimator})" if is_robust(fit) else ""),
            "Uji chi-square kecocokan sempurna" + (f" (terskala, {fit.estimator})" if is_robust(fit) else ""),
        ),
        checks=(
            "Does the model reproduce the variances and covariances of the data exactly?",
            "Apakah model mereproduksi varians dan kovarians data secara persis?",
        ),
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        problem=bad,
        statistic=chi,
        p_value=p,
        alpha=alpha,
        statistic_name="chi-square",
        how_to_read=(
            "A small p-value (below 0.05) means the model does not fit perfectly. Almost no model fits perfectly "
            "in large samples, so this test is reported but rarely decides on its own.",
            "p-value kecil (di bawah 0,05) berarti model tidak cocok sempurna. Hampir tidak ada model yang cocok "
            "sempurna pada sampel besar, jadi uji ini dilaporkan tetapi jarang menjadi penentu tunggal.",
        ),
        details=details,
    )


def _check_cfi(fit: SEMResult, which: str) -> BiResult:
    v = float(shown_fit(fit)[which])
    name = which.upper()
    long_en = "comparative fit index" if which == "cfi" else "Tucker-Lewis index"
    long_id = "comparative fit index" if which == "cfi" else "indeks Tucker-Lewis"
    if v >= CFI_GOOD:
        status, problem = "good", False
        verdict = (
            f"{name} = {f3(v)}, at or above 0.95: good fit.",
            f"{name} = {f3(v)}, minimal 0,95: kecocokan baik.",
        )
    elif v >= CFI_OK:
        status, problem = "ok", None
        verdict = (
            f"{name} = {f3(v)}, between 0.90 and 0.95: acceptable by the older rule, below the stricter one.",
            f"{name} = {f3(v)}, antara 0,90 dan 0,95: dapat diterima menurut aturan lama, di bawah aturan yang lebih ketat.",
        )
    else:
        status, problem = "poor", True
        verdict = (
            f"{name} = {f3(v)}, below 0.90: poor fit.",
            f"{name} = {f3(v)}, di bawah 0,90: kecocokan buruk.",
        )
    return bi_result(
        key=f"sem_{which}",
        outcome=status,
        test=(f"{name} ({long_en})", f"{name} ({long_id})"),
        checks=(
            f"How much better does the model fit than a model where nothing is related? {name} runs from 0 to 1"
            + (" (TLI can pass 1) and it penalises extra parameters." if which == "tli" else "."),
            f"Seberapa jauh model lebih cocok dibanding model tanpa hubungan apa pun? {name} bernilai 0 sampai 1"
            + (
                " (TLI bisa melewati 1) dan memberi penalti untuk parameter tambahan."
                if which == "tli"
                else "."
            ),
        ),
        verdict=verdict,
        meaning=(
            "Hu and Bentler (1999) suggest 0.95 or more; 0.90 is an older, looser rule (Bentler & Bonett, 1980). "
            "These are guidelines, not laws (Marsh et al., 2004).",
            "Hu dan Bentler (1999) menyarankan 0,95 atau lebih; 0,90 adalah aturan lama yang lebih longgar "
            "(Bentler & Bonett, 1980). Angka ini pedoman, bukan hukum (Marsh dkk., 2004).",
        ),
        next_step=("Nothing to do.", "Tidak ada yang perlu dilakukan.")
        if status == "good"
        else (
            "Look at the residual correlations and modification indices to see where the model misses, then run "
            "pm.advise(fit).",
            "Lihat korelasi residual dan indeks modifikasi untuk mengetahui di bagian mana model meleset, lalu "
            "jalankan pm.advise(fit).",
        ),
        problem=problem,
        statistic=v,
        statistic_name=name,
    )


def _check_rmsea(fit: SEMResult) -> BiResult:
    fm = shown_fit(fit)
    v = float(fm["rmsea"])
    lo, hi, pc = float(fm["rmsea.ci.lower"]), float(fm["rmsea.ci.upper"]), float(fm["rmsea.pvalue"])
    status = _rmsea_status(v)
    problem: bool | None = {"good": False, "ok": None, "mediocre": None, "poor": True}[status]
    words = {
        "good": ("good fit", "kecocokan baik"),
        "ok": ("reasonable fit", "kecocokan memadai"),
        "mediocre": ("mediocre fit", "kecocokan sedang"),
        "poor": ("poor fit", "kecocokan buruk"),
    }[status]
    small_df = fit.df < 10 and fit.nobs < N_TYPICAL
    return bi_result(
        key="sem_rmsea",
        outcome=status,
        test=(
            "RMSEA (root mean square error of approximation)",
            "RMSEA (root mean square error of approximation)",
        ),
        checks=(
            "How large is the misfit per degree of freedom, in the population? 0 is perfect.",
            "Seberapa besar ketidakcocokan per derajat bebas, pada populasi? 0 berarti sempurna.",
        ),
        verdict=(
            f"RMSEA = {f3(v)} (90% CI {f3(lo)} to {f3(hi)}): {words[0]}. The chance that the true RMSEA is 0.05 "
            f"or less (p-close) is {format_p(pc)}.",
            f"RMSEA = {f3(v)} (90% CI {f3(lo)} s.d. {f3(hi)}): {words[1]}. Peluang bahwa RMSEA sebenarnya 0,05 "
            f"atau kurang (p-close) adalah {format_p(pc)}.",
        ),
        meaning=(
            "Hu and Bentler (1999) suggest 0.06 or less; Browne and Cudeck (1993) call up to 0.08 reasonable and "
            "above 0.10 poor."
            + (
                " With few df and a small sample RMSEA is often too high, so do not judge by it alone."
                if small_df
                else ""
            ),
            "Hu dan Bentler (1999) menyarankan 0,06 atau kurang; Browne dan Cudeck (1993) menyebut sampai 0,08 "
            "memadai dan di atas 0,10 buruk."
            + (
                " Dengan df sedikit dan sampel kecil RMSEA sering terlalu tinggi, jadi jangan menilai dari RMSEA saja."
                if small_df
                else ""
            ),
        ),
        next_step=("Nothing to do.", "Tidak ada yang perlu dilakukan.")
        if status == "good"
        else (
            "Report it with its interval; see pm.advise(fit) for how to respond.",
            "Laporkan bersama selangnya; lihat pm.advise(fit) untuk cara menanggapinya.",
        ),
        problem=problem,
        statistic=v,
        statistic_name="RMSEA",
        details={"ci_lower": lo, "ci_upper": hi, "p_close": pc},
    )


def _check_srmr(fit: SEMResult) -> BiResult:
    v = float(fit.fit_measures["srmr"])
    if v <= SRMR_GOOD:
        status, problem = "good", False
        word = ("good fit", "kecocokan baik")
    elif v <= SRMR_POOR:
        status, problem = "ok", None
        word = ("borderline fit", "kecocokan batas")
    else:
        status, problem = "poor", True
        word = ("poor fit", "kecocokan buruk")
    return bi_result(
        key="sem_srmr",
        outcome=status,
        test=(
            "SRMR (standardised root mean square residual)",
            "SRMR (standardized root mean square residual)",
        ),
        checks=(
            "On average, how far are the model's correlations from the observed ones?",
            "Rata-rata, seberapa jauh korelasi model dari korelasi yang teramati?",
        ),
        verdict=(f"SRMR = {f3(v)}: {word[0]}.", f"SRMR = {f3(v)}: {word[1]}."),
        meaning=(
            "Hu and Bentler (1999) suggest 0.08 or less. SRMR is the easiest index to picture: an average residual "
            "correlation.",
            "Hu dan Bentler (1999) menyarankan 0,08 atau kurang. SRMR paling mudah dibayangkan: rata-rata korelasi "
            "residual.",
        ),
        next_step=("Nothing to do.", "Tidak ada yang perlu dilakukan.")
        if status == "good"
        else (
            "Find the biggest residual correlations (fit.residual_correlations or fit.plot('residuals')).",
            "Cari korelasi residual terbesar (fit.residual_correlations atau fit.plot('residuals')).",
        ),
        problem=problem,
        statistic=v,
        statistic_name="SRMR",
    )


def _check_loadings(fit: SEMResult) -> BiResult:
    load = fit.loadings()
    load = load[load["rhs"].isin(fit.observed)]
    weak = load[load["std.all"].abs() < LOAD_MIN]
    mid = load[(load["std.all"].abs() >= LOAD_MIN) & (load["std.all"].abs() < LOAD_GOOD)]

    def lst(t: pd.DataFrame) -> str:
        return ", ".join(f"{r.rhs} ({f3(r.std_all)} on {r.lhs})" for r in _recs(t))

    def lst_id(t: pd.DataFrame) -> str:
        return ", ".join(f"{r.rhs} ({f3(r.std_all)} pada {r.lhs})" for r in _recs(t))

    if len(weak):
        problem: bool | None = True
        verdict = (
            f"{len(weak)} item(s) load below 0.50: {lst(weak)}.",
            f"{len(weak)} butir memiliki loading di bawah 0,50: {lst_id(weak)}.",
        )
        meaning = (
            "A loading below 0.50 means the construct explains less than a quarter of the item's variation, so the "
            "item measures mostly something else (Hair et al., 2019).",
            "Loading di bawah 0,50 berarti konstruk menjelaskan kurang dari seperempat variasi butir, sehingga butir "
            "itu sebagian besar mengukur hal lain (Hair dkk., 2019).",
        )
        nxt = (
            "Read the item's wording. Run pm.advise(fit) to weigh dropping it against keeping it for content.",
            "Baca kembali kalimat butirnya. Jalankan pm.advise(fit) untuk menimbang antara membuangnya atau "
            "mempertahankannya demi cakupan isi.",
        )
    elif len(mid):
        problem = None
        verdict = (
            f"All loadings are 0.50 or more, but these are below 0.70: {lst(mid)}.",
            f"Semua loading minimal 0,50, tetapi yang berikut di bawah 0,70: {lst_id(mid)}.",
        )
        meaning = (
            "Hair et al. (2019) call 0.50 the minimum and 0.70 or more ideal (then the construct explains about "
            "half of the item).",
            "Hair dkk. (2019) menyebut 0,50 sebagai batas minimum dan 0,70 atau lebih sebagai ideal (konstruk "
            "menjelaskan sekitar separuh variasi butir).",
        )
        nxt = (
            "Keep these items if reliability (omega) and AVE are fine; mention them in your write-up.",
            "Pertahankan butir-butir ini jika reliabilitas (omega) dan AVE memadai; sebutkan dalam laporan Anda.",
        )
    else:
        problem = False
        verdict = (
            f"All {len(load)} standardised loadings are 0.70 or more.",
            f"Semua {len(load)} loading terstandar bernilai 0,70 atau lebih.",
        )
        meaning = (
            "Every item reflects its construct strongly.",
            "Setiap butir mencerminkan konstruknya dengan kuat.",
        )
        nxt = ("Nothing to do.", "Tidak ada yang perlu dilakukan.")
    return bi_result(
        key="sem_loadings",
        outcome="weak" if problem else ("moderate" if problem is None else "strong"),
        test=("Standardised loadings", "Loading terstandar"),
        checks=(
            "Does each item reflect its construct strongly? A standardised loading is the correlation between the "
            "item and its construct.",
            "Apakah setiap butir mencerminkan konstruknya dengan kuat? Loading terstandar adalah korelasi antara "
            "butir dan konstruknya.",
        ),
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        problem=problem,
        statistic=float(load["std.all"].abs().min()) if len(load) else None,
        statistic_name="min. loading (std.all)",
        details={
            "weak": list(weak["rhs"]),
            "moderate": list(mid["rhs"]),
            "weak_factor": list(weak["lhs"]),
            "items_per_factor": {f: len(v) for f, v in fit.indicators.items()},
        },
    )


def _check_reliability(fit: SEMResult) -> BiResult:
    rel = fit.reliability
    low = rel[rel["omega"] < OMEGA_MIN]
    txt = ", ".join(f"{f} = {f3(v)}" for f, v in rel["omega"].items())
    if len(low):
        problem: bool | None = True
        verdict = (
            f"Omega: {txt}. Below 0.70: {_names(list(low.index))}.",
            f"Omega: {txt}. Di bawah 0,70: {_names(list(low.index), 'id')}.",
        )
        nxt = (
            "Look at the weakest items of these constructs; adding better items raises reliability.",
            "Periksa butir terlemah dari konstruk tersebut; menambah butir yang lebih baik akan menaikkan reliabilitas.",
        )
    else:
        problem = False
        verdict = (
            f"Omega: {txt}. All are 0.70 or more.",
            f"Omega: {txt}. Semuanya 0,70 atau lebih.",
        )
        nxt = ("Report omega for each construct.", "Laporkan omega untuk setiap konstruk.")
    return bi_result(
        key="sem_reliability",
        outcome="low" if problem else "ok",
        test=("Composite reliability (omega)", "Reliabilitas komposit (omega)"),
        checks=(
            "Do the items of each construct, added up, give a consistent score? Omega is the share of the variance "
            "of the summed items that comes from the construct (McDonald, 1999).",
            "Apakah butir-butir tiap konstruk, bila dijumlahkan, memberi skor yang konsisten? Omega adalah porsi "
            "varians jumlah butir yang berasal dari konstruk (McDonald, 1999).",
        ),
        verdict=verdict,
        meaning=(
            "Hair et al. (2019) suggest 0.70 or more. Omega uses the loadings, so unlike Cronbach's alpha it does "
            "not assume every item is equally good.",
            "Hair dkk. (2019) menyarankan 0,70 atau lebih. Omega memakai loading, sehingga, berbeda dari alpha "
            "Cronbach, omega tidak menganggap semua butir sama baiknya.",
        ),
        next_step=nxt,
        problem=problem,
        statistic=float(rel["omega"].min()),
        statistic_name="min. omega",
        details={"low": list(low.index)},
    )


def _check_ave(fit: SEMResult) -> BiResult:
    rel = fit.reliability
    low = rel[rel["ave"] < AVE_MIN]
    txt = ", ".join(f"{f} = {f3(v)}" for f, v in rel["ave"].items())
    problem = bool(len(low))
    return bi_result(
        key="sem_ave",
        outcome="low" if problem else "ok",
        test=("Convergent validity (AVE)", "Validitas konvergen (AVE)"),
        checks=(
            "Does each construct explain at least half of the variation of its items? AVE (average variance "
            "extracted) is that share, averaged over the items.",
            "Apakah setiap konstruk menjelaskan minimal separuh variasi butir-butirnya? AVE (average variance "
            "extracted) adalah porsi tersebut, dirata-ratakan atas butir.",
        ),
        verdict=(
            f"AVE: {txt}."
            + (f" Below 0.50: {_names(list(low.index))}." if problem else " All are 0.50 or more."),
            f"AVE: {txt}."
            + (
                f" Di bawah 0,50: {_names(list(low.index), 'id')}."
                if problem
                else " Semuanya 0,50 atau lebih."
            ),
        ),
        meaning=(
            "Fornell and Larcker (1981) ask for 0.50 or more; below that, measurement error outweighs the construct "
            "in its items. If omega is still 0.70 or more, many authors accept an AVE a little below 0.50.",
            "Fornell dan Larcker (1981) mensyaratkan 0,50 atau lebih; di bawah itu, kesalahan pengukuran lebih besar "
            "daripada konstruk dalam butir-butirnya. Jika omega tetap 0,70 atau lebih, banyak penulis menerima AVE "
            "yang sedikit di bawah 0,50.",
        ),
        next_step=(
            "Check the items with the weakest loadings in these constructs.",
            "Periksa butir dengan loading terlemah pada konstruk tersebut.",
        )
        if problem
        else ("Report AVE for each construct.", "Laporkan AVE untuk setiap konstruk."),
        problem=problem,
        statistic=float(rel["ave"].min()),
        statistic_name="min. AVE",
        details={"low": list(low.index)},
    )


def _check_discriminant(fit: SEMResult) -> BiResult | None:
    fc = fit.factor_correlations
    if len(fc) < 2:
        return None
    from .sem import nested

    pairs_r = []
    names = list(fc.index)
    # a first-order factor and the higher-order factor it measures are not separate constructs
    apart = [(a, b) for i, a in enumerate(names) for b in names[i + 1 :] if not nested(fit._spec, a, b)]
    if not apart:
        return None
    for a, b in apart:
        if abs(fc.loc[a, b]) > R_MAX:
            pairs_r.append((a, b, float(fc.loc[a, b])))
    pairs_h = []
    if fit.htmt is not None:
        hn = list(fit.htmt.index)
        for i, a in enumerate(hn):
            for b in hn[i + 1 :]:
                if fit.htmt.loc[a, b] > HTMT_MAX:
                    pairs_h.append((a, b, float(fit.htmt.loc[a, b])))
    fl = []
    rel = fit.reliability
    for a, b in apart:
        if a in rel.index and b in rel.index:
            r2 = fc.loc[a, b] ** 2
            if r2 > rel.loc[a, "ave"] or r2 > rel.loc[b, "ave"]:
                fl.append((a, b))
    max_h = (
        float(np.nanmax(fit.htmt.to_numpy()[np.triu_indices(len(fit.htmt), 1)]))
        if fit.htmt is not None
        else None
    )
    max_r = float(max(abs(fc.loc[a, b]) for a, b in apart))
    problem: bool | None
    linked: list[tuple[str, str]] = []
    if pairs_r or pairs_h:
        problem = True
        bits_en = [f"{a} and {b} correlate {f2(r)}" for a, b, r in pairs_r] + [
            f"HTMT of {a} and {b} is {f2(h)}" for a, b, h in pairs_h
        ]
        bits_id = [f"{a} dan {b} berkorelasi {f2(r)}" for a, b, r in pairs_r] + [
            f"HTMT {a} dan {b} sebesar {f2(h)}" for a, b, h in pairs_h
        ]
        verdict = (
            "Some constructs may not be distinct: " + "; ".join(bits_en) + ".",
            "Sebagian konstruk mungkin tidak berbeda: " + "; ".join(bits_id) + ".",
        )
        regs = fit.regressions()
        paths = set(zip(regs["lhs"], regs["rhs"], strict=True))
        linked = list(
            dict.fromkeys((a, b) for a, b, _ in pairs_r + pairs_h if (a, b) in paths or (b, a) in paths)
        )
        note_en = note_id = ""
        if linked:
            a, b = linked[0]
            note_en = (
                f" Here one of {a} and {b} predicts the other directly, so a high correlation can also reflect a "
                "strong effect (for example the same construct measured twice); HTMT, which uses only the items, is "
                "the better guide."
            )
            note_id = (
                f" Di sini salah satu dari {a} dan {b} memprediksi yang lain secara langsung, sehingga korelasi yang "
                "tinggi juga bisa mencerminkan pengaruh yang kuat (misalnya konstruk yang sama diukur dua kali); HTMT, "
                "yang hanya memakai butir, adalah panduan yang lebih baik."
            )
        meaning = (
            "Above 0.85 two constructs behave almost like one (Brown, 2015; Henseler et al., 2015), so their separate "
            "effects are hard to tell apart." + note_en,
            "Di atas 0,85 dua konstruk berperilaku hampir seperti satu (Brown, 2015; Henseler dkk., 2015), sehingga "
            "pengaruh masing-masing sulit dibedakan." + note_id,
        )
        nxt = (
            "Run pm.advise(fit): compare with a model that merges them, or revise the items.",
            "Jalankan pm.advise(fit): bandingkan dengan model yang menggabungkan keduanya, atau perbaiki butirnya.",
        )
    elif fl:
        problem = None
        verdict = (
            f"HTMT and factor correlations are below 0.85, but the Fornell-Larcker rule fails for {_names([f'{a}-{b}' for a, b in fl])}.",
            f"HTMT dan korelasi antarfaktor di bawah 0,85, tetapi kriteria Fornell-Larcker tidak terpenuhi untuk {_names([f'{a}-{b}' for a, b in fl], 'id')}.",
        )
        meaning = (
            "The Fornell-Larcker rule (AVE of each construct above their squared correlation) is strict and often "
            "fails when AVE is low; HTMT is the more trusted test (Henseler et al., 2015).",
            "Kriteria Fornell-Larcker (AVE tiap konstruk lebih besar dari kuadrat korelasinya) ketat dan sering gagal "
            "bila AVE rendah; HTMT adalah uji yang lebih dipercaya (Henseler dkk., 2015).",
        )
        nxt = (
            "Report HTMT as your main evidence and mention the Fornell-Larcker result.",
            "Laporkan HTMT sebagai bukti utama dan sebutkan hasil Fornell-Larcker.",
        )
    else:
        problem = False
        verdict = (
            f"The largest factor correlation is {f2(max_r)}"
            + (f" and the largest HTMT is {f2(max_h)}" if max_h is not None else "")
            + ", both below 0.85, and every AVE is above the squared correlations (Fornell-Larcker).",
            f"Korelasi antarfaktor terbesar {f2(max_r)}"
            + (f" dan HTMT terbesar {f2(max_h)}" if max_h is not None else "")
            + ", keduanya di bawah 0,85, dan setiap AVE lebih besar dari kuadrat korelasi (Fornell-Larcker).",
        )
        meaning = (
            "The constructs are distinct from one another.",
            "Konstruk-konstruk berbeda satu sama lain.",
        )
        nxt = ("Report HTMT in your validity table.", "Laporkan HTMT dalam tabel validitas Anda.")
    return bi_result(
        key="sem_discriminant",
        outcome="poor" if problem else ("fornell_larcker" if problem is None else "ok"),
        test=("Discriminant validity (HTMT, correlations)", "Validitas diskriminan (HTMT, korelasi)"),
        checks=(
            "Are the constructs really different from one another? HTMT (heterotrait-monotrait ratio) compares how "
            "strongly items of different constructs correlate with how strongly items of the same construct do.",
            "Apakah konstruk-konstruk benar-benar berbeda satu sama lain? HTMT (heterotrait-monotrait ratio) "
            "membandingkan kuatnya korelasi antarbutir dari konstruk berbeda dengan antarbutir dari konstruk yang sama.",
        ),
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        problem=problem,
        statistic=max_h if max_h is not None else max_r,
        statistic_name="max. HTMT" if max_h is not None else "max. r",
        details={
            "pairs_r": pairs_r,
            "pairs_htmt": pairs_h,
            "fornell_larcker_fail": fl,
            "linked": linked if problem else [],
        },
    )


def _top_residuals(fit: SEMResult, k: int = 3) -> list[tuple[str, str, float]]:
    res = fit.residual_correlations
    names = list(res.index)
    vals = []
    for i, a in enumerate(names):
        for b in names[:i]:
            vals.append((b, a, float(res.iloc[i, names.index(b)])))
    vals.sort(key=lambda t: -abs(t[2]))
    return vals[:k]


def _check_residuals(fit: SEMResult) -> BiResult:
    top = _top_residuals(fit, 50)
    big = [t for t in top if abs(t[2]) > RES_BIG]
    problem: bool | None = None if big else False
    show = big[:3]
    txt_en = ", ".join(f"{a}-{b} ({f2(r)})" for a, b, r in show)
    zinfo = _std_residual_summary(fit)
    extra = ("", "")
    if zinfo is not None:
        n_big, (za, zb, zv) = zinfo
        extra = (
            f" Standardised residuals (z): {n_big} pair(s) beyond +/-2.58; the largest is {za}-{zb} (z = {f2(zv)}).",
            f" Residual terstandar (z): {n_big} pasangan melewati +/-2,58; yang terbesar {za}-{zb} (z = {f2(zv)}).",
        )
    return bi_result(
        key="sem_residuals",
        outcome="large" if big else "small",
        test=("Residual correlations", "Korelasi residual"),
        checks=(
            "Which pairs of items does the model reproduce badly? A residual correlation is the observed correlation "
            "minus the one the model implies.",
            "Pasangan butir mana yang direproduksi model dengan buruk? Korelasi residual adalah korelasi teramati "
            "dikurangi korelasi yang diimplikasikan model.",
        ),
        verdict=(
            f"{len(big)} pair(s) differ by more than 0.10, the largest: {txt_en}." + extra[0],
            f"{len(big)} pasangan berbeda lebih dari 0,10, yang terbesar: {txt_en}." + extra[1],
        )
        if big
        else (
            f"No residual correlation is beyond +/-0.10 (largest {f2(top[0][2]) if top else '0'})."
            + extra[0],
            f"Tidak ada korelasi residual yang melewati +/-0,10 (terbesar {f2(top[0][2]) if top else '0'})."
            + extra[1],
        ),
        meaning=(
            "Kline (2016) treats residual correlations beyond 0.10 as worth a look: the model misses the link "
            "between those items, for example because of similar wording or a shared method.",
            "Kline (2016) menganggap korelasi residual di atas 0,10 perlu diperhatikan: model melewatkan hubungan "
            "antara butir-butir itu, misalnya karena kalimatnya mirip atau metodenya sama.",
        )
        if big
        else (
            (
                "The model reproduces every pair of items well in correlation terms. Some standardised residuals "
                "pass 2.58, which in larger samples flags misses too small to matter (Brown, 2015).",
                "Model mereproduksi setiap pasangan butir dengan baik dalam ukuran korelasi. Beberapa residual "
                "terstandar melewati 2,58, yang pada sampel besar menandai selisih yang terlalu kecil untuk "
                "dipersoalkan (Brown, 2015).",
            )
            if zinfo is not None and zinfo[0] > 0
            else (
                "The model reproduces every pair of items well.",
                "Model mereproduksi setiap pasangan butir dengan baik.",
            )
        ),
        next_step=(
            "Read those items side by side. A residual covariance is justified only by a reason you can name before "
            "looking at the data.",
            "Baca butir-butir itu berdampingan. Kovarians residual hanya layak ditambahkan jika ada alasan yang bisa "
            "Anda sebutkan sebelum melihat data.",
        )
        if big
        else ("Nothing to do.", "Tidak ada yang perlu dilakukan."),
        problem=problem,
        statistic=float(abs(top[0][2])) if top else 0.0,
        statistic_name="max. |r residual|",
        details={
            "large": big,
            "std_residuals_beyond_2.58": None if zinfo is None else zinfo[0],
            "max_std_residual": None if zinfo is None else zinfo[1],
        },
    )


def _std_residual_summary(fit: SEMResult) -> tuple[int, tuple[str, str, float]] | None:
    """Count of |standardised residual| > 2.58 and the largest one (Brown, 2015), when available."""
    try:
        z = fit.residuals("standardized")
    except (ValueError, np.linalg.LinAlgError):
        return None
    obs = list(z.index)
    pairs = [(obs[i], obs[j], float(z.iat[i, j])) for j in range(len(obs)) for i in range(j + 1, len(obs))]
    pairs = [t for t in pairs if np.isfinite(t[2])]
    if not pairs:
        return None
    worst = max(pairs, key=lambda t: abs(t[2]))
    return sum(abs(t[2]) > 2.58 for t in pairs), (worst[1], worst[0], worst[2])


def _check_modindices(fit: SEMResult) -> BiResult:
    mi = fit.modification_indices
    big = mi[mi["mi"] > MI_BIG] if len(mi) else mi
    if len(big):
        top = big.iloc[0]
        desc_en, desc_id = describe_mi(top)
        verdict = (
            f"{len(big)} modification index(es) are above 10. The largest is {f2(top['mi'])}: {desc_en}"
            f" (expected change {f2(top['epc'])}, standardised {f2(top['sepc.all'])}).",
            f"{len(big)} indeks modifikasi di atas 10. Yang terbesar {f2(top['mi'])}: {desc_id}"
            f" (perkiraan perubahan {f2(top['epc'])}, terstandar {f2(top['sepc.all'])}).",
        )
        problem: bool | None = None
    else:
        verdict = (
            "No modification index is above 10.",
            "Tidak ada indeks modifikasi yang di atas 10.",
        )
        problem = False
    return bi_result(
        key="sem_modindices",
        outcome="large" if len(big) else "small",
        test=("Modification indices", "Indeks modifikasi (modification indices)"),
        checks=(
            "Which single added parameter would improve the fit most? A modification index (MI) is the expected "
            "drop in chi-square if that parameter were added.",
            "Parameter tambahan mana yang paling memperbaiki kecocokan? Indeks modifikasi (MI) adalah perkiraan "
            "penurunan chi-square bila parameter itu ditambahkan.",
        ),
        verdict=verdict,
        meaning=(
            "A large MI shows where the model misses, not what is true. Adding parameters because the data suggest "
            "them makes the model fit this sample by chance and fail in the next one (MacCallum et al., 1992).",
            "MI yang besar menunjukkan di mana model meleset, bukan apa yang benar. Menambah parameter hanya karena "
            "disarankan data membuat model cocok dengan sampel ini secara kebetulan dan gagal pada sampel berikutnya "
            "(MacCallum dkk., 1992).",
        ),
        next_step=(
            "Add a parameter only if theory or item wording clearly supports it, one at a time, and report every "
            "change.",
            "Tambahkan parameter hanya jika teori atau kalimat butir jelas mendukungnya, satu per satu, dan laporkan "
            "setiap perubahan.",
        )
        if len(big)
        else ("Nothing to do.", "Tidak ada yang perlu dilakukan."),
        problem=problem,
        statistic=float(mi["mi"].iloc[0]) if len(mi) else 0.0,
        statistic_name="max. MI",
        details={"top": big.head(5).to_dict("records") if len(big) else []},
    )


def describe_mi(row: Any) -> Text:
    lhs, op, rhs = row["lhs"], row["op"], row["rhs"]
    if op == "=~":
        return (
            f"let item {rhs} also load on {lhs} (a cross-loading)",
            f"biarkan butir {rhs} juga memiliki loading pada {lhs} (cross-loading)",
        )
    if op == "~~":
        return (
            f"let the errors of {lhs} and {rhs} correlate (a residual covariance)",
            f"biarkan galat {lhs} dan {rhs} berkorelasi (kovarians residual)",
        )
    return (f"add the path {lhs} ~ {rhs}", f"tambahkan jalur {lhs} ~ {rhs}")


def _check_sample_size(fit: SEMResult) -> BiResult:
    n, q = fit.nobs, fit.npar
    ratio = n / q if q else float("inf")
    if n < N_SMALL or ratio < 5:
        problem: bool | None = True
        verdict = (
            f"N = {n} with {q} free parameters ({f2(ratio)} cases per parameter): a small sample for SEM.",
            f"N = {n} dengan {q} parameter bebas ({f2(ratio)} kasus per parameter): sampel kecil untuk SEM.",
        )
        meaning = (
            "With so few cases estimates are unstable, Heywood cases and non-convergence are common, and fit "
            "indices are unreliable (Kline, 2016).",
            "Dengan kasus sesedikit ini, estimasi tidak stabil, kasus Heywood dan kegagalan konvergensi sering "
            "terjadi, dan indeks kecocokan tidak dapat diandalkan (Kline, 2016).",
        )
        nxt = (
            "Collect more data if you can, keep the model simple, and report the sample size as a limitation.",
            "Kumpulkan data tambahan bila memungkinkan, buat model tetap sederhana, dan laporkan ukuran sampel "
            "sebagai keterbatasan.",
        )
    elif n < N_TYPICAL or ratio < 10:
        problem = None
        verdict = (
            f"N = {n} with {q} free parameters ({f2(ratio)} cases per parameter): workable, but below the usual 200.",
            f"N = {n} dengan {q} parameter bebas ({f2(ratio)} kasus per parameter): masih bisa, tetapi di bawah "
            "patokan umum 200.",
        )
        meaning = (
            "Kline (2016) notes that about 200 cases is typical in SEM studies and that 10 to 20 cases per free "
            "parameter is a common guide; smaller samples give wider intervals.",
            "Kline (2016) mencatat bahwa sekitar 200 kasus lazim dalam penelitian SEM dan 10 sampai 20 kasus per "
            "parameter bebas adalah pedoman umum; sampel lebih kecil memberi selang yang lebih lebar.",
        )
        nxt = (
            "Report the sample size; prefer bootstrap intervals (fit.bootstrap()) for indirect effects.",
            "Laporkan ukuran sampel; utamakan selang bootstrap (fit.bootstrap()) untuk efek tidak langsung.",
        )
    else:
        problem = False
        verdict = (
            f"N = {n} with {q} free parameters ({f2(ratio)} cases per parameter).",
            f"N = {n} dengan {q} parameter bebas ({f2(ratio)} kasus per parameter).",
        )
        meaning = (
            "This meets the usual guides of about 200 cases and 10 or more cases per parameter (Kline, 2016).",
            "Ini memenuhi pedoman umum sekitar 200 kasus dan 10 kasus atau lebih per parameter (Kline, 2016).",
        )
        nxt = ("Nothing to do.", "Tidak ada yang perlu dilakukan.")
    return bi_result(
        key="sem_sample_size",
        outcome="small" if problem else ("modest" if problem is None else "ok"),
        test=("Sample size", "Ukuran sampel"),
        checks=(
            "Is the sample large enough for this model?",
            "Apakah sampel cukup besar untuk model ini?",
        ),
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        problem=problem,
        details={"cases_per_parameter": ratio, "npar": q},
    )


def _check_normality(fit: SEMResult, alpha: float) -> BiResult:
    m = fit.mardia
    ps, pk = m["p_skew"], m["p_kurt"]
    bad_s, bad_k = ps < alpha, pk < alpha
    nonnormal = bool(bad_s or bad_k)
    mlr = is_robust(fit)
    problem = nonnormal and not mlr
    what_en = []
    what_id = []
    if bad_s:
        what_en.append("skewness")
        what_id.append("kemencengan (skewness)")
    if bad_k:
        what_en.append("kurtosis")
        what_id.append("keruncingan (kurtosis)")
    return bi_result(
        key="sem_normality",
        outcome=("nonnormal_mlr" if mlr else "nonnormal") if nonnormal else "normal",
        test=("Multivariate normality (Mardia)", "Normalitas multivariat (Mardia)"),
        checks=(
            "Do the items together follow a multivariate normal distribution, as maximum likelihood assumes? "
            "Mardia's tests look at skewness (lopsidedness) and kurtosis (heavy tails).",
            "Apakah butir-butir bersama-sama berdistribusi normal multivariat, seperti yang diasumsikan maximum "
            "likelihood? Uji Mardia melihat kemencengan (skewness) dan keruncingan (kurtosis).",
        ),
        verdict=(
            f"Mardia skewness = {f2(m['b1p'])} (chi-square {f2(m['skew'])}, {p_phrase(ps)}); kurtosis = "
            f"{f2(m['b2p'])} (z = {f2(m['kurtosis'])}, {p_phrase(pk)}). "
            + (
                f"The data depart from normality in {_names(what_en)}."
                if nonnormal
                else "No clear departure from normality."
            ),
            f"Skewness Mardia = {f2(m['b1p'])} (chi-square {f2(m['skew'])}, {p_phrase(ps)}); kurtosis = "
            f"{f2(m['b2p'])} (z = {f2(m['kurtosis'])}, {p_phrase(pk)}). "
            + (
                f"Data menyimpang dari normalitas pada {_names(what_id, 'id')}."
                if nonnormal
                else "Tidak ada penyimpangan yang jelas dari normalitas."
            ),
        ),
        meaning=(
            f"You used {fit.estimator}, whose robust standard errors and scaled chi-square already allow for "
            "non-normal data ("
            + ("Satorra & Bentler, 1994" if fit.estimator == "MLM" else "Yuan & Bentler, 2000")
            + ")."
            if nonnormal and mlr
            else "ML estimates stay fair, but with non-normal data, especially heavy tails, the chi-square tends to be "
            "too large and standard errors too small (Curran et al., 1996)."
            if problem
            else "The usual ML standard errors and chi-square can be trusted on this point.",
            f"Anda memakai {fit.estimator}, yang standard error robust dan chi-square terskalanya sudah "
            "memperhitungkan data yang tidak normal ("
            + ("Satorra & Bentler, 1994" if fit.estimator == "MLM" else "Yuan & Bentler, 2000")
            + ")."
            if nonnormal and mlr
            else "Estimasi ML tetap wajar, tetapi pada data tidak normal, terutama berekor tebal, chi-square cenderung "
            "terlalu besar dan standard error terlalu kecil (Curran dkk., 1996)."
            if problem
            else "Standard error dan chi-square ML yang biasa dapat dipercaya dalam hal ini.",
        ),
        next_step=(
            "Refit with estimator='MLR' (robust standard errors and fit indices) and bootstrap indirect effects "
            "(fit.bootstrap()); run pm.advise(fit) to weigh them.",
            "Estimasi ulang dengan estimator='MLR' (standard error dan indeks kecocokan robust) dan gunakan bootstrap "
            "untuk efek tidak langsung (fit.bootstrap()); jalankan pm.advise(fit) untuk menimbangnya.",
        )
        if problem
        else ("Nothing to do.", "Tidak ada yang perlu dilakukan."),
        problem=problem,
        statistic=float(m["kurtosis"]),
        p_value=float(min(ps, pk)),
        alpha=alpha,
        statistic_name="z kurtosis (Mardia)",
        how_to_read=(
            "A p-value below 0.05 means the data are not multivariate normal. Likert items often are not; what "
            "matters is how far they are from normal and how large the sample is.",
            "p-value di bawah 0,05 berarti data tidak normal multivariat. Butir Likert sering tidak normal; yang "
            "penting seberapa jauh penyimpangannya dan seberapa besar sampelnya.",
        ),
        details=dict(m),
    )


def compare_models(a: SEMResult, b: SEMResult, alpha: float = 0.05) -> BiResult:
    """Chi-square difference test (lavaan anova / lavTestLRT) of two nested models."""
    from scipy import stats

    from ._compat import check_alpha

    alpha = check_alpha(alpha)
    if not hasattr(b, "fit_measures") or not hasattr(b, "_spec"):
        raise TypeError(f"compare() needs another fitted pm.cfa()/pm.sem() model, got {type(b).__name__}.")
    if a.estimator != b.estimator or a.missing != b.missing:
        raise ValueError(
            "Fit both models with the same estimator ('ML', 'MLR' or 'MLM') and the same missing-data option before "
            "comparing them."
        )
    if a.nobs != b.nobs or list(a.data.index) != list(b.data.index):
        raise ValueError(
            "The two models were fitted to different rows (check missing values and the data you passed). "
            "A chi-square difference test needs the same respondents in both models."
        )
    if a.df == b.df:
        raise ValueError(
            f"Both models have df = {a.df}, so neither is a restricted version of the other. Compare non-nested "
            "models with AIC and BIC instead (lower is better): fit.fit_measures[['aic', 'bic']]."
        )
    free_m, restricted = (a, b) if a.df < b.df else (b, a)
    f1, f0 = free_m.fit_measures, restricted.fit_measures
    t1, t0 = float(f1["chisq"]), float(f0["chisq"])
    d1, d0 = int(f1["df"]), int(f0["df"])
    ddf = d0 - d1
    robust = is_robust(a)
    if robust:
        c1, c0 = float(f1["chisq.scaling.factor"]), float(f0["chisq.scaling.factor"])
        cd = (d0 * c0 - d1 * c1) / ddf
        diff = (t0 - t1) / cd if cd > 0 else float("nan")
        method = "satorra.bentler.2001"
    else:
        diff = t0 - t1
        method = "standard"
    if np.isfinite(diff) and -1e-6 * (1.0 + abs(t0)) < diff < 0:
        # Equal fit up to the optimizer's tolerance: a tiny negative difference is rounding, not a result.
        diff = 0.0
    p = float(stats.chi2.sf(diff, ddf)) if np.isfinite(diff) and diff >= 0 else float("nan")
    n = a.nobs
    table = pd.DataFrame(
        {
            "Df": [d1, d0],
            "AIC": [float(f1["aic"]), float(f0["aic"])],
            "BIC": [float(f1["bic"]), float(f0["bic"])],
            "Chisq": [t1, t0],
            "Chisq diff": [np.nan, diff],
            "Df diff": [np.nan, ddf],
            "Pr(>Chisq)": [np.nan, p],
        },
        index=["less restricted", "more restricted"],
    )
    if not robust:
        table.insert(5, "RMSEA", [np.nan, float(np.sqrt(max(diff - ddf, 0.0) / (n * ddf)))])
    worse = bool(np.isfinite(p) and p < alpha)
    name = "Satorra-Bentler scaled chi-square difference test" if robust else "Chi-square difference test"
    name_id = "Uji selisih chi-square terskala Satorra-Bentler" if robust else "Uji selisih chi-square"
    aic_pick = "less restricted" if f1["aic"] < f0["aic"] else "more restricted"
    bic_pick = "less restricted" if f1["bic"] < f0["bic"] else "more restricted"
    aic_pick_id = "yang kurang dibatasi" if aic_pick == "less restricted" else "yang lebih dibatasi"
    bic_pick_id = "yang kurang dibatasi" if bic_pick == "less restricted" else "yang lebih dibatasi"
    if not np.isfinite(p):
        verdict = (
            f"The scaled difference could not be computed (the scaling correction is not positive). AIC favours "
            f"the {aic_pick} model and BIC the {bic_pick} model.",
            f"Selisih terskala tidak dapat dihitung (koreksi skalanya tidak positif). AIC memilih model "
            f"{aic_pick_id} dan BIC memilih model {bic_pick_id}.",
        )
        meaning = (
            "The Satorra-Bentler (2001) correction sometimes fails in small samples or with tiny differences between "
            "the models; compare the models with AIC and BIC.",
            "Koreksi Satorra-Bentler (2001) kadang gagal pada sampel kecil atau bila perbedaan kedua model sangat kecil; "
            "bandingkan model dengan AIC dan BIC.",
        )
        nxt = ("Report AIC and BIC of both models.", "Laporkan AIC dan BIC kedua model.")
        problem: bool | None = None
    else:
        verdict = (
            f"Chi-square difference = {f2(diff)} with {ddf} df, {p_phrase(p)}: the more restricted model (df = {d0}) "
            + ("fits significantly worse" if worse else "does not fit significantly worse")
            + f" than the less restricted one (df = {d1}). AIC favours the {aic_pick} model and BIC the {bic_pick} "
            "model.",
            f"Selisih chi-square = {f2(diff)} dengan df {ddf}, {p_phrase(p)}: model yang lebih dibatasi (df = {d0}) "
            + (
                "cocok secara signifikan lebih buruk"
                if worse
                else "tidak cocok secara signifikan lebih buruk"
            )
            + f" dibanding model yang kurang dibatasi (df = {d1}). AIC memilih model {aic_pick_id} dan BIC memilih "
            f"model {bic_pick_id}.",
        )
        meaning = (
            (
                "The restrictions (the fixed or equal parameters, or the merged constructs) do not hold in these data."
                if worse
                else "The simpler model explains the data as well, so by parsimony it is preferred."
            ),
            (
                "Batasan-batasan itu (parameter yang ditetapkan atau disamakan, atau konstruk yang digabung) tidak "
                "berlaku pada data ini."
                if worse
                else "Model yang lebih sederhana menjelaskan data sama baiknya, sehingga lebih dipilih karena "
                "kesederhanaannya."
            ),
        )
        nxt = (
            ("Keep the less restricted model." if worse else "Keep the simpler (more restricted) model.")
            + " The test is valid only if one model is a restricted version of the other (nested).",
            (
                "Pertahankan model yang kurang dibatasi."
                if worse
                else "Pertahankan model yang lebih sederhana."
            )
            + " Uji ini hanya sah bila satu model merupakan versi terbatas dari model lainnya (nested).",
        )
        problem = worse
    return bi_result(
        key="sem_compare",
        outcome="different" if worse else "same",
        test=(name, name_id),
        checks=(
            "Does the model with fewer free parameters fit worse than the one with more?",
            "Apakah model dengan parameter bebas lebih sedikit cocok lebih buruk daripada model dengan parameter "
            "bebas lebih banyak?",
        ),
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        problem=problem,
        statistic=diff if np.isfinite(diff) else None,
        p_value=p if np.isfinite(p) else None,
        alpha=alpha,
        statistic_name="Δ chi-square",
        details={"table": table, "method": method, "df_diff": ddf, "series": "sem_compare"},
    )


# ---------------------------------------------------------------------------------------------------
# Sections (the reading)
# ---------------------------------------------------------------------------------------------------


def _fit_table(fit: SEMResult) -> pd.DataFrame:
    fm = shown_fit(fit)
    rows = [
        ("chi-square", fm["chisq"], "p > 0.05"),
        ("df", fm["df"], ""),
        ("p", fm["pvalue"], "> 0.05"),
        ("CFI", fm["cfi"], ">= 0.95 (0.90)"),
        ("TLI", fm["tli"], ">= 0.95 (0.90)"),
        ("RMSEA", fm["rmsea"], "<= 0.06 (0.08)"),
        ("RMSEA 90% CI (min)", fm["rmsea.ci.lower"], ""),
        ("RMSEA 90% CI (max)", fm["rmsea.ci.upper"], ""),
        ("p-close (RMSEA <= .05)", fm["rmsea.pvalue"], ""),
        ("SRMR", fm["srmr"], "<= 0.08"),
        ("AIC", fm["aic"], ""),
        ("BIC", fm["bic"], ""),
    ]
    tab = pd.DataFrame(rows, columns=["index", "value", "guideline"]).set_index("index")
    tab.index.name = None
    return tab


def build_sections(fit: SEMResult) -> list[Section]:
    secs: list[Section] = []
    n_lat = len(fit.latent)
    drop_en = f" ({fit.n_dropped} rows with missing values were dropped)" if fit.n_dropped else ""
    drop_id = f" ({fit.n_dropped} baris dengan nilai kosong dibuang)" if fit.n_dropped else ""
    scale = (
        (
            "each factor's variance is fixed to 1 (std_lv=True)",
            "varians setiap faktor ditetapkan 1 (std_lv=True)",
        )
        if fit.std_lv
        else (
            "each factor takes the scale of its first item (loading fixed to 1)",
            "setiap faktor memakai skala butir pertamanya (loading ditetapkan 1)",
        )
    )
    lines: list[Text | Msg] = [
        (
            f"{fit.nobs} rows were used{drop_en}. The model has {n_lat} latent variable(s) ({_names(fit.latent)}) "
            f"and {len(fit.observed)} observed variables, with {fit.npar} free parameters and {fit.df} degrees of "
            "freedom (df: how many variances and covariances the model does not simply copy; more df makes the "
            "fit test stricter).",
            f"{fit.nobs} baris data digunakan{drop_id}. Model memiliki {n_lat} variabel laten ({_names(fit.latent, 'id')}) "
            f"dan {len(fit.observed)} variabel teramati, dengan {fit.npar} parameter bebas dan derajat bebas {fit.df} "
            "(df: banyaknya varians dan kovarians yang tidak sekadar disalin oleh model; df lebih besar membuat uji "
            "kecocokan lebih ketat).",
        ),
        (
            (
                "Estimated by robust maximum likelihood (MLR), as lavaan's estimator = 'MLR': the usual ML "
                "estimates with Huber-White (sandwich) standard errors and a Yuan-Bentler scaled chi-square, which "
                "stay valid when the data are not normal (Yuan & Bentler, 2000)"
                if fit.estimator == "MLR"
                else "Estimated by maximum likelihood with robust standard errors and the Satorra-Bentler scaled "
                "chi-square (MLM), as lavaan's estimator = 'MLM', which stay valid when the data are not normal "
                "(Satorra & Bentler, 1994)"
                if fit.estimator == "MLM"
                else "Estimated by maximum likelihood (ML), as in R's lavaan"
            )
            + f"; {scale[0]}. "
            + ("The estimation converged." if fit.converged else "The estimation did NOT converge."),
            (
                "Diestimasi dengan maximum likelihood robust (MLR), seperti estimator = 'MLR' di lavaan: estimasi ML "
                "biasa dengan standard error Huber-White (sandwich) dan chi-square terskala Yuan-Bentler, yang tetap "
                "sahih bila data tidak normal (Yuan & Bentler, 2000)"
                if fit.estimator == "MLR"
                else "Diestimasi dengan maximum likelihood dengan standard error robust dan chi-square terskala "
                "Satorra-Bentler (MLM), seperti estimator = 'MLM' di lavaan, yang tetap sahih bila data tidak normal "
                "(Satorra & Bentler, 1994)"
                if fit.estimator == "MLM"
                else "Diestimasi dengan maximum likelihood (ML), seperti lavaan di R"
            )
            + f"; {scale[1]}. "
            + ("Estimasi konvergen." if fit.converged else "Estimasi TIDAK konvergen."),
        ),
    ]
    if fit.missing == "ml":
        x = fit.data[fit.observed].to_numpy(dtype=float)
        pct = 100 * float(np.isnan(x).mean())
        complete = int((~np.isnan(x).any(axis=1)).sum())
        lines.append(
            (
                f"{f2(pct)}% of the answers are missing ({complete} of {fit.nobs} rows are complete). They are "
                "handled by full-information maximum likelihood (FIML), which uses every available answer instead "
                "of dropping incomplete rows (lavaan's missing = 'ml'); the item means are estimated too, and the "
                "fit is judged against the unrestricted model estimated by the EM algorithm. Mardia's test and "
                "HTMT use the complete rows.",
                f"{f2(pct)}% jawaban kosong ({complete} dari {fit.nobs} baris lengkap). Data kosong ditangani dengan "
                "full-information maximum likelihood (FIML), yang memakai setiap jawaban yang tersedia alih-alih "
                "membuang baris yang tidak lengkap (missing = 'ml' di lavaan); rata-rata butir ikut diestimasi, dan "
                "kecocokan dinilai terhadap model tak terbatas yang diestimasi dengan algoritma EM. Uji Mardia dan "
                "HTMT memakai baris yang lengkap.",
            )
        )
    secs.append(Section(title=("The data and the model", "Data dan model"), lines=lines))

    fm = shown_fit(fit)
    if fit.df > 0:
        flines: list[Text | Msg] = [
            (
                f"Chi-square = {f2(fm['chisq'])}, df = {fit.df}, {p_phrase(fm['pvalue'])}. CFI = {f3(fm['cfi'])}, "
                f"TLI = {f3(fm['tli'])}, RMSEA = {f3(fm['rmsea'])} (90% CI {f3(fm['rmsea.ci.lower'])} to "
                f"{f3(fm['rmsea.ci.upper'])}), SRMR = {f3(fm['srmr'])}.",
                f"Chi-square = {f2(fm['chisq'])}, df = {fit.df}, {p_phrase(fm['pvalue'])}. CFI = {f3(fm['cfi'])}, "
                f"TLI = {f3(fm['tli'])}, RMSEA = {f3(fm['rmsea'])} (90% CI {f3(fm['rmsea.ci.lower'])} s.d. "
                f"{f3(fm['rmsea.ci.upper'])}), SRMR = {f3(fm['srmr'])}.",
            ),
            _fit_reading(fit),
        ]
        if is_robust(fit):
            flines.append(
                (
                    f"With {fit.estimator} the chi-square is scaled (scaling factor {f3(fm['chisq.scaling.factor'])}) and CFI, "
                    "TLI and RMSEA are the robust versions (Brosseau-Liard et al., 2012; Brosseau-Liard & Savalei, "
                    "2014). The plain ML values are also in fit.fit_measures.",
                    f"Dengan {fit.estimator} chi-square diskalakan (faktor skala {f3(fm['chisq.scaling.factor'])}) dan CFI, TLI "
                    "serta RMSEA adalah versi robust (Brosseau-Liard dkk., 2012; Brosseau-Liard & Savalei, 2014). "
                    "Nilai ML biasa juga tersedia di fit.fit_measures.",
                )
            )
        flines += [
            (
                "Guidelines (Hu & Bentler, 1999): CFI and TLI 0.95 or more, RMSEA 0.06 or less, SRMR 0.08 or less. "
                "Treat them as guides, not pass/fail rules (Marsh et al., 2004). AIC and BIC compare models fitted "
                "to the same data: lower is better.",
                "Pedoman (Hu & Bentler, 1999): CFI dan TLI 0,95 atau lebih, RMSEA 0,06 atau kurang, SRMR 0,08 atau "
                "kurang. Anggap sebagai pedoman, bukan aturan lulus/gagal (Marsh dkk., 2004). AIC dan BIC dipakai "
                "untuk membandingkan model pada data yang sama: lebih kecil lebih baik.",
            ),
        ]
        secs.append(
            Section(
                title=(
                    "Model fit (does the model reproduce the data)",
                    "Kecocokan model / model fit (apakah model mereproduksi data)",
                ),
                lines=flines,
                table=_fit_table(fit),
                table_id_columns={"value": "nilai", "guideline": "pedoman"},
            )
        )
    else:
        secs.append(
            Section(
                title=("Model fit", "Kecocokan model"),
                lines=[
                    (
                        f"df = {fit.df}: the fit of this model cannot be tested"
                        + (
                            " (it is saturated and reproduces the data exactly)."
                            if fit.df == 0
                            else " (it is not identified)."
                        ),
                        f"df = {fit.df}: kecocokan model ini tidak dapat diuji"
                        + (
                            " (model jenuh dan mereproduksi data secara persis)."
                            if fit.df == 0
                            else " (model tidak teridentifikasi)."
                        ),
                    )
                ],
            )
        )

    load = fit.loadings()
    if len(load):
        tab = load[["lhs", "rhs", "est", "se", "pvalue", "std.all"]].copy()
        tab["pvalue"] = [format_p(v) if np.isfinite(v) else "" for v in tab["pvalue"]]
        r2 = [fit.r2.get(v, np.nan) for v in tab["rhs"]]
        tab["r2"] = r2
        tab = tab.rename(columns={"lhs": "factor", "rhs": "item"}).set_index(["factor", "item"])
        mlines: list[Text | Msg] = []
        for f in fit.latent:
            sub = load[load["lhs"] == f]
            if not len(sub):
                continue
            lo = sub.loc[sub["std.all"].abs().idxmin()]
            hi = sub.loc[sub["std.all"].abs().idxmax()]
            mlines.append(
                (
                    f"{f}: standardised loadings from {f2(lo['std.all'])} ({lo['rhs']}) to {f2(hi['std.all'])} "
                    f"({hi['rhs']}).",
                    f"{f}: loading terstandar dari {f2(lo['std.all'])} ({lo['rhs']}) sampai {f2(hi['std.all'])} "
                    f"({hi['rhs']}).",
                )
            )
        mlines.append(
            (
                "A standardised loading (std.all) is the correlation between an item and its construct; r2 is the "
                "share of the item's variation the construct explains. Hair et al. (2019) suggest 0.70 or more "
                "(0.50 at the least). 'est' is in the item's own units; the first item of each factor is fixed to 1 "
                "and has no p-value.",
                "Loading terstandar (std.all) adalah korelasi antara butir dan konstruknya; r2 adalah porsi variasi "
                "butir yang dijelaskan konstruk. Hair dkk. (2019) menyarankan 0,70 atau lebih (minimal 0,50). 'est' "
                "dalam satuan butir itu sendiri; butir pertama setiap faktor ditetapkan 1 dan tidak punya p-value.",
            )
        )
        secs.append(
            Section(
                title=(
                    "Measurement model (is each construct measured well)",
                    "Model pengukuran / outer model (apakah setiap konstruk terukur dengan baik)",
                ),
                lines=mlines,
                table=tab,
                table_id_columns={"r2": "r2"},
            )
        )

    if len(fit.reliability):
        rel = fit.reliability[["items", "omega", "ave", "sqrt_ave", "max_r"]]
        rlines: list[Text | Msg] = [
            (
                "Omega (composite reliability) is the share of the summed items' variance that comes from the "
                "construct: 0.70 or more is good (Hair et al., 2019). AVE (average variance extracted) is the share of "
                "each item's variation the construct explains, on average: 0.50 or more shows convergent validity "
                "(Fornell & Larcker, 1981). Discriminant validity (Fornell-Larcker): sqrt_ave should be larger than "
                "the construct's largest correlation with another construct (max_r).",
                "Omega (reliabilitas komposit) adalah porsi varians jumlah butir yang berasal dari konstruk: 0,70 atau "
                "lebih tergolong baik (Hair dkk., 2019). AVE (average variance extracted) adalah rata-rata porsi "
                "variasi tiap butir yang dijelaskan konstruk: 0,50 atau lebih menunjukkan validitas konvergen "
                "(Fornell & Larcker, 1981). Validitas diskriminan (Fornell-Larcker): sqrt_ave sebaiknya lebih besar "
                "dari korelasi terbesar konstruk dengan konstruk lain (max_r).",
            )
        ]
        for f, r in fit.reliability.iterrows():
            rlines.append(
                (
                    f"{f}: omega = {f3(r['omega'])}, AVE = {f3(r['ave'])}"
                    + (
                        f"; its largest correlation is {f2(r['max_r'])} (with {r['max_r_with']})."
                        if np.isfinite(r["max_r"])
                        else "."
                    ),
                    f"{f}: omega = {f3(r['omega'])}, AVE = {f3(r['ave'])}"
                    + (
                        f"; korelasi terbesarnya {f2(r['max_r'])} (dengan {r['max_r_with']})."
                        if np.isfinite(r["max_r"])
                        else "."
                    ),
                )
            )
        for f, r in fit.reliability_higher.iterrows():
            rlines.append(
                (
                    f"Higher-order factor {f}: omega_L1 = {f3(r['omega_l1'])}, the share of the variance of its "
                    f"{int(r['items'])} summed items that it explains through its factors (semTools compRelSEM, "
                    "higher =). A first-order factor and the factor it measures are not compared for discriminant "
                    "validity.",
                    f"Faktor orde lebih tinggi {f}: omega_L1 = {f3(r['omega_l1'])}, porsi varians jumlah "
                    f"{int(r['items'])} butirnya yang dijelaskan melalui faktor-faktornya (compRelSEM semTools, "
                    "higher =). Faktor orde pertama dan faktor yang diukurnya tidak dibandingkan untuk validitas "
                    "diskriminan.",
                )
            )
        secs.append(
            Section(
                title=("Reliability and convergent validity", "Reliabilitas dan validitas konvergen"),
                lines=rlines,
                table=rel,
                table_id_columns={"items": "butir"},
            )
        )
    if fit.htmt is not None:
        secs.append(
            Section(
                title=("Discriminant validity: HTMT", "Validitas diskriminan: HTMT"),
                lines=[
                    (
                        "HTMT (heterotrait-monotrait ratio) compares correlations between items of different "
                        "constructs with correlations within a construct. Below 0.85 the constructs are distinct "
                        "(Henseler et al., 2015). HTMT2, which uses geometric means, is in fit.htmt2 (Roemer et al., "
                        "2021).",
                        "HTMT (heterotrait-monotrait ratio) membandingkan korelasi antarbutir dari konstruk berbeda "
                        "dengan korelasi di dalam satu konstruk. Di bawah 0,85 konstruk-konstruk dianggap berbeda "
                        "(Henseler dkk., 2015). HTMT2, yang memakai rata-rata geometrik, tersedia di fit.htmt2 "
                        "(Roemer dkk., 2021).",
                    )
                ],
                table=fit.htmt,
            )
        )

    regs = fit.regressions()
    if len(regs):
        tab = regs[["lhs", "rhs", "label", "est", "se", "z", "pvalue", "std.all"]].copy()
        tab["pvalue"] = [format_p(v) for v in tab["pvalue"]]
        tab["path"] = tab["rhs"] + " -> " + tab["lhs"]
        tab = tab.set_index("path").drop(columns=["lhs", "rhs"])
        slines: list[Text | Msg] = []
        for r in _recs(regs):
            sig = r.pvalue < 0.05
            slines.append(
                (
                    f"{r.rhs} -> {r.lhs}: b = {f3(r.est)}, standardised {f2(r.std_all)}, {p_phrase(r.pvalue)} ("
                    + ("significant" if sig else "not significant")
                    + ").",
                    f"{r.rhs} -> {r.lhs}: b = {f3(r.est)}, terstandar {f2(r.std_all)}, {p_phrase(r.pvalue)} ("
                    + ("signifikan" if sig else "tidak signifikan")
                    + ").",
                )
            )
        ys = list(dict.fromkeys(regs["lhs"]))
        r2txt = ", ".join(f"{y} = {f2(fit.r2.get(y, np.nan))}" for y in ys)
        slines.append(
            (
                f"R-squared (share of each outcome explained by its predictors): {r2txt}.",
                f"R-squared (porsi tiap variabel dependen yang dijelaskan prediktornya): {r2txt}.",
            )
        )
        slines.append(
            (
                "The standardised coefficient (std.all) says by how many standard deviations the outcome moves when "
                "the predictor rises by one standard deviation, holding the other predictors fixed.",
                "Koefisien terstandar (std.all) menunjukkan berapa simpangan baku variabel dependen berubah bila "
                "prediktor naik satu simpangan baku, dengan prediktor lain tetap.",
            )
        )
        secs.append(
            Section(
                title=(
                    "Structural model: the arrows between constructs",
                    "Model struktural (inner model): panah antarkonstruk",
                ),
                lines=slines,
                table=tab,
            )
        )

    if len(fit.latent) >= 2:
        secs.append(
            Section(
                title=("Correlations between the latent variables", "Korelasi antarvariabel laten"),
                lines=[
                    (
                        "Correlations implied by the model, free of measurement error. Above 0.85 two constructs may "
                        "not be distinct (Brown, 2015).",
                        "Korelasi yang diimplikasikan model, bebas dari kesalahan pengukuran. Di atas 0,85 dua "
                        "konstruk mungkin tidak berbeda (Brown, 2015).",
                    )
                ],
                table=fit.factor_correlations,
            )
        )

    if len(fit.defined):
        dlines: list[Text | Msg] = []
        for r in _recs(fit.defined):
            excl = not (r.ci_lower <= 0 <= r.ci_upper)
            dlines.append(
                (
                    f"{r.name} = {r.formula} = {f3(r.est)} (SE {f3(r.se)}, {p_phrase(r.pvalue)}, {int(round(fit.level * 100))}% CI "
                    f"{f3(r.ci_lower)} to {f3(r.ci_upper)}; standardised {f3(r.std_all)}): "
                    + ("the interval excludes 0." if excl else "the interval includes 0."),
                    f"{r.name} = {r.formula} = {f3(r.est)} (SE {f3(r.se)}, {p_phrase(r.pvalue)}, {int(round(fit.level * 100))}% CI "
                    f"{f3(r.ci_lower)} s.d. {f3(r.ci_upper)}; terstandar {f3(r.std_all)}): "
                    + ("selangnya tidak mencakup 0." if excl else "selangnya mencakup 0."),
                )
            )
        dlines.append(
            (
                "Standard errors come from the delta method (Sobel, 1982). A product such as an indirect effect a*b is "
                "often skewed, so a bootstrap interval is preferred (Preacher & Hayes, 2008): run fit.bootstrap(2000).",
                "Standard error dihitung dengan metode delta (Sobel, 1982). Hasil kali seperti efek tidak langsung a*b "
                "sering menceng, sehingga selang bootstrap lebih dianjurkan (Preacher & Hayes, 2008): jalankan "
                "fit.bootstrap(2000).",
            )
        )
        dtab = fit.defined.set_index("name")[
            ["formula", "est", "se", "z", "pvalue", "ci.lower", "ci.upper", "std.all"]
        ].copy()
        dtab["pvalue"] = [format_p(v) for v in dtab["pvalue"]]
        secs.append(
            Section(
                title=(
                    "Defined effects (such as indirect effects)",
                    "Efek yang didefinisikan (misalnya efek tidak langsung)",
                ),
                lines=dlines,
                table=dtab,
                table_id_columns={"formula": "rumus"},
            )
        )

    if fit._boot is not None:
        b = fit._boot
        bc = b.attrs.get("ci") == "bc"
        blines: list[Text | Msg] = [
            (
                ("Bias-corrected" if bc else "Percentile")
                + f" bootstrap with {b.attrs.get('n_boot')} resamples ({int(b['n_ok'].iloc[0])} converged), "
                f"{int(round(b.attrs.get('level', fit.level) * 100))}% intervals. An effect is supported when its "
                "interval excludes 0.",
                ("Bootstrap terkoreksi bias" if bc else "Bootstrap persentil")
                + f" dengan {b.attrs.get('n_boot')} sampel ulang ({int(b['n_ok'].iloc[0])} konvergen), "
                f"selang {int(round(b.attrs.get('level', fit.level) * 100))}%. Suatu efek didukung bila selangnya tidak "
                "mencakup 0.",
            )
        ]
        names_def = list(fit.defined["name"]) if len(fit.defined) else []
        show = b.loc[[i for i in b.index if i in names_def]] if names_def else b
        secs.append(
            Section(
                title=("Bootstrap confidence intervals", "Selang kepercayaan bootstrap"),
                lines=blines,
                table=show.drop(columns=["n_ok"]),
            )
        )

    if fit.df > 0 and len(fit.modification_indices):
        mi = fit.modification_indices
        top = mi[mi["mi"] >= 3.84].head(5)
        if len(top):
            mtab = top.copy()
            mtab.index = [f"{r.lhs} {r.op} {r.rhs}" for r in _recs(top)]
            mtab = mtab[["mi", "epc", "sepc.all"]]
            secs.append(
                Section(
                    title=("Largest modification indices", "Indeks modifikasi terbesar"),
                    lines=[
                        (
                            "Each row is a parameter the model leaves out; mi is the expected drop in chi-square if it "
                            "were added (3.84 is significant at 0.05) and sepc.all its expected standardised value. "
                            "Add one only with a clear theoretical reason, never just to improve fit "
                            "(MacCallum et al., 1992). '=~' is a cross-loading, '~~' a residual covariance.",
                            "Setiap baris adalah parameter yang tidak dimasukkan dalam model; mi adalah perkiraan "
                            "penurunan chi-square bila parameter itu ditambahkan (3,84 signifikan pada 0,05) dan "
                            "sepc.all perkiraan nilai terstandarnya. Tambahkan hanya dengan alasan teoretis yang "
                            "jelas, jangan hanya demi memperbaiki kecocokan (MacCallum dkk., 1992). '=~' adalah "
                            "cross-loading, '~~' adalah kovarians residual.",
                        )
                    ],
                    table=mtab,
                )
            )

    top_res = [t for t in _top_residuals(fit, 50) if abs(t[2]) > RES_BIG][:5]
    if fit.df > 0:
        secs.append(
            Section(
                title=("Residual correlations", "Korelasi residual"),
                lines=[
                    (
                        "Largest differences between observed and model-implied correlations: "
                        + ", ".join(f"{a}-{b} {f2(r)}" for a, b, r in top_res)
                        + ". Pairs beyond +/-0.10 show where the model misses (Kline, 2016); see fit.plot('residuals').",
                        "Selisih terbesar antara korelasi teramati dan korelasi yang diimplikasikan model: "
                        + ", ".join(f"{a}-{b} {f2(r)}" for a, b, r in top_res)
                        + ". Pasangan di luar +/-0,10 menunjukkan bagian yang meleset (Kline, 2016); lihat "
                        "fit.plot('residuals').",
                    )
                    if top_res
                    else (
                        "Every residual correlation is within +/-0.10: the model reproduces each pair of items well.",
                        "Semua korelasi residual berada dalam +/-0,10: model mereproduksi setiap pasangan butir dengan baik.",
                    )
                ],
            )
        )
    return secs


def _fit_reading(fit: SEMResult) -> Text:
    fm = shown_fit(fit)
    good = [
        fm["cfi"] >= CFI_GOOD,
        fm["tli"] >= CFI_GOOD,
        fm["rmsea"] <= RMSEA_GOOD,
        fm["srmr"] <= SRMR_GOOD,
    ]
    poor = [fm["cfi"] < CFI_OK, fm["tli"] < CFI_OK, fm["rmsea"] >= RMSEA_POOR, fm["srmr"] > SRMR_POOR]
    if all(good):
        return (
            "All four indices meet the usual guidelines: the model fits the data well.",
            "Keempat indeks memenuhi pedoman umum: model cocok dengan data.",
        )
    if any(poor):
        return (
            "At least one index points to poor fit: the model misses part of the pattern in the data.",
            "Setidaknya satu indeks menunjukkan kecocokan buruk: model melewatkan sebagian pola dalam data.",
        )
    return (
        "The indices are mixed: some meet the guidelines and some fall a little short, so the fit is acceptable but "
        "not good.",
        "Indeks-indeksnya campuran: sebagian memenuhi pedoman dan sebagian sedikit di bawahnya, jadi kecocokan dapat "
        "diterima tetapi belum baik.",
    )


# ---------------------------------------------------------------------------------------------------
# Write-up
# ---------------------------------------------------------------------------------------------------


def write_up(fit: SEMResult, language: str) -> str:
    fm = shown_fit(fit)
    kind_en = (
        "A confirmatory factor analysis (CFA)" if fit.kind == "cfa" else "A structural equation model (SEM)"
    )
    kind_id = (
        "Analisis faktor konfirmatori (CFA)" if fit.kind == "cfa" else "Model persamaan struktural (SEM)"
    )
    load = fit.loadings()
    load = load[load["rhs"].isin(fit.observed)]
    lo, hi = (float(load["std.all"].min()), float(load["std.all"].max())) if len(load) else (np.nan, np.nan)
    m = fit.mardia
    nonnormal = m["p_kurt"] < 0.05 or m["p_skew"] < 0.05
    if language == "id":
        parts = [
            f"{kind_id} diestimasi dengan "
            + (
                "maximum likelihood dengan koreksi robust Satorra-Bentler (MLM) "
                if fit.estimator == "MLM"
                else "maximum likelihood robust (MLR) "
                if fit.estimator == "MLR"
                else "maximum likelihood "
            )
            + f"(paket plainmetrics, yang hasilnya setara dengan lavaan; Rosseel, 2012) pada {fit.nobs} responden."
            + (
                " Jawaban yang kosong ditangani dengan full-information maximum likelihood (FIML)."
                if fit.missing == "ml"
                else ""
            )
            + (
                f" Chi-square yang dilaporkan adalah chi-square terskala {scaled_name(fit)}, dan CFI, TLI serta RMSEA "
                "adalah versi robust."
                if is_robust(fit)
                else ""
            )
        ]
        if fit.df > 0:
            parts.append(
                f"Model menghasilkan chi-square = {f2(fm['chisq'])} (df = {fit.df}, {p_phrase(fm['pvalue'])}), "
                f"CFI = {f3(fm['cfi'])}, TLI = {f3(fm['tli'])}, RMSEA = {f3(fm['rmsea'])} (90% CI {f3(fm['rmsea.ci.lower'])}"
                f"-{f3(fm['rmsea.ci.upper'])}) dan SRMR = {f3(fm['srmr'])}; dibandingkan dengan pedoman Hu dan Bentler "
                f"(1999), {pick_reading(fit, 'id')}"
            )
            bs = fit._bollen_stine
            if bs is not None:
                parts.append(
                    f"Nilai p bootstrap Bollen-Stine ({int(bs['n_ok'])} sampel ulang) adalah "
                    f"{format_number(float(bs['pvalue']), 3)}."
                )
        if len(load):
            parts.append(f"Loading terstandar berkisar antara {f2(lo)} dan {f2(hi)}.")
        if len(fit.reliability):
            rel = fit.reliability
            parts.append(
                "Reliabilitas komposit (omega) berkisar antara "
                f"{f2(rel['omega'].min())} dan {f2(rel['omega'].max())}, dan AVE antara {f2(rel['ave'].min())} dan "
                f"{f2(rel['ave'].max())}."
            )
        if fit.htmt is not None:
            mx = float(np.max(fit.htmt.to_numpy()[np.triu_indices(len(fit.htmt), 1)]))
            parts.append(
                f"Nilai HTMT tertinggi adalah {f2(mx)}"
                + (
                    ", di bawah batas 0,85 (Henseler dkk., 2015)."
                    if mx < HTMT_MAX
                    else ", melebihi batas 0,85 (Henseler dkk., 2015)."
                )
            )
        regs = fit.regressions()
        for r in _recs(regs):
            parts.append(
                f"Jalur {r.rhs} -> {r.lhs} {'signifikan' if r.pvalue < 0.05 else 'tidak signifikan'} "
                f"(b = {f3(r.est)}, beta = {f2(r.std_all)}, {p_phrase(r.pvalue)})."
            )
        for r in _recs(fit.defined):
            parts.append(
                f"Parameter {r.name} = {f3(r.est)} (SE metode delta {f3(r.se)}, {p_phrase(r.pvalue)}, "
                f"{int(round(fit.level * 100))}% CI {f3(r.ci_lower)} s.d. {f3(r.ci_upper)})."
            )
        if nonnormal and not is_robust(fit):
            parts.append(
                "Uji Mardia menunjukkan data tidak berdistribusi normal multivariat, sehingga standard error dan "
                "chi-square perlu ditafsirkan dengan hati-hati."
            )
        return " ".join(parts)
    parts = [
        f"{kind_en} was estimated by "
        + (
            "maximum likelihood with Satorra-Bentler robust corrections (MLM) "
            if fit.estimator == "MLM"
            else "robust maximum likelihood (MLR) "
            if fit.estimator == "MLR"
            else "maximum likelihood "
        )
        + f"(plainmetrics, which reproduces lavaan; Rosseel, 2012) on {fit.nobs} respondents."
        + (
            " Missing answers were handled by full-information maximum likelihood (FIML)."
            if fit.missing == "ml"
            else ""
        )
        + (
            f" The chi-square reported is the {scaled_name(fit)} scaled chi-square, and CFI, TLI and RMSEA are the "
            "robust versions."
            if is_robust(fit)
            else ""
        )
    ]
    if fit.df > 0:
        parts.append(
            f"The model gave chi-square = {f2(fm['chisq'])} (df = {fit.df}, {p_phrase(fm['pvalue'])}), CFI = "
            f"{f3(fm['cfi'])}, TLI = {f3(fm['tli'])}, RMSEA = {f3(fm['rmsea'])} (90% CI {f3(fm['rmsea.ci.lower'])}-"
            f"{f3(fm['rmsea.ci.upper'])}) and SRMR = {f3(fm['srmr'])}; against the guidelines of Hu and Bentler "
            f"(1999), {pick_reading(fit, 'en')}"
        )
        bs = fit._bollen_stine
        if bs is not None:
            parts.append(
                f"The Bollen-Stine bootstrap p-value ({int(bs['n_ok'])} resamples) was "
                f"{format_number(float(bs['pvalue']), 3)}."
            )
    if len(load):
        parts.append(f"Standardised loadings ranged from {f2(lo)} to {f2(hi)}.")
    if len(fit.reliability):
        rel = fit.reliability
        parts.append(
            f"Composite reliability (omega) ranged from {f2(rel['omega'].min())} to {f2(rel['omega'].max())} and AVE "
            f"from {f2(rel['ave'].min())} to {f2(rel['ave'].max())}."
        )
    if fit.htmt is not None:
        mx = float(np.max(fit.htmt.to_numpy()[np.triu_indices(len(fit.htmt), 1)]))
        parts.append(
            f"The highest HTMT was {f2(mx)}"
            + (
                ", below the 0.85 threshold (Henseler et al., 2015)."
                if mx < HTMT_MAX
                else ", above the 0.85 threshold (Henseler et al., 2015)."
            )
        )
    regs = fit.regressions()
    for r in _recs(regs):
        parts.append(
            f"The path {r.rhs} -> {r.lhs} was {'significant' if r.pvalue < 0.05 else 'not significant'} "
            f"(b = {f3(r.est)}, beta = {f2(r.std_all)}, {p_phrase(r.pvalue)})."
        )
    for r in _recs(fit.defined):
        parts.append(
            f"The parameter {r.name} = {f3(r.est)} (delta-method SE {f3(r.se)}, {p_phrase(r.pvalue)}, "
            f"{int(round(fit.level * 100))}% CI {f3(r.ci_lower)} to {f3(r.ci_upper)})."
        )
    if nonnormal and not is_robust(fit):
        parts.append(
            "Mardia's tests showed that the data were not multivariate normal, so standard errors and the chi-square "
            "should be read with caution."
        )
    return " ".join(parts)


def pick_reading(fit: SEMResult, language: str) -> str:
    en, id_ = _fit_reading(fit)
    text = id_ if language == "id" else en
    return text[0].lower() + text[1:]


# ---------------------------------------------------------------------------------------------------
# Advice
# ---------------------------------------------------------------------------------------------------


def _advice(results: list[Result], ctx: Any) -> Decision | None:
    from ._sem_advice import advise_sem

    return advise_sem(results, ctx)


register_advice("sem", KEYS, _advice)

__all__ = ["build_checks", "build_sections", "write_up", "KEYS", "join"]
