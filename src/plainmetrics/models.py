"""Read a whole fitted regression in plain English.

:func:`explain` works out what kind of model it was given, says what each
coefficient means on a scale people can picture (units, percentages, odds,
rates or percentage points), reports how well the model fits, and runs the
checks that suit that kind of model.
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ._compat import check_alpha
from ._model_report import Coefficient, ModelReport
from ._result import Result, format_number, p_phrase

_CONST_NAMES = {"const", "intercept", "Intercept", "_cons", "(Intercept)"}
_LOG_RE = re.compile(r"^(?:np\.)?log\((.+)\)$")
_CAT_RE = re.compile(r"^(.*)\[T\.(.+)\]$")

# ---------------------------------------------------------------------------
# What kind of model is this?
# ---------------------------------------------------------------------------

_KIND_TEXT = {
    "ols": (
        "Linear regression (OLS)",
        "Ordinary least squares fits a straight-line relationship between the outcome and the "
        "predictors. Each coefficient is the change in the outcome for a one-unit change in that "
        "predictor.",
    ),
    "wls": (
        "Weighted least squares (WLS)",
        "A linear regression that gives some rows more weight than others, usually to correct for "
        "uneven spread of the errors. Coefficients read the same way as in ordinary regression.",
    ),
    "gls": (
        "Generalized least squares (GLS)",
        "A linear regression that allows for errors that are related to each other or unevenly "
        "spread. Coefficients read the same way as in ordinary regression.",
    ),
    "logit": (
        "Logistic regression (logit)",
        "Models the chance of a yes/no outcome. Coefficients are on the log-odds scale, so we turn "
        "them into odds ratios and into changes in percentage points, which are easier to picture.",
    ),
    "probit": (
        "Probit regression",
        "Models the chance of a yes/no outcome using the normal curve. Probit coefficients have no "
        "direct everyday meaning, so we report average changes in percentage points instead.",
    ),
    "poisson": (
        "Poisson regression (counts)",
        "Models a count, such as visits or patents, that can be 0, 1, 2 and so on. Coefficients "
        "work on a multiplying scale, so we report how much each predictor multiplies the "
        "expected count.",
    ),
    "negbin": (
        "Negative binomial regression (counts)",
        "Models a count whose variance is larger than its average, which plain Poisson cannot "
        "handle. Coefficients multiply the expected count, as in Poisson.",
    ),
    "glm": (
        "Generalized linear model (GLM)",
        "A regression that links the predictors to the average outcome through a link function, "
        "with a distribution chosen to suit the outcome.",
    ),
    "quantile": (
        "Quantile regression",
        "Instead of the average outcome, it models one point of the outcome's distribution, such as "
        "the median. That shows how predictors matter for low, typical or high values, and it is "
        "not pulled around by extreme values.",
    ),
    "rlm": (
        "Robust linear regression (RLM)",
        "A linear regression that gives less weight to rows with very large errors, so a few odd "
        "cases cannot steer the results. Coefficients read as in ordinary regression.",
    ),
    "regularized": (
        "Penalised regression (lasso, ridge or elastic net)",
        "A regression that shrinks coefficients toward zero to avoid overfitting. Lasso can set some "
        "to exactly zero, which drops those predictors. It is built for prediction; the usual "
        "p-values and confidence intervals do not apply.",
    ),
    "panel_fe": (
        "Fixed effects panel regression",
        "Uses repeated observations of the same units (people, firms, countries) and compares each "
        "unit with itself over time. Anything about a unit that never changes is removed, even if "
        "you did not measure it.",
    ),
    "panel_re": (
        "Random effects panel regression",
        "Uses repeated observations of the same units and treats each unit's own level as a random "
        "draw. It is more precise than fixed effects but assumes those unit levels are unrelated to "
        "the predictors.",
    ),
    "panel_pooled": (
        "Pooled OLS on panel data",
        "Treats every row as a separate observation and ignores that the same units appear several times.",
    ),
    "panel_other": (
        "Panel regression",
        "A regression on repeated observations of the same units.",
    ),
    "iv": (
        "Instrumental variables regression (IV / 2SLS)",
        "Estimates the effect of a predictor that is tangled up with the error (endogenous) by using "
        "instruments: variables that move the predictor but affect the outcome only through it.",
    ),
}


#: ``_KIND_TEXT`` in Bahasa Indonesia (added in 0.4.0).
_KIND_TEXT_ID = {
    "ols": (
        "Regresi linear (OLS)",
        "Ordinary least squares (kuadrat terkecil biasa) mencocokkan hubungan garis lurus antara variabel "
        "terikat dan prediktor. Setiap koefisien adalah perubahan variabel terikat untuk perubahan satu unit "
        "pada prediktor itu.",
    ),
    "wls": (
        "Weighted least squares (WLS)",
        "Regresi linear yang memberi bobot lebih besar pada sebagian baris, biasanya untuk mengoreksi sebaran "
        "galat yang tidak rata. Koefisiennya dibaca sama seperti pada regresi biasa.",
    ),
    "gls": (
        "Generalized least squares (GLS)",
        "Regresi linear yang mengizinkan galat saling berhubungan atau sebarannya tidak rata. Koefisiennya "
        "dibaca sama seperti pada regresi biasa.",
    ),
    "logit": (
        "Regresi logistik (logit)",
        "Memodelkan peluang hasil ya/tidak. Koefisiennya berada pada skala log-odds, jadi kami mengubahnya "
        "menjadi odds ratio dan perubahan dalam poin persentase, yang lebih mudah dibayangkan.",
    ),
    "probit": (
        "Regresi probit",
        "Memodelkan peluang hasil ya/tidak dengan kurva normal. Koefisien probit tidak punya arti sehari-hari "
        "yang langsung, jadi kami melaporkan perubahan rata-rata dalam poin persentase.",
    ),
    "poisson": (
        "Regresi Poisson (data hitungan)",
        "Memodelkan hitungan, seperti jumlah kunjungan atau paten, yang bisa bernilai 0, 1, 2 dan seterusnya. "
        "Koefisiennya bekerja pada skala perkalian, jadi kami melaporkan berapa kali setiap prediktor "
        "mengalikan hitungan yang diharapkan.",
    ),
    "negbin": (
        "Regresi binomial negatif (data hitungan)",
        "Memodelkan hitungan yang variansnya lebih besar daripada rata-ratanya, yang tidak bisa ditangani "
        "Poisson biasa. Koefisiennya mengalikan hitungan yang diharapkan, seperti pada Poisson.",
    ),
    "glm": (
        "Generalized linear model (GLM)",
        "Regresi yang menghubungkan prediktor dengan rata-rata variabel terikat lewat fungsi link, dengan "
        "distribusi yang dipilih sesuai jenis variabel terikatnya.",
    ),
    "quantile": (
        "Regresi kuantil",
        "Bukan rata-rata, melainkan satu titik dari sebaran variabel terikat yang dimodelkan, misalnya median. "
        "Ini menunjukkan peran prediktor bagi nilai rendah, biasa atau tinggi, dan tidak mudah tertarik oleh "
        "nilai ekstrem.",
    ),
    "rlm": (
        "Regresi linear robust (RLM)",
        "Regresi linear yang memberi bobot lebih kecil pada baris dengan galat sangat besar, sehingga beberapa "
        "kasus aneh tidak bisa menyetir hasil. Koefisiennya dibaca seperti pada regresi biasa.",
    ),
    "regularized": (
        "Regresi berpenalti (lasso, ridge atau elastic net)",
        "Regresi yang menyusutkan koefisien ke arah nol agar tidak overfitting. Lasso bisa membuat sebagian "
        "koefisien tepat nol, sehingga prediktor itu dikeluarkan. Metode ini dibuat untuk prediksi; p-value dan "
        "selang kepercayaan biasa tidak berlaku.",
    ),
    "panel_fe": (
        "Regresi panel fixed effects",
        "Memakai pengamatan berulang atas unit yang sama (orang, perusahaan, negara) dan membandingkan setiap "
        "unit dengan dirinya sendiri dari waktu ke waktu. Semua ciri unit yang tidak pernah berubah ikut "
        "terhapus, walaupun Anda tidak mengukurnya.",
    ),
    "panel_re": (
        "Regresi panel random effects",
        "Memakai pengamatan berulang atas unit yang sama dan menganggap tingkat khas setiap unit sebagai "
        "undian acak. Lebih presisi daripada fixed effects, tetapi mengasumsikan tingkat unit itu tidak "
        "berhubungan dengan prediktor.",
    ),
    "panel_pooled": (
        "Pooled OLS pada data panel",
        "Memperlakukan setiap baris sebagai pengamatan terpisah dan mengabaikan bahwa unit yang sama muncul "
        "beberapa kali.",
    ),
    "panel_other": (
        "Regresi panel",
        "Regresi pada pengamatan berulang atas unit yang sama.",
    ),
    "iv": (
        "Regresi variabel instrumen (IV / 2SLS)",
        "Mengestimasi efek prediktor yang terkait dengan galat (endogen) memakai instrumen: variabel yang "
        "menggerakkan prediktor tetapi memengaruhi variabel terikat hanya lewat prediktor itu.",
    ),
}


def _is_bayesian(obj) -> bool:
    from .bayes import _is_inference_data

    return _is_inference_data(obj)


def model_kind(model) -> str:
    """Name the kind of fitted model, as :func:`explain` sees it.

    Returns one of: "ols", "wls", "gls", "logit", "probit", "poisson",
    "negbin", "glm", "quantile", "rlm", "regularized", "panel_fe",
    "panel_re", "panel_pooled", "panel_other", "iv", "bayes", "cox", or "other";
    or, for categorical and limited outcomes, "ordered", "multinomial",
    "conditional_logit", "tobit", "truncated", "heckman", "beta",
    "fractional", "zero_inflated", "hurdle", "gee" or "re_binary"; or, for
    time series, systems, frontiers and curves (also added in 0.4.0),
    "arima", "var", "vecm", "ardl", "uecm", "garch", "markov", "sur", "3sls",
    "unobserved_components", "exp_smoothing", "ets", "nls", "sfa" and
    "dynamic_panel".
    """
    if _is_bayesian(model):
        return "bayes"
    from ._limited import limited_kind
    from ._registry import extra_kind

    limited = limited_kind(model)
    if limited is not None:
        return limited
    extra = extra_kind(model)
    if extra is not None:
        return extra
    rcls = type(model).__name__
    inner: Any = getattr(model, "model", None)
    cls = type(inner).__name__
    if rcls.startswith("Regularized") or rcls.startswith("L1"):
        return "regularized"
    if hasattr(model, "first_stage"):
        return "iv"
    if cls == "PanelOLS" and inner is not None:
        return (
            "panel_fe"
            if (inner.entity_effects or inner.time_effects or inner.other_effects)
            else "panel_pooled"
        )
    if cls == "RandomEffects":
        return "panel_re"
    if cls == "PooledOLS":
        return "panel_pooled"
    if cls in ("BetweenOLS", "FirstDifferenceOLS", "FamaMacBeth"):
        return "panel_other"
    mapping = {
        "OLS": "ols",
        "WLS": "wls",
        "GLS": "gls",
        "GLSAR": "gls",
        "Logit": "logit",
        "Probit": "probit",
        "Poisson": "poisson",
        "NegativeBinomial": "negbin",
        "NegativeBinomialP": "negbin",
        "GLM": "glm",
        "QuantReg": "quantile",
        "RLM": "rlm",
        "PHReg": "cox",
    }
    return mapping.get(cls, "other")


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _series(x, index=None):
    if isinstance(x, pd.Series):
        return x
    arr = np.asarray(x, dtype=float).ravel()
    return pd.Series(arr, index=index)


def _params_p_ci(model, alpha):
    """Coefficients, p-values and confidence intervals as aligned Series."""
    params = getattr(model, "params", None)
    if params is None:
        raise TypeError("Expected a fitted model with coefficients (.params).")
    if isinstance(params, pd.DataFrame):
        raise TypeError(
            "This model has a table of coefficients (one column per outcome), which explain() "
            "does not read yet. The checks in plainmetrics still work on it where they apply."
        )
    inner: Any = getattr(model, "model", None)
    names = getattr(inner, "exog_names", None)
    params = _series(params, index=names if names is not None and len(names) == np.size(params) else None)
    try:
        pvals = _series(model.pvalues, index=params.index)
    except Exception:  # regularized fits have none
        pvals = pd.Series(np.nan, index=params.index)
    try:
        try:
            ci = model.conf_int(alpha=alpha)
        except TypeError:
            ci = model.conf_int(level=1 - alpha)
        ci = pd.DataFrame(np.asarray(ci, dtype=float), index=params.index)
        low, high = ci.iloc[:, 0], ci.iloc[:, 1]
    except Exception:
        low = high = pd.Series(np.nan, index=params.index)
    return params, pvals, low, high


def _y_name(model) -> str:
    inner: Any = getattr(model, "model", None)
    name = getattr(inner, "endog_names", None)
    if name is None:
        dep = getattr(inner, "dependent", None)
        cols = getattr(dep, "vars", None) or getattr(dep, "cols", None)
        if cols:
            name = cols[0]
    if isinstance(name, (list, tuple)):
        name = name[0] if name else None
    return str(name) if name else "y"


def _num(x, digits=3):
    return format_number(x, digits)


def _ci_text(low, high, level, transform=None, suffix="", digits=None):
    if low is None or high is None or not (np.isfinite(low) and np.isfinite(high)):
        return ""
    if transform is not None:
        low, high = transform(low), transform(high)
    if digits is None:
        digits = 1 if suffix == "%" else 3
    return f" ({level}% confidence interval {_num(low, digits)}{suffix} to {_num(high, digits)}{suffix})"


def _evidence(p, alpha):
    if p is None or not np.isfinite(p):
        return "", None
    if p < alpha:
        return f" The evidence that it is not zero is clear ({p_phrase(p)}).", True
    return f" The evidence is not clear: zero is still a plausible value ({p_phrase(p)}).", False


def _ci_id(low, high, level, transform=None, suffix="", digits=None):
    """The confidence interval in Bahasa Indonesia, built from the same numbers as :func:`_ci_text`."""
    if low is None or high is None or not (np.isfinite(low) and np.isfinite(high)):
        return ""
    if transform is not None:
        low, high = transform(low), transform(high)
    if digits is None:
        digits = 1 if suffix == "%" else 3
    return f" (selang kepercayaan {level}% {_num(low, digits)}{suffix} sampai {_num(high, digits)}{suffix})"


def _evidence_id(p, alpha):
    """The evidence sentence of :func:`_evidence`, in Bahasa Indonesia."""
    if p is None or not np.isfinite(p):
        return ""
    if p < alpha:
        return f" Bukti bahwa efeknya tidak nol cukup jelas ({p_phrase(p)})."
    return f" Buktinya belum jelas: nol masih merupakan nilai yang masuk akal ({p_phrase(p)})."


def _tidy(sentence):
    return sentence.replace(",.", ".").replace(", (", " (")


def _term_label(name: str):
    """Describe a term: ('cat', var, level) | ('inter', a, b) | ('square', var) | ('log', var) | ('plain', name)."""
    m = _CAT_RE.match(name)
    if m:
        var = m.group(1)
        inner = re.match(r"^C\((.+?)(?:,.*)?\)$", var)
        return ("cat", inner.group(1) if inner else var, m.group(2))
    if ":" in name:
        a, b = name.split(":", 1)
        return ("inter", a, b)
    if re.match(r"^I\((.+)\s*\*\*\s*2\)$", name) or re.match(r"^np\.square\((.+)\)$", name):
        return ("square", name)
    m = _LOG_RE.match(name)
    if m:
        return ("log", m.group(1))
    return ("plain", name)


def _exp(b):
    """exp(b) that gives infinity instead of an OverflowError (perfect prediction makes b huge)."""
    return math.inf if b >= 709.0 else math.exp(b)


def _pct(b):
    return 100.0 * (_exp(b) - 1.0)


# ---------------------------------------------------------------------------
# Sentences for each scale
# ---------------------------------------------------------------------------


def _linear_sentence(name, b, low, high, p, alpha, y, others, y_log, *, prefix=""):
    """Sentence for an identity-link coefficient (OLS, WLS, RLM, panel, IV, quantile)."""
    level = int(round((1 - alpha) * 100))
    hold = " holding the other predictors fixed," if others else ""
    hold_id = " dengan prediktor lain tetap," if others else ""
    kind = _term_label(name)
    ev, clear = _evidence(p, alpha)
    effect = None
    effect_name = ""
    if y_log:
        matched = _LOG_RE.match(y)
        y_word = matched.group(1) if matched else y
        pct = _pct(b)
        effect, effect_name = pct, "percent change in y"
        direction = "higher" if pct >= 0 else "lower"
        arah = "lebih tinggi" if pct >= 0 else "lebih rendah"
        if kind[0] == "log":
            sent = (
                f"{name}: a 1% increase in {kind[1]} goes with {y_word} about {_num(abs(b))}% {direction},"
                f"{hold}{_ci_text(low, high, level, suffix='%', digits=3)}. This number is called an elasticity."
            )
            sid = (
                f"{name}: kenaikan 1% pada {kind[1]} diikuti {y_word} sekitar {_num(abs(b))}% {arah},"
                f"{hold_id}{_ci_id(low, high, level, suffix='%', digits=3)}. Angka ini disebut elastisitas."
            )
            effect, effect_name = b, "elasticity"
        elif kind[0] == "cat":
            sent = (
                f"{name}: {kind[1]} = {kind[2]} goes with {y_word} about {_num(abs(pct), 1)}% {direction} "
                f"than the reference group,{hold}{_ci_text(low, high, level, _pct, '%')}."
            )
            sid = (
                f"{name}: {kind[1]} = {kind[2]} diikuti {y_word} sekitar {_num(abs(pct), 1)}% {arah} "
                f"dibanding kelompok acuan,{hold_id}{_ci_id(low, high, level, _pct, '%')}."
            )
        else:
            sent = (
                f"{name}: each one-unit increase goes with {y_word} about {_num(abs(pct), 1)}% {direction},"
                f"{hold}{_ci_text(low, high, level, _pct, '%')}."
            )
            sid = (
                f"{name}: setiap kenaikan satu unit diikuti {y_word} sekitar {_num(abs(pct), 1)}% {arah},"
                f"{hold_id}{_ci_id(low, high, level, _pct, '%')}."
            )
    else:
        direction = "higher" if b >= 0 else "lower"
        arah = "lebih tinggi" if b >= 0 else "lebih rendah"
        if kind[0] == "cat":
            sent = (
                f"{name}: {kind[1]} = {kind[2]} goes with {y} {_num(abs(b))} {direction} than the "
                f"reference group,{hold}{_ci_text(low, high, level)}."
            )
            sid = (
                f"{name}: {kind[1]} = {kind[2]} diikuti {y} {_num(abs(b))} {arah} dibanding "
                f"kelompok acuan,{hold_id}{_ci_id(low, high, level)}."
            )
        elif kind[0] == "log":
            sent = (
                f"{name}: a 1% increase in {kind[1]} goes with {y} about {_num(abs(b) / 100)} {direction},"
                f"{hold}{_ci_text(low, high, level)}."
            )
            sid = (
                f"{name}: kenaikan 1% pada {kind[1]} diikuti {y} sekitar {_num(abs(b) / 100)} {arah},"
                f"{hold_id}{_ci_id(low, high, level)}."
            )
        elif kind[0] == "inter":
            sent = (
                f"{name}: the effect of {kind[1]} changes with {kind[2]}. Each extra unit of {kind[2]} "
                f"changes the effect of {kind[1]} on {y} by {_num(b)}{_ci_text(low, high, level)}."
            )
            sid = (
                f"{name}: efek {kind[1]} berubah menurut {kind[2]}. Setiap tambahan satu unit {kind[2]} "
                f"mengubah efek {kind[1]} terhadap {y} sebesar {_num(b)}{_ci_id(low, high, level)}."
            )
        elif kind[0] == "square":
            shape = "flattens and then turns down" if b < 0 else "gets steeper"
            bentuk = "mendatar lalu berbalik turun" if b < 0 else "makin curam"
            sent = (
                f"{name}: this term lets the effect curve. With a coefficient of {_num(b)}, the effect "
                f"{shape} as the variable grows. Read it together with the main term"
                f"{_ci_text(low, high, level)}."
            )
            sid = (
                f"{name}: suku ini membuat efeknya melengkung. Dengan koefisien {_num(b)}, efeknya "
                f"{bentuk} ketika variabelnya makin besar. Baca bersama suku utamanya"
                f"{_ci_id(low, high, level)}."
            )
        else:
            sent = (
                f"{name}: each one-unit increase goes with {y} {_num(abs(b))} {direction},{hold}"
                f"{_ci_text(low, high, level)}."
            )
            sid = (
                f"{name}: setiap kenaikan satu unit diikuti {y} {_num(abs(b))} {arah},{hold_id}"
                f"{_ci_id(low, high, level)}."
            )
    sent = prefix + sent.replace(",.", ".").replace(", (", " (") + ev
    coef = Coefficient(name, float(b), _f(low), _f(high), _f(p), clear, sent, effect, effect_name)
    coef.sentence_id = _tidy(sid) + _evidence_id(p, alpha)
    return coef


def _f(x):
    if x is None:
        return None
    x = float(x)
    return x if np.isfinite(x) else None


def _ratio_sentence(name, b, low, high, p, alpha, scale_word, ratio_name, others, scale_id=None):
    """Sentence for log-link coefficients (odds ratios, rate ratios).

    ``scale_id`` is ``scale_word`` in Bahasa Indonesia, for the Indonesian sentence.
    """
    level = int(round((1 - alpha) * 100))
    hold = ", holding the other predictors fixed" if others else ""
    hold_id = ", dengan prediktor lain tetap" if others else ""
    kind = _term_label(name)
    r = _exp(b)
    pct = _pct(b)
    more = "higher" if r >= 1 else "lower"
    arah = "lebih tinggi" if r >= 1 else "lebih rendah"
    ev, clear = _evidence(p, alpha)
    ci = _ci_text(low, high, level, _exp)
    word_id = scale_id or scale_word
    if kind[0] == "cat":
        lead = f"{name}: {kind[1]} = {kind[2]}, compared with the reference group, multiplies {scale_word} by"
        lead_id = f"{name}: {kind[1]} = {kind[2]}, dibanding kelompok acuan, mengalikan {word_id} dengan"
    elif kind[0] == "inter":
        lead = f"{name}: the effect of {kind[1]} changes with {kind[2]}; each extra unit of {kind[2]} multiplies the effect of {kind[1]} on {scale_word} by"
        lead_id = (
            f"{name}: efek {kind[1]} berubah menurut {kind[2]}; setiap tambahan satu unit {kind[2]} "
            f"mengalikan efek {kind[1]} terhadap {word_id} dengan"
        )
    else:
        lead = f"{name}: each one-unit increase multiplies {scale_word} by"
        lead_id = f"{name}: setiap kenaikan satu unit mengalikan {word_id} dengan"
    sent = f"{lead} {_num(r)}, that is {_num(abs(pct), 1)}% {more}{hold}{ci}." + ev
    coef = Coefficient(name, float(b), _f(low), _f(high), _f(p), clear, sent, r, ratio_name)
    coef.sentence_id = (
        f"{lead_id} {_num(r)}, yaitu {_num(abs(pct), 1)}% {arah}{hold_id}{_ci_id(low, high, level, _exp)}."
        + _evidence_id(p, alpha)
    )
    return coef


# ---------------------------------------------------------------------------
# Building the report
# ---------------------------------------------------------------------------


def _run(results, notes, name, fn, *args, **kwargs):
    try:
        results.append(fn(*args, **kwargs))
    except (ValueError, TypeError, ZeroDivisionError, ArithmeticError, np.linalg.LinAlgError) as err:
        notes.append(f"{name} was skipped: {err}")
    except Exception as err:  # numerical failures inside statsmodels
        notes.append(f"{name} could not run ({type(err).__name__}: {err}).")


def _robust_note(model):
    cov = getattr(model, "cov_type", None)
    if cov is None:
        cov = getattr(model, "_cov_type", None)
    cov = str(cov or "")
    if cov and cov.lower() not in ("nonrobust", "unadjusted", "homoskedastic", ""):
        return cov
    return None


def _ame(model, kind):
    """Average marginal effects for discrete logit/probit, as a dict by name."""
    if kind not in ("logit", "probit"):
        return {}
    try:
        me = model.get_margeff(at="overall", method="dydx", dummy=True)
    except Exception:
        return {}
    names = [n for n in model.model.exog_names if n not in _CONST_NAMES]
    eff = np.asarray(me.margeff, dtype=float).ravel()
    if eff.size != len(names):
        return {}
    ci = np.asarray(me.conf_int(), dtype=float)
    return {n: (eff[i], ci[i, 0], ci[i, 1]) for i, n in enumerate(names)}


def _fit_lines(model, kind, alpha):
    """Sentences on how well the model fits, in English."""
    return [en for en, _ in _fit_pairs(model, kind, alpha)]


def _improve_pair(p, alpha, stat, p_text):
    if p < alpha:
        return (
            f"Compared with a model with no predictors, these predictors clearly improve the fit "
            f"(likelihood ratio chi-squared = {stat}, {p_text}).",
            f"Dibanding model tanpa prediktor, prediktor ini jelas memperbaiki kecocokan model "
            f"(rasio likelihood chi-kuadrat = {stat}, {p_text}).",
        )
    return (
        f"Compared with a model with no predictors, these predictors do not clearly improve the fit "
        f"(likelihood ratio chi-squared = {stat}, {p_text}).",
        f"Dibanding model tanpa prediktor, prediktor ini tidak jelas memperbaiki kecocokan model "
        f"(rasio likelihood chi-kuadrat = {stat}, {p_text}).",
    )


def _fit_pairs(model, kind, alpha):
    """Sentences on how well the model fits, each as an (English, Bahasa Indonesia) pair."""
    out = []
    y = _y_name(model)
    if kind in ("ols", "wls", "gls", "iv", "panel_pooled", "panel_other"):
        r2 = getattr(model, "rsquared", None)
        if r2 is not None and np.isfinite(r2):
            line = (
                f"The predictors explain {_num(100 * r2, 0)}% of the variation in {y} (R-squared = {_num(r2)}"
            )
            line_id = f"Prediktor menjelaskan {_num(100 * r2, 0)}% variasi {y} (R-kuadrat = {_num(r2)}"
            adj = getattr(model, "rsquared_adj", None)
            line += f", adjusted {_num(adj)})." if adj is not None else ")."
            line_id += f", disesuaikan {_num(adj)})." if adj is not None else ")."
            if kind == "iv":
                line += " In IV models R-squared has no clear meaning and can even be negative, so judge the model by the IV checks instead."
                line_id += (
                    " Pada model IV, R-kuadrat tidak punya arti yang jelas dan bisa negatif, jadi nilailah "
                    "model dari pemeriksaan IV."
                )
            out.append((line, line_id))
        kappa = getattr(model, "kappa", None) if kind == "iv" else None
        if kappa is not None and np.isfinite(kappa):
            # Added in 0.4.0: LIML (and Fuller) fits report kappa.
            out.append(
                (
                    f"This is a k-class (LIML-type) fit with kappa = {_num(kappa)}. kappa = 1 is 2SLS; LIML picks kappa "
                    "from the data, which keeps the estimate close to unbiased even when the instruments are weak "
                    "(Stock, Wright and Yogo, 2002).",
                    f"Ini estimasi k-class (jenis LIML) dengan kappa = {_num(kappa)}. kappa = 1 sama dengan 2SLS; "
                    "LIML memilih kappa dari data, sehingga estimasinya tetap hampir tidak bias walaupun instrumennya "
                    "lemah (Stock, Wright dan Yogo, 2002).",
                )
            )
        f = getattr(model, "fvalue", None)
        fp = getattr(model, "f_pvalue", None)
        if f is not None and fp is not None and np.isfinite(fp):
            verb = "clearly help" if fp < alpha else "do not clearly help"
            verb_id = "jelas membantu" if fp < alpha else "tidak jelas membantu"
            out.append(
                (
                    f"Taken together, the predictors {verb} to explain {y} (F = {_num(f)}, {p_phrase(fp)}).",
                    f"Secara bersama-sama, prediktor {verb_id} menjelaskan {y} (F = {_num(f)}, {p_phrase(fp)}).",
                )
            )
    elif kind in ("logit", "probit"):
        out.append(
            (
                f"McFadden's pseudo R-squared is {_num(model.prsquared)}. It runs lower than an OLS "
                "R-squared; values from 0.2 to 0.4 already indicate a very good fit (McFadden, 1979).",
                f"Pseudo R-kuadrat McFadden adalah {_num(model.prsquared)}. Nilainya cenderung lebih rendah "
                "daripada R-kuadrat OLS; nilai 0.2 sampai 0.4 sudah menunjukkan kecocokan yang sangat baik "
                "(McFadden, 1979).",
            )
        )
        out.append(_improve_pair(model.llr_pvalue, alpha, _num(model.llr), p_phrase(model.llr_pvalue)))
    elif kind in ("poisson", "negbin"):
        pr2 = getattr(model, "prsquared", None)
        if pr2 is not None:
            out.append(
                (
                    f"McFadden's pseudo R-squared is {_num(pr2)}.",
                    f"Pseudo R-kuadrat McFadden adalah {_num(pr2)}.",
                )
            )
        llr_p = getattr(model, "llr_pvalue", None)
        if llr_p is not None:
            out.append(_improve_pair(llr_p, alpha, _num(model.llr), p_phrase(llr_p)))
        if kind == "negbin":
            params = model.params
            a = params.get("alpha") if isinstance(params, pd.Series) else np.asarray(params, dtype=float)[-1]
            if a is not None:
                out.append(
                    (
                        f"The dispersion parameter alpha is {_num(a)}. Above 0 means the counts vary more "
                        "than Poisson allows, which is why negative binomial is used.",
                        f"Parameter dispersi alpha adalah {_num(a)}. Di atas 0 berarti hitungannya lebih "
                        "bervariasi daripada yang dimungkinkan Poisson, karena itu dipakai binomial negatif.",
                    )
                )
    elif kind == "glm":
        dev, null = getattr(model, "deviance", None), getattr(model, "null_deviance", None)
        if dev is not None and null:
            share = 1 - dev / null
            out.append(
                (
                    f"The model accounts for {_num(100 * share, 0)}% of the deviance of a model with no "
                    f"predictors (deviance {_num(dev)} against {_num(null)}).",
                    f"Model ini menjelaskan {_num(100 * share, 0)}% deviance dari model tanpa prediktor "
                    f"(deviance {_num(dev)} dibanding {_num(null)}).",
                )
            )
        llnull = getattr(model, "llnull", None)
        if llnull is not None and np.isfinite(llnull):
            lr = 2 * (model.llf - llnull)
            dfm = float(model.df_model)
            if dfm > 0:
                p = float(stats.chi2.sf(lr, dfm))
                out.append(_improve_pair(p, alpha, _num(lr), p_phrase(p)))
    elif kind == "quantile":
        out.append(
            (
                f"The pseudo R-squared for this quantile is {_num(model.prsquared)} (Koenker and Machado, "
                "1999). It is usually lower than an OLS R-squared.",
                f"Pseudo R-kuadrat untuk kuantil ini adalah {_num(model.prsquared)} (Koenker dan Machado, "
                "1999). Nilainya biasanya lebih rendah daripada R-kuadrat OLS.",
            )
        )
    elif kind == "panel_fe":
        rw = getattr(model, "rsquared_within", None)
        if rw is not None:
            out.append(
                (
                    f"Within units, the predictors explain {_num(100 * rw, 0)}% of the changes in {y} over "
                    f"time (within R-squared = {_num(rw)}).",
                    f"Di dalam tiap unit, prediktor menjelaskan {_num(100 * rw, 0)}% perubahan {y} dari "
                    f"waktu ke waktu (R-kuadrat within = {_num(rw)}).",
                )
            )
    elif kind == "panel_re":
        ro = getattr(model, "rsquared_overall", None)
        if ro is not None:
            out.append((f"Overall R-squared is {_num(ro)}.", f"R-kuadrat keseluruhan adalah {_num(ro)}."))
    elif kind == "rlm":
        w = np.asarray(model.weights, dtype=float)
        n_down = int(np.sum(w < 0.999))
        n_half = int(np.sum(w < 0.5))
        out.append(
            (
                f"{n_down} of {w.size} rows were given less weight because of large errors, "
                f"{n_half} of them less than half weight. RLM reports no R-squared.",
                f"{n_down} dari {w.size} baris diberi bobot lebih kecil karena galatnya besar, "
                f"{n_half} di antaranya kurang dari setengah bobot. RLM tidak melaporkan R-kuadrat.",
            )
        )
    return out


def _coefficients(model, kind, alpha):
    params, pvals, low, high = _params_p_ci(model, alpha)
    y = _y_name(model)
    names = [str(n) for n in params.index if str(n) not in _CONST_NAMES]
    if kind == "negbin" and names and names[-1] == "alpha":
        names = names[:-1]
    others = len(names) > 1
    y_log = bool(_LOG_RE.match(y))
    coefs = []
    inner: Any = getattr(model, "model", None)

    def get(series, n):
        v = series.get(n, np.nan)
        return float(v) if v is not None else np.nan

    if kind == "logit":
        ame = _ame(model, kind)
        for n in names:
            c = _ratio_sentence(
                n,
                get(params, n),
                get(low, n),
                get(high, n),
                get(pvals, n),
                alpha,
                f"the odds that {y} is 1",
                "odds ratio",
                others,
                f"odds bahwa {y} bernilai 1",
            )
            if n in ame:
                e, lo, hi = ame[n]
                more = "more" if e >= 0 else "less"
                tail = (
                    f" On average that makes {y} = 1 about {_num(abs(e) * 100, 1)} percentage points "
                    f"{more} likely."
                )
                tail_id = (
                    f" Rata-rata, hal itu membuat {y} = 1 sekitar {_num(abs(e) * 100, 1)} poin persentase "
                    f"{'lebih' if e >= 0 else 'kurang'} mungkin."
                )
                c.sentence = c.sentence.replace(" The evidence", tail + " The evidence", 1)
                c.sentence_id = c.sentence_id.replace(" Bukti", tail_id + " Bukti", 1)
                c.details["average_marginal_effect"] = e
            coefs.append(c)
    elif kind == "probit":
        ame = _ame(model, kind)
        level = int(round((1 - alpha) * 100))
        for n in names:
            b, p = get(params, n), get(pvals, n)
            ev, clear = _evidence(p, alpha)
            ev_id = _evidence_id(p, alpha)
            if n in ame:
                e, lo, hi = ame[n]
                more = "more" if e >= 0 else "less"
                sent = (
                    f"{n}: on average, each one-unit increase makes {y} = 1 about {_num(abs(e) * 100, 1)} "
                    f"percentage points {more} likely ({level}% confidence interval "
                    f"{_num(lo * 100, 1)} to {_num(hi * 100, 1)} points). The probit coefficient itself "
                    f"({_num(b)}) has no direct reading.{ev}"
                )
                sid = (
                    f"{n}: rata-rata, setiap kenaikan satu unit membuat {y} = 1 sekitar {_num(abs(e) * 100, 1)} "
                    f"poin persentase {'lebih' if e >= 0 else 'kurang'} mungkin (selang kepercayaan {level}% "
                    f"{_num(lo * 100, 1)} sampai {_num(hi * 100, 1)} poin). Koefisien probit itu sendiri "
                    f"({_num(b)}) tidak punya arti langsung.{ev_id}"
                )
                eff = e
            else:
                direction = "more" if b >= 0 else "less"
                sent = (
                    f"{n}: higher values make {y} = 1 {direction} likely (probit coefficient {_num(b)}).{ev}"
                )
                sid = (
                    f"{n}: nilai yang lebih tinggi membuat {y} = 1 {'lebih' if b >= 0 else 'kurang'} mungkin "
                    f"(koefisien probit {_num(b)}).{ev_id}"
                )
                eff = None
            coef = Coefficient(
                n,
                b,
                _f(get(low, n)),
                _f(get(high, n)),
                _f(p),
                clear,
                sent,
                eff,
                "average marginal effect" if eff is not None else "",
            )
            coef.sentence_id = sid
            coefs.append(coef)
    elif kind in ("poisson", "negbin"):
        for n in names:
            coefs.append(
                _ratio_sentence(
                    n,
                    get(params, n),
                    get(low, n),
                    get(high, n),
                    get(pvals, n),
                    alpha,
                    f"the expected {y}",
                    "rate ratio",
                    others,
                    f"nilai harapan {y}",
                )
            )
    elif kind == "glm":
        link = type(inner.family.link).__name__
        family = type(inner.family).__name__
        for n in names:
            args = (n, get(params, n), get(low, n), get(high, n), get(pvals, n), alpha)
            if link == "Logit":
                coefs.append(
                    _ratio_sentence(
                        *args, f"the odds that {y} is 1", "odds ratio", others, f"odds bahwa {y} bernilai 1"
                    )
                )
            elif link == "Log":
                counts = family in ("Poisson", "NegativeBinomial")
                word = f"the expected {y}" if counts else f"the average {y}"
                word_id = f"nilai harapan {y}" if counts else f"rata-rata {y}"
                coefs.append(_ratio_sentence(*args, word, "ratio", others, word_id))
            elif link == "Identity":
                coefs.append(_linear_sentence(*args, y, others, False))
            else:
                b, p = args[1], args[4]
                ev, clear = _evidence(p, alpha)
                direction = "higher" if b >= 0 else "lower"
                sent = (
                    f"{n}: higher values go with a {direction} average {y} (coefficient {_num(b)} on the "
                    f"{link.lower()} link scale, which has no simple everyday reading).{ev}"
                )
                coef = Coefficient(n, b, _f(args[2]), _f(args[3]), _f(p), clear, sent)
                coef.sentence_id = (
                    f"{n}: nilai yang lebih tinggi diikuti rata-rata {y} yang "
                    f"{'lebih tinggi' if b >= 0 else 'lebih rendah'} (koefisien {_num(b)} pada skala link "
                    f"{link.lower()}, yang tidak punya arti sehari-hari yang sederhana).{_evidence_id(p, alpha)}"
                )
                coefs.append(coef)
    elif kind == "regularized":
        for n in names:
            b = get(params, n)
            if b == 0:
                sent = f"{n}: dropped. The penalty set its coefficient to zero, so it adds nothing to the predictions."
                sid = f"{n}: dikeluarkan. Penalti membuat koefisiennya nol, jadi ia tidak menambah apa pun pada prediksi."
            else:
                direction = "higher" if b > 0 else "lower"
                sent = (
                    f"{n}: kept. Each one-unit increase goes with {y} {_num(abs(b))} {direction} in the "
                    "model's predictions. This value is shrunk toward zero on purpose, so it understates "
                    "the size of the effect."
                )
                sid = (
                    f"{n}: dipertahankan. Setiap kenaikan satu unit diikuti {y} {_num(abs(b))} "
                    f"{'lebih tinggi' if b > 0 else 'lebih rendah'} dalam prediksi model. Nilai ini sengaja "
                    "disusutkan ke arah nol, jadi ukuran efeknya tampak lebih kecil dari sebenarnya."
                )
            coef = Coefficient(n, b, None, None, None, None, sent)
            coef.sentence_id = sid
            coefs.append(coef)
    else:
        prefix = prefix_id = ""
        if kind == "quantile":
            q = float(getattr(model, "q", 0.5))
            pct = int(round(q * 100))
            where = "median" if pct == 50 else f"{pct}th percentile"
            prefix = f"at the {where} of {y}, "
            prefix_id = f"pada {'median' if pct == 50 else f'persentil ke-{pct}'} dari {y}, "
        for n in names:
            c = _linear_sentence(
                n,
                get(params, n),
                get(low, n),
                get(high, n),
                get(pvals, n),
                alpha,
                y,
                others,
                y_log,
            )
            if kind == "panel_fe":
                c.sentence = c.sentence.replace(
                    "each one-unit increase goes with",
                    "a one-unit rise within the same entity over time goes with",
                    1,
                )
                c.sentence_id = c.sentence_id.replace(
                    "setiap kenaikan satu unit diikuti",
                    "kenaikan satu unit dalam entitas yang sama dari waktu ke waktu diikuti",
                    1,
                )
            if prefix:
                head, _, rest = c.sentence.partition(": ")
                c.sentence = f"{head}: {prefix}{rest}"
                head_id, _, rest_id = c.sentence_id.partition(": ")
                c.sentence_id = f"{head_id}: {prefix_id}{rest_id}"
            coefs.append(c)
    if kind != "regularized":
        dummies = _binary_names(model)
        for c in coefs:
            if c.name in dummies:
                c.sentence = c.sentence.replace("each one-unit increase", "going from 0 to 1", 1)
                c.sentence_id = c.sentence_id.replace("setiap kenaikan satu unit", "berubah dari 0 ke 1", 1)
    return coefs


def _binary_names(model) -> set[str]:
    """Names of predictors that only take the values 0 and 1 (dummies)."""
    inner: Any = getattr(model, "model", None)
    names = getattr(inner, "exog_names", None)
    exog = getattr(inner, "exog", None)
    if names is None or exog is None:
        return set()
    try:
        X = np.asarray(exog, dtype=float)
    except (TypeError, ValueError):
        return set()
    out = set()
    for j, n in enumerate(list(names)[: X.shape[1]]):
        if _term_label(str(n))[0] != "plain":
            continue
        vals = np.unique(X[:, j])
        if vals.size == 2 and vals[0] == 0 and vals[1] == 1:
            out.add(str(n))
    return out


_READING = {
    "logit": (
        "An odds ratio above 1 means higher odds, below 1 lower odds. Percentage points tell you how "
        "much the chance itself moves, averaged over the people in your data."
    ),
    "probit": "Percentage points tell you how much the chance itself moves, averaged over the people in your data.",
    "poisson": "A rate ratio of 1.10 means 10% more of the count; 0.90 means 10% fewer.",
    "negbin": "A rate ratio of 1.10 means 10% more of the count; 0.90 means 10% fewer.",
    "panel_fe": (
        "Each effect compares a unit with itself at other times. Predictors that never change within a "
        "unit cannot be estimated."
    ),
    "iv": (
        "If the instruments are valid, the instrumented coefficient is a cause-and-effect estimate. "
        "Check the instrument diagnostics below before you rely on it."
    ),
    "regularized": "Read which predictors the penalty kept and their direction, not their p-values.",
}

_ASSOCIATION = (
    "These are associations in your data. They show cause and effect only if the study design "
    "supports it, for example a randomised experiment."
)

#: ``_READING`` and ``_ASSOCIATION`` in Bahasa Indonesia (added in 0.4.0).
_READING_ID = {
    "logit": (
        "Odds ratio di atas 1 berarti odds lebih tinggi, di bawah 1 odds lebih rendah. Poin persentase "
        "menunjukkan seberapa besar peluangnya sendiri bergeser, dirata-rata atas orang-orang dalam data Anda."
    ),
    "probit": (
        "Poin persentase menunjukkan seberapa besar peluangnya sendiri bergeser, dirata-rata atas "
        "orang-orang dalam data Anda."
    ),
    "poisson": "Rate ratio 1.10 berarti hitungannya 10% lebih banyak; 0.90 berarti 10% lebih sedikit.",
    "negbin": "Rate ratio 1.10 berarti hitungannya 10% lebih banyak; 0.90 berarti 10% lebih sedikit.",
    "panel_fe": (
        "Setiap efek membandingkan satu unit dengan dirinya sendiri pada waktu lain. Prediktor yang tidak "
        "pernah berubah di dalam satu unit tidak bisa diestimasi."
    ),
    "iv": (
        "Jika instrumennya valid, koefisien yang diinstrumenkan adalah estimasi sebab-akibat. Periksa "
        "diagnostik instrumen di bawah sebelum Anda mengandalkannya."
    ),
    "regularized": "Baca prediktor mana yang dipertahankan penalti dan arahnya, bukan p-value-nya.",
}

_ASSOCIATION_ID = (
    "Ini adalah hubungan (asosiasi) dalam data Anda. Hubungan ini menunjukkan sebab-akibat hanya jika "
    "desain penelitiannya mendukung, misalnya eksperimen acak."
)


def _checks(model, kind, alpha, time_series):
    from .binary import classification, hosmer_lemeshow, link_test, separation
    from .count import excess_zeros, overdispersion
    from .diagnose import diagnose
    from .influence import influence
    from .iv import diagnose_iv
    from .multicollinearity import vif
    from .panel import poolability

    results: list[Result] = []
    notes: list[str] = []
    n_pred = 0
    inner: Any = getattr(model, "model", None)
    exog_names = getattr(inner, "exog_names", None)
    if exog_names is not None:
        n_pred = len([n for n in exog_names if n not in _CONST_NAMES])

    if kind == "ols":
        rep = diagnose(model, time_series=time_series, alpha=alpha)
        results += rep.results
        notes += rep.notes
        _run(results, notes, "Cook's distance", influence, model)
    elif kind in ("wls", "gls"):
        notes.append(
            "The usual checks for uneven spread and bell shape assume ordinary least squares, so they "
            f"are not run on a {kind.upper()} model, which already allows for uneven or related errors."
        )
        if n_pred >= 2:
            _run(results, notes, "VIF", vif, model)
        if kind == "wls":
            _run(results, notes, "Cook's distance", influence, model)
    elif kind in ("logit", "probit") or (kind == "glm" and type(inner.family).__name__ == "Binomial"):
        _run(results, notes, "Separation check", separation, model)
        _run(results, notes, "Hosmer-Lemeshow", hosmer_lemeshow, model, alpha=alpha)
        _run(results, notes, "Link test", link_test, model, alpha=alpha)
        _run(results, notes, "Classification", classification, model)
        if n_pred >= 2:
            _run(results, notes, "VIF", vif, model)
    elif kind == "poisson" or (kind == "glm" and type(inner.family).__name__ == "Poisson"):
        _run(results, notes, "Overdispersion", overdispersion, model, alpha=alpha)
        _run(results, notes, "Excess zeros", excess_zeros, model, alpha=alpha)
        if n_pred >= 2:
            _run(results, notes, "VIF", vif, model)
    elif kind in ("negbin", "glm", "quantile", "rlm"):
        if n_pred >= 2:
            _run(results, notes, "VIF", vif, model)
    elif kind == "panel_fe":
        _run(results, notes, "F test for fixed effects", poolability, model, alpha=alpha)
        notes.append(
            "To choose between fixed and random effects, fit both and run pm.hausman(fixed, random)."
        )
    elif kind == "panel_re":
        notes.append(
            "To check whether random effects is safe, also fit fixed effects and run pm.hausman(fixed, random)."
        )
    elif kind == "iv":
        rep = diagnose_iv(model, alpha=alpha)
        results += rep.results
        notes += rep.notes
    elif kind == "regularized":
        notes.append(
            "No significance checks are run: after a penalised fit the usual p-values are not valid. "
            "To judge the model, compare its prediction error on data it was not fitted to (cross-validation)."
        )
    return results, notes


def explain(
    model,
    alpha: float = 0.05,
    time_series: bool = False,
    checks: bool = True,
    *,
    hdi_prob: float = 0.94,
    rope=None,
    var_names=None,
    context=None,
) -> ModelReport:
    """Explain a fitted regression in plain English and run the checks that suit it.

    One call for any common regression. It says what kind of model it is,
    what each coefficient means on a scale people can picture, how well the
    model fits, and then runs the diagnostic checks for that kind of model.

    Supported models
    ----------------
    statsmodels: OLS, WLS, GLS, Logit, Probit, Poisson, NegativeBinomial,
    GLM (any family), QuantReg, RLM, and penalised fits (``fit_regularized``).
    linearmodels: PanelOLS, RandomEffects, PooledOLS and other panel models,
    and IV models (IV2SLS, IVLIML, IVGMM). Bayesian: an ArviZ InferenceData
    or DataTree, for example from PyMC or Bambi (see :func:`plainmetrics.bayes.explain`).
    plainmetrics analyses (added in 0.4.0): PLS-SEM, multilevel (mixed)
    models, CFA and SEM, factor analysis, cluster analysis, conjoint
    analysis, principal component and PLS regression. For these, ``explain``
    returns a :class:`~plainmetrics.MethodReport`.

    Parameters
    ----------
    model : fitted model
    alpha : float, default 0.05
        Significance level for the verdicts; confidence intervals use
        ``1 - alpha``.
    time_series : bool, default False
        Set True if rows are in time order, to add autocorrelation checks
        (linear regression only).
    checks : bool, default True
        Set False to get only the reading of the model, without checks.
    hdi_prob, rope, var_names
        Used only for Bayesian models; see :func:`plainmetrics.bayes.explain`.
    context : Context, optional
        Your field and variable roles (see :func:`plainmetrics.context`). Adds effect sizes judged
        against your field's benchmarks and warnings about role mix-ups, such as a mediator entered as an
        ordinary predictor.

    Returns
    -------
    ModelReport
        ``print(report)`` shows everything. ``report.coefficients`` holds one
        :class:`Coefficient` per predictor and ``report.results`` the checks.

    Examples
    --------
    >>> import plainmetrics as pm
    >>> model = smf.logit("admit ~ gre + gpa", data=df).fit()  # doctest: +SKIP
    >>> print(pm.explain(model))  # doctest: +SKIP
    """
    from ._methods_core import is_method

    if is_method(model):
        # PLS-SEM, multilevel models, factor analysis and the other 0.4.0 methods explain themselves.
        return model._pm_report(alpha=alpha, checks=checks)
    if type(getattr(model, "model", None)).__name__ == "MixedLM":
        # A statsmodels mixed model: read it as a multilevel model.
        from .multilevel import from_statsmodels

        mixed: Any = from_statsmodels(model)._pm_report(alpha=alpha, checks=checks)  # a MethodReport
        return mixed
    if _is_bayesian(model):
        from .bayes import explain as bayes_explain

        return bayes_explain(model, hdi_prob=hdi_prob, rope=rope, var_names=var_names, checks=checks)
    alpha = check_alpha(alpha)
    # Estimators added in 0.4.0 (survival, designs, spatial, gravity) read themselves.
    own = getattr(model, "_pm_explain", None)
    if callable(own):
        return own(alpha=alpha, checks=checks)
    if type(getattr(model, "model", None)).__name__ == "PHReg":
        from .survival import explain_cox

        return explain_cox(model, alpha=alpha, checks=checks)

    from ._registry import explain_extra

    extra = explain_extra(model, alpha=alpha, checks=checks)
    if extra is not None:
        return extra
    if not hasattr(model, "params"):
        raise TypeError(
            "explain() needs a fitted model, for example smf.ols('y ~ x', data=df).fit(). "
            "Did you pass the model before calling .fit()?"
        )
    kind = model_kind(model)
    from ._limited import LIMITED_KINDS, explain_limited

    if kind in LIMITED_KINDS:
        return explain_limited(model, kind, alpha, checks=checks)
    model_type = type(getattr(model, "model", model)).__name__
    name, about = _KIND_TEXT.get(
        kind,
        (
            f"{model_type} model",
            "plainmetrics does not have a tailored reading for this kind of model yet, so coefficients "
            "are described on the model's own scale.",
        ),
    )
    name_id, about_id = _KIND_TEXT_ID.get(
        kind,
        (
            f"Model {model_type}",
            "plainmetrics belum punya bacaan khusus untuk jenis model ini, jadi koefisiennya dijelaskan pada "
            "skala model itu sendiri.",
        ),
    )
    if kind == "glm":
        fam = type(model.model.family).__name__
        link = type(model.model.family.link).__name__
        name = f"Generalized linear model ({fam} family, {link.lower()} link)"
        name_id = f"Generalized linear model (keluarga {fam}, link {link.lower()})"
    if kind == "quantile":
        q = float(getattr(model, "q", 0.5))
        name = f"Quantile regression (quantile {q:g})"
        name_id = f"Regresi kuantil (kuantil {q:g})"
    coefs = _coefficients(model, kind, alpha)
    reading = _READING.get(kind, "")
    reading_id = _READING_ID.get(kind, "")
    if kind == "glm":
        link = type(model.model.family.link).__name__
        if link == "Logit":
            reading = "An odds ratio above 1 means higher odds, below 1 lower odds."
            reading_id = "Odds ratio di atas 1 berarti odds lebih tinggi, di bawah 1 odds lebih rendah."
        elif link == "Log":
            reading = "A ratio of 1.10 means a 10% higher average outcome; 0.90 means 10% lower."
            reading_id = "Rasio 1.10 berarti rata-rata variabel terikat 10% lebih tinggi; 0.90 berarti 10% lebih rendah."
    if kind not in ("iv", "regularized"):
        reading = (reading + " " + _ASSOCIATION).strip()
        reading_id = (reading_id + " " + _ASSOCIATION_ID).strip()
    fit_pairs = _fit_pairs(model, kind, alpha)
    fit = [en for en, _ in fit_pairs]
    robust = _robust_note(model)
    results, notes = ([], [])
    if checks:
        results, notes = _checks(model, kind, alpha, time_series)
    if robust:
        notes.insert(
            0,
            "This model already uses robust standard errors"
            + ("" if robust.lower() == "robust" else f" ({robust})")
            + ", so its p-values and confidence "
            "intervals allow for uneven spread of the errors.",
        )
    if context is not None:
        from .context import Context

        if not isinstance(context, Context):
            raise TypeError("context= must come from pm.context(...).")
        results = context.findings_for_model(model) + results
    nobs = getattr(model, "nobs", None)
    n_text = f"n = {int(nobs)}" if nobs is not None else ""
    title = "Checks for this model" + (f" ({n_text})" if n_text else "")
    return ModelReport(
        title=title,
        results=results,
        notes=notes,
        model=name,
        about=about,
        reading=reading,
        fit=fit,
        coefficients=coefs,
        translations={
            "id": {
                "model": name_id,
                "about": about_id,
                "reading": reading_id,
                "fit": [idn for _, idn in fit_pairs],
                "coefficients": [c.sentence_id or c.sentence for c in coefs],
            }
        },
    )
