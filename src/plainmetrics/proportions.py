"""Models for outcomes that are shares, rates or proportions between 0 and 1.

- :func:`beta_regression` - for proportions strictly between 0 and 1, such as
  the share of income saved. The spread can depend on predictors too.
  Matches R's ``betareg``.
- :func:`fractional` - fractional logit or probit (Papke & Wooldridge, 1996)
  for proportions that can be exactly 0 or 1, such as the share of
  students who passed. Matches R's ``glm(family = quasibinomial)`` with
  ``sandwich::vcovHC(type = "HC0")``.

Checks: :func:`precision_test` (does the spread of a beta regression vary?)
and :func:`fractional_reset` (is the fractional model's form right?).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ._bilingual import Spec, add_labels, make_result
from ._compat import check_alpha
from ._fitting import check_formula, check_frame, plain_outcome
from ._result import Result, format_number, p_phrase

add_labels({"Wald chi-squared": "chi-kuadrat Wald"})

_LINKS = ("logit", "probit")


def _link(name: str):
    import statsmodels.api as sm

    if name not in _LINKS:
        raise ValueError(f"link must be 'logit' or 'probit'; got {name!r}.")
    return sm.families.links.Logit() if name == "logit" else sm.families.links.Probit()


def _proportion(data: pd.DataFrame, y_name: str) -> pd.Series:
    y = pd.to_numeric(data[y_name], errors="coerce")
    if y.dropna().empty:
        raise ValueError(f"{y_name!r} has no numeric values.")
    if (y.dropna() < 0).any() or (y.dropna() > 1).any():
        raise ValueError(
            f"{y_name!r} must be a proportion between 0 and 1. If it is a percentage, divide it by 100 first."
        )
    return y


def beta_regression(formula: str, data: pd.DataFrame, precision: str | None = None, link: str = "logit"):
    """Fit a beta regression in one call.

    Use it when the outcome is a proportion strictly between 0 and 1, such
    as a share of a budget or a percentage score turned into a proportion.

    Parameters
    ----------
    formula : str
        The model for the mean, for example ``"share ~ income + age"``.
    data : pandas.DataFrame
    precision : str, optional
        A model for the precision (the opposite of spread), for example
        ``"~ income"``. By default the precision is the same for everyone.
    link : {"logit", "probit"}, default "logit"

    Returns
    -------
    statsmodels BetaResults
        Standard errors use the expected (Fisher) information, as R's
        ``betareg`` does.

    Notes
    -----
    Ferrari and Cribari-Neto (2004); Smithson and Verkuilen (2006). Values of
    exactly 0 or 1 cannot be modelled by a beta distribution: use
    :func:`fractional`, or squeeze the values with
    ``(y * (n - 1) + 0.5) / n`` (Smithson & Verkuilen, 2006).
    """
    from statsmodels.othermod.betareg import BetaModel

    data = check_frame(data)
    left, right = check_formula(formula)
    y_name = plain_outcome(left, data)
    y = _proportion(data, y_name)
    n_edge = int(((y == 0) | (y == 1)).sum())
    if n_edge:
        raise ValueError(
            f"{n_edge} values of {y_name!r} are exactly 0 or 1, which a beta regression cannot handle. Use "
            "pm.fractional(...) instead, or squeeze the values: (y * (n - 1) + 0.5) / n."
        )
    kwargs: dict[str, Any] = {"link": _link(link)}
    if precision is not None:
        if not isinstance(precision, str) or not precision.strip().startswith("~"):
            raise ValueError("precision must be a formula such as '~ x1 + x2'.")
        kwargs["exog_precision_formula"] = precision
    model = BetaModel.from_formula(f"{y_name} ~ {right}", data, **kwargs)
    if precision is not None:
        import patsy

        info = patsy.dmatrix(precision.strip().lstrip("~"), data.head(5), NA_action="drop").design_info
        model.pm_precision_names = list(info.column_names)
    first = model.fit(disp=0, maxiter=5000)
    res = model.fit(start_params=first.params, method="newton", disp=0, maxiter=200)
    return _expected_information(res)


def _expected_information(res):
    """Refit-free swap of the covariance for the expected (Fisher) information."""
    import copy

    model = res.model
    cov = np.linalg.inv(_beta_information(model, np.asarray(res.params, dtype=float)))

    inner = copy.copy(res._results)
    inner.normalized_cov_params = cov
    inner._cache = {}
    out = type(res)(inner)
    model.pm_expected_info = True
    return out


def _beta_information(model, params: np.ndarray) -> np.ndarray:
    """Expected (Fisher) information of a beta regression (Ferrari & Cribari-Neto, 2004;
    Simas, Barreto-Souza & Rocha, 2010, for a precision model)."""
    from scipy import special

    X = np.asarray(model.exog, dtype=float)
    Z = np.asarray(model.exog_precision, dtype=float)
    k = X.shape[1]
    eta1, eta2 = X @ params[:k], Z @ params[k:]
    mu = model.link.inverse(eta1)
    phi = model.link_precision.inverse(eta2)
    m1 = model.link.inverse_deriv(eta1)
    m2 = model.link_precision.inverse_deriv(eta2)
    ta, tb = special.polygamma(1, mu * phi), special.polygamma(1, (1 - mu) * phi)
    w_mm = phi**2 * (ta + tb)
    w_mp = phi * (mu * ta - (1 - mu) * tb)
    w_pp = mu**2 * ta + (1 - mu) ** 2 * tb - special.polygamma(1, phi)
    i_bb = X.T @ (X * (w_mm * m1**2)[:, None])
    i_bg = X.T @ (Z * (w_mp * m1 * m2)[:, None])
    i_gg = Z.T @ (Z * (w_pp * m2**2)[:, None])
    return np.block([[i_bb, i_bg], [i_bg.T, i_gg]])


def fractional(formula: str, data: pd.DataFrame, link: str = "logit"):
    """Fit a fractional logit or probit model in one call (Papke & Wooldridge, 1996).

    Use it when the outcome is a proportion that can be exactly 0 or 1, such
    as the share of a firm's workers who are women or a pass rate.

    Parameters
    ----------
    formula : str
    data : pandas.DataFrame
    link : {"logit", "probit"}, default "logit"

    Returns
    -------
    statsmodels GLM results
        A binomial quasi-likelihood fit with robust (HC0) standard errors,
        which stay valid whatever the spread of the proportions.
    """
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    data = check_frame(data)
    left, right = check_formula(formula)
    y_name = plain_outcome(left, data)
    _proportion(data, y_name)
    family = sm.families.Binomial(link=_link(link))
    res = smf.glm(f"{y_name} ~ {right}", data, family=family).fit(cov_type="HC0")
    res.model.pm_fractional = True
    if link == "probit":
        res = _expected_sandwich(res)
    return res


def _expected_sandwich(res):
    """HC0 sandwich with the expected-information bread, as R's sandwich package uses for glm."""
    import copy

    model = res.model
    X = np.asarray(model.exog, dtype=float)
    y = np.asarray(model.endog, dtype=float)
    eta = X @ np.asarray(res.params, dtype=float)
    mu = model.family.link.inverse(eta)
    dmu = model.family.link.inverse_deriv(eta)
    var = mu * (1 - mu)
    bread = np.linalg.inv(X.T @ (X * (dmu**2 / var)[:, None]))
    scores = ((y - mu) * dmu / var)[:, None] * X
    inner = copy.copy(res._results)
    inner.cov_params_default = bread @ (scores.T @ scores) @ bread
    inner._cache = {}
    return type(res)(inner)


# ---------------------------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------------------------

_PRECISION = Spec(
    key="beta_precision",
    test=("Likelihood ratio test (varying precision)", "Uji rasio likelihood (presisi bervariasi)"),
    checks=(
        "Whether the spread of the proportions around their mean changes with {what}, instead of being the same "
        "for everyone as the model assumes.",
        "Apakah sebaran proporsi di sekitar rata-ratanya berubah seiring {what_id}, alih-alih sama untuk semua "
        "orang seperti yang diasumsikan model.",
    ),
    outcomes={
        "problem": {
            "verdict": (
                "The spread changes with {what} ({p}, below {alpha}).",
                "Sebarannya berubah seiring {what_id} ({p}, di bawah {alpha}).",
            ),
            "meaning": (
                "Some groups have proportions bunched close to their mean and others spread widely. Modelling "
                "that gives better standard errors and can be a finding in itself.",
                "Sebagian kelompok punya proporsi yang rapat di sekitar rata-ratanya dan kelompok lain tersebar "
                "lebar. Memodelkan hal itu memberi standard error yang lebih baik dan bisa menjadi temuan tersendiri.",
            ),
            "next_step": (
                "Refit with a precision model, for example pm.beta_regression(formula, data, precision='{formula}').",
                "Estimasi ulang dengan model presisi, misalnya pm.beta_regression(formula, data, "
                "precision='{formula}').",
            ),
        },
        "ok": {
            "verdict": (
                "No clear sign that the spread changes with {what} ({p}, not below {alpha}).",
                "Tidak ada tanda jelas bahwa sebaran berubah seiring {what_id} ({p}, tidak di bawah {alpha}).",
            ),
            "meaning": (
                "A single precision for everyone describes the data well.",
                "Satu presisi untuk semua orang sudah menggambarkan data dengan baik.",
            ),
            "next_step": ("No change needed for this issue.", "Tidak perlu perubahan untuk masalah ini."),
        },
    },
    assumes=("the spread is the same for everyone", "sebarannya sama untuk semua orang"),
    writeup=(
        "LR",
        "A likelihood ratio test showed that the precision of the beta regression varied with the predictors ({s}).",
        "A likelihood ratio test gave no clear sign that the precision varied with the predictors ({s}).",
    ),
)

_FRAC_RESET = Spec(
    key="fractional_reset",
    test=("RESET test (fractional model form)", "Uji RESET (bentuk model pecahan)"),
    checks=(
        "Whether the square and cube of the model's own prediction add anything. If they do, the model misses "
        "a curve, an interaction or the right link (Papke & Wooldridge, 1996).",
        "Apakah kuadrat dan pangkat tiga prediksi model menambah informasi, yang berarti model melewatkan "
        "lengkungan, interaksi, atau link yang tepat (Papke & Wooldridge, 1996).",
    ),
    outcomes={
        "problem": {
            "verdict": (
                "The model's form may be wrong ({p}, below {alpha}).",
                "Bentuk model mungkin keliru ({p}, di bawah {alpha}).",
            ),
            "meaning": (
                "The average proportion does not follow the S-shape the model assumes for these predictors. The "
                "effects it reports can be off.",
                "Rata-rata proporsi tidak mengikuti bentuk S yang diasumsikan model untuk prediktor ini. Efek yang "
                "dilaporkan bisa meleset.",
            ),
            "next_step": (
                "Try squared terms or interactions, or the other link (probit instead of logit), then test again.",
                "Coba suku kuadrat atau interaksi, atau link lain (probit, bukan logit), lalu uji lagi.",
            ),
        },
        "ok": {
            "verdict": (
                "No clear sign that the model's form is wrong ({p}, not below {alpha}).",
                "Tidak ada tanda jelas bahwa bentuk model keliru ({p}, tidak di bawah {alpha}).",
            ),
            "meaning": ("The S-shaped mean fits these data.", "Rata-rata berbentuk S cocok dengan data ini."),
            "next_step": ("No change needed for this issue.", "Tidak perlu perubahan untuk masalah ini."),
        },
    },
    assumes=("the model's form is right", "bentuk model sudah benar"),
    writeup=(
        "chi2",
        "A robust RESET test suggested misspecification of the fractional model ({s}).",
        "A robust RESET test gave no clear sign of misspecification of the fractional model ({s}).",
    ),
)


def _beta_parts(model):
    inner = getattr(model, "model", None)
    if type(inner).__name__ != "BetaModel":
        raise TypeError(
            "Expected a fitted beta regression, for example pm.beta_regression('y ~ x', data=df)."
        )
    return inner


def precision_test(model, precision: str | None = None, alpha: float = 0.05) -> Result:
    """Likelihood ratio test: does the precision (spread) of a beta regression vary?

    Fits the same mean model with a precision model and compares the two.

    Parameters
    ----------
    model : beta regression with a constant precision
    precision : str, optional
        Formula for the precision, for example ``"~ x2"``. By default all the
        mean model's predictors are used.
    alpha : float, default 0.05

    Notes
    -----
    Matches ``lmtest::lrtest`` on two ``betareg`` fits in R.
    """
    from statsmodels.othermod.betareg import BetaModel

    alpha = check_alpha(alpha)
    inner = _beta_parts(model)
    if np.asarray(inner.exog_precision).shape[1] > 1:
        raise ValueError("the model already has a precision model; compare it with a simpler one by hand.")
    X = np.asarray(inner.exog, dtype=float)
    names = list(inner.exog_names)
    if precision is None:
        keep = [j for j in range(X.shape[1]) if not np.all(X[:, j] == X[0, j])]
        if not keep:
            raise ValueError("the mean model has no predictors to let the precision depend on.")
        Z = np.column_stack([np.ones(X.shape[0]), X[:, keep]])
        what_list = [names[j] for j in keep]
    else:
        import patsy

        data = getattr(getattr(inner, "data", None), "frame", None)
        if data is None:
            raise ValueError("pass a model fitted from a formula and data to use precision=.")
        Z = np.asarray(patsy.dmatrix(precision.strip().lstrip("~"), data, NA_action="raise"), dtype=float)
        what_list = [
            c
            for c in patsy.dmatrix(precision.strip().lstrip("~"), data.head(2)).design_info.column_names
            if c != "Intercept"
        ]
    full = BetaModel(inner.endog, X, exog_precision=Z, link=inner.link, link_precision=inner.link_precision)
    start = np.concatenate([np.asarray(model.params, dtype=float), np.zeros(Z.shape[1] - 1)])
    fit = full.fit(start_params=start, disp=0, maxiter=5000)
    stat = float(2 * (fit.llf - model.llf))
    df = Z.shape[1] - 1
    pval = float(stats.chi2.sf(max(stat, 0.0), df))
    problem = pval < alpha
    what = ", ".join(what_list)
    return make_result(
        _PRECISION,
        "problem" if problem else "ok",
        params={
            "p": p_phrase(pval),
            "alpha": f"{alpha:g}",
            "what": what,
            "what_id": what,
            "formula": "~ " + " + ".join(what_list),
        },
        statistic=stat,
        p_value=pval,
        alpha=alpha,
        problem=problem,
        statistic_name="LR chi-squared",
        details={"df": df, "precision_predictors": what_list},
    )


def _fractional_parts(model):
    inner = getattr(model, "model", None)
    from ._limited import _is_fractional_glm

    if inner is None or not _is_fractional_glm(inner):
        raise TypeError("Expected a fractional logit or probit, for example pm.fractional('y ~ x', data=df).")
    return inner


def fractional_reset(model, alpha: float = 0.05) -> Result:
    """Robust RESET test for a fractional logit or probit (Papke & Wooldridge, 1996).

    Adds the squared and cubed linear prediction to the model and tests them
    with a robust (HC0) Wald test. Matches
    ``lmtest::waldtest(..., vcov = sandwich::vcovHC(type = "HC0"), test = "Chisq")`` in R.
    """
    import statsmodels.api as sm

    alpha = check_alpha(alpha)
    inner = _fractional_parts(model)
    X = np.asarray(inner.exog, dtype=float)
    xb = X @ np.asarray(model.params, dtype=float)
    Xa = np.column_stack([X, xb**2, xb**3])
    aug = sm.GLM(np.asarray(inner.endog, dtype=float), Xa, family=inner.family).fit(cov_type="HC0")
    b = np.asarray(aug.params)[-2:]
    V = np.asarray(aug.cov_params())[-2:, -2:]
    stat = float(b @ np.linalg.solve(V, b))
    pval = float(stats.chi2.sf(stat, 2))
    problem = pval < alpha
    return make_result(
        _FRAC_RESET,
        "problem" if problem else "ok",
        params={"p": p_phrase(pval), "alpha": f"{alpha:g}"},
        statistic=stat,
        p_value=pval,
        alpha=alpha,
        problem=problem,
        statistic_name="Wald chi-squared",
        details={"df": 2},
    )


# ---------------------------------------------------------------------------------------------
# Reading the models (used by plainmetrics.explain)
# ---------------------------------------------------------------------------------------------


def _n(x, digits=3):
    return format_number(x, digits)


def _dmu(link_name: str, eta: np.ndarray) -> np.ndarray:
    if link_name == "Logit":
        mu = 1 / (1 + np.exp(-eta))
        return mu * (1 - mu)
    return stats.norm.pdf(eta)


def _proportion_coefs(names, params, pvals, ci, alpha, X, link_name, y_name):
    from .categorical import _ci_pair, _evidence

    level = int(round((1 - alpha) * 100))
    eta = X @ params[: X.shape[1]]
    dmu = _dmu(link_name, eta)
    coefs = []
    for k, name in enumerate(names):
        if name in ("Intercept", "const"):
            continue
        b = params[k]
        (ev_en, ev_id), clear = _evidence(pvals[k], alpha)
        ame = float(b * dmu.mean())
        more_en = "higher" if ame >= 0 else "lower"
        more_id = "lebih tinggi" if ame >= 0 else "lebih rendah"
        if link_name == "Logit":
            r = float(np.exp(b))
            ci_en, ci_id = _ci_pair(ci[k, 0], ci[k, 1], level, np.exp)
            en = (
                f"{name}: each one-unit increase goes with an average {y_name} about {_n(abs(ame) * 100, 1)} "
                f"percentage points {more_en}. On the odds scale it multiplies {y_name} / (1 - {y_name}) by "
                f"{_n(r)}{ci_en}.{ev_en}"
            )
            idn = (
                f"{name}: setiap kenaikan satu unit disertai rata-rata {y_name} sekitar {_n(abs(ame) * 100, 1)} poin "
                f"persentase {more_id}. Pada skala odds, hal itu mengalikan {y_name} / (1 - {y_name}) dengan "
                f"{_n(r)}{ci_id}.{ev_id}"
            )
        else:
            ci_en, ci_id = _ci_pair(ci[k, 0], ci[k, 1], level)
            en = (
                f"{name}: each one-unit increase goes with an average {y_name} about {_n(abs(ame) * 100, 1)} "
                f"percentage points {more_en} (probit coefficient {_n(b)}{ci_en}).{ev_en}"
            )
            idn = (
                f"{name}: setiap kenaikan satu unit disertai rata-rata {y_name} sekitar {_n(abs(ame) * 100, 1)} poin "
                f"persentase {more_id} (koefisien probit {_n(b)}{ci_id}).{ev_id}"
            )
        coefs.append(
            {
                "name": name,
                "estimate": float(b),
                "low": float(ci[k, 0]),
                "high": float(ci[k, 1]),
                "p_value": float(pvals[k]),
                "clear": clear,
                "sentence": (en, idn),
                "effect": ame,
                "effect_name": "average marginal effect (proportion)",
                "details": {},
            }
        )
    return coefs


def read_beta(model, alpha: float) -> dict[str, Any]:
    """The plain-language reading of a beta regression, in both languages."""
    from .categorical import _evidence

    inner = _beta_parts(model)
    X = np.asarray(inner.exog, dtype=float)
    Z = np.asarray(inner.exog_precision, dtype=float)
    k_mean = X.shape[1]
    names = list(inner.exog_names)
    params = np.asarray(model.params, dtype=float)
    pvals = np.asarray(model.pvalues, dtype=float)
    ci = np.asarray(model.conf_int(alpha=alpha), dtype=float)
    link_name = type(inner.link).__name__
    y_name = str(inner.endog_names)
    coefs = _proportion_coefs(names[:k_mean], params, pvals, ci, alpha, X, link_name, y_name)
    prec_names = getattr(inner, "pm_precision_names", None) or [f"term {j}" for j in range(Z.shape[1])]
    fit = []
    if Z.shape[1] == 1:
        phi = float(np.exp(params[k_mean]))
        fit.append(
            (
                f"The precision (phi) is {_n(phi)}: the larger it is, the closer the proportions sit to their mean.",
                f"Presisi (phi) adalah {_n(phi)}: makin besar, makin dekat proporsi ke rata-ratanya.",
            )
        )
    else:
        for j in range(1, Z.shape[1]):
            b = params[k_mean + j]
            (ev_en, ev_id), clear = _evidence(pvals[k_mean + j], alpha)
            word = str(prec_names[j]) if j < len(prec_names) else f"term {j}"
            r = float(np.exp(b))
            coefs.append(
                {
                    "name": f"precision: {word}",
                    "estimate": float(b),
                    "low": float(ci[k_mean + j, 0]),
                    "high": float(ci[k_mean + j, 1]),
                    "p_value": float(pvals[k_mean + j]),
                    "clear": clear,
                    "sentence": (
                        f"precision: {word}: each one-unit increase multiplies the precision by {_n(r)}, so the "
                        f"proportions sit {'closer to' if r >= 1 else 'further from'} their mean.{ev_en}",
                        f"presisi: {word}: setiap kenaikan satu unit mengalikan presisi dengan {_n(r)}, sehingga "
                        f"proporsi {'makin dekat ke' if r >= 1 else 'makin jauh dari'} rata-ratanya.{ev_id}",
                    ),
                    "effect": r,
                    "effect_name": "precision ratio",
                    "details": {"equation": "precision"},
                }
            )
    eta = X @ params[:k_mean]
    y = np.asarray(inner.endog, dtype=float)
    g = np.log(y / (1 - y)) if link_name == "Logit" else stats.norm.ppf(y)
    pr2 = float(np.corrcoef(eta, g)[0, 1] ** 2)
    fit.insert(
        0,
        (
            f"Pseudo R-squared (Ferrari & Cribari-Neto, 2004) is {_n(pr2)}: the predictors account for about "
            f"{_n(pr2 * 100, 0)}% of the variation of {y_name} on the link scale.",
            f"Pseudo R-kuadrat (Ferrari & Cribari-Neto, 2004) adalah {_n(pr2)}: prediktor menjelaskan sekitar "
            f"{_n(pr2 * 100, 0)}% variasi {y_name} pada skala link.",
        ),
    )
    fit.append(
        (
            f"The AIC is {_n(model.aic)} (log-likelihood {_n(model.llf)}). Lower AIC means a better fit when you compare models of the same data.",
            f"AIC-nya {_n(model.aic)} (log-likelihood {_n(model.llf)}). AIC yang lebih kecil berarti lebih cocok saat membandingkan model untuk data yang sama.",
        )
    )
    return {
        "name": (f"Beta regression ({link_name.lower()} link)", f"Regresi beta (link {link_name.lower()})"),
        "about": (
            f"Models {y_name}, a proportion strictly between 0 and 1. It respects those limits and lets the "
            "spread be wider in the middle than near 0 or 1, as proportions usually behave.",
            f"Memodelkan {y_name}, proporsi yang berada di antara 0 dan 1. Model ini menghormati batas itu dan "
            "membolehkan sebaran lebih lebar di tengah daripada di dekat 0 atau 1, seperti perilaku proporsi pada "
            "umumnya.",
        ),
        "reading": (
            "Percentage points say how much the average proportion moves, averaged over the rows in your data. "
            "Standard errors use the expected information, as R's betareg does.",
            "Poin persentase menunjukkan seberapa besar rata-rata proporsi bergeser, dirata-rata atas baris di data "
            "Anda. Standard error memakai informasi harapan (expected information), seperti betareg di R.",
        ),
        "fit": fit,
        "coefficients": coefs,
        "notes": [],
        "details": {"pseudo_r2": pr2},
    }


def read_fractional(model, alpha: float) -> dict[str, Any]:
    """The plain-language reading of a fractional logit or probit, in both languages."""
    inner = _fractional_parts(model)
    X = np.asarray(inner.exog, dtype=float)
    names = list(inner.exog_names)
    params = np.asarray(model.params, dtype=float)
    pvals = np.asarray(model.pvalues, dtype=float)
    ci = np.asarray(model.conf_int(alpha=alpha), dtype=float)
    link_name = type(inner.family.link).__name__
    if link_name not in ("Logit", "Probit"):
        link_name = "Logit"
    y_name = str(inner.endog_names)
    coefs = _proportion_coefs(names, params, pvals, ci, alpha, X, link_name, y_name)
    y = np.asarray(inner.endog, dtype=float)
    n0, n1 = int((y == 0).sum()), int((y == 1).sum())
    mu = np.asarray(model.fittedvalues, dtype=float)
    r2 = float(np.corrcoef(mu, y)[0, 1] ** 2)
    fit = [
        (
            f"The squared correlation between the predicted and the observed {y_name} is {_n(r2)}.",
            f"Kuadrat korelasi antara {y_name} prediksi dan teramati adalah {_n(r2)}.",
        ),
        (
            f"{n0} rows are exactly 0 and {n1} exactly 1; the fractional model handles both without any change.",
            f"{n0} baris bernilai tepat 0 dan {n1} tepat 1; model pecahan menangani keduanya tanpa perubahan.",
        ),
    ]
    robust = str(getattr(model, "cov_type", "")).lower() not in ("nonrobust", "")
    notes = []
    if not robust:
        notes.append(
            (
                "This fit does not use robust standard errors. Fractional models need them; refit with "
                ".fit(cov_type='HC0') or use pm.fractional(...).",
                "Estimasi ini tidak memakai standard error robust. Model pecahan membutuhkannya; estimasi ulang "
                "dengan .fit(cov_type='HC0') atau gunakan pm.fractional(...).",
            )
        )
    return {
        "name": (
            f"Fractional {link_name.lower()} (Papke-Wooldridge)",
            f"{link_name} pecahan (Papke-Wooldridge)",
        ),
        "about": (
            f"Models the average of {y_name}, a proportion that can be exactly 0 or 1. It only assumes the "
            "average follows an S-shaped curve, not any particular distribution, so it is robust.",
            f"Memodelkan rata-rata {y_name}, proporsi yang bisa tepat 0 atau 1. Model ini hanya mengasumsikan "
            "rata-ratanya mengikuti kurva berbentuk S, bukan distribusi tertentu, sehingga kokoh.",
        ),
        "reading": (
            "Percentage points say how much the average proportion moves, averaged over the rows in your data. "
            "Standard errors are robust (HC0), as the method requires.",
            "Poin persentase menunjukkan seberapa besar rata-rata proporsi bergeser, dirata-rata atas baris di data "
            "Anda. Standard error bersifat robust (HC0), sesuai tuntutan metode ini.",
        ),
        "fit": fit,
        "coefficients": coefs,
        "notes": notes,
        "details": {"zeros": n0, "ones": n1},
    }


def _checks_beta(model, alpha, results, notes, run) -> None:
    inner = _beta_parts(model)
    if np.asarray(inner.exog_precision).shape[1] == 1:
        run(results, notes, "Varying precision test", precision_test, model, alpha=alpha)


def _checks_fractional(model, alpha, results, notes, run) -> None:
    run(results, notes, "RESET test", fractional_reset, model, alpha=alpha)
