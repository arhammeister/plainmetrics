"""Tests for whether the spread of the errors is constant."""

from __future__ import annotations

import numpy as np
from statsmodels.stats.diagnostic import het_breuschpagan, het_white

from ._compat import check_alpha, exog_of, get_fitted, has_constant, resid_of
from ._result import Result, p_phrase
from .guides import guide_for

_CHECKS = (
    "Whether the errors (residuals) spread out evenly, or fan out as some "
    "values get larger. Even spread is called homoskedasticity."
)

_MEANING_PROBLEM = (
    "Your coefficients are still unbiased, but the usual standard errors are "
    "wrong, so the p-values and confidence intervals in the regression table "
    "cannot be trusted as they are."
)

_MEANING_OK = (
    "The data do not show clear evidence of uneven spread, so the usual "
    "standard errors are reasonable. This does not prove the spread is "
    "constant; small samples can miss a real problem."
)

_NEXT_PROBLEM = (
    "Refit with robust standard errors, for example "
    ".fit(cov_type='HC3'), and read the p-values from that table. If the "
    "spread grows with the size of y, a log of y may also help."
)

_NEXT_OK = "No change needed for this issue. Keep the usual standard errors."


def _build(name, stat, p, alpha, extra, key=""):
    problem = p < alpha
    if problem:
        verdict = (
            f"The spread of the errors is not constant ({p_phrase(p)}, "
            f"below {alpha:g}). This is heteroskedasticity."
        )
    else:
        verdict = f"No clear sign that the spread of the errors changes ({p_phrase(p)}, not below {alpha:g})."
    return Result(
        test=name,
        checks=_CHECKS,
        statistic=float(stat),
        p_value=float(p),
        alpha=alpha,
        problem=problem,
        verdict=verdict,
        meaning=_MEANING_PROBLEM if problem else _MEANING_OK,
        next_step=_NEXT_PROBLEM if problem else _NEXT_OK,
        guide=guide_for("heteroskedasticity"),
        details=extra,
        key=key,
        outcome="problem" if problem else "ok",
        params={
            "p": p_phrase(p),
            "alpha": f"{alpha:g}",
            **{k: v for k, v in extra.items() if isinstance(v, str)},
        },
    )


def breusch_pagan(model, alpha: float = 0.05) -> Result:
    """Breusch-Pagan test for heteroskedasticity.

    Parameters
    ----------
    model : fitted statsmodels regression
        For example ``smf.ols("y ~ x", data=df).fit()``.
    alpha : float, default 0.05
        Significance level.

    Returns
    -------
    Result
        Print it to read the explanation.

    Notes
    -----
    The null hypothesis is that the error variance is constant. Uses the
    Lagrange multiplier version of the test, with the model's own predictors.
    """
    alpha = check_alpha(alpha)
    model = get_fitted(model)
    exog = exog_of(model)
    if not has_constant(model):
        import statsmodels.api as sm

        exog = sm.add_constant(exog, has_constant="add")
    lm, lm_p, f, f_p = het_breuschpagan(resid_of(model), exog)
    return _build(
        "Breusch-Pagan test (heteroskedasticity)",
        lm,
        lm_p,
        alpha,
        {"f_statistic": float(f), "f_p_value": float(f_p)},
        key="heteroskedasticity",
    )


def white(model, alpha: float = 0.05) -> Result:
    """White test for heteroskedasticity.

    Like Breusch-Pagan, but it also uses squares and cross-products of the
    predictors, so it can catch curved patterns in the spread. It needs more
    observations, because the number of terms grows fast.

    Parameters
    ----------
    model : fitted statsmodels regression
    alpha : float, default 0.05

    Returns
    -------
    Result
    """
    alpha = check_alpha(alpha)
    model = get_fitted(model)
    exog = exog_of(model)
    if not has_constant(model):
        import statsmodels.api as sm

        exog = sm.add_constant(exog, has_constant="add")
    k = exog.shape[1]
    n_terms = k * (k + 1) // 2
    if n_terms >= exog.shape[0] - 1:
        raise ValueError(
            f"the White test needs more observations than its {n_terms} terms "
            f"(have {exog.shape[0]}). Use breusch_pagan() instead."
        )
    lm, lm_p, f, f_p = het_white(resid_of(model), exog)
    return _build(
        "White test (heteroskedasticity)",
        lm,
        lm_p,
        alpha,
        {"f_statistic": float(f), "f_p_value": float(f_p)},
        key="heteroskedasticity",
    )


def goldfeld_quandt(model, sort_by: int | str | None = None, alpha: float = 0.05) -> Result:
    """Goldfeld-Quandt test: is the error spread larger in one part of the data?

    Sorts the rows by one predictor, drops the middle, and compares the
    error spread in the low and high groups.

    Parameters
    ----------
    model : fitted statsmodels regression
    sort_by : int or str, optional
        Column position or name of the predictor to sort by. Defaults to
        the first predictor after the constant.
    alpha : float, default 0.05

    Returns
    -------
    Result

    Notes
    -----
    The null hypothesis is equal spread in both groups. This version tests
    whether the spread increases with the sorting variable.
    """
    from statsmodels.stats.diagnostic import het_goldfeldquandt

    from ._compat import call_tuple

    alpha = check_alpha(alpha)
    model = get_fitted(model)
    exog = exog_of(model)
    names = list(getattr(model.model, "exog_names", [f"x{i}" for i in range(exog.shape[1])]))
    if sort_by is None:
        idx = 1 if has_constant(model) and exog.shape[1] > 1 else 0
    elif isinstance(sort_by, str):
        if sort_by not in names:
            raise ValueError(f"'{sort_by}' is not a predictor in the model. Choose from {names}.")
        idx = names.index(sort_by)
    else:
        idx = int(sort_by)
    endog = np.asarray(model.model.endog, dtype=float)
    out = call_tuple(het_goldfeldquandt, endog, exog, idx=idx, alternative="increasing")
    f, p = float(out[0]), float(out[1])
    res = _build(
        "Goldfeld-Quandt test (heteroskedasticity)",
        f,
        p,
        alpha,
        {"sorted_by": names[idx]},
        key="goldfeld_quandt",
    )
    res.checks = f"Whether the errors spread out more for high values of {names[idx]} than for low ones."
    res.statistic_name = "F"
    return res
