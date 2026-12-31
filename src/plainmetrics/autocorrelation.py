"""Tests for whether the errors follow each other over time."""

from __future__ import annotations

from statsmodels.stats.diagnostic import acorr_breusch_godfrey
from statsmodels.stats.stattools import durbin_watson as _sm_dw

from ._compat import call_tuple, check_alpha, get_fitted, resid_of
from ._result import Result, format_number, p_phrase
from .guides import guide_for

_CHECKS = (
    "Whether each error (residual) is linked to the errors just before it. "
    "This matters when your rows are in time order, such as months or years."
)

_MEANING_PROBLEM = (
    "Your coefficients can still be unbiased, but the usual standard errors "
    "are usually too small, so effects can look more significant than they "
    "are. It can also mean the model is missing something that carries over "
    "from one period to the next."
)

_NEXT_PROBLEM = (
    "Refit with Newey-West (HAC) standard errors, for example "
    ".fit(cov_type='HAC', cov_kwds={'maxlags': 4}). Also consider adding a "
    "lag of y or of key predictors, or trend and season terms."
)


def durbin_watson(model) -> Result:
    """Durbin-Watson statistic for first-order autocorrelation.

    The statistic runs from 0 to 4. Values near 2 mean no first-order
    autocorrelation. There is no simple p-value, so the verdict uses the
    common rule of thumb (below 1.5 or above 2.5 is a warning sign).

    Parameters
    ----------
    model : fitted statsmodels regression
        Rows must be in time order.

    Returns
    -------
    Result

    Notes
    -----
    Durbin-Watson is not valid when the model includes a lag of y as a
    predictor. Use :func:`breusch_godfrey` instead in that case.
    """
    model = get_fitted(model)
    dw = float(_sm_dw(resid_of(model)))
    if dw < 1.5:
        problem = True
        verdict = (
            f"Durbin-Watson is {format_number(dw, 2)}, well below 2. Errors "
            "tend to follow the error before them (positive autocorrelation)."
        )
    elif dw > 2.5:
        problem = True
        verdict = (
            f"Durbin-Watson is {format_number(dw, 2)}, well above 2. Errors "
            "tend to flip sign from one period to the next (negative "
            "autocorrelation)."
        )
    else:
        problem = False
        verdict = (
            f"Durbin-Watson is {format_number(dw, 2)}, close to 2. No clear "
            "sign of first-order autocorrelation."
        )
    if problem:
        meaning = _MEANING_PROBLEM
        next_step = "Confirm with breusch_godfrey(model), which gives a p-value. " + _NEXT_PROBLEM
    else:
        meaning = (
            "By the usual rule of thumb, each error does not seem tied to the "
            "one before it. Durbin-Watson only looks one step back, so it can "
            "miss longer patterns."
        )
        next_step = "For a formal p-value and longer lags, run breusch_godfrey(model)."
    return Result(
        test="Durbin-Watson statistic (autocorrelation)",
        checks=_CHECKS,
        statistic=dw,
        p_value=None,
        alpha=None,
        problem=problem,
        verdict=verdict,
        meaning=meaning,
        next_step=next_step,
        guide=guide_for("autocorrelation"),
        details={"rule_of_thumb": "between 1.5 and 2.5 is usually fine"},
        statistic_name="Durbin-Watson",
        key="durbin_watson",
        outcome=("positive" if dw < 1.5 else "negative" if dw > 2.5 else "ok"),
        params={"dw": format_number(dw, 2)},
    )


def breusch_godfrey(model, nlags: int | None = None, alpha: float = 0.05) -> Result:
    """Breusch-Godfrey test for autocorrelation up to ``nlags`` periods back.

    Parameters
    ----------
    model : fitted statsmodels regression
        Rows must be in time order.
    nlags : int, optional
        How many periods back to check. Defaults to ``min(10, n // 5)``.
        Use 4 for quarterly data or 12 for monthly data if you want to
        include a full year.
    alpha : float, default 0.05

    Returns
    -------
    Result

    Notes
    -----
    The null hypothesis is no autocorrelation up to ``nlags``. Unlike
    Durbin-Watson, this test stays valid when the model includes a lag of y.
    """
    alpha = check_alpha(alpha)
    model = get_fitted(model)
    n = resid_of(model).shape[0]
    if nlags is None:
        nlags = max(1, min(10, n // 5))
    nlags = int(nlags)
    if nlags < 1:
        raise ValueError("nlags must be at least 1.")
    out = call_tuple(acorr_breusch_godfrey, model, nlags=nlags)
    lm, lm_p, f, f_p = (float(v) for v in out[:4])
    problem = lm_p < alpha
    lag_word = "period" if nlags == 1 else "periods"
    if problem:
        verdict = (
            f"The errors are linked to earlier errors within {nlags} {lag_word} "
            f"({p_phrase(lm_p)}, below {alpha:g}). This is autocorrelation."
        )
        meaning = _MEANING_PROBLEM
        next_step = _NEXT_PROBLEM
    else:
        verdict = (
            f"No clear sign that errors are linked to earlier errors within "
            f"{nlags} {lag_word} ({p_phrase(lm_p)}, not below {alpha:g})."
        )
        meaning = (
            "The usual standard errors are reasonable for this issue. Patterns "
            f"longer than {nlags} {lag_word} are not checked."
        )
        next_step = "No change needed for this issue."
    return Result(
        test="Breusch-Godfrey test (autocorrelation)",
        checks=_CHECKS,
        statistic=lm,
        p_value=lm_p,
        alpha=alpha,
        problem=problem,
        verdict=verdict,
        meaning=meaning,
        next_step=next_step,
        guide=guide_for("autocorrelation"),
        details={"nlags": nlags, "f_statistic": f, "f_p_value": f_p},
        key="breusch_godfrey",
        outcome=("problem" if problem else "ok"),
        params={"p": p_phrase(lm_p), "alpha": f"{alpha:g}", "lags": nlags},
    )


def ljung_box(model_or_series, lags: int | None = None, alpha: float = 0.05, model_df: int = 0) -> Result:
    """Ljung-Box test: are values (or residuals) linked to earlier ones?

    Works on a single series or on a fitted model's residuals, so it is
    useful for checking ARIMA-type models and plain time series.

    Parameters
    ----------
    model_or_series : fitted model with ``.resid``, or array-like
    lags : int, optional
        How many periods back to check. Defaults to ``min(10, n // 5)``.
    alpha : float, default 0.05
    model_df : int, default 0
        Number of ARMA coefficients estimated (p + q, plus P + Q for a
        seasonal model) when testing a model's residuals. The degrees of
        freedom become ``lags - model_df``, as in R's
        ``Box.test(..., fitdf = p + q)`` (added in 0.4.0).

    Returns
    -------
    Result

    Notes
    -----
    The null hypothesis is no autocorrelation up to ``lags``.
    """
    import numpy as np
    from statsmodels.stats.diagnostic import acorr_ljungbox

    from ._compat import as_series

    alpha = check_alpha(alpha)
    if hasattr(model_or_series, "resid"):
        x = np.asarray(model_or_series.resid, dtype=float)
        x = x[np.isfinite(x)]
        what = "the errors (residuals)"
    else:
        x = as_series(model_or_series)
        what = "the series"
    n = x.size
    if lags is None:
        lags = max(1, min(10, n // 5))
    lags = int(lags)
    if lags < 1:
        raise ValueError("lags must be at least 1.")
    model_df = int(model_df)
    if model_df < 0 or model_df >= lags:
        raise ValueError(f"model_df must be between 0 and lags - 1 ({lags - 1}); got {model_df}.")
    table = acorr_ljungbox(x, lags=[lags], return_df=True, model_df=model_df)
    stat = float(table["lb_stat"].iloc[-1])
    p = float(table["lb_pvalue"].iloc[-1])
    problem = p < alpha
    lag_word = "period" if lags == 1 else "periods"
    if problem:
        verdict = (
            f"Values in {what} are linked to earlier values within {lags} {lag_word} "
            f"({p_phrase(p)}, below {alpha:g})."
        )
        meaning = (
            "There is a pattern over time that the model has not captured, so forecasts "
            "and standard errors that assume independent errors can be off."
        )
        next_step = (
            "Add lags to the model (for example an AR term), or model the series with "
            "ARIMA. For a regression, Newey-West (HAC) standard errors help."
        )
    else:
        verdict = (
            f"No clear sign that {what} are linked to earlier values within {lags} {lag_word} "
            f"({p_phrase(p)}, not below {alpha:g})."
        )
        meaning = "The values look like independent noise over this range of lags."
        next_step = "No change needed for this issue."
    return Result(
        test="Ljung-Box test (autocorrelation)",
        checks="Whether values in a series, or a model's errors, are linked to earlier values.",
        statistic=stat,
        p_value=p,
        alpha=alpha,
        problem=problem,
        verdict=verdict,
        meaning=meaning,
        next_step=next_step,
        guide=guide_for("autocorrelation"),
        details={"lags": lags, "nobs": int(n), "model_df": model_df},
        statistic_name="Q",
        key="ljung_box",
        outcome=("problem" if problem else "ok"),
        params={
            "p": p_phrase(p),
            "alpha": f"{alpha:g}",
            "lags": lags,
            "model": what.startswith("the errors"),
        },
    )
