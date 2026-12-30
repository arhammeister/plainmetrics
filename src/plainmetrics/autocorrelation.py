"""Tests for whether the errors follow each other over time."""

from __future__ import annotations

from typing import Optional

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
        next_step = (
            "Confirm with breusch_godfrey(model), which gives a p-value. "
            + _NEXT_PROBLEM
        )
    else:
        meaning = (
            "By the usual rule of thumb, each error does not seem tied to the "
            "one before it. Durbin-Watson only looks one step back, so it can "
            "miss longer patterns."
        )
        next_step = (
            "For a formal p-value and longer lags, run breusch_godfrey(model)."
        )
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
    )


def breusch_godfrey(model, nlags: Optional[int] = None, alpha: float = 0.05) -> Result:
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
    )
