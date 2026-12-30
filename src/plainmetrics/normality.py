"""Normality tests: are the errors bell-shaped?"""

from __future__ import annotations

import numpy as np
from statsmodels.stats.stattools import jarque_bera as _sm_jb

from ._compat import as_series, check_alpha
from ._result import Result, format_number, p_phrase
from .guides import guide_for

_CHECKS = (
    "Whether the errors (or a variable) follow a bell shape. It looks at skew "
    "(lopsidedness, 0 for a bell) and kurtosis (heavy tails, 3 for a bell)."
)


def jarque_bera(model_or_series, alpha: float = 0.05) -> Result:
    """Jarque-Bera normality test.

    Parameters
    ----------
    model_or_series : fitted statsmodels regression or array-like
        A fitted model (its residuals are tested) or any series of numbers.
    alpha : float, default 0.05

    Returns
    -------
    Result

    Notes
    -----
    The null hypothesis is that the data are normally distributed. The test
    relies on large-sample theory and can be too eager to reject in small
    samples (below about 30 observations).
    """
    alpha = check_alpha(alpha)
    if hasattr(model_or_series, "resid") and hasattr(model_or_series, "model"):
        x = np.asarray(model_or_series.resid, dtype=float)
        what = "the errors (residuals)"
        is_model = True
    else:
        x = as_series(model_or_series)
        what = "the data"
        is_model = False
    x = x[np.isfinite(x)]
    stat, p, skew, kurt = (float(v) for v in _sm_jb(x))
    n = int(x.size)
    shape = f"skew {format_number(skew, 2)}, kurtosis {format_number(kurt, 2)}"
    not_normal = p < alpha
    if not_normal:
        verdict = f"{what.capitalize()} are not bell-shaped ({shape}; {p_phrase(p)}, below {alpha:g})."
        if not is_model:
            meaning = (
                "Methods that assume a bell shape, such as t-tests on small "
                "samples, may give p-values that are off for this variable. "
                "In a regression, what matters is the shape of the errors, not "
                "of each variable."
            )
        elif n >= 100:
            meaning = (
                f"With {n} observations this matters less than it sounds: OLS "
                "coefficients stay unbiased, and t-tests and F-tests are close to "
                "right in large samples. The cause may matter more, such as a few "
                "extreme values or a skewed outcome."
            )
        else:
            meaning = (
                f"With only {n} observations, p-values and confidence intervals "
                "that assume a bell shape may be off. Coefficients are still unbiased."
            )
        if is_model:
            next_step = (
                "Look at a histogram or Q-Q plot of the residuals and check for "
                "outliers. For a skewed positive outcome, try log(y). Bootstrap "
                "confidence intervals do not need a bell shape."
            )
        else:
            next_step = (
                "Look at a histogram or Q-Q plot and check for outliers. For a "
                "skewed positive variable, a log may help. Rank-based tests "
                "(such as Mann-Whitney) do not need a bell shape."
            )
    else:
        verdict = f"No clear sign that {what} depart from a bell shape ({shape}; {p_phrase(p)})."
        meaning = (
            "Methods that assume a bell shape are fine on this count. A small "
            "sample can still hide a real departure, so a quick plot is worth it."
        )
        next_step = "No change needed for this issue."
    return Result(
        test="Jarque-Bera test (normality)",
        checks=_CHECKS,
        statistic=stat,
        p_value=p,
        alpha=alpha,
        problem=not_normal,
        verdict=verdict,
        meaning=meaning,
        next_step=next_step,
        guide=guide_for("normality"),
        details={"skew": skew, "kurtosis": kurt, "nobs": n},
    )
