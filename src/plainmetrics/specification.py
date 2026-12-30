"""Ramsey RESET test: is the model the right shape?"""

from __future__ import annotations

import numpy as np
from scipy import stats
from statsmodels.regression.linear_model import OLS

from ._compat import check_alpha, get_fitted
from ._result import Result, p_phrase
from .guides import guide_for

_CHECKS = (
    "Whether a straight-line model misses curves or interactions, by testing "
    "if powers of the fitted values add anything."
)


def reset(model, power: int = 3, alpha: float = 0.05) -> Result:
    """Ramsey RESET test for functional form.

    Parameters
    ----------
    model : fitted statsmodels regression
    power : int, default 3
        Adds squares (and cubes for 3) of the fitted values.
    alpha : float, default 0.05

    Returns
    -------
    Result

    Notes
    -----
    The null hypothesis is that the model's form is right. Uses the F
    version. Gives the same answer as statsmodels ``linear_reset``, but
    standardises the fitted values first, which avoids numerical trouble
    when y is large (cubes of big numbers).
    """
    alpha = check_alpha(alpha)
    model = get_fitted(model)
    if int(power) < 2:
        raise ValueError("power must be 2 or more.")
    power = int(power)
    exog = np.asarray(model.model.exog, dtype=float)
    endog = np.asarray(model.model.endog, dtype=float)
    fitted = np.asarray(model.fittedvalues, dtype=float)
    sd = fitted.std()
    if not np.isfinite(sd) or sd == 0:
        raise ValueError("the fitted values do not vary, so RESET cannot run.")
    z = (fitted - fitted.mean()) / sd
    extra = np.column_stack([z**k for k in range(2, power + 1)])
    full = OLS(endog, np.column_stack([exog, extra])).fit()
    q = extra.shape[1]
    df_resid = full.df_resid
    if df_resid <= 0:
        raise ValueError("too few observations for the RESET test.")
    ssr_r = float(np.sum(np.asarray(model.resid, dtype=float) ** 2))
    ssr_u = float(full.ssr)
    stat = ((ssr_r - ssr_u) / q) / (ssr_u / df_resid)
    p = float(stats.f.sf(stat, q, df_resid))
    wrong = p < alpha
    if wrong:
        verdict = f"The model may be the wrong shape ({p_phrase(p)}, below {alpha:g})."
        meaning = (
            "Some predictor probably affects y in a curved way, or two predictors "
            "work together. A straight-line model then gives misleading effects."
        )
        next_step = (
            "Try a squared term (I(x**2)), a log (np.log(x) or np.log(y)), or an "
            "interaction (x1:x2), guided by theory and a residual plot. RESET "
            "shows that something is missing, not what."
        )
    else:
        verdict = f"No clear sign the model is the wrong shape ({p_phrase(p)}, not below {alpha:g})."
        meaning = "Powers of the fitted values add nothing, so the straight-line form looks adequate."
        next_step = "No change needed for this issue."
    return Result(
        test="Ramsey RESET test (functional form)",
        checks=_CHECKS,
        statistic=stat,
        p_value=p,
        alpha=alpha,
        problem=wrong,
        verdict=verdict,
        meaning=meaning,
        next_step=next_step,
        guide=guide_for("functional_form"),
        details={"power": power, "df_num": q, "df_denom": float(df_resid)},
        key="reset",
        outcome=("problem" if wrong else "ok"),
        params={"p": p_phrase(p), "alpha": f"{alpha:g}"},
    )
