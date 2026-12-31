"""Variance inflation factors (VIF): do predictors tell the same story?"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from statsmodels.stats.outliers_influence import variance_inflation_factor

from ._result import Result, format_number
from .guides import guide_for

_CHECKS = (
    "Whether some predictors overlap so much that the model cannot tell their "
    "effects apart. A VIF of 1 means no overlap; above 5 is worth a look; "
    "above 10 is serious."
)


def _design(model_or_data: Any) -> pd.DataFrame:
    if hasattr(model_or_data, "model") and hasattr(model_or_data.model, "exog"):
        exog = np.asarray(model_or_data.model.exog, dtype=float)
        names = list(getattr(model_or_data.model, "exog_names", [f"x{i}" for i in range(exog.shape[1])]))
        # Some models (negative binomial) list extra parameters such as alpha after the predictors.
        names = names[: exog.shape[1]]
        return pd.DataFrame(exog, columns=names)
    df = pd.DataFrame(model_or_data).apply(pd.to_numeric, errors="coerce").dropna()
    import statsmodels.api as sm

    return sm.add_constant(df, has_constant="skip")


def vif(model_or_data, warn_at: float = 5.0, serious_at: float = 10.0) -> Result:
    """Variance inflation factor for each predictor.

    Parameters
    ----------
    model_or_data : fitted statsmodels regression or DataFrame
        A fitted model, or a DataFrame of predictors only. A constant is
        added to a DataFrame automatically, because VIF is only meaningful
        with one.
    warn_at : float, default 5.0
        VIF above this is mentioned as worth a look.
    serious_at : float, default 10.0
        VIF above this counts as a problem.

    Returns
    -------
    Result
        ``details["vif"]`` maps each predictor to its VIF.
    """
    X = _design(model_or_data)
    const_cols = [c for c in X.columns if np.allclose(X[c].to_numpy(), X[c].iloc[0]) and X[c].iloc[0] != 0]
    predictors = [c for c in X.columns if c not in const_cols]
    if len(predictors) < 2:
        raise ValueError("VIF needs at least two predictors besides the constant.")
    values = {}
    arr = X.to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        for i, c in enumerate(X.columns):
            if c in const_cols:
                continue
            v = float(variance_inflation_factor(arr, i))
            values[str(c)] = v if np.isfinite(v) else float("inf")
    serious = {k: v for k, v in values.items() if v > serious_at}
    watch = {k: v for k, v in values.items() if warn_at < v <= serious_at}
    worst = max(values, key=lambda k: values[k])

    def _list(d):
        return ", ".join(f"{k} ({format_number(v, 1)})" for k, v in sorted(d.items(), key=lambda kv: -kv[1]))

    if serious:
        verdict = f"Strong overlap between predictors: {_list(serious)}."
        if any(v == float("inf") for v in serious.values()):
            verdict += " An infinite VIF means one predictor is an exact mix of others."
        meaning = (
            "The model struggles to separate the effects of these predictors, so "
            "their standard errors are inflated and their signs and sizes can "
            "swing with small changes in the data. Predictions are not harmed."
        )
        next_step = (
            "Drop one of the overlapping predictors, combine them into one "
            "measure, or centre variables before making squares or "
            "interactions. If you only care about prediction, you can leave them."
        )
        problem = True
    elif watch:
        verdict = f"Some overlap worth a look: {_list(watch)}. Nothing above {serious_at:g}."
        meaning = (
            "These predictors share part of their information, which makes their "
            "estimates less precise, but not to a serious degree."
        )
        next_step = "Usually fine to keep. Mention it if the affected coefficients are not significant."
        problem = False
    else:
        verdict = (
            f"No worrying overlap between predictors. The highest VIF is "
            f"{format_number(values[worst], 1)} ({worst})."
        )
        meaning = "Each predictor brings enough of its own information for the model to estimate it."
        next_step = "No change needed for this issue."
        problem = False
    return Result(
        test="Variance inflation factors (multicollinearity)",
        checks=_CHECKS,
        statistic=float(values[worst]),
        p_value=None,
        alpha=None,
        problem=problem,
        verdict=verdict,
        meaning=meaning,
        next_step=next_step,
        guide=guide_for("multicollinearity"),
        details={"vif": values, "warn_at": warn_at, "serious_at": serious_at},
        statistic_name="highest VIF",
        key="vif",
        outcome=("problem" if serious else "watch" if watch else "ok"),
        params={
            "list": _list(serious) if serious else _list(watch) if watch else "",
            "worst": worst,
            "worst_value": format_number(values[worst], 1),
            "serious_at": f"{serious_at:g}",
            "infinite": any(v == float("inf") for v in serious.values()),
        },
    )
