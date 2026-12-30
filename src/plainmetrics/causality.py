"""Granger causality: does the past of one series help predict another?"""

from __future__ import annotations

import contextlib
import io
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import grangercausalitytests

from ._compat import check_alpha
from ._result import Result, p_phrase
from .guides import guide_for


def granger(y, x, maxlag: int = 4, alpha: float = 0.05) -> Result:
    """Granger causality test: does the past of ``x`` help predict ``y``?

    Parameters
    ----------
    y : array-like
        The series you want to predict.
    x : array-like
        The series whose past values may help.
    maxlag : int, default 4
        Number of past periods of both series in the model. 4 suits
        quarterly data; 12 suits monthly data.
    alpha : float, default 0.05

    Returns
    -------
    Result
        ``details["by_lag"]`` holds the F test for every lag from 1 to
        ``maxlag``.

    Notes
    -----
    The null hypothesis is that past values of ``x`` add nothing to the
    prediction of ``y`` once past values of ``y`` are known. Both series
    should be stationary; difference them first if they wander. "Granger
    causes" means "helps predict", not "causes".
    """
    alpha = check_alpha(alpha)
    maxlag = int(maxlag)
    if maxlag < 1:
        raise ValueError("maxlag must be at least 1.")
    data = pd.DataFrame(
        {"y": np.asarray(y, dtype=float).ravel(), "x": np.asarray(x, dtype=float).ravel()}
    ).dropna()
    if len(data) < 3 * maxlag + 10:
        raise ValueError(f"Too few observations ({len(data)}) for maxlag={maxlag}.")
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        try:
            out = grangercausalitytests(data[["y", "x"]].to_numpy(), maxlag=maxlag, verbose=False)
        except TypeError:
            out = grangercausalitytests(data[["y", "x"]].to_numpy(), maxlag=maxlag)
    by_lag = {}
    for lag in range(1, maxlag + 1):
        f, p, df_denom, df_num = out[lag][0]["ssr_ftest"]
        by_lag[lag] = {"F": float(f), "p_value": float(p), "df_num": int(df_num), "df_denom": float(df_denom)}
    f = by_lag[maxlag]["F"]
    p = by_lag[maxlag]["p_value"]
    helps = p < alpha
    lag_word = "period" if maxlag == 1 else "periods"
    if helps:
        verdict = (
            f"Past values of x help predict y, using {maxlag} {lag_word} of history "
            f"({p_phrase(p)}, below {alpha:g}). In the jargon, x Granger-causes y."
        )
        meaning = (
            "x moves first and y tends to follow. That is a pattern in timing, not proof "
            "that x causes y: a third factor could drive both, with x simply reacting faster."
        )
        next_step = (
            "Swap the order, granger(x, y), to see if the link also runs the other way. "
            "To use the link, fit a VAR model with both series."
        )
    else:
        verdict = (
            f"No clear sign that past values of x help predict y, using {maxlag} {lag_word} "
            f"of history ({p_phrase(p)}, not below {alpha:g})."
        )
        meaning = "Knowing the history of x adds little once you know the history of y."
        next_step = (
            "Check other lag lengths in details['by_lag'] and make sure both series are "
            "stationary; a wandering series can hide or fake this link."
        )
    return Result(
        test="Granger causality test",
        checks="Whether the past of one series helps predict another, beyond what its own past already tells you.",
        statistic=f,
        p_value=p,
        alpha=alpha,
        problem=False,  # an answer about timing, not a problem with the analysis
        verdict=verdict,
        meaning=meaning,
        next_step=next_step,
        guide=guide_for("cointegration"),
        details={"maxlag": maxlag, "by_lag": by_lag, "nobs": int(len(data)), "helps_predict": helps},
        statistic_name="F",
    )
