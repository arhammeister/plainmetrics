"""Unit root and stationarity tests: is a series steady or does it wander?"""

from __future__ import annotations

import warnings

from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.stattools import kpss as _sm_kpss

from ._compat import as_series, call_tuple, check_alpha
from ._result import Report, Result, p_phrase
from .guides import guide_for

_TRENDS = {"c": "a constant mean", "ct": "a constant mean plus a straight-line trend"}

_CHECKS_ADF = (
    "Whether the series wanders with no fixed level to return to (a unit "
    "root), or keeps coming back to a steady level (stationary)."
)
_CHECKS_KPSS = (
    "The same question as ADF, asked the other way round: it starts from "
    "the idea that the series is steady and looks for evidence that it wanders."
)

_MEANING_WANDERS = (
    "A wandering series has no fixed average, so regressing one wandering "
    "series on another can show a strong link that is not real (a spurious "
    "regression)."
)
_NEXT_WANDERS = (
    "Use the change in the series instead, for example series.diff().dropna(), "
    "and test that again. If you have two or more wandering series that may "
    "move together, test for cointegration before differencing them."
)
_MEANING_STEADY = (
    "The series seems to keep returning to its level, so using it in a "
    "regression as it is, without differencing, is reasonable."
)


def _check_trend(trend: str) -> str:
    if trend not in _TRENDS:
        raise ValueError("trend must be 'c' (constant) or 'ct' (constant and trend).")
    return trend


def adf(series, trend: str = "c", alpha: float = 0.05, maxlag: int | None = None) -> Result:
    """Augmented Dickey-Fuller (ADF) unit root test.

    Parameters
    ----------
    series : array-like or pandas Series
        One time series, in time order. Missing values are dropped.
    trend : {"c", "ct"}, default "c"
        ``"c"`` if the series moves around a fixed level, ``"ct"`` if it
        moves around a straight-line trend.
    alpha : float, default 0.05
    maxlag : int, optional
        Largest number of lags to consider. The number used is picked by AIC.

    Returns
    -------
    Result

    Notes
    -----
    The null hypothesis is a unit root (the series wanders). A small p-value
    means the series is stationary around the chosen trend.
    """
    alpha = check_alpha(alpha)
    trend = _check_trend(trend)
    x = as_series(series)
    out = call_tuple(adfuller, x, maxlag=maxlag, regression=trend, autolag="AIC")
    stat, p, usedlag, nobs, crit = float(out[0]), float(out[1]), int(out[2]), int(out[3]), out[4]
    stationary = p < alpha
    around = _TRENDS[trend]
    if stationary:
        verdict = f"The series looks stationary around {around} ({p_phrase(p)}, below {alpha:g})."
        meaning = _MEANING_STEADY
        next_step = (
            "You can use the series in levels. To double-check, run kpss() on "
            "it too; the two tests together give a firmer answer."
        )
    else:
        verdict = (
            f"The series looks like it wanders (unit root not ruled out, {p_phrase(p)}, not below {alpha:g})."
        )
        meaning = _MEANING_WANDERS
        next_step = _NEXT_WANDERS
    return Result(
        test="Augmented Dickey-Fuller test (unit root)",
        checks=_CHECKS_ADF,
        statistic=stat,
        p_value=p,
        alpha=alpha,
        problem=not stationary,
        verdict=verdict,
        meaning=meaning,
        next_step=next_step,
        guide=guide_for("unit_root"),
        details={
            "trend": trend,
            "lags_used": usedlag,
            "nobs": nobs,
            "critical_values": {k: float(v) for k, v in dict(crit).items()},
        },
        key="adf",
        outcome=("ok" if stationary else "problem"),
        params={"p": p_phrase(p), "alpha": f"{alpha:g}", "trend": trend},
    )


def kpss(series, trend: str = "c", alpha: float = 0.05) -> Result:
    """KPSS stationarity test.

    Parameters
    ----------
    series : array-like or pandas Series
        One time series, in time order. Missing values are dropped.
    trend : {"c", "ct"}, default "c"
    alpha : float, default 0.05

    Returns
    -------
    Result

    Notes
    -----
    The null hypothesis is that the series is stationary, the opposite of ADF.
    statsmodels can only give the p-value within a table range (0.01 to 0.10);
    outside that range the true p-value is smaller or larger than shown, and
    ``details["p_value_bound"]`` says which.
    """
    alpha = check_alpha(alpha)
    trend = _check_trend(trend)
    x = as_series(series)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = call_tuple(_sm_kpss, x, regression=trend, nlags="auto")
    stat, p, lags, crit = float(out[0]), float(out[1]), int(out[2]), out[3]
    bound = None
    if any("InterpolationWarning" in type(w.message).__name__ for w in caught):
        bound = "smaller" if p <= 0.01 else "larger"
    p_text = p_phrase(p)
    if bound == "smaller":
        p_text = f"p at most {p:.2f}"
    elif bound == "larger":
        p_text = f"p at least {p:.2f}"
    wanders = p < alpha
    around = _TRENDS[trend]
    if wanders:
        verdict = f"The series does not look stationary around {around} ({p_text}, below {alpha:g})."
        meaning = _MEANING_WANDERS
        next_step = _NEXT_WANDERS
    else:
        verdict = f"No clear evidence against stationarity around {around} ({p_text}, not below {alpha:g})."
        meaning = _MEANING_STEADY
        next_step = "Run adf() on the series too; the two tests together give a firmer answer."
    return Result(
        test="KPSS test (stationarity)",
        checks=_CHECKS_KPSS,
        statistic=stat,
        p_value=p,
        alpha=alpha,
        problem=wanders,
        verdict=verdict,
        meaning=meaning,
        next_step=next_step,
        guide=guide_for("unit_root"),
        details={
            "trend": trend,
            "lags_used": lags,
            "p_value_bound": bound,
            "critical_values": {k: float(v) for k, v in dict(crit).items()},
        },
        key="kpss",
        outcome=("problem" if wanders else "ok"),
        params={"p": p_text, "alpha": f"{alpha:g}", "trend": trend},
    )


def stationarity(series, trend: str = "c", alpha: float = 0.05) -> Report:
    """Run ADF and KPSS together and give one combined answer.

    ADF starts from "the series wanders"; KPSS starts from "the series is
    steady". Reading both avoids trusting one test that simply had too
    little data to decide.

    Returns
    -------
    Report
        ``report.results`` holds the ADF and KPSS results.
        ``report.notes[0]`` holds the combined reading.
    """
    a = adf(series, trend=trend, alpha=alpha)
    k = kpss(series, trend=trend, alpha=alpha)
    adf_steady = a.problem is False
    kpss_steady = k.problem is False
    if adf_steady and kpss_steady:
        note = "Both tests agree: the series is stationary. Use it in levels."
    elif not adf_steady and not kpss_steady:
        note = (
            "Both tests agree: the series wanders (has a unit root). Use its "
            "changes (differences), or test for cointegration with related series."
        )
    elif adf_steady and not kpss_steady:
        note = (
            "The tests disagree: ADF says steady, KPSS says it wanders. This often "
            "happens with a trend or a break in the series. Try trend='ct', plot "
            "the series, and look for a sudden shift."
        )
    else:
        note = (
            "The tests disagree: neither finds clear evidence either way. The "
            "series may be too short to tell. Treat it with care; differencing "
            "is the safer choice for a regression."
        )
    return Report(
        title="Stationarity check (ADF and KPSS together)",
        results=[a, k],
        notes=[note],
    )
