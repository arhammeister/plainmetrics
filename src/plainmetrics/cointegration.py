"""Cointegration tests: do wandering series stay tied together in the long run?"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint
from statsmodels.tsa.vector_ar.vecm import coint_johansen

from ._compat import check_alpha
from ._result import Result, format_number, p_phrase
from .guides import guide_for

_CHECKS = (
    "Whether series that each wander on their own still keep a stable long-run "
    "link, so they never drift far apart (like a person walking a dog on a lead)."
)

_EG_TRENDS = {"c": "c", "ct": "ct", "n": "n"}


def engle_granger(y, x, trend: str = "c", alpha: float = 0.05) -> Result:
    """Engle-Granger two-step cointegration test.

    Parameters
    ----------
    y : array-like
        The series you treat as the outcome.
    x : array-like or DataFrame
        One or more series that may be tied to ``y``.
    trend : {"c", "ct", "n"}, default "c"
        Deterministic terms in the long-run regression.
    alpha : float, default 0.05

    Returns
    -------
    Result

    Notes
    -----
    The null hypothesis is no cointegration. Each series should wander on
    its own first (check with :func:`plainmetrics.stationarity`). The
    result can depend on which series you put as ``y``.
    """
    alpha = check_alpha(alpha)
    if trend not in _EG_TRENDS:
        raise ValueError("trend must be 'c', 'ct' or 'n'.")
    data = pd.concat(
        [pd.Series(np.asarray(y, dtype=float).ravel()), pd.DataFrame(np.asarray(x, dtype=float))], axis=1
    ).dropna()
    if len(data) < 20:
        raise ValueError("Cointegration tests need at least 20 complete observations.")
    yv = data.iloc[:, 0].to_numpy()
    xv = data.iloc[:, 1:].to_numpy()
    if xv.shape[1] == 1:
        xv = xv[:, 0]
    out = coint(yv, xv, trend=trend)
    stat, p, crit = float(out[0]), float(out[1]), np.asarray(out[2], dtype=float)
    tied = p < alpha
    if tied:
        verdict = (
            f"The series are cointegrated: they keep a stable long-run link ({p_phrase(p)}, below {alpha:g})."
        )
        meaning = (
            "Even though each series wanders, the gap between them keeps closing "
            "back. A regression in levels describes a real long-run relationship, "
            "not a spurious one."
        )
        next_step = (
            "Model short-run changes and the pull back to the long-run link with "
            "an error correction model (ECM or VECM). See johansen() for more "
            "than two series."
        )
    else:
        verdict = f"No clear long-run link between the series ({p_phrase(p)}, not below {alpha:g})."
        meaning = (
            "A regression of these series in levels may show a link that is not real (a spurious regression)."
        )
        next_step = (
            "Work with the changes (differences) of the series instead. If you "
            "expected a link, check the trend setting and try johansen(), which "
            "does not depend on which series is y."
        )
    return Result(
        test="Engle-Granger test (cointegration)",
        checks=_CHECKS,
        statistic=stat,
        p_value=p,
        alpha=alpha,
        problem=not tied,
        verdict=verdict,
        meaning=meaning,
        next_step=next_step,
        guide=guide_for("cointegration"),
        details={
            "trend": trend,
            "critical_values": {"1%": float(crit[0]), "5%": float(crit[1]), "10%": float(crit[2])},
            "nobs": int(len(data)),
        },
        key="engle_granger",
        outcome=("problem" if not tied else "ok"),
        params={"p": p_phrase(p), "alpha": f"{alpha:g}"},
    )


_JOHANSEN_ALPHAS = {0.10: 0, 0.05: 1, 0.01: 2}


def johansen(data, det_order: int = 0, k_ar_diff: int = 1, alpha: float = 0.05) -> Result:
    """Johansen test: how many long-run links tie a group of series together.

    Parameters
    ----------
    data : DataFrame or 2-D array
        Two or more series as columns, rows in time order.
    det_order : {-1, 0, 1}, default 0
        -1 for no constant, 0 for a constant, 1 for a constant and trend.
        The default (0) suits series that drift upward or downward over
        time, like most prices and GDP. For series with no drift it can
        find one link too many; the "as many links as series" message
        then tells you to check each series with stationarity().
    k_ar_diff : int, default 1
        Number of lagged differences in the model.
    alpha : {0.10, 0.05, 0.01}, default 0.05
        Only these three levels are available, because the test compares the
        statistics with tabulated critical values instead of giving p-values.

    Returns
    -------
    Result
        ``details["rank"]`` is the number of long-run links found by the
        trace test; ``details["rank_max_eigen"]`` is the count from the
        maximum eigenvalue test.
    """
    alpha = float(alpha)
    col = None
    for a, c in _JOHANSEN_ALPHAS.items():
        if abs(alpha - a) < 1e-12:
            col = c
    if col is None:
        raise ValueError("For johansen(), alpha must be 0.10, 0.05 or 0.01.")
    if det_order not in (-1, 0, 1):
        raise ValueError("det_order must be -1, 0 or 1.")
    df = pd.DataFrame(data).apply(pd.to_numeric, errors="coerce").dropna()
    n_series = df.shape[1]
    if n_series < 2:
        raise ValueError("johansen() needs at least two series (columns).")
    if len(df) < 20:
        raise ValueError("Cointegration tests need at least 20 complete observations.")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = coint_johansen(df.to_numpy(dtype=float), det_order, int(k_ar_diff))
    trace = np.asarray(res.lr1, dtype=float)
    trace_cv = np.asarray(res.cvt, dtype=float)[:, col]
    maxeig = np.asarray(res.lr2, dtype=float)
    maxeig_cv = np.asarray(res.cvm, dtype=float)[:, col]

    def _rank(stats, cvs):
        r = 0
        for s, c in zip(stats, cvs, strict=True):
            if s > c:
                r += 1
            else:
                break
        return r

    rank = _rank(trace, trace_cv)
    rank_me = _rank(maxeig, maxeig_cv)
    level = f"{int(round((1 - alpha) * 100))}% level"
    first = f"trace {format_number(trace[0], 2)} vs critical value {format_number(trace_cv[0], 2)}"
    if rank == 0:
        verdict = f"No long-run links found among the {n_series} series (trace test, {level}; {first})."
        meaning = (
            "The series do not seem tied together, so a regression of them in "
            "levels may show links that are not real."
        )
        next_step = "Model the changes (differences) of the series, for example with a VAR."
        problem = True
    elif rank < n_series:
        link_word = "link" if rank == 1 else "links"
        verdict = f"{rank} long-run {link_word} found among the {n_series} series (trace test, {level})."
        meaning = (
            f"The series wander, but {rank} combination(s) of them stay steady, "
            "so they are tied together in the long run."
        )
        next_step = (
            f"Fit a vector error correction model with this rank, for example "
            f"statsmodels VECM(data, k_ar_diff={int(k_ar_diff)}, coint_rank={rank})."
        )
        problem = False
    else:
        verdict = (
            f"The test finds as many links as series ({n_series}), which usually "
            "means the series are stationary on their own."
        )
        meaning = "Cointegration is about wandering series; these may not wander at all."
        next_step = "Check each series with stationarity(). If they are steady, a VAR in levels may fit."
        problem = None
    if rank_me != rank:
        meaning += (
            f" The maximum eigenvalue test gives {rank_me} instead, so treat the exact number with some care."
        )
    return Result(
        test="Johansen test (cointegration)",
        checks=_CHECKS,
        statistic=float(trace[0]),
        p_value=None,
        alpha=alpha,
        problem=problem,
        verdict=verdict,
        meaning=meaning,
        next_step=next_step,
        guide=guide_for("cointegration"),
        statistic_name="trace statistic (r = 0)",
        details={
            "rank": rank,
            "rank_max_eigen": rank_me,
            "trace_statistics": [float(v) for v in trace],
            "trace_critical_values": [float(v) for v in trace_cv],
            "max_eigen_statistics": [float(v) for v in maxeig],
            "max_eigen_critical_values": [float(v) for v in maxeig_cv],
            "det_order": det_order,
            "k_ar_diff": int(k_ar_diff),
            "columns": [str(c) for c in df.columns],
            "trace_vs_critical": [
                f"r <= {i}: {format_number(s)} vs {format_number(c)}"
                for i, (s, c) in enumerate(zip(trace, trace_cv, strict=True))
            ],
        },
    )
