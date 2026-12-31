"""More normality tests (added in 0.4.0).

Each test here has a twin in R that it matches: ``ks.test`` and
``nortest::lillie.test``, ``nortest::cvm.test``, ``nortest::pearson.test``,
``fBasics::dagoTest`` (skewness and kurtosis parts, as ``moments::agostino.test``
and ``moments::anscombe.test``), ``moments::bonett.test``, and Minitab's
Ryan-Joiner test.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats

from ._compat import check_alpha
from ._result import Result, format_number, p_phrase
from .guides import guide_for
from .normality import _normal_result, _normality_values


def _values(obj: Any, alpha: float, min_n: int, test: str) -> tuple[float, np.ndarray, str, bool, int]:
    alpha = check_alpha(alpha)
    x, what, is_model = _normality_values(obj)
    n = int(x.size)
    if n < min_n:
        raise ValueError(f"{test} needs at least {min_n} values; got {n}.")
    if np.ptp(x) == 0:
        raise ValueError(f"{test} needs values that are not all the same.")
    return alpha, x, what, is_model, n


def kolmogorov_smirnov(
    model_or_series: Any, mean: float | None = None, sd: float | None = None, alpha: float = 0.05
) -> Result:
    """Kolmogorov-Smirnov test against a bell curve.

    Finds the largest gap between the data's running share and that of a
    bell curve.

    Parameters
    ----------
    model_or_series : fitted model (its residuals are tested) or array-like
    mean, sd : float, optional
        The bell curve to compare with. Give both when they come from theory
        or earlier data. Leave both out to use the data's own mean and
        spread; the p-value then uses the Lilliefors (1967) table, because
        the classic p-value is far too large in that case.
    alpha : float, default 0.05

    Returns
    -------
    Result

    Notes
    -----
    With ``mean`` and ``sd`` given this is R's
    ``ks.test(x, "pnorm", mean, sd, exact = TRUE)`` (scipy's exact
    distribution for up to 10,000 values). Without them it is R's
    ``nortest::lillie.test`` statistic with the tabulated p-value used by
    :func:`lilliefors`.
    """
    alpha, x, what, is_model, n = _values(model_or_series, alpha, 5, "Kolmogorov-Smirnov")
    if (mean is None) != (sd is None):
        raise ValueError("Give both mean and sd, or neither (then the data's own mean and spread are used).")
    if mean is None or sd is None:
        from statsmodels.stats.diagnostic import lilliefors as _sm_lilliefors

        stat, p = _sm_lilliefors(x, dist="norm", pvalmethod="table")
        extra = {
            "estimated": True,
            "note": "Mean and spread came from the data, so the Lilliefors p-value is used.",
        }
    else:
        mean, sd = float(mean), float(sd)
        if not np.isfinite(mean) or not np.isfinite(sd) or sd <= 0:
            raise ValueError("mean must be a number and sd must be above 0.")
        method = "exact" if n <= 10000 else "asymp"
        res = stats.kstest(x, stats.norm(loc=mean, scale=sd).cdf, method=method)
        stat, p = res.statistic, res.pvalue
        extra = {"estimated": False, "mean": mean, "sd": sd}
    checks = "Whether the values follow a bell curve, by finding the largest gap between the data's running share and the curve's."
    if not extra["estimated"]:
        checks += (
            f" The curve has the mean ({format_number(mean)}) and spread ({format_number(sd)}) you gave."
        )
    return _normal_result(
        "Kolmogorov-Smirnov",
        "KS",
        checks,
        stat,
        "D",
        p,
        alpha,
        what,
        is_model,
        n,
        "kolmogorov_smirnov",
        extra,
    )


def cramer_von_mises(model_or_series: Any, alpha: float = 0.05) -> Result:
    """Cramer-von Mises normality test.

    Adds up the squared gaps between the data's running share and a bell
    curve's, over the whole range. Often stronger than Kolmogorov-Smirnov.

    Parameters
    ----------
    model_or_series : fitted model (its residuals are tested) or array-like
    alpha : float, default 0.05

    Returns
    -------
    Result

    Notes
    -----
    Mean and spread are estimated from the data. The statistic W and the
    p-value (Stephens, 1986, Table 4.9, for the modified statistic
    ``(1 + 0.5/n) W``) follow R's ``nortest::cvm.test``. Needs at least 8
    values.
    """
    alpha, x, what, is_model, n = _values(model_or_series, alpha, 8, "Cramer-von Mises")
    xs = np.sort(x)
    u = stats.norm.cdf((xs - xs.mean()) / xs.std(ddof=1))
    w = 1 / (12 * n) + float(np.sum((u - (2 * np.arange(1, n + 1) - 1) / (2 * n)) ** 2))
    ww = (1 + 0.5 / n) * w
    p: float
    if ww < 0.0275:
        p = float(1 - np.exp(-13.953 + 775.5 * ww - 12542.61 * ww**2))
    elif ww < 0.051:
        p = float(1 - np.exp(-5.903 + 179.546 * ww - 1515.29 * ww**2))
    elif ww < 0.092:
        p = float(np.exp(0.886 - 31.62 * ww + 10.897 * ww**2))
    elif ww < 1.1:
        p = float(np.exp(1.111 - 34.242 * ww + 12.832 * ww**2))
    else:
        p = 7.37e-10  # the table's floor, as in R
    return _normal_result(
        "Cramer-von Mises",
        "CvM",
        "Whether the values follow a bell curve, by adding up the gaps between the data's running share and "
        "the curve's.",
        w,
        "W",
        float(p),
        alpha,
        what,
        is_model,
        n,
        "cramer_von_mises",
        {"modified_statistic": ww},
    )


def pearson_chi_square(
    model_or_series: Any, n_classes: int | None = None, adjust: bool = True, alpha: float = 0.05
) -> Result:
    """Pearson chi-square normality test.

    Splits a bell curve into equally likely bins and compares how many
    values fall in each bin with how many should.

    Parameters
    ----------
    model_or_series : fitted model (its residuals are tested) or array-like
    n_classes : int, optional
        Number of bins. Defaults to ``ceil(2 * n ** 0.4)`` (Moore, 1986).
    adjust : bool, default True
        Take 2 degrees of freedom off for the estimated mean and spread.
    alpha : float, default 0.05

    Returns
    -------
    Result

    Notes
    -----
    Follows R's ``nortest::pearson.test``. It is the weakest test here,
    because grouping values into bins throws information away; prefer
    :func:`shapiro_wilk` or :func:`anderson_darling`.
    """
    alpha, x, what, is_model, n = _values(model_or_series, alpha, 8, "Pearson chi-square")
    k = int(np.ceil(2 * n**0.4)) if n_classes is None else int(n_classes)
    dfd = 2 if adjust else 0
    if k - dfd - 1 < 1:
        raise ValueError(f"n_classes must be at least {dfd + 2}.")
    cls = np.floor(1 + k * stats.norm.cdf(x, x.mean(), x.std(ddof=1))).astype(int)
    count = np.bincount(cls, minlength=k + 2)[1 : k + 1]
    expected = n / k
    stat = float(np.sum((count - expected) ** 2) / expected)
    df = k - dfd - 1
    p = float(stats.chi2.sf(stat, df))
    return _normal_result(
        "Pearson chi-square",
        "P",
        "Whether the values follow a bell curve, by counting how many values fall in each of several equally "
        "likely bins.",
        stat,
        "chi-squared",
        p,
        alpha,
        what,
        is_model,
        n,
        "pearson_chi_square",
        {"n_classes": k, "df": df, "counts": count.tolist()},
    )


def _shape_result(
    key: str,
    name: str,
    checks: str,
    stat_name: str,
    z: float,
    p: float,
    alpha: float,
    what: str,
    is_model: bool,
    n: int,
    value: float,
    value_name: str,
    side: tuple[Any, ...],
    centre: float,
) -> Result:
    """A result for one part of the shape (skew or tails), saying which way it leans.

    The direction comes from the shape value itself, not the z score: for two-humped data the
    Anscombe-Glynn z can come out positive even though the tails are light.
    """
    found = p < alpha
    high = value > centre
    shown = format_number(value, 2)
    if found:
        verdict = f"{what.capitalize()} {side[0 if high else 1]} ({value_name} {shown}; {p_phrase(p)}, below {alpha:g})."
        meaning = side[2]
        next_step = side[3][0 if high else 1]
    else:
        verdict = (
            f"No clear sign that {what} {side[4]} ({value_name} {shown}; {p_phrase(p)}, not below {alpha:g})."
        )
        meaning = "This part of the bell shape looks fine. A small sample can hide a real departure."
        next_step = "No change needed for this issue."
    return Result(
        test=f"{name} test (normality)",
        checks=checks,
        statistic=float(z),
        p_value=float(p),
        alpha=alpha,
        problem=found,
        verdict=verdict,
        meaning=meaning,
        next_step=next_step,
        guide=guide_for("normality"),
        details={"nobs": n, value_name: value},
        statistic_name=stat_name,
        key=key,
        outcome=("problem" if found else "ok"),
        params={
            "p": p_phrase(p),
            "alpha": f"{alpha:g}",
            "model": is_model,
            "value": shown,
            "high": bool(high),
        },
    )


_SKEW_SIDE = (
    "lean to the right: there is a long tail of high values",
    "lean to the left: there is a long tail of low values",
    "A lopsided shape pulls the mean away from the middle, and tests that assume a bell shape can be off in "
    "small samples.",
    (
        "Look at a histogram. A long right tail in a positive variable often shrinks with a log. Check the far "
        "values for typing errors.",
        "Look at a histogram and check the far low values for typing errors. A long left tail often comes from a "
        "ceiling, such as many top scores on a test.",
    ),
    "lean to one side",
)

_KURT_SIDE = (
    "have heavier tails than a bell curve: extreme values turn up more often",
    "have lighter tails than a bell curve: values bunch more evenly, with few extremes",
    "The tails decide how often extreme values appear, so tests that assume a bell shape can be off in small "
    "samples.",
    (
        "Look at a box plot for outliers. For heavy tails, robust or bootstrap methods are safer.",
        "Light tails rarely harm regression p-values. Check whether the values are bunched in a fixed range, such "
        "as a rating scale, or come from two different groups.",
    ),
    "have tails that differ from a bell curve",
)


def skewness_test(model_or_series: Any, alpha: float = 0.05) -> Result:
    """D'Agostino skewness test: is the shape lopsided?

    Parameters
    ----------
    model_or_series : fitted model (its residuals are tested) or array-like
    alpha : float, default 0.05

    Returns
    -------
    Result
        ``statistic`` is the z score; ``details["skew"]`` is the sample skew
        (0 for a bell curve).

    Notes
    -----
    D'Agostino (1970), two-sided. Matches the "Z3 | Skewness" line of R's
    ``fBasics::dagoTest`` and ``moments::agostino.test``. Needs at least 8
    values.
    """
    alpha, x, what, is_model, n = _values(model_or_series, alpha, 8, "The skewness test")
    res = stats.skewtest(x)
    return _shape_result(
        "skewness_test",
        "D'Agostino skewness",
        "Whether the values lean to one side (skew). A bell curve has a skew of 0.",
        "z",
        res.statistic,
        res.pvalue,
        alpha,
        what,
        is_model,
        n,
        float(stats.skew(x)),
        "skew",
        _SKEW_SIDE,
        0.0,
    )


def kurtosis_test(model_or_series: Any, alpha: float = 0.05) -> Result:
    """Anscombe-Glynn kurtosis test: are the tails too heavy or too light?

    Parameters
    ----------
    model_or_series : fitted model (its residuals are tested) or array-like
    alpha : float, default 0.05

    Returns
    -------
    Result
        ``statistic`` is the z score; ``details["kurtosis"]`` is the sample
        kurtosis (3 for a bell curve).

    Notes
    -----
    Anscombe and Glynn (1983), two-sided. Matches the "Z4 | Kurtosis" line
    of R's ``fBasics::dagoTest`` and ``moments::anscombe.test``. Needs at
    least 20 values. For two-humped data the z formula can come out
    positive although the tails are light; the verdict reads the direction
    from the kurtosis itself.
    """
    alpha, x, what, is_model, n = _values(model_or_series, alpha, 20, "The kurtosis test")
    res = stats.kurtosistest(x)
    return _shape_result(
        "kurtosis_test",
        "Anscombe-Glynn kurtosis",
        "Whether the tails are heavier or lighter than a bell curve's (kurtosis). A bell curve has a kurtosis of 3.",
        "z",
        res.statistic,
        res.pvalue,
        alpha,
        what,
        is_model,
        n,
        float(stats.kurtosis(x, fisher=False)),
        "kurtosis",
        _KURT_SIDE,
        3.0,
    )


def bonett_seier(model_or_series: Any, alpha: float = 0.05) -> Result:
    """Bonett-Seier test of tails, based on Geary's kurtosis.

    Compares two ways of measuring spread: the usual one and the average
    distance from the mean. Their ratio shows heavy or light tails, and it
    is less thrown by a single outlier than the usual kurtosis.

    Parameters
    ----------
    model_or_series : fitted model (its residuals are tested) or array-like
    alpha : float, default 0.05

    Returns
    -------
    Result
        ``details["omega"]`` is the Bonett-Seier tail measure (3 for a bell
        curve) and ``details["geary"]`` is Geary's ratio (about 0.80 for a
        bell curve).

    Notes
    -----
    Bonett and Seier (2002): omega = 13.29 (log s - log tau) and
    z = sqrt(n + 2) (omega - 3) / 3.54, two-sided, as in R's
    ``moments::bonett.test``.
    """
    alpha, x, what, is_model, n = _values(model_or_series, alpha, 8, "Bonett-Seier")
    d = x - x.mean()
    rho = float(np.sqrt(np.mean(d**2)))
    tau = float(np.mean(np.abs(d)))
    omega = 13.29 * (np.log(rho) - np.log(tau))
    z = float(np.sqrt(n + 2) * (omega - 3) / 3.54)
    p = float(2 * stats.norm.sf(abs(z)))
    res = _shape_result(
        "bonett_seier",
        "Bonett-Seier",
        "Whether the tails are heavier or lighter than a bell curve's, using a measure that one outlier does "
        "not sway much. A bell curve scores 3.",
        "z",
        z,
        p,
        alpha,
        what,
        is_model,
        n,
        float(omega),
        "omega",
        _KURT_SIDE,
        3.0,
    )
    res.details["geary"] = tau / rho
    return res


# Ryan and Joiner (1976), as in Minitab and the normtest package.
_RJ_CV = {
    0.10: (1.0071, 0.1371, 0.3682, 0.7780),
    0.05: (1.0063, 0.1288, 0.6118, 1.3505),
    0.01: (0.9963, 0.0211, 1.4106, 3.1791),
}


def _rj_cv(n: int, level: float) -> float:
    a, b, c, d = _RJ_CV[level]
    return float(a - b / np.sqrt(n) - c / n + d / n**2)


def ryan_joiner(model_or_series: Any, alpha: float = 0.05) -> Result:
    """Ryan-Joiner normality test (Minitab's correlation test).

    The correlation between the sorted values and the values a bell curve
    would give. Close to 1 means the points sit on the straight line of a
    normal probability plot.

    Parameters
    ----------
    model_or_series : fitted model (its residuals are tested) or array-like
    alpha : {0.10, 0.05, 0.01}, default 0.05
        Ryan and Joiner published critical values for these three levels.

    Returns
    -------
    Result
        ``p_value`` is None; ``details["p_range"]`` gives the range the
        p-value falls in and ``details["critical_values"]`` the cut-offs.

    Notes
    -----
    Uses Blom's scores ``(i - 3/8) / (n + 1/4)`` and the critical value
    formulas of Ryan and Joiner (1976), valid for 4 to 5,000 values.
    """
    alpha = float(alpha)
    level = next((lv for lv in _RJ_CV if abs(lv - alpha) < 1e-9), None)
    if level is None:
        raise ValueError("Ryan-Joiner has critical values only for alpha = 0.10, 0.05 or 0.01.")
    _, x, what, is_model, n = _values(model_or_series, 0.05, 4, "Ryan-Joiner")
    if n > 5000:
        raise ValueError(
            "Ryan-Joiner's critical values are for up to 5,000 values. Use anderson_darling() instead."
        )
    xs = np.sort(x)
    m = stats.norm.ppf((np.arange(1, n + 1) - 0.375) / (n + 0.25))
    r = float(np.corrcoef(xs, m)[0, 1])
    cvs = {lv: float(_rj_cv(n, lv)) for lv in _RJ_CV}
    if r < cvs[0.01]:
        p_range = "p < 0.01"
    elif r < cvs[0.05]:
        p_range = "0.01 < p < 0.05"
    elif r < cvs[0.10]:
        p_range = "0.05 < p < 0.10"
    else:
        p_range = "p > 0.10"
    found = r < cvs[level]
    cut = format_number(cvs[level], 4)
    if found:
        verdict = (
            f"{what.capitalize()} are not bell-shaped: the correlation {format_number(r, 4)} is below the "
            f"cut-off {cut} ({p_range})."
        )
        meaning = (
            "The points bend away from the straight line of a normal probability plot. Methods that assume a "
            "bell shape may give p-values that are off in small samples."
        )
        next_step = (
            "Look at the normal probability plot to see where the points bend. A log can help a skewed "
            "positive variable; bootstrap or rank-based methods do not need a bell shape."
        )
    else:
        verdict = (
            f"No clear sign that {what} depart from a bell shape: the correlation {format_number(r, 4)} is at or "
            f"above the cut-off {cut} ({p_range})."
        )
        meaning = "The points sit close to the straight line of a normal probability plot."
        next_step = "No change needed for this issue."
    return Result(
        test="Ryan-Joiner test (normality)",
        checks=(
            "Whether the values follow a bell curve, by how closely the sorted values line up with the values a "
            "bell curve would give. A correlation close to 1 is good."
        ),
        statistic=r,
        p_value=None,
        alpha=level,
        problem=found,
        verdict=verdict,
        meaning=meaning,
        next_step=next_step,
        guide=guide_for("normality"),
        details={"nobs": n, "critical_values": cvs, "p_range": p_range},
        statistic_name="R",
        key="ryan_joiner",
        outcome=("problem" if found else "ok"),
        params={"model": is_model, "r": format_number(r, 4), "cut": cut, "p_range": p_range},
    )
