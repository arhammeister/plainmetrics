"""Normality tests: are the errors bell-shaped?"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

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
        key="jarque_bera",
        outcome=("problem" if not_normal else "ok"),
        params={
            "p": p_phrase(p),
            "alpha": f"{alpha:g}",
            "n": n,
            "skew": format_number(skew, 2),
            "kurt": format_number(kurt, 2),
            "model": is_model,
            "large": n >= 100,
        },
    )


def shapiro_wilk(model_or_series, alpha: float = 0.05) -> Result:
    """Shapiro-Wilk normality test.

    Often more powerful than Jarque-Bera in small samples. scipy warns
    that the p-value may be inaccurate above 5,000 observations; use
    :func:`jarque_bera` there.

    Parameters
    ----------
    model_or_series : fitted statsmodels regression or array-like
    alpha : float, default 0.05

    Returns
    -------
    Result

    Notes
    -----
    The null hypothesis is that the data are normally distributed.
    """
    from scipy import stats

    alpha = check_alpha(alpha)
    if hasattr(model_or_series, "resid") and hasattr(model_or_series, "model"):
        x = np.asarray(model_or_series.resid, dtype=float)
        what, is_model = "the errors (residuals)", True
    else:
        x = as_series(model_or_series)
        what, is_model = "the data", False
    x = x[np.isfinite(x)]
    n = int(x.size)
    if n < 3:
        raise ValueError("Shapiro-Wilk needs at least 3 values.")
    if n > 5000:
        raise ValueError(
            "Shapiro-Wilk p-values are unreliable above 5,000 values. Use jarque_bera() instead."
        )
    stat, p = stats.shapiro(x)
    stat, p = float(stat), float(p)
    not_normal = p < alpha
    if not_normal:
        verdict = f"{what.capitalize()} are not bell-shaped ({p_phrase(p)}, below {alpha:g})."
        meaning = (
            "Methods that assume a bell shape may give p-values that are off, "
            "especially in small samples." + (" Coefficients are still unbiased." if is_model else "")
        )
        next_step = (
            "Look at a histogram or Q-Q plot and check for outliers. A log can help a "
            "skewed positive variable; bootstrap or rank-based methods do not need a bell shape."
        )
    else:
        verdict = f"No clear sign that {what} depart from a bell shape ({p_phrase(p)}, not below {alpha:g})."
        meaning = "Methods that assume a bell shape are fine on this count."
        next_step = "No change needed for this issue."
    return Result(
        test="Shapiro-Wilk test (normality)",
        checks="Whether the errors (or a variable) follow a bell shape.",
        statistic=stat,
        p_value=p,
        alpha=alpha,
        problem=not_normal,
        verdict=verdict,
        meaning=meaning,
        next_step=next_step,
        guide=guide_for("normality"),
        details={"nobs": n},
        statistic_name="W",
        key="shapiro_wilk",
        outcome=("problem" if not_normal else "ok"),
        params={"p": p_phrase(p), "alpha": f"{alpha:g}", "model": is_model},
    )


# ---------------------------------------------------------------------------
# More normality tests (added in 0.2.0) and a one-call check.
# ---------------------------------------------------------------------------

_NOT_EXPECTED = {
    "logit": "a logit model, where the outcome is 0 or 1",
    "probit": "a probit model, where the outcome is 0 or 1",
    "poisson": "a count model",
    "negbin": "a count model",
    "quantile": "a quantile regression, which makes no assumption about the shape of the errors",
    "rlm": "a robust regression, which is built for errors that are not bell-shaped",
    "regularized": "a penalised regression",
}

_INSTEAD = {
    "logit": "pm.hosmer_lemeshow(model) and pm.link_test(model)",
    "probit": "pm.hosmer_lemeshow(model) and pm.link_test(model)",
    "poisson": "pm.overdispersion(model) and pm.excess_zeros(model)",
    "negbin": "the fit section of pm.explain(model)",
    "quantile": "pm.explain(model)",
    "rlm": "pm.explain(model)",
    "regularized": "its prediction error on new data",
}


def _normality_values(obj: Any) -> tuple[np.ndarray, str, bool]:
    """Return (values, what, is_model) for a variable or a model's residuals.

    Raises ValueError, with what to check instead, for models whose errors are
    not meant to be bell-shaped.
    """
    if hasattr(obj, "params") and hasattr(obj, "model"):
        from .models import model_kind

        kind = model_kind(obj)
        if kind == "glm" and type(obj.model.family).__name__ != "Gaussian":
            fam = type(obj.model.family).__name__
            raise ValueError(
                f"Bell-shaped errors are not an assumption of a GLM with the {fam} family, so a normality "
                "test on its residuals has no clear meaning. Check the fit with pm.explain(model) instead."
            )
        if kind in _NOT_EXPECTED:
            raise ValueError(
                f"Bell-shaped errors are not an assumption of {_NOT_EXPECTED[kind]}, so a normality test "
                f"on its residuals has no clear meaning. Check {_INSTEAD[kind]} instead."
            )
        resid = getattr(obj, "resid", None)
        if resid is None:
            resid = getattr(obj, "resids", None)
        if resid is None:
            raise ValueError("Could not find residuals on this model (.resid or .resids).")
        x = np.asarray(resid, dtype=float).ravel()
        return x[np.isfinite(x)], "the errors (residuals)", True
    x = as_series(obj)
    return x[np.isfinite(x)], "the data", False


def _normal_result(
    name: str,
    short: str,
    checks: str,
    stat: float,
    stat_name: str,
    p: float,
    alpha: float,
    what: str,
    is_model: bool,
    n: int,
    key: str,
    extra: dict[str, Any] | None = None,
) -> Result:
    not_normal = p < alpha
    if not_normal:
        verdict = f"{what.capitalize()} are not bell-shaped ({p_phrase(p)}, below {alpha:g})."
        meaning = (
            "Methods that assume a bell shape may give p-values that are off, especially in small samples."
            + (" Regression coefficients are still unbiased." if is_model else "")
        )
        if n >= 1000:
            meaning += (
                f" With {n:,} values this test flags even small, harmless departures, so look at a plot "
                "before acting on it."
            )
        next_step = (
            "Look at a histogram or Q-Q plot and check for outliers. A log can help a skewed positive "
            "variable; bootstrap or rank-based methods do not need a bell shape."
        )
    else:
        verdict = f"No clear sign that {what} depart from a bell shape ({p_phrase(p)}, not below {alpha:g})."
        meaning = "Methods that assume a bell shape are fine on this count. A small sample can hide a real departure."
        next_step = "No change needed for this issue."
    return Result(
        test=f"{name} test (normality)",
        checks=checks,
        statistic=float(stat),
        p_value=float(p),
        alpha=alpha,
        problem=not_normal,
        verdict=verdict,
        meaning=meaning,
        next_step=next_step,
        guide=guide_for("normality"),
        details={"nobs": n, **(extra or {})},
        statistic_name=stat_name,
        key=key,
        outcome="problem" if not_normal else "ok",
        params={"p": p_phrase(p), "alpha": f"{alpha:g}", "model": is_model},
    )


def anderson_darling(model_or_series, alpha: float = 0.05) -> Result:
    """Anderson-Darling normality test.

    Pays more attention to the tails than most normality tests, so it is good
    at spotting heavy tails and outliers.

    Parameters
    ----------
    model_or_series : fitted model (its residuals are tested) or array-like
    alpha : float, default 0.05

    Returns
    -------
    Result

    Notes
    -----
    Uses statsmodels' ``normal_ad``: mean and variance are estimated from the
    data, and the p-value follows Stephens (1974) and D'Agostino and Stephens
    (1986), as in R's ``nortest::ad.test``. Needs at least 8 values.
    """
    from statsmodels.stats.diagnostic import normal_ad

    alpha = check_alpha(alpha)
    x, what, is_model = _normality_values(model_or_series)
    n = int(x.size)
    if n < 8:
        raise ValueError("Anderson-Darling needs at least 8 values.")
    stat, p = normal_ad(x)
    return _normal_result(
        "Anderson-Darling",
        "AD",
        "Whether the values follow a bell shape, paying extra attention to the tails, where outliers live.",
        stat,
        "A-squared",
        p,
        alpha,
        what,
        is_model,
        n,
        "anderson_darling",
    )


def lilliefors(model_or_series, alpha: float = 0.05) -> Result:
    """Lilliefors (Kolmogorov-Smirnov) normality test.

    Compares the data's running total share (empirical distribution) with
    that of a bell curve with the same mean and spread, and looks at the
    largest gap.

    Parameters
    ----------
    model_or_series : fitted model (its residuals are tested) or array-like
    alpha : float, default 0.05

    Returns
    -------
    Result

    Notes
    -----
    Uses statsmodels' ``lilliefors`` with tabulated p-values (Lilliefors,
    1967). It is the right version of the Kolmogorov-Smirnov test when the
    mean and variance are estimated from the data. It is usually less
    powerful than Shapiro-Wilk or Anderson-Darling.
    """
    from statsmodels.stats.diagnostic import lilliefors as _sm_lilliefors

    alpha = check_alpha(alpha)
    x, what, is_model = _normality_values(model_or_series)
    n = int(x.size)
    if n < 5:
        raise ValueError("Lilliefors needs at least 5 values.")
    stat, p = _sm_lilliefors(x, dist="norm", pvalmethod="table")
    return _normal_result(
        "Lilliefors (Kolmogorov-Smirnov)",
        "KS",
        "Whether the values follow a bell shape, by finding the largest gap between the data's cumulative "
        "share and a bell curve's.",
        stat,
        "D",
        p,
        alpha,
        what,
        is_model,
        n,
        "lilliefors",
    )


def dagostino(model_or_series, alpha: float = 0.05) -> Result:
    """D'Agostino-Pearson K-squared normality test.

    Combines a test of skew (lopsidedness) and a test of kurtosis (heavy
    tails) into one.

    Parameters
    ----------
    model_or_series : fitted model (its residuals are tested) or array-like
    alpha : float, default 0.05

    Returns
    -------
    Result

    Notes
    -----
    Uses ``scipy.stats.normaltest`` (D'Agostino, 1971; D'Agostino and
    Pearson, 1973). Needs at least 8 values and works best with 20 or more.
    """
    from scipy import stats

    alpha = check_alpha(alpha)
    x, what, is_model = _normality_values(model_or_series)
    n = int(x.size)
    if n < 20:
        raise ValueError(
            "D'Agostino-Pearson needs at least 20 values to be reliable. Use shapiro_wilk() instead."
        )
    res = stats.normaltest(x)
    skew = float(stats.skew(x))
    kurt = float(stats.kurtosis(x, fisher=False))
    return _normal_result(
        "D'Agostino-Pearson",
        "K2",
        "Whether the values follow a bell shape, by combining a test of lopsidedness (skew) and a test of "
        "heavy tails (kurtosis).",
        res.statistic,
        "K-squared",
        res.pvalue,
        alpha,
        what,
        is_model,
        n,
        "dagostino",
        {"skew": skew, "kurtosis": kurt},
    )


def shapiro_francia(model_or_series, alpha: float = 0.05) -> Result:
    """Shapiro-Francia normality test.

    A simpler form of Shapiro-Wilk: the squared correlation between the
    sorted data and the values a bell curve would give. Works well with
    large samples (up to 5,000 values).

    Parameters
    ----------
    model_or_series : fitted model (its residuals are tested) or array-like
    alpha : float, default 0.05

    Returns
    -------
    Result

    Notes
    -----
    W' is the squared correlation between the sorted data and normal scores
    from Blom's formula (i - 3/8) / (n + 1/4). The p-value uses Royston's
    (1993) normal approximation for log(1 - W'), as in R's
    ``nortest::sf.test``. Valid for 5 to 5,000 values.
    """
    from scipy import stats

    alpha = check_alpha(alpha)
    x, what, is_model = _normality_values(model_or_series)
    n = int(x.size)
    if n < 5 or n > 5000:
        raise ValueError("Shapiro-Francia needs between 5 and 5,000 values. Use anderson_darling() for more.")
    xs = np.sort(x)
    m = stats.norm.ppf((np.arange(1, n + 1) - 0.375) / (n + 0.25))
    w = float(np.corrcoef(xs, m)[0, 1] ** 2)
    u = np.log(n)
    v = np.log(u)
    mu = -1.2725 + 1.0521 * (v - u)
    sig = 1.0308 - 0.26758 * (v + 2 / u)
    z = (np.log(1 - w) - mu) / sig
    p = float(stats.norm.sf(z))
    return _normal_result(
        "Shapiro-Francia",
        "SF",
        "Whether the values follow a bell shape, by checking how closely the sorted values line up with "
        "the values a bell curve would give.",
        w,
        "W'",
        p,
        alpha,
        what,
        is_model,
        n,
        "shapiro_francia",
    )


def normality_tests(model_or_series, alpha: float = 0.05, include: str = "main"):
    """Run the main normality tests at once and give one overall answer.

    Runs Shapiro-Wilk, Shapiro-Francia, Anderson-Darling, Lilliefors,
    D'Agostino-Pearson and Jarque-Bera, skipping any that do not suit the
    sample size, and adds a note with the overall verdict. With
    ``include="all"`` it also runs Cramer-von Mises, Pearson chi-square,
    the skewness and kurtosis tests, Bonett-Seier and Ryan-Joiner (added in
    0.4.0).

    Parameters
    ----------
    model_or_series : fitted model or array-like
        A variable, or a fitted regression whose residuals are tested
        (statsmodels or linearmodels). For models where bell-shaped errors
        are not expected (logit, probit, counts, quantile, robust), the
        report says so and names the checks to use instead.
    alpha : float, default 0.05
    include : {"main", "all"}, default "main"
        "main" runs the six tests above; "all" adds the rest. The overall
        verdict counts every test that ran.

    Returns
    -------
    Report
    """
    from ._result import Report

    alpha = check_alpha(alpha)
    if include not in ("main", "all"):
        raise ValueError('include must be "main" or "all".')
    try:
        x, what, is_model = _normality_values(model_or_series)
    except ValueError as err:
        return Report(title="Normality checks", results=[], notes=[str(err)])
    n = int(x.size)
    results, notes = [], []
    target = x if not is_model else model_or_series
    if is_model and not hasattr(model_or_series, "resid"):
        target = x  # linearmodels results: test the residuals directly
    tests: list[tuple[str, Callable[..., Result]]] = [
        ("Shapiro-Wilk", shapiro_wilk),
        ("Shapiro-Francia", shapiro_francia),
        ("Anderson-Darling", anderson_darling),
        ("Lilliefors", lilliefors),
        ("D'Agostino-Pearson", dagostino),
        ("Jarque-Bera", jarque_bera),
    ]
    if include == "all":
        from . import normality_more as more

        tests += [
            ("Cramer-von Mises", more.cramer_von_mises),
            ("Pearson chi-square", more.pearson_chi_square),
            ("Skewness", more.skewness_test),
            ("Kurtosis", more.kurtosis_test),
            ("Bonett-Seier", more.bonett_seier),
            ("Ryan-Joiner", more.ryan_joiner),
        ]
    for name, fn in tests:
        try:
            results.append(fn(target, alpha=alpha))
        except ValueError as err:
            notes.append(f"{name} was skipped: {err}")
    if is_model and target is x:
        for r in results:
            r.verdict = r.verdict.replace("The data are", "The errors (residuals) are").replace(
                "that the data depart", "that the errors (residuals) depart"
            )
    k = sum(r.problem is True for r in results)
    total = len(results)
    if total:
        if k == 0:
            overall = f"Overall: none of the {total} tests finds a clear departure from a bell shape."
        elif k == total:
            overall = f"Overall: all {total} tests agree that {what} are not bell-shaped."
        elif k * 2 > total:
            overall = f"Overall: most tests ({k} of {total}) find that {what} are not bell-shaped."
        else:
            overall = (
                f"Overall: the tests disagree ({k} of {total} find a departure). The departure, if any, "
                "is mild; a Q-Q plot will show where it is."
            )
        if is_model and n >= 100:
            overall += (
                f" With {n} observations, regression p-values are close to right even when the errors are "
                "not bell-shaped."
            )
        notes.insert(0, overall)
    word = "residuals" if is_model else "values"
    return Report(title=f"Normality checks ({n} {word})", results=results, notes=notes)
