"""Checks for instrumental variable (IV / 2SLS) models fitted with linearmodels."""

from __future__ import annotations

import numpy as np

from ._compat import check_alpha
from ._result import Report, Result, format_number, p_phrase


def _need_iv(result):
    if not hasattr(result, "first_stage"):
        raise TypeError(
            "Expected a fitted linearmodels IV result, for example "
            "IV2SLS.from_formula('y ~ 1 + [x ~ z1 + z2]', df).fit()."
        )
    return result


def weak_instruments(result, threshold: float = 10.0) -> Result:
    """First-stage F test: are the instruments strong enough?

    Parameters
    ----------
    result : linearmodels IV result
    threshold : float, default 10
        The common rule of thumb (Staiger and Stock) is that a first-stage F
        below 10 means the instruments are weak.

    Returns
    -------
    Result
        One line per endogenous variable in ``details["first_stage"]``.
    """
    result = _need_iv(result)
    diag = result.first_stage.diagnostics
    rows = {}
    for var in diag.index:
        rows[str(var)] = {
            "F": float(diag.loc[var, "f.stat"]),
            "p_value": float(diag.loc[var, "f.pval"]),
            "partial_r2": float(diag.loc[var, "partial.rsquared"]),
        }
    weakest = min(rows, key=lambda k: rows[k]["F"])
    f_min = rows[weakest]["F"]
    weak = f_min < threshold
    if weak:
        verdict = (
            f"The instruments look weak for {weakest}: first-stage F is {format_number(f_min, 1)}, "
            f"below the rule-of-thumb {threshold:g}."
        )
        meaning = (
            "Weak instruments barely move the endogenous variable, so the IV estimate can be "
            "biased toward OLS and its p-values can be badly wrong."
        )
        next_step = (
            "Look for stronger instruments. Until then, use inference that stays valid with weak "
            "instruments, such as the Anderson-Rubin test, or LIML (IVLIML in linearmodels)."
        )
    else:
        verdict = (
            f"The instruments look strong enough: the lowest first-stage F is "
            f"{format_number(f_min, 1)} ({weakest}), above {threshold:g}."
        )
        meaning = "The instruments move the endogenous variable enough for the IV estimate to be reliable on this count."
        next_step = "No change needed for this issue."
    return Result(
        test="First-stage F test (weak instruments)",
        checks="Whether the instruments move the endogenous variable strongly enough to be useful.",
        statistic=f_min,
        p_value=None,
        alpha=None,
        problem=weak,
        verdict=verdict,
        meaning=meaning,
        next_step=next_step,
        guide=None,
        details={"first_stage": rows, "threshold": threshold},
        statistic_name="lowest first-stage F",
    )


def overidentification(result, alpha: float = 0.05) -> Result:
    """Sargan test: are the extra instruments consistent with each other?

    Only possible when there are more instruments than endogenous variables.

    Notes
    -----
    The null hypothesis is that all instruments are valid (uncorrelated with
    the error). A small p-value means at least one is probably not.
    """
    alpha = check_alpha(alpha)
    result = _need_iv(result)
    s = result.sargan
    df = int(getattr(s, "df", 0) or 0)
    invalid = "Invalid" in type(s).__name__ or not np.isfinite(float(getattr(s, "stat", np.nan)))
    if df < 1 or invalid:
        raise ValueError("The model has as many instruments as endogenous variables, so it cannot be tested.")
    stat, p = float(s.stat), float(s.pval)
    bad = p < alpha
    if bad:
        verdict = f"At least one instrument looks invalid ({p_phrase(p)}, below {alpha:g})."
        meaning = (
            "The instruments point to different answers, which suggests one of them is linked "
            "to the error term. The IV estimate may then be biased."
        )
        next_step = (
            "Check the reasoning behind each instrument and refit with the most convincing ones. "
            "The test cannot say which instrument is the problem."
        )
    else:
        verdict = f"No clear sign that the instruments disagree ({p_phrase(p)}, not below {alpha:g})."
        meaning = (
            "The instruments are consistent with each other. This cannot prove they are valid: "
            "if all of them are wrong in the same way, the test will not notice."
        )
        next_step = "No change needed for this issue. Keep the argument for each instrument in your write-up."
    return Result(
        test="Sargan test (overidentification)",
        checks="Whether the extra instruments agree with each other, as they should if all are valid.",
        statistic=stat,
        p_value=p,
        alpha=alpha,
        problem=bad,
        verdict=verdict,
        meaning=meaning,
        next_step=next_step,
        guide=None,
        details={"df": df},
    )


def endogeneity(result, alpha: float = 0.05) -> Result:
    """Wu-Hausman test: was IV needed at all?

    Notes
    -----
    The null hypothesis is that the suspected endogenous variables are in
    fact exogenous, in which case OLS is consistent and more precise.
    """
    alpha = check_alpha(alpha)
    result = _need_iv(result)
    t = result.wu_hausman()
    stat, p = float(t.stat), float(t.pval)
    endog = p < alpha
    if endog:
        verdict = f"The variable is endogenous, so IV was needed ({p_phrase(p)}, below {alpha:g})."
        meaning = (
            "OLS would be biased here; the IV estimate corrects for that, provided the instruments are valid."
        )
        next_step = "Report the IV results, together with the weak-instrument check."
    else:
        verdict = f"No clear sign the variable is endogenous ({p_phrase(p)}, not below {alpha:g})."
        meaning = (
            "OLS and IV give similar answers, and OLS is more precise. This relies on the "
            "instruments being valid and strong."
        )
        next_step = "Consider reporting OLS as the main result, with IV as a robustness check."
    return Result(
        test="Wu-Hausman test (endogeneity)",
        checks="Whether the variable you instrumented really is endogenous, or whether OLS would have been fine.",
        statistic=stat,
        p_value=p,
        alpha=alpha,
        problem=False,  # either answer is a finding, not a problem with the model
        verdict=verdict,
        meaning=meaning,
        next_step=next_step,
        guide=None,
        details={},
    )


def diagnose_iv(result, alpha: float = 0.05) -> Report:
    """Run the standard IV checks: weak instruments, overidentification, endogeneity."""
    results, notes = [], []
    results.append(weak_instruments(result))
    try:
        results.append(overidentification(result, alpha=alpha))
    except ValueError as err:
        notes.append(f"Sargan test was skipped: {err}")
    results.append(endogeneity(result, alpha=alpha))
    return Report(title="Instrumental variable check", results=results, notes=notes)
