"""Hausman test: fixed effects or random effects for panel data?"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from ._compat import check_alpha
from ._result import Result, p_phrase
from .guides import guide_for

_CONST_NAMES = {"const", "intercept", "Intercept", "_cons", "(Intercept)"}

_CHECKS = (
    "Whether the random effects estimates differ in a systematic way from the "
    "fixed effects estimates. If they do, the random effects model is likely "
    "biased because the unit-level effects are linked to your predictors."
)


def _params_cov(res):
    """Get coefficients and their covariance from statsmodels or linearmodels."""
    params = getattr(res, "params", None)
    if params is None:
        raise TypeError("Expected a fitted model with .params (statsmodels or linearmodels).")
    params = pd.Series(params)
    cov = getattr(res, "cov", None)
    if cov is None or callable(cov):
        cov_fn = getattr(res, "cov_params", None)
        if cov_fn is None:
            raise TypeError("Could not find the covariance matrix (.cov or .cov_params()).")
        cov = cov_fn()
    cov = (
        pd.DataFrame(cov, index=params.index, columns=params.index)
        if not isinstance(cov, pd.DataFrame)
        else cov
    )
    return params, cov


def hausman(fixed, random, alpha: float = 0.05) -> Result:
    """Hausman test comparing fixed effects and random effects estimates.

    Parameters
    ----------
    fixed : fitted model
        The fixed effects (within) model, for example
        ``linearmodels.PanelOLS(y, X, entity_effects=True).fit()``.
    random : fitted model
        The random effects model, for example
        ``linearmodels.RandomEffects(y, X).fit()``.
    alpha : float, default 0.05

    Returns
    -------
    Result

    Notes
    -----
    Uses the coefficients that both models share, leaving out the constant.
    Fit both models with the usual (non-robust) standard errors, because
    the classic Hausman test assumes random effects is efficient under the
    null. The null hypothesis is that random effects is consistent.
    """
    alpha = check_alpha(alpha)
    b_fe, v_fe = _params_cov(fixed)
    b_re, v_re = _params_cov(random)
    common = [n for n in b_fe.index if n in b_re.index and str(n) not in _CONST_NAMES]
    if not common:
        raise ValueError(
            "The two models share no coefficients apart from the constant. Use the same predictors in both."
        )
    diff = (b_fe[common] - b_re[common]).to_numpy(dtype=float)
    v_diff = (v_fe.loc[common, common] - v_re.loc[common, common]).to_numpy(dtype=float)
    notes = []
    eig = np.linalg.eigvalsh((v_diff + v_diff.T) / 2)
    if np.any(eig <= 0):
        notes.append(
            "The difference of the two covariance matrices is not positive "
            "definite, so a generalised inverse was used. The test can be "
            "unreliable here; a robust (Mundlak) version is a safer check."
        )
    stat = float(diff @ np.linalg.pinv(v_diff) @ diff)
    dof = len(common)
    if stat < 0:
        notes.append("The statistic came out negative, which is a sign the test is not reliable here.")
        stat = abs(stat)
    p = float(stats.chi2.sf(stat, dof))
    use_fe = p < alpha
    if use_fe:
        verdict = (
            f"Use fixed effects. The random effects estimates differ in a "
            f"systematic way ({p_phrase(p)}, below {alpha:g})."
        )
        meaning = (
            "Something about each unit (person, firm, country) that you do not "
            "measure is linked to your predictors. Random effects would mix that "
            "into your coefficients; fixed effects removes it."
        )
        next_step = (
            "Report the fixed effects model. Consider clustered standard errors "
            "by unit, for example .fit(cov_type='clustered', cluster_entity=True) "
            "in linearmodels."
        )
    else:
        verdict = (
            f"Random effects is acceptable. No systematic difference from fixed "
            f"effects ({p_phrase(p)}, not below {alpha:g})."
        )
        meaning = (
            "The data do not show that unit-level effects are linked to your "
            "predictors, so random effects gives similar answers with more "
            "precision, and keeps variables that do not change over time."
        )
        next_step = (
            "You can report random effects. Show the fixed effects results alongside as a robustness check."
        )
    if notes:
        meaning += " " + " ".join(notes)
    return Result(
        test="Hausman test (fixed vs random effects)",
        checks=_CHECKS,
        statistic=stat,
        p_value=p,
        alpha=alpha,
        problem=use_fe,
        verdict=verdict,
        meaning=meaning,
        next_step=next_step,
        guide=guide_for("panel"),
        details={"df": dof, "coefficients_compared": [str(c) for c in common], "warnings": notes},
        key="hausman",
        outcome=("problem" if use_fe else "ok"),
        params={"p": p_phrase(p), "alpha": f"{alpha:g}", "pd_warning": bool(notes)},
    )
