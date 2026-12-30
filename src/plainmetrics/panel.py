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


def poolability(fixed, alpha: float = 0.05) -> Result:
    """F test for fixed effects: do the units really differ?

    Tests whether the entity (and time) effects in a fixed effects model are
    all zero. If they are, one pooled OLS regression would do.

    Parameters
    ----------
    fixed : linearmodels PanelOLS result with entity or time effects
        For example ``PanelOLS.from_formula('y ~ x + EntityEffects', df).fit()``.
    alpha : float, default 0.05

    Returns
    -------
    Result

    Notes
    -----
    Reads linearmodels' ``f_pooled`` statistic. Its null hypothesis is that
    all the effects are zero (pooled OLS is fine). It is computed with the
    usual, non-robust variance.
    """
    alpha = check_alpha(alpha)
    test = getattr(fixed, "f_pooled", None)
    if test is None or not hasattr(test, "stat"):
        raise TypeError(
            "Expected a linearmodels PanelOLS result with entity or time effects, for example "
            "PanelOLS.from_formula('y ~ x + EntityEffects', df).fit()."
        )
    stat = float(test.stat)
    p = float(test.pval)
    df_num = int(test.df)
    df_den = getattr(test, "df_denom", None)
    df_den = None if df_den is None else int(df_den)
    effects = []
    model = getattr(fixed, "model", None)
    if getattr(model, "entity_effects", False):
        effects.append("unit")
    if getattr(model, "time_effects", False):
        effects.append("period")
    what = " and ".join(effects) or "fixed"
    problem = p < alpha
    if problem:
        verdict = (
            f"The {what} effects matter: the units differ in ways the predictors do not capture "
            f"({p_phrase(p)}, below {alpha:g})."
        )
        meaning = (
            "A single pooled regression would ignore these differences and could mix them into your "
            "coefficients. The fixed effects model is preferred over pooled OLS."
        )
        next_step = (
            "Keep the fixed effects. To choose between fixed and random effects, run "
            "pm.hausman(fixed, random)."
        )
    else:
        verdict = f"No clear sign that the {what} effects matter ({p_phrase(p)}, not below {alpha:g})."
        meaning = (
            "The units do not differ much once the predictors are in the model, so a pooled OLS "
            "regression gives similar answers with more precision."
        )
        next_step = "You can use pooled OLS. Show the fixed effects results alongside as a robustness check."
    return Result(
        test="F test for fixed effects (poolability)",
        checks=(
            "Whether the fixed effects add anything: do the units (people, firms, countries) differ in "
            "ways your predictors leave out? If not, one pooled regression is enough."
        ),
        statistic=stat,
        p_value=p,
        alpha=alpha,
        problem=problem,
        verdict=verdict,
        meaning=meaning,
        next_step=next_step,
        guide=guide_for("panel"),
        details={"df_num": df_num, "df_den": df_den, "effects": effects},
        statistic_name="F",
        key="poolability",
        outcome="problem" if problem else "ok",
        params={"p": p_phrase(p), "alpha": f"{alpha:g}"},
    )
