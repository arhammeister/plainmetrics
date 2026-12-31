"""Checks for count models: Poisson regression and its relatives."""

from __future__ import annotations

import numpy as np

from ._compat import check_alpha
from ._result import Result, format_number, p_phrase

_POISSON_HINT = (
    "Expected a fitted Poisson model, for example smf.poisson('y ~ x', data=df).fit() or "
    "smf.glm('y ~ x', data=df, family=sm.families.Poisson()).fit()."
)


def _poisson_parts(model):
    inner = getattr(model, "model", None)
    cls = type(inner).__name__
    family = getattr(inner, "family", None)
    ok = cls == "Poisson" or (cls == "GLM" and family is not None and type(family).__name__ == "Poisson")
    if not ok or inner is None:
        raise TypeError(_POISSON_HINT)
    y = np.asarray(inner.endog, dtype=np.float64).ravel()
    if np.any(y < 0) or np.any(np.abs(y - np.round(y)) > 1e-9):
        raise ValueError("A count model needs y to be whole numbers 0, 1, 2, ...")
    mu = np.asarray(model.predict(), dtype=float).ravel()
    return y, mu


def overdispersion(model, alpha: float = 0.05) -> Result:
    """Cameron-Trivedi test: is the variance of the counts bigger than the mean?

    A Poisson model assumes the variance of the count equals its mean. Real
    counts usually vary more (overdispersion), which makes Poisson standard
    errors too small.

    Parameters
    ----------
    model : fitted Poisson result (discrete Poisson or GLM Poisson)
    alpha : float, default 0.05

    Returns
    -------
    Result
        ``details["dispersion_ratio"]`` is the Pearson chi-squared divided by
        the residual degrees of freedom: about 1 for Poisson-like data.

    Notes
    -----
    Uses the auxiliary regression of Cameron and Trivedi (1990) for the
    alternative Var(y) = mu + a * mu^2 (the negative binomial 2 form), as
    computed by statsmodels' ``test_poisson_dispersion`` ("CT nb2"). The
    p-value is two-sided, so too little variance (underdispersion) is also
    reported.
    """
    alpha = check_alpha(alpha)
    from statsmodels.discrete.diagnostic import test_poisson_dispersion

    y, mu = _poisson_parts(model)
    res = test_poisson_dispersion(model)
    methods = list(res.method)
    i = methods.index("CT nb2")
    stat = float(np.asarray(res.statistic)[i])
    pval = float(np.asarray(res.pvalue)[i])
    df_resid = float(y.size - np.asarray(model.params).size)
    ratio = float(np.sum((y - mu) ** 2 / mu) / df_resid)
    problem = pval < alpha
    over = stat > 0
    if problem and over:
        verdict = (
            f"The counts vary more than a Poisson model allows ({p_phrase(pval)}, below {alpha:g}). "
            f"This is overdispersion; the variance is about {format_number(ratio, 1)} times what "
            "Poisson expects."
        )
        meaning = (
            "The Poisson coefficients are still a fair estimate of the effects, but their standard "
            "errors are too small, so p-values look stronger than they are."
        )
        next_step = (
            "Fit a negative binomial model, for example smf.negativebinomial('y ~ x', data=df).fit(), "
            "or keep Poisson and use robust standard errors with .fit(cov_type='HC0'). If there are "
            "many zeros, also run pm.excess_zeros(model)."
        )
    elif problem:
        verdict = (
            f"The counts vary less than a Poisson model expects ({p_phrase(pval)}, below {alpha:g}). "
            "This is underdispersion."
        )
        meaning = (
            "The standard errors are too large, so the model is more cautious than it needs to be. "
            "Underdispersion is less common and can come from counts with a ceiling."
        )
        next_step = (
            "Use robust standard errors, .fit(cov_type='HC0'), or a generalized Poisson model "
            "(statsmodels GeneralizedPoisson)."
        )
    else:
        verdict = (
            f"No clear sign that the variance differs from the mean ({p_phrase(pval)}, not below "
            f"{alpha:g}). The variance is about {format_number(ratio, 2)} times what Poisson expects."
        )
        meaning = "The Poisson assumption that the variance equals the mean is reasonable for these data."
        next_step = "No change needed for this issue. Poisson standard errors are fine."
    return Result(
        test="Cameron-Trivedi test (overdispersion)",
        checks=(
            "Whether the counts spread out more than a Poisson model assumes. Poisson expects the "
            "variance to equal the average; real counts often vary more."
        ),
        statistic=stat,
        p_value=pval,
        alpha=alpha,
        problem=problem,
        verdict=verdict,
        meaning=meaning,
        next_step=next_step,
        details={"dispersion_ratio": ratio, "direction": "over" if over else "under"},
        statistic_name="z",
        key="overdispersion",
        outcome=("over" if over else "under") if problem else "ok",
        params={"p": p_phrase(pval), "alpha": f"{alpha:g}", "ratio": format_number(ratio, 1)},
    )


def excess_zeros(model, alpha: float = 0.05) -> Result:
    """Score test for more zeros than a Poisson model expects.

    Parameters
    ----------
    model : fitted Poisson result (discrete Poisson or GLM Poisson)
    alpha : float, default 0.05

    Returns
    -------
    Result
        ``details`` has the observed and expected number of zeros.

    Notes
    -----
    Uses statsmodels' ``test_poisson_zeros`` (a score test for zero
    inflation; see Broek, 1995). Overdispersion also produces extra zeros,
    so read this together with :func:`overdispersion`.
    """
    alpha = check_alpha(alpha)
    from statsmodels.discrete.diagnostic import test_poisson_zeros

    y, mu = _poisson_parts(model)
    res = test_poisson_zeros(model)
    stat = float(res.statistic)
    pval = float(res.pvalue)
    observed = int((y == 0).sum())
    expected = float(np.exp(-mu).sum())
    problem = pval < alpha and stat > 0
    if problem:
        verdict = (
            f"There are more zeros than a Poisson model expects: {format_number(observed, 0)} observed, about "
            f"{format_number(expected, 0)} expected ({p_phrase(pval)}, below {alpha:g})."
        )
        meaning = (
            "Some cases may be zero for a different reason than the rest, for example people who "
            "never smoke in a count of cigarettes per day. A plain Poisson model treats all zeros "
            "the same and can get the effects wrong."
        )
        next_step = (
            "Try a negative binomial model first, since extra variance also creates extra zeros. If "
            "zeros still stand out, fit a zero-inflated model (statsmodels ZeroInflatedPoisson or "
            "ZeroInflatedNegativeBinomialP) or a hurdle model."
        )
    else:
        verdict = (
            f"No clear excess of zeros: {format_number(observed, 0)} observed, about {format_number(expected, 0)} "
            f"expected ({p_phrase(pval)})."
        )
        meaning = "The number of zero counts is in line with what the Poisson model predicts."
        next_step = "No change needed for this issue."
    counts_id = f"{format_number(observed, 0)} teramati, sekitar {format_number(expected, 0)} diharapkan"
    text_id = {
        "checks": (
            "Apakah ada lebih banyak hitungan nol daripada yang diprediksi model Poisson. Nol yang terlalu banyak "
            "menandakan sebagian kasus bernilai nol karena alasan tersendiri."
        ),
        "verdict": (
            f"Ada lebih banyak nol daripada yang diharapkan model Poisson: {counts_id} ({p_phrase(pval)}, di bawah {alpha:g})."
            if problem
            else f"Tidak ada kelebihan nol yang jelas: {counts_id} ({p_phrase(pval)})."
        ),
        "meaning": (
            "Sebagian kasus mungkin bernilai nol karena alasan yang berbeda dari kasus lain, misalnya orang yang "
            "memang tidak pernah merokok dalam hitungan rokok per hari. Model Poisson biasa memperlakukan semua nol "
            "sama dan bisa salah menaksir efeknya."
            if problem
            else "Jumlah hitungan nol sesuai dengan yang diprediksi model Poisson."
        ),
        "next_step": (
            "Coba model binomial negatif dulu, karena varians yang berlebih juga menghasilkan nol tambahan. Jika nol "
            "masih menonjol, pakai model zero-inflated (ZeroInflatedPoisson atau ZeroInflatedNegativeBinomialP di "
            "statsmodels) atau model hurdle."
            if problem
            else "Tidak perlu perubahan untuk masalah ini."
        ),
    }
    return Result(
        test="Excess zeros test (zero inflation)",
        checks=(
            "Whether there are more zero counts than the Poisson model predicts. Too many zeros "
            "suggest some cases are zero for a separate reason."
        ),
        statistic=stat,
        p_value=pval,
        alpha=alpha,
        problem=problem,
        verdict=verdict,
        meaning=meaning,
        next_step=next_step,
        details={"observed_zeros": observed, "expected_zeros": expected},
        statistic_name="z",
        key="excess_zeros",
        outcome="problem" if problem else "ok",
        params={"p": p_phrase(pval), "alpha": f"{alpha:g}", "_text": {"id": text_id}},
    )
