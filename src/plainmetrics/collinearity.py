"""Collinearity diagnostics beyond VIF (added in 0.4.0).

Every number here matches R: tolerance and GVIF as ``car::vif``, condition
indices and variance-decomposition proportions as ``olsrr::ols_eigen_cindex``
and ``perturb::colldiag`` (Belsley, Kuh and Welsch, 1980), and the
Farrar-Glauber chi-square as ``psych::cortest.bartlett``. The reference R
script is ``tests/reference/collinearity.R``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ._compat import check_alpha
from ._result import Report, Result, format_number, p_phrase
from .guides import guide_for
from .multicollinearity import _design, vif

_GUIDE = "multicollinearity"


def _split(model_or_data: Any) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The full design (with constant) and the predictors without the constant."""
    X = _design(model_or_data)
    if not np.all(np.isfinite(X.to_numpy(dtype=float))):
        raise ValueError("The predictors contain missing or infinite values. Drop those rows first.")
    const = [c for c in X.columns if np.ptp(X[c].to_numpy(dtype=float)) == 0]
    preds = X.drop(columns=const)
    if preds.shape[1] < 2:
        raise ValueError("Collinearity checks need at least two predictors besides the constant.")
    if X.shape[0] <= preds.shape[1] + 1:
        raise ValueError(f"Need more rows ({X.shape[0]}) than predictors plus one ({preds.shape[1] + 1}).")
    X.columns = [str(c) for c in X.columns]
    preds.columns = [str(c) for c in preds.columns]
    return X, preds


def _corr(preds: pd.DataFrame) -> np.ndarray:
    return np.asarray(np.corrcoef(preds.to_numpy(dtype=float), rowvar=False))


def _vifs(preds: pd.DataFrame) -> dict[str, float]:
    """VIF of each predictor: the diagonal of the inverse correlation matrix."""
    r = _corr(preds)
    if np.linalg.matrix_rank(r) < r.shape[0]:
        return {c: float("inf") for c in preds.columns}
    return dict(zip(preds.columns, np.diag(np.linalg.inv(r)).tolist(), strict=True))


def _listing(d: dict[str, float], digits: int = 2) -> str:
    return ", ".join(f"{k} ({format_number(v, digits)})" for k, v in d.items())


def tolerance(model_or_data: Any, warn_at: float = 0.2, serious_at: float = 0.1) -> Result:
    """Tolerance of each predictor: the share of it that the others do not explain.

    Tolerance is 1 / VIF. A tolerance of 0.1 means 90% of the predictor can
    be predicted from the other predictors.

    Parameters
    ----------
    model_or_data : fitted regression or DataFrame of predictors
    warn_at : float, default 0.2
        Tolerance below this is worth a look (VIF above 5).
    serious_at : float, default 0.1
        Tolerance below this counts as a problem (VIF above 10).

    Returns
    -------
    Result
        ``details["tolerance"]`` maps each predictor to its tolerance and
        ``details["r_squared"]`` to the R-squared of the predictor on the
        others.
    """
    _, preds = _split(model_or_data)
    tol = {k: (0.0 if v == float("inf") else 1 / v) for k, v in _vifs(preds).items()}
    tol = dict(sorted(tol.items(), key=lambda kv: kv[1]))
    serious = {k: v for k, v in tol.items() if v < serious_at}
    watch = {k: v for k, v in tol.items() if serious_at <= v < warn_at}
    worst = min(tol, key=lambda k: tol[k])
    if serious:
        verdict = f"Some predictors are mostly copies of the others: {_listing(serious, 3)}."
        meaning = (
            "Most of each of these predictors can be predicted from the others. The model cannot tell their "
            "effects apart, so their standard errors swell."
        )
        next_step = "Drop or combine the overlapping predictors, or centre them before making squares or interactions."
        outcome = "problem"
    elif watch:
        verdict = f"Some overlap worth a look: {_listing(watch, 3)}. None is below {serious_at:g}."
        meaning = "These predictors share much of their information, so their estimates are less precise."
        next_step = "Usually fine to keep. Mention it if the affected coefficients are not significant."
        outcome = "watch"
    else:
        verdict = f"Each predictor has enough of its own information. The lowest tolerance is {format_number(tol[worst], 2)} ({worst})."
        meaning = "The model can tell the predictors apart."
        next_step = "No change needed for this issue."
        outcome = "ok"
    return Result(
        test="Tolerance (multicollinearity)",
        checks=(
            "How much of each predictor the other predictors cannot explain. 1 is best; below 0.2 is worth a "
            "look; below 0.1 is serious."
        ),
        statistic=tol[worst],
        p_value=None,
        alpha=None,
        problem=bool(serious),
        verdict=verdict,
        meaning=meaning,
        next_step=next_step,
        guide=guide_for(_GUIDE),
        details={"tolerance": tol, "r_squared": {k: 1 - v for k, v in tol.items()}},
        statistic_name="lowest tolerance",
        key="tolerance",
        outcome=outcome,
        params={
            "list": _listing(serious or watch, 3),
            "serious_at": f"{serious_at:g}",
            "worst": worst,
            "worst_value": format_number(tol[worst], 2),
        },
    )


def condition_index(model_or_data: Any, warn_at: float = 10.0, serious_at: float = 30.0) -> Result:
    """Condition indices and variance-decomposition proportions (Belsley).

    Finds the hidden "directions" in which the predictors almost repeat
    each other, how strong each one is (its condition index) and which
    coefficients it harms (its variance proportions).

    Parameters
    ----------
    model_or_data : fitted regression or DataFrame of predictors
        The constant is kept, as Belsley advises, and each column is
        scaled to length 1 (not centred).
    warn_at : float, default 10
        A condition index above this is a weak link worth a look.
    serious_at : float, default 30
        A condition index above this, with two or more coefficients that
        have more than half their variance in it, is a problem.

    Returns
    -------
    Result
        ``statistic`` is the condition number (the largest index).
        ``details`` holds ``eigenvalues``, ``condition_indices`` and
        ``proportions`` (one dict per dimension, mapping each column to
        the share of its coefficient's variance in that dimension).

    Notes
    -----
    Belsley, Kuh and Welsch (1980) and Belsley (1991). Matches R's
    ``olsrr::ols_eigen_cindex`` and ``perturb::colldiag``.
    """
    X, _ = _split(model_or_data)
    names = list(X.columns)
    A = X.to_numpy(dtype=float)
    A = A / np.linalg.norm(A, axis=0)
    _, d, vt = np.linalg.svd(A, full_matrices=False)
    if d[-1] <= d[0] * 1e-12:
        raise ValueError("One predictor is an exact mix of the others. Drop it, then check again.")
    ci = d[0] / d
    phi = (vt.T**2) / d**2  # rows: columns of X, columns: dimensions
    prop = phi / phi.sum(axis=1, keepdims=True)
    proportions = [dict(zip(names, prop[:, k].tolist(), strict=True)) for k in range(len(d))]
    harmful = []
    for k in range(len(d)):
        hit = [c for c in names if proportions[k][c] > 0.5]
        if ci[k] > serious_at and len(hit) >= 2:
            harmful.append((float(ci[k]), hit))
    cn = float(ci[-1])
    if harmful:
        groups = "; ".join(f"{', '.join(h)} (index {format_number(c, 1)})" for c, h in harmful)
        verdict = f"Strong hidden overlap: {groups}."
        meaning = (
            "These coefficients share a near-repeat in the data, so their standard errors are inflated and their "
            "sizes can swing with small changes."
        )
        next_step = (
            "Drop or combine the predictors named together. If the constant is among them, centre the "
            "predictors and check again."
        )
        outcome = "problem"
    elif cn > warn_at:
        verdict = f"Some hidden overlap: the condition number is {format_number(cn, 1)}, but no strong link harms two or more coefficients."
        meaning = "There is a weak near-repeat in the data. It rarely changes the conclusions."
        next_step = "Usually fine to keep. Look at the variance proportions if a coefficient looks odd."
        outcome = "watch"
    else:
        verdict = f"No hidden overlap: the condition number is {format_number(cn, 1)}, below {warn_at:g}."
        meaning = "The predictors point in clearly different directions."
        next_step = "No change needed for this issue."
        outcome = "ok"
    return Result(
        test="Condition indices (multicollinearity)",
        checks=(
            "Whether the predictors, taken together, almost repeat each other in some hidden direction. A condition "
            "index above 30 that harms two or more coefficients is serious."
        ),
        statistic=cn,
        p_value=None,
        alpha=None,
        problem=bool(harmful),
        verdict=verdict,
        meaning=meaning,
        next_step=next_step,
        guide=guide_for(_GUIDE),
        details={
            "eigenvalues": (d**2).tolist(),
            "condition_indices": ci.tolist(),
            "proportions": proportions,
            "harmful": harmful,
        },
        statistic_name="condition number",
        key="condition_index",
        outcome=outcome,
        params={
            "cn": format_number(cn, 1),
            "warn_at": f"{warn_at:g}",
            "groups": "; ".join(f"{', '.join(h)} (indeks {format_number(c, 1)})" for c, h in harmful),
        },
    )


def farrar_glauber(model_or_data: Any, alpha: float = 0.05) -> Result:
    """Farrar-Glauber tests: overall, for each predictor, and for each pair.

    Three tests in one. A chi-square test asks whether the predictors are
    linked at all; an F test per predictor asks which ones are explained by
    the others; a t test per pair asks which pairs stay linked once the
    rest are held fixed (partial correlation).

    Parameters
    ----------
    model_or_data : fitted regression or DataFrame of predictors
    alpha : float, default 0.05

    Returns
    -------
    Result
        ``statistic`` and ``p_value`` are the overall chi-square test.
        ``details`` holds ``determinant`` (of the correlation matrix,
        1 = unlinked, 0 = exact repeat), ``f_tests`` and ``t_tests``.

    Notes
    -----
    Farrar and Glauber (1967), as given by Gujarati and Porter (2009,
    Ch. 10). With n rows and k predictors: chi-square =
    -(n - 1 - (2k + 5) / 6) ln|R| with k(k - 1)/2 degrees of freedom (the
    same as Bartlett's test, R's ``psych::cortest.bartlett``);
    F_j = (VIF_j - 1)(n - k)/(k - 1) with (k - 1, n - k) degrees of
    freedom; t_ij = r_ij.rest sqrt(n - k) / sqrt(1 - r_ij.rest^2) with
    n - k degrees of freedom. In large samples the chi-square test flags
    even harmless links, so read it with VIF.
    """
    alpha = check_alpha(alpha)
    _, preds = _split(model_or_data)
    n, k = preds.shape
    r = _corr(preds)
    det = float(np.linalg.det(r))
    if det <= 0 or np.linalg.matrix_rank(r) < k:
        raise ValueError("One predictor is an exact mix of the others. Drop it, then check again.")
    chi2 = float(-(n - 1 - (2 * k + 5) / 6) * np.log(det))
    df = k * (k - 1) / 2
    p = float(stats.chi2.sf(chi2, df))
    rinv = np.linalg.inv(r)
    names = list(preds.columns)
    f_tests: dict[str, dict[str, float]] = {}
    for j, c in enumerate(names):
        f = (rinv[j, j] - 1) * (n - k) / (k - 1)
        f_tests[c] = {"F": float(f), "df1": k - 1, "df2": n - k, "p": float(stats.f.sf(f, k - 1, n - k))}
    t_tests: dict[str, dict[str, float]] = {}
    for i in range(k):
        for j in range(i + 1, k):
            pr = -rinv[i, j] / np.sqrt(rinv[i, i] * rinv[j, j])
            t = pr * np.sqrt(n - k) / np.sqrt(1 - pr**2)
            t_tests[f"{names[i]} & {names[j]}"] = {
                "partial_r": float(pr),
                "t": float(t),
                "df": n - k,
                "p": float(2 * stats.t.sf(abs(t), n - k)),
            }
    flagged = [c for c in names if f_tests[c]["p"] < alpha]
    pairs = sorted((kv for kv in t_tests.items() if kv[1]["p"] < alpha), key=lambda kv: kv[1]["p"])
    pair_text = ", ".join(f"{name} (partial r {format_number(v['partial_r'], 2)})" for name, v in pairs[:3])
    found = p < alpha
    if found:
        verdict = f"The predictors are linked ({p_phrase(p)}, below {alpha:g})."
        if flagged:
            verdict += f" The others explain {', '.join(flagged)}."
        if pair_text:
            verdict += f" Closest pairs: {pair_text}."
        meaning = (
            "Linked predictors make each other's estimates less precise. In large samples this test flags even "
            "small links, so check how big they are with VIF before acting."
        )
        next_step = "Look at the VIF values. Act only if some are above 5, for example by dropping or combining predictors."
    else:
        verdict = f"No clear sign that the predictors are linked ({p_phrase(p)}, not below {alpha:g})."
        meaning = "The predictors carry separate information, so the model can tell their effects apart."
        next_step = "No change needed for this issue."
    return Result(
        test="Farrar-Glauber test (multicollinearity)",
        checks=(
            "Whether the predictors are linked to each other at all, which ones the others explain, and which pairs "
            "stay linked when the rest are held fixed."
        ),
        statistic=chi2,
        p_value=p,
        alpha=alpha,
        problem=found,
        verdict=verdict,
        meaning=meaning,
        next_step=next_step,
        guide=guide_for(_GUIDE),
        details={"determinant": det, "df": df, "f_tests": f_tests, "t_tests": t_tests, "nobs": n},
        statistic_name="chi-squared",
        key="farrar_glauber",
        outcome="problem" if found else "ok",
        params={
            "p": p_phrase(p),
            "alpha": f"{alpha:g}",
            "flagged": ", ".join(flagged),
            "pairs": pair_text.replace("partial r", "r parsial"),
        },
    )


def _r_squared(y: np.ndarray, X: np.ndarray) -> float:
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    return float(1 - resid @ resid / np.sum((y - y.mean()) ** 2))


def _model_parts(model: Any) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    if not (hasattr(model, "model") and hasattr(model.model, "endog") and hasattr(model.model, "exog")):
        raise TypeError(
            "This check needs a fitted regression, for example smf.ols('y ~ x1 + x2', data=df).fit()."
        )
    X, preds = _split(model)
    y = np.asarray(model.model.endog, dtype=float).ravel()
    return y, X, preds


def klein(model: Any) -> Result:
    """Klein's rule: is any predictor explained by the others better than y is?

    Parameters
    ----------
    model : fitted regression with a constant

    Returns
    -------
    Result
        ``details["aux_r_squared"]`` maps each predictor to its R-squared on
        the other predictors; ``details["r_squared"]`` is the model's.

    Notes
    -----
    Klein (1962): collinearity is troublesome when a predictor's auxiliary
    R-squared is above the R-squared of the model itself (Gujarati and
    Porter, 2009, Ch. 10).
    """
    y, X, preds = _model_parts(model)
    r2 = _r_squared(y, X.to_numpy(dtype=float))
    aux = {k: (1.0 if v == float("inf") else 1 - 1 / v) for k, v in _vifs(preds).items()}
    over = {k: v for k, v in aux.items() if v > r2}
    shown = format_number(r2, 3)
    if over:
        verdict = f"Some predictors are explained by the others better than the outcome is (model R-squared {shown}): {_listing(over, 3)}."
        meaning = (
            "By Klein's rule, the overlap between these predictors is large enough to blur their effects."
        )
        next_step = (
            "Check VIF and the condition indices. Consider dropping or combining the predictors named."
        )
    else:
        verdict = (
            f"No predictor is explained by the others better than the outcome is (model R-squared {shown})."
        )
        meaning = "By Klein's rule, the overlap between predictors is not troublesome."
        next_step = "No change needed for this issue."
    return Result(
        test="Klein's rule (multicollinearity)",
        checks="Whether any predictor is explained by the other predictors better than the outcome is explained by the model.",
        statistic=max(aux.values()),
        p_value=None,
        alpha=None,
        problem=bool(over),
        verdict=verdict,
        meaning=meaning,
        next_step=next_step,
        guide=guide_for(_GUIDE),
        details={"aux_r_squared": aux, "r_squared": r2},
        statistic_name="highest auxiliary R-squared",
        key="klein",
        outcome="problem" if over else "ok",
        params={"r2": shown, "list": _listing(over, 3)},
    )


def _terms(model: Any) -> dict[str, list[int]] | None:
    """Columns of each formula term (patsy or formulaic), or None without a formula."""
    data = getattr(model.model, "data", None)
    spec = getattr(data, "model_spec", None) or getattr(data, "design_info", None)
    slices = getattr(spec, "term_name_slices", None)
    term_slices = getattr(spec, "term_slices", None)
    if slices is None and term_slices is not None:
        slices = {str(t): s for t, s in term_slices.items()}
    if not slices:
        return None
    width = np.asarray(model.model.exog).shape[1]
    return {str(t): list(range(width))[s] for t, s in slices.items()}


def gvif(model: Any, warn_at: float = 5.0, serious_at: float = 10.0) -> Result:
    """Generalized VIF for formula terms, such as a factor with several dummies.

    The usual VIF looks at one column at a time, so for a factor coded as
    several dummy columns it depends on which level is left out. GVIF
    looks at all the columns of a term together.

    Parameters
    ----------
    model : fitted regression made with a formula
    warn_at, serious_at : float, default 5 and 10
        Compared with GVIF^(1/(2 df)) squared, so the usual VIF rules apply
        to terms of any size.

    Returns
    -------
    Result
        ``details["gvif"]`` maps each term to a dict with ``GVIF``, ``df``
        and ``GVIF^(1/(2*df))``.

    Notes
    -----
    Fox and Monette (1992), as R's ``car::vif``. Interaction terms are
    reported too, but their GVIF is expected to be high and is usually
    not a concern.
    """
    terms = _terms(model)
    if terms is None:
        raise ValueError(
            "GVIF needs a model made with a formula, for example smf.ols('y ~ x + C(group)', data=df).fit()."
        )
    exog = np.asarray(model.model.exog, dtype=float)
    keep = [i for i in range(exog.shape[1]) if np.ptp(exog[:, i]) > 0]
    terms = {t: [keep.index(i) for i in cols if i in keep] for t, cols in terms.items()}
    terms = {t: cols for t, cols in terms.items() if cols}
    if len(terms) < 2:
        raise ValueError("GVIF needs at least two terms besides the constant.")
    r = np.corrcoef(exog[:, keep], rowvar=False)
    det_r = np.linalg.det(r)
    if det_r <= 0:
        raise ValueError("One predictor is an exact mix of the others. Drop it, then check again.")
    out: dict[str, dict[str, float]] = {}
    for t, cols in terms.items():
        rest = [i for i in range(len(keep)) if i not in cols]
        g = float(np.linalg.det(r[np.ix_(cols, cols)]) * np.linalg.det(r[np.ix_(rest, rest)]) / det_r)
        out[t] = {"GVIF": g, "df": len(cols), "GVIF^(1/(2*df))": g ** (1 / (2 * len(cols)))}
    scaled = {t: v["GVIF^(1/(2*df))"] ** 2 for t, v in out.items()}
    serious = {t: v for t, v in scaled.items() if v > serious_at}
    watch = {t: v for t, v in scaled.items() if warn_at < v <= serious_at}
    worst = max(scaled, key=lambda t: scaled[t])
    if serious:
        verdict = f"Strong overlap between terms: {_listing(serious, 1)}."
        meaning = "The model struggles to separate the effects of these terms, so their standard errors are inflated."
        next_step = "Drop or combine overlapping terms. High values for interaction terms are expected and usually fine."
        outcome = "problem"
    elif watch:
        verdict = f"Some overlap worth a look: {_listing(watch, 1)}."
        meaning = "These terms share part of their information, which makes their estimates less precise."
        next_step = "Usually fine to keep."
        outcome = "watch"
    else:
        verdict = f"No worrying overlap between terms. The highest adjusted GVIF is {format_number(scaled[worst], 1)} ({worst})."
        meaning = "Each term, including each factor as a whole, brings enough of its own information."
        next_step = "No change needed for this issue."
        outcome = "ok"
    return Result(
        test="Generalized VIF (multicollinearity)",
        checks=(
            "Whether whole terms overlap, treating all the dummy columns of a factor as one. Read the squared "
            "adjusted value like a VIF: above 5 is worth a look; above 10 is serious."
        ),
        statistic=scaled[worst],
        p_value=None,
        alpha=None,
        problem=bool(serious),
        verdict=verdict,
        meaning=meaning,
        next_step=next_step,
        guide=guide_for(_GUIDE),
        details={"gvif": out, "adjusted_squared": scaled},
        statistic_name="highest adjusted GVIF",
        key="gvif",
        outcome=outcome,
        params={
            "list": _listing(serious or watch, 1),
            "worst": worst,
            "worst_value": format_number(scaled[worst], 1),
        },
    )


def collinearity_indicators(model_or_data: Any) -> dict[str, Any]:
    """Overall collinearity numbers that researchers sometimes report.

    Parameters
    ----------
    model_or_data : fitted regression or DataFrame of predictors

    Returns
    -------
    dict
        ``determinant``: of the predictors' correlation matrix (1 = unlinked,
        0 = exact repeat). ``red``: Kovacs, Petres and Toth's (2005) red
        indicator, the root mean square of the correlations between
        predictors (0 = unlinked, 1 = exact repeat). ``sum_inverse_eigenvalues``:
        the sum of 1 / eigenvalue of the correlation matrix, equal to the sum
        of the VIFs (k when unlinked). ``eigenvalues``: of the correlation
        matrix. ``leamer``: Leamer's (1978) measure for each predictor,
        sqrt(1 / VIF) (1 = unlinked). For a fitted model, also ``theil``:
        Theil's (1971) measure, R-squared minus the sum of each predictor's
        drop in R-squared when it is left out (0 = no overlap).
    """
    _, preds = _split(model_or_data)
    k = preds.shape[1]
    r = _corr(preds)
    lam = np.linalg.eigvalsh(r)[::-1]
    off = r[~np.eye(k, dtype=bool)]
    vifs = _vifs(preds)
    out: dict[str, Any] = {
        "determinant": float(np.linalg.det(r)),
        "red": float(np.sqrt(np.mean(off**2))),
        "sum_inverse_eigenvalues": float(np.sum(1 / lam)) if lam[-1] > 1e-12 else float("inf"),
        "eigenvalues": lam.tolist(),
        "leamer": {c: float(np.sqrt(1 / v)) for c, v in vifs.items()},
    }
    if hasattr(model_or_data, "model") and hasattr(model_or_data.model, "endog"):
        y, X, _ = _model_parts(model_or_data)
        A = X.to_numpy(dtype=float)
        r2 = _r_squared(y, A)
        cols = list(X.columns)
        drops = [r2 - _r_squared(y, np.delete(A, cols.index(c), axis=1)) for c in preds.columns]
        out["theil"] = float(r2 - sum(drops))
    return out


def collinearity(model_or_data: Any, alpha: float = 0.05) -> Report:
    """Run the collinearity checks at once and give one overall answer.

    Runs VIF, tolerance, condition indices with variance proportions,
    Farrar-Glauber, Klein's rule (for a fitted model) and GVIF (for a
    formula model with a factor or other many-column term), and adds a note
    with the overall verdict and the overall indicators.

    Parameters
    ----------
    model_or_data : fitted regression or DataFrame of predictors
    alpha : float, default 0.05

    Returns
    -------
    Report
    """
    alpha = check_alpha(alpha)
    _, preds = _split(model_or_data)
    results = [vif(model_or_data), tolerance(model_or_data)]
    notes: list[str] = []
    try:
        results.append(condition_index(model_or_data))
        results.append(farrar_glauber(model_or_data, alpha=alpha))
    except ValueError as err:  # only an exact repeat gets here, and VIF has already said so
        notes.append(f"Condition indices and Farrar-Glauber were skipped: {err}")
    is_model = hasattr(model_or_data, "model") and hasattr(model_or_data.model, "endog")
    if is_model:
        results.append(klein(model_or_data))
        terms = _terms(model_or_data)
        if terms and any(len(c) > 1 for t, c in terms.items() if t != "Intercept"):
            try:
                results.append(gvif(model_or_data))
            except ValueError as err:
                notes.append(f"GVIF was skipped: {err}")
    size = {"vif", "tolerance", "condition_index", "klein", "gvif"}
    serious = [r for r in results if r.problem is True and r.key in size]
    if serious:
        overall = (
            f"Overall: {len(serious)} of the size checks find serious overlap between predictors. Start with the "
            "predictors they name."
        )
    elif any(r.problem is True for r in results):
        overall = "Overall: the predictors are linked, but not strongly enough to blur their effects. No change is needed."
    else:
        overall = "Overall: no check finds worrying overlap between predictors."
    notes.insert(0, overall)
    ind = collinearity_indicators(model_or_data)
    line = (
        f"Overall indicators: determinant of the correlation matrix {format_number(ind['determinant'], 3)} "
        f"(1 = unlinked, 0 = exact repeat); red indicator {format_number(ind['red'], 3)} (0 = unlinked); sum of "
        f"1/eigenvalue {format_number(ind['sum_inverse_eigenvalues'], 2)} ({preds.shape[1]} when unlinked)"
    )
    if "theil" in ind:
        line += f"; Theil's measure {format_number(ind['theil'], 3)} (0 = no overlap)"
    notes.append(line + ".")
    return Report(
        title=f"Collinearity checks ({preds.shape[0]} rows, {preds.shape[1]} predictors)",
        results=results,
        notes=notes,
    )
