"""Nonlinear least squares, explained in plain words (added in 0.4.0).

:func:`nls` fits ``y = f(x, theta) + error`` for any function you write in
Python, the way R's ``nls()`` does. The model is given as a Python function,
never as a text formula, so nothing is ever evaluated from a string.
"""

from __future__ import annotations

import inspect
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize, stats

from ._advice_core import Msg
from ._compat import check_alpha
from ._ext import Residuals, ci_msg, coef, make_result, note, num, num_id, register_test, report, run
from ._model_report import ModelReport
from ._result import Result

M = Msg

register_test(
    "runs_test",
    "Runs test (does the curve miss a pattern?)",
    "Uji runs (apakah kurva melewatkan pola?)",
    "the residuals above and below the curve are mixed at random",
    "residual di atas dan di bawah kurva bercampur secara acak",
)


@dataclass
class NLSResults:
    """A fitted nonlinear least squares model.

    Attributes
    ----------
    params, bse, tvalues, pvalues : pandas.Series
        Estimates, standard errors, t statistics and two-sided p-values
        (t distribution with n - k degrees of freedom, as in R).
    sigma : float
        Residual standard error, sqrt(SSR / (n - k)).
    resid, fittedvalues : numpy.ndarray
    nobs, df_resid : int
    converged : bool
    """

    params: pd.Series
    bse: pd.Series
    tvalues: pd.Series
    pvalues: pd.Series
    sigma: float
    resid: np.ndarray
    fittedvalues: np.ndarray
    nobs: int
    df_resid: int
    converged: bool
    func_name: str
    y_name: str
    cov_params_: np.ndarray = field(repr=False)
    message: str = ""

    @property
    def model(self) -> NLSResults:
        """So :func:`plainmetrics.explain` and the residual checks recognise this as a fitted model."""
        return self

    @property
    def ssr(self) -> float:
        return float(np.sum(self.resid**2))

    def cov_params(self) -> pd.DataFrame:
        names = list(self.params.index)
        return pd.DataFrame(self.cov_params_, index=names, columns=names)

    def conf_int(self, alpha: float = 0.05) -> pd.DataFrame:
        """Wald confidence intervals with the t distribution (R's confint.default uses the normal)."""
        alpha = check_alpha(alpha)
        q = stats.t.ppf(1 - alpha / 2, self.df_resid)
        return pd.DataFrame({0: self.params - q * self.bse, 1: self.params + q * self.bse})

    def __str__(self) -> str:
        rows = "\n".join(
            f"  {n}: {num(self.params[n])} (se {num(self.bse[n])}, p {num(self.pvalues[n])})"
            for n in self.params.index
        )
        return f"Nonlinear least squares ({self.func_name}), n = {self.nobs}\n{rows}\n  sigma = {num(self.sigma)}"


def nls(
    func: Callable[..., Any],
    x,
    y,
    start: dict[str, float],
    *,
    bounds: tuple[Any, Any] | None = None,
    max_nfev: int = 2000,
    y_name: str | None = None,
) -> NLSResults:
    """Fit a nonlinear regression ``y = func(x, **params) + error`` by least squares.

    Parameters
    ----------
    func : callable
        ``func(x, a, b, ...)`` returning the predicted y, with one keyword per
        parameter named in ``start``. For example
        ``lambda conc, Vm, K: Vm * conc / (K + conc)``.
    x : array-like or DataFrame
        Passed to ``func`` as its first argument, unchanged (so a DataFrame
        can hold several predictors).
    y : array-like
        The outcome.
    start : dict
        Starting values, one per parameter, for example ``{"Vm": 200, "K": 0.1}``.
        Good starting values matter: read them off a plot.
    bounds : (lower, upper), optional
        Limits for the parameters, as for ``scipy.optimize.least_squares``.
    max_nfev : int, default 2000
        Most function evaluations before giving up.
    y_name : str, optional
        Name of the outcome, for the explanation.

    Returns
    -------
    NLSResults
        Pass it to :func:`plainmetrics.explain` for a plain-language reading.

    Examples
    --------
    >>> res = pm.nls(lambda c, Vm, K: Vm * c / (K + c), df.conc, df.rate, {"Vm": 200, "K": 0.05})  # doctest: +SKIP
    >>> print(pm.explain(res))  # doctest: +SKIP
    """
    if not callable(func):
        raise TypeError("func must be a Python function such as lambda x, a, b: a * np.exp(b * x).")
    if not isinstance(start, dict) or not start:
        raise ValueError("start must be a dictionary of starting values, for example {'a': 1.0, 'b': 0.1}.")
    names = [str(k) for k in start]
    sig = inspect.signature(func)
    missing = [n for n in names if n not in sig.parameters]
    if missing:
        raise ValueError(
            f"func has no parameter called {', '.join(missing)}; its parameters are {list(sig.parameters)}."
        )
    yv = np.asarray(y, dtype=float).ravel()
    if not np.all(np.isfinite(yv)):
        raise ValueError("y has missing or infinite values; drop those rows first.")
    k = len(names)
    n = yv.size
    if n <= k:
        raise ValueError(f"need more observations ({n}) than parameters ({k}).")
    p0 = np.array([float(start[nm]) for nm in names])

    def resid(theta):
        pred = np.asarray(func(x, **dict(zip(names, theta, strict=True))), dtype=float).ravel()
        if pred.shape != yv.shape:
            raise ValueError(f"func returned {pred.size} values for {yv.size} observations.")
        return pred - yv

    if not np.all(np.isfinite(resid(p0))):
        raise ValueError(
            "func gives missing or infinite values at the starting values; try other starting values."
        )
    kwargs: dict[str, Any] = {"x_scale": "jac", "max_nfev": int(max_nfev)}
    if bounds is not None:
        kwargs["bounds"] = bounds
    else:
        kwargs["method"] = "lm"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sol = optimize.least_squares(resid, p0, xtol=1e-12, ftol=1e-12, gtol=1e-12, **kwargs)
    e = -sol.fun  # y - fitted
    df = n - k
    s2 = float(e @ e) / df
    J = sol.jac
    try:
        cov = s2 * np.linalg.inv(J.T @ J)
    except np.linalg.LinAlgError:
        cov = np.full((k, k), np.nan)
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    params = pd.Series(sol.x, index=names)
    bse = pd.Series(se, index=names)
    tv = params / bse
    pv = pd.Series(2 * stats.t.sf(np.abs(tv), df), index=names)
    return NLSResults(
        params=params,
        bse=bse,
        tvalues=tv,
        pvalues=pv,
        sigma=float(np.sqrt(s2)),
        resid=e,
        fittedvalues=yv - e,
        nobs=n,
        df_resid=df,
        converged=bool(sol.success),
        func_name=getattr(func, "__name__", "f"),
        y_name=y_name or (str(y.name) if isinstance(y, pd.Series) and y.name is not None else "y"),
        cov_params_=cov,
        message=str(sol.message),
    )


def kind_of(model) -> str | None:
    return "nls" if isinstance(model, NLSResults) else None


def explain_nls(model: NLSResults, alpha: float = 0.05, checks: bool = True) -> ModelReport:
    """Plain-language reading of an :class:`NLSResults` fit."""
    ci = model.conf_int(alpha)
    y = model.y_name
    coefs = []
    for name in model.params.index:
        b = float(model.params[name])
        lo, hi = float(ci.loc[name, 0]), float(ci.loc[name, 1])
        sent = M(
            "{n}: estimated at {b}{c}. In a nonlinear model a parameter is read through the formula you gave, not as "
            "a change per unit.",
            "{n}: diestimasi sebesar {bi}{c}. Dalam model nonlinear, parameter dibaca lewat rumus yang Anda berikan, "
            "bukan sebagai perubahan per unit.",
            n=name,
            b=num(b),
            bi=num_id(b),
            c=ci_msg(lo, hi, alpha),
        )
        coefs.append(coef(name, b, lo, hi, float(model.pvalues[name]), alpha, sent))
    yv = model.fittedvalues + model.resid
    sst = float(np.sum((yv - yv.mean()) ** 2))
    pseudo = 1 - model.ssr / sst if sst > 0 else float("nan")
    fit = [
        M(
            "The typical distance between the data and the curve (residual standard error) is {s} on {d} degrees "
            "of freedom.",
            "Jarak umum antara data dan kurva (residual standard error) adalah {si} dengan derajat bebas {d}.",
            s=num(model.sigma),
            si=num_id(model.sigma),
            d=model.df_resid,
        ),
        M(
            "The curve accounts for {r}% of the variation in {y} (a rough guide only: R-squared has no exact meaning "
            "for nonlinear models).",
            "Kurva menjelaskan {ri}% variasi pada {y} (hanya panduan kasar: R-squared tidak punya arti pasti untuk "
            "model nonlinear).",
            r=num(100 * pseudo, 0),
            ri=num_id(100 * pseudo, 0),
            y=y,
        ),
    ]
    results: list[Result] = []
    notes: list[str] = []
    if not model.converged:
        notes.append(
            note(
                "The fit did not converge. Try other starting values.",
                "Estimasi tidak konvergen. Coba nilai awal yang lain.",
            )
        )
    if checks:
        from .normality import shapiro_wilk

        run(results, notes, "Shapiro-Wilk", shapiro_wilk, Residuals(model.resid))
        x_order = np.argsort(model.fittedvalues)
        signs = np.sign(model.resid[x_order])
        runs = int(1 + np.sum(signs[1:] != signs[:-1]))
        results.append(_runs_test(signs, runs, alpha))
    return report(
        model=M(
            f"Nonlinear least squares ({len(model.params)} parameters)",
            f"Kuadrat terkecil nonlinear ({len(model.params)} parameter)",
        ),
        about=M(
            "Nonlinear least squares fits a curve of the shape you chose, such as growth that levels off, by making "
            "the squared gaps between the data and the curve as small as possible.",
            "Kuadrat terkecil nonlinear mencocokkan kurva berbentuk pilihan Anda, misalnya pertumbuhan yang mendatar, "
            "dengan membuat kuadrat selisih antara data dan kurva sekecil mungkin.",
        ),
        reading=M(
            "Standard errors and intervals come from a straight-line approximation of the curve near the estimate "
            "(as in R's nls()), so with few observations they are only approximate.",
            "Standard error dan selang berasal dari pendekatan garis lurus terhadap kurva di dekat estimasi (seperti "
            "nls() di R), jadi dengan sedikit observasi nilainya hanya perkiraan.",
        ),
        fit=fit,
        coefs=coefs,
        results=results,
        notes=notes,
        title=f"Checks for this model (n = {model.nobs})",
    )


def _runs_test(signs: np.ndarray, runs: int, alpha: float) -> Result:
    """Wald-Wolfowitz runs test on the signs of the residuals, ordered by fitted value."""
    n1 = int(np.sum(signs > 0))
    n2 = int(np.sum(signs < 0))
    n = n1 + n2
    if n1 == 0 or n2 == 0:
        mean, var = float("nan"), float("nan")
        z, p = float("nan"), float("nan")
    else:
        mean = 2 * n1 * n2 / n + 1
        var = 2 * n1 * n2 * (2 * n1 * n2 - n) / (n**2 * (n - 1))
        z = (runs - mean) / np.sqrt(var) if var > 0 else float("nan")
        p = float(2 * stats.norm.sf(abs(z))) if np.isfinite(z) else float("nan")
    problem = bool(np.isfinite(p) and p < alpha and runs < mean)
    checks = M(
        "Whether points above and below the curve are mixed at random. Long stretches on one side mean the curve "
        "has the wrong shape.",
        "Apakah titik di atas dan di bawah kurva bercampur secara acak. Rentetan panjang di satu sisi berarti bentuk "
        "kurvanya salah.",
    )
    if problem:
        verdict = M(
            "The residuals come in long stretches on one side ({r} runs, {p}).",
            "Residual datang dalam rentetan panjang di satu sisi ({r} runs, {p}).",
            r=runs,
            p=f"p = {num(p)}",
        )
        meaning = M(
            "The curve's shape misses part of the pattern, so its estimates and intervals can be off.",
            "Bentuk kurva melewatkan sebagian pola, jadi estimasi dan selangnya bisa meleset.",
        )
        nxt = M(
            "Plot the data with the fitted curve and try a shape with one more parameter.",
            "Buat plot data dengan kurva hasil estimasi dan coba bentuk dengan satu parameter tambahan.",
        )
    else:
        verdict = M(
            "No clear sign of long stretches on one side of the curve ({r} runs).",
            "Tidak ada tanda jelas rentetan panjang di satu sisi kurva ({r} runs).",
            r=runs,
        )
        meaning = M(
            "The curve's shape fits the pattern in the data.", "Bentuk kurva sesuai dengan pola data."
        )
        nxt = M("No change needed for this issue.", "Tidak perlu perubahan untuk masalah ini.")
    return make_result(
        test="Runs test (does the curve miss a pattern?)",
        key="runs_test",
        checks=checks,
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        statistic=z if np.isfinite(z) else None,
        p_value=p if np.isfinite(p) else None,
        alpha=alpha,
        problem=problem,
        statistic_name="z",
        details={"runs": runs, "expected_runs": mean, "n_above": n1, "n_below": n2},
    )


READERS = {"nls": explain_nls}
