"""Models for outcomes that are cut off, cut out or only seen for some people.

- :func:`tobit` - censored regression: the outcome piles up at a limit,
  such as hours worked (many zeros) or a test score capped at 100. Matches
  R's ``AER::tobit``.
- :func:`truncated` - truncated regression: rows beyond a limit were never
  collected at all. Matches R's ``truncreg``.
- :func:`heckman` - sample selection: the outcome is seen only for a
  selected group, such as wages for people who work. Two-step or maximum
  likelihood; matches R's ``sampleSelection::heckit`` and ``selection``.

Checks: :func:`tobit_normality` and :func:`tobit_heteroskedasticity`
(conditional moment tests that match R's ``micsr::cmtest``) and
:func:`selection_test` (is selection bias present?).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import special, stats
from statsmodels.base.model import GenericLikelihoodModel
from statsmodels.tools.numdiff import approx_fprime

from ._bilingual import Spec, add_labels, make_result
from ._compat import check_alpha
from ._fitting import check_formula, check_frame, plain_outcome
from ._result import Result, format_number, p_phrase

_LOG2PI = float(np.log(2 * np.pi))

add_labels({"VIF of the Mills ratio": "VIF rasio Mills", "LR chi-squared": "chi-kuadrat LR"})


def _mills(x):
    """phi(x) / Phi(x), computed safely in the tails."""
    return np.exp(stats.norm.logpdf(x) - special.log_ndtr(x))


def _wrap(res):
    """Give a GenericLikelihoodModel result named (pandas) params, bse and p-values."""
    from statsmodels.base.model import LikelihoodResultsWrapper

    return LikelihoodResultsWrapper(res)


class _NumericHessian:
    """Hessian from the analytic score by central differences (accurate to about 1e-8).

    A mix-in: the model class that uses it supplies ``score``.
    """

    score: Any

    def hessian(self, params):
        h = approx_fprime(np.asarray(params, dtype=float), self.score, centered=True)
        return (h + h.T) / 2


# ---------------------------------------------------------------------------------------------
# Tobit
# ---------------------------------------------------------------------------------------------


class Tobit(_NumericHessian, GenericLikelihoodModel):
    """Censored normal regression (Tobit), with a lower limit, an upper limit or both.

    The last parameter is ``log(sigma)``, the log of the standard deviation
    of the hidden (latent) outcome, as in R's ``AER::tobit``.
    """

    def __init__(self, endog, exog, left: float | None = 0.0, right: float | None = None, **kwargs):
        if left is None and right is None:
            raise ValueError("Give at least one limit: left (for example 0) or right.")
        if left is not None and right is not None and not left < right:
            raise ValueError("left must be below right.")
        super().__init__(endog, exog, extra_params_names=["log(sigma)"], **kwargs)
        self.left = None if left is None else float(left)
        self.right = None if right is None else float(right)
        y = np.asarray(self.endog, dtype=float)
        # As in R's AER::tobit, values at or beyond a limit count as censored there.
        self.is_left = (y <= self.left) if self.left is not None else np.zeros(y.size, bool)
        self.is_right = (y >= self.right) if self.right is not None else np.zeros(y.size, bool)
        self.is_mid = ~(self.is_left | self.is_right)
        if self.is_mid.sum() <= self.exog.shape[1]:
            raise ValueError("Too few rows are inside the limits to fit a Tobit model.")

    def _parts(self, params):
        beta, sigma = params[:-1], float(np.exp(params[-1]))
        return self.exog @ beta, sigma

    def loglikeobs(self, params):
        xb, sigma = self._parts(params)
        y = self.endog
        ll = np.empty(y.size)
        z = (y - xb) / sigma
        ll[self.is_mid] = -0.5 * _LOG2PI - 0.5 * z[self.is_mid] ** 2 - np.log(sigma)
        if self.left is not None:
            a = (self.left - xb[self.is_left]) / sigma
            ll[self.is_left] = special.log_ndtr(a)
        if self.right is not None:
            b = (xb[self.is_right] - self.right) / sigma
            ll[self.is_right] = special.log_ndtr(b)
        return ll

    def score_obs(self, params):
        xb, sigma = self._parts(params)
        y = self.endog
        g_xb = np.zeros(y.size)
        g_s = np.zeros(y.size)
        z = (y - xb) / sigma
        m = self.is_mid
        g_xb[m] = z[m] / sigma
        g_s[m] = z[m] ** 2 - 1
        if self.left is not None:
            a = (self.left - xb[self.is_left]) / sigma
            lam = _mills(a)
            g_xb[self.is_left] = -lam / sigma
            g_s[self.is_left] = -lam * a
        if self.right is not None:
            b = (xb[self.is_right] - self.right) / sigma
            lam = _mills(b)
            g_xb[self.is_right] = lam / sigma
            g_s[self.is_right] = -lam * b
        return np.column_stack([self.exog * g_xb[:, None], g_s])

    def score(self, params):
        return self.score_obs(params).sum(axis=0)

    def loglike(self, params):
        return float(self.loglikeobs(params).sum())

    def fit(self, start_params=None, method="newton", maxiter=200, **kwargs):
        if start_params is None:
            beta = np.linalg.lstsq(self.exog, self.endog, rcond=None)[0]
            resid = self.endog - self.exog @ beta
            start_params = np.append(beta, np.log(max(np.std(resid), 1e-6)))
        kwargs.setdefault("disp", 0)
        res = super().fit(start_params=start_params, method="bfgs", maxiter=1000, **kwargs)
        return _wrap(super().fit(start_params=res.params, method=method, maxiter=maxiter, **kwargs))


class TruncatedRegression(_NumericHessian, GenericLikelihoodModel):
    """Truncated normal regression: rows outside the limits were never observed.

    The last parameter is ``log(sigma)``. R's ``truncreg`` reports sigma
    itself; :func:`plainmetrics.explain` shows both.
    """

    def __init__(self, endog, exog, left: float | None = 0.0, right: float | None = None, **kwargs):
        if left is None and right is None:
            raise ValueError("Give at least one truncation point: left (for example 0) or right.")
        if left is not None and right is not None and not left < right:
            raise ValueError("left must be below right.")
        super().__init__(endog, exog, extra_params_names=["log(sigma)"], **kwargs)
        self.left = None if left is None else float(left)
        self.right = None if right is None else float(right)
        y = np.asarray(self.endog, dtype=float)
        if (self.left is not None and np.any(y <= self.left)) or (
            self.right is not None and np.any(y >= self.right)
        ):
            raise ValueError(
                "Some values lie at or beyond a truncation point. In a truncated sample every value is "
                "strictly inside the limits; if values pile up at the limit, the data are censored: use "
                "pm.tobit instead."
            )

    def _bounds(self, xb, sigma):
        lo = (self.left - xb) / sigma if self.left is not None else np.full(xb.size, -np.inf)
        hi = (self.right - xb) / sigma if self.right is not None else np.full(xb.size, np.inf)
        return lo, hi

    def loglikeobs(self, params):
        beta, sigma = params[:-1], float(np.exp(params[-1]))
        xb = self.exog @ beta
        z = (self.endog - xb) / sigma
        lo, hi = self._bounds(xb, sigma)
        if self.right is None:
            logp = special.log_ndtr(-lo)
        elif self.left is None:
            logp = special.log_ndtr(hi)
        else:
            logp = np.log(special.ndtr(hi) - special.ndtr(lo))
        return -0.5 * _LOG2PI - 0.5 * z**2 - np.log(sigma) - logp

    def score_obs(self, params):
        beta, sigma = params[:-1], float(np.exp(params[-1]))
        xb = self.exog @ beta
        z = (self.endog - xb) / sigma
        lo, hi = self._bounds(xb, sigma)
        if self.right is None:
            p = special.ndtr(-lo)
        elif self.left is None:
            p = special.ndtr(hi)
        else:
            p = special.ndtr(hi) - special.ndtr(lo)
        phi_lo = np.where(np.isfinite(lo), stats.norm.pdf(lo), 0.0)
        phi_hi = np.where(np.isfinite(hi), stats.norm.pdf(hi), 0.0)
        lo_phi = np.where(np.isfinite(lo), np.nan_to_num(lo) * phi_lo, 0.0)
        hi_phi = np.where(np.isfinite(hi), np.nan_to_num(hi) * phi_hi, 0.0)
        g_xb = z / sigma + (phi_hi - phi_lo) / (sigma * p)
        g_s = z**2 - 1 + (hi_phi - lo_phi) / p
        return np.column_stack([self.exog * g_xb[:, None], g_s])

    def score(self, params):
        return self.score_obs(params).sum(axis=0)

    def loglike(self, params):
        return float(self.loglikeobs(params).sum())

    def fit(self, start_params=None, method="newton", maxiter=200, **kwargs):
        if start_params is None:
            beta = np.linalg.lstsq(self.exog, self.endog, rcond=None)[0]
            resid = self.endog - self.exog @ beta
            start_params = np.append(beta, np.log(max(np.std(resid), 1e-6)))
        kwargs.setdefault("disp", 0)
        res = super().fit(start_params=start_params, method="bfgs", maxiter=1000, **kwargs)
        return _wrap(super().fit(start_params=res.params, method=method, maxiter=maxiter, **kwargs))


def _design(formula: str, data: pd.DataFrame):
    import patsy

    left, right = check_formula(formula)
    plain_outcome(left, data)
    y, X = patsy.dmatrices(f"{left} ~ {right}", data, return_type="dataframe", NA_action="drop")
    return y.iloc[:, 0], X


def tobit(formula: str, data: pd.DataFrame, left: float | None = 0.0, right: float | None = None):
    """Fit a Tobit (censored regression) model in one call.

    Use it when many values sit exactly at a limit because of how the
    outcome works, such as hours worked (0 for people who do not work),
    spending (0 for people who buy nothing) or a score capped at a maximum.

    Parameters
    ----------
    formula : str
        For example ``"hours ~ age + kids"``.
    data : pandas.DataFrame
    left : float or None, default 0
        The lower limit. Values at or below it count as censored.
    right : float or None, default None
        The upper limit, if there is one.

    Returns
    -------
    fitted Tobit results
        Read it with ``pm.explain(model)``.

    Notes
    -----
    Maximum likelihood with the analytic score; standard errors from the
    Hessian. Estimates match R's ``AER::tobit`` (Kleiber & Zeileis, 2008).
    """
    data = check_frame(data)
    y, X = _design(formula, data)
    model = Tobit(y, X, left=left, right=right)
    model.formula = formula
    return model.fit()


def truncated(formula: str, data: pd.DataFrame, left: float | None = 0.0, right: float | None = None):
    """Fit a truncated regression in one call.

    Use it when cases beyond a limit were never collected, for example a
    survey of people who earn above a threshold. Unlike Tobit, the rows at
    or beyond the limit are missing from the data, not piled up at it.

    Parameters
    ----------
    formula : str
    data : pandas.DataFrame
    left : float or None, default 0
        Truncation point from below: only values above it were kept.
    right : float or None, default None
        Truncation point from above.

    Returns
    -------
    fitted TruncatedRegression results

    Notes
    -----
    Estimates match R's ``truncreg::truncreg``.
    """
    data = check_frame(data)
    y, X = _design(formula, data)
    model = TruncatedRegression(y, X, left=left, right=right)
    model.formula = formula
    return model.fit()


# ---------------------------------------------------------------------------------------------
# Heckman sample selection
# ---------------------------------------------------------------------------------------------


class Heckman(_NumericHessian, GenericLikelihoodModel):
    """Heckman sample selection model fitted by maximum likelihood.

    Parameters, in order: the selection (probit) coefficients, the outcome
    coefficients, ``log(sigma)`` and ``atanh(rho)``. ``rho`` is the
    correlation between the unobserved parts of selection and outcome.
    """

    def __init__(self, select, y, Z, X, z_names, x_names, **kwargs):
        s = np.asarray(select, dtype=float).ravel()
        Z = np.asarray(Z, dtype=float)
        X = np.asarray(X, dtype=float)
        names = [f"select: {n}" for n in z_names] + [f"outcome: {n}" for n in x_names]
        exog = pd.DataFrame(np.column_stack([Z, X]), columns=names)
        super().__init__(
            pd.Series(s, name="selected"), exog, extra_params_names=["log(sigma)", "atanh(rho)"], **kwargs
        )
        self.s = s.astype(bool)
        self.y = np.asarray(y, dtype=float).ravel()
        self.Z, self.X = Z, X
        self.kz, self.kx = Z.shape[1], X.shape[1]

    def _unpack(self, params):
        g = params[: self.kz]
        b = params[self.kz : self.kz + self.kx]
        sigma = float(np.exp(params[-2]))
        rho = float(np.tanh(params[-1]))
        return g, b, sigma, rho

    def loglikeobs(self, params):
        g, b, sigma, rho = self._unpack(params)
        zg = self.Z @ g
        ll = np.empty(self.s.size)
        ll[~self.s] = special.log_ndtr(-zg[~self.s])
        u = (self.y[self.s] - self.X[self.s] @ b) / sigma
        r = np.sqrt(1 - rho**2)
        a = (zg[self.s] + rho * u) / r
        ll[self.s] = special.log_ndtr(a) - np.log(sigma) - 0.5 * _LOG2PI - 0.5 * u**2
        return ll

    def score_obs(self, params):
        g, b, sigma, rho = self._unpack(params)
        zg = self.Z @ g
        n = self.s.size
        out = np.zeros((n, self.nparams))
        o = ~self.s
        lam0 = _mills(-zg[o])
        out[o, : self.kz] = -lam0[:, None] * self.Z[o]
        sel = self.s
        u = (self.y[sel] - self.X[sel] @ b) / sigma
        r = np.sqrt(1 - rho**2)
        a = (zg[sel] + rho * u) / r
        lam = _mills(a)
        out[sel, : self.kz] = (lam / r)[:, None] * self.Z[sel]
        out[sel, self.kz : self.kz + self.kx] = ((u - lam * rho / r) / sigma)[:, None] * self.X[sel]
        out[sel, -2] = -lam * rho * u / r - 1 + u**2
        da_drho = u / r + (zg[sel] + rho * u) * rho / r**3
        out[sel, -1] = lam * da_drho * (1 - rho**2)
        return out

    def score(self, params):
        return self.score_obs(params).sum(axis=0)

    def loglike(self, params):
        return float(self.loglikeobs(params).sum())


class HeckmanTwoStepResults:
    """The Heckman two-step (Heckit) estimate, with corrected standard errors.

    Attributes
    ----------
    params, bse, pvalues : pandas.Series
        Selection coefficients (``select: ...``), outcome coefficients
        (``outcome: ...``) and the coefficient on the inverse Mills ratio
        (``lambda``), with standard errors corrected for the first step.
    sigma, rho : float
    model : Heckman
        The model, so the result can be refitted by maximum likelihood.
    """

    method = "two-step"

    def __init__(self, model: Heckman, params, cov, sigma: float, rho: float, probit):
        self.model = model
        names = model.exog_names[: model.kz + model.kx] + ["lambda"]
        self.params = pd.Series(params, index=names)
        self._cov = pd.DataFrame(cov, index=names, columns=names)
        self.bse = pd.Series(np.sqrt(np.diag(cov)), index=names)
        self.tvalues = self.params / self.bse
        self.pvalues = pd.Series(2 * stats.norm.sf(np.abs(self.tvalues)), index=names)
        self.sigma = sigma
        self.rho = rho
        self.probit = probit
        self.nobs = int(model.s.size)
        self.nobs_selected = int(model.s.sum())

    def cov_params(self):
        return self._cov

    def conf_int(self, alpha: float = 0.05):
        q = stats.norm.ppf(1 - alpha / 2)
        return pd.DataFrame(
            {0: self.params - q * self.bse, 1: self.params + q * self.bse}, index=self.params.index
        )

    def summary(self) -> str:
        frame = pd.DataFrame(
            {"coef": self.params, "std err": self.bse, "z": self.tvalues, "P>|z|": self.pvalues}
        )
        return (
            f"Heckman two-step (n = {self.nobs}, selected = {self.nobs_selected})\n{frame.to_string()}\n"
            f"sigma = {self.sigma:.6g}, rho = {self.rho:.6g}"
        )


def _heckman_two_step(model: Heckman) -> HeckmanTwoStepResults:
    import statsmodels.api as sm

    probit = sm.Probit(model.s.astype(float), model.Z).fit(disp=0, maxiter=200)
    zg = model.Z @ np.asarray(probit.params)
    sel = model.s
    imr = _mills(zg[sel])
    delta = imr * (imr + zg[sel])
    Xs = np.column_stack([model.X[sel], imr])
    ys = model.y[sel]
    coef, *_ = np.linalg.lstsq(Xs, ys, rcond=None)
    e = ys - Xs @ coef
    b_lambda = coef[-1]
    n1 = int(sel.sum())
    sigma2 = float(e @ e / n1 + np.mean(delta) * b_lambda**2)
    sigma = float(np.sqrt(sigma2))
    rho = b_lambda / sigma
    XtX_inv = np.linalg.inv(Xs.T @ Xs)
    Zs = model.Z[sel]
    Q = (
        rho**2
        * (Xs.T @ (delta[:, None] * Zs))
        @ np.asarray(probit.cov_params())
        @ (Zs.T @ (delta[:, None] * Xs))
    )
    middle = Xs.T @ ((1 - rho**2 * delta)[:, None] * Xs) + Q
    cov_out = sigma2 * XtX_inv @ middle @ XtX_inv
    kz = model.kz
    k = kz + Xs.shape[1]
    cov = np.zeros((k, k))
    cov[:kz, :kz] = np.asarray(probit.cov_params())
    cov[kz:, kz:] = cov_out
    params = np.concatenate([np.asarray(probit.params), coef])
    return HeckmanTwoStepResults(model, params, cov, sigma, float(rho), probit)


def heckman(selection: str, outcome: str, data: pd.DataFrame, method: str = "ml"):
    """Fit a Heckman sample selection model in one call.

    Use it when the outcome is only seen for a group that chose (or was
    chosen) to be seen, and that choice may be linked to the outcome: wages
    only for people who work, test scores only for students who sat the test.

    Parameters
    ----------
    selection : str
        The selection equation, for example ``"works ~ age + kids + educ"``.
        Its outcome is 1 for rows whose outcome you see, 0 otherwise.
    outcome : str
        The outcome equation, for example ``"wage ~ age + educ"``. Rows
        with ``works = 0`` may hold anything (often a missing value) here.
    data : pandas.DataFrame
    method : {"ml", "two-step"}, default "ml"
        Maximum likelihood (more efficient, gives a test of rho) or Heckman's
        two-step method (Heckit), which needs fewer assumptions to compute.

    Returns
    -------
    fitted Heckman results (maximum likelihood) or HeckmanTwoStepResults

    Notes
    -----
    Give the selection equation at least one variable that is not in the
    outcome equation (an exclusion restriction); without it the model
    rests only on the normal curve's shape (Puhani, 2000). Estimates match
    R's ``sampleSelection::selection`` (ML) and ``heckit`` (two-step).
    """
    import patsy

    data = check_frame(data)
    if method not in ("ml", "two-step"):
        raise ValueError("method must be 'ml' or 'two-step'.")
    s_left, s_right = check_formula(selection)
    o_left, o_right = check_formula(outcome)
    plain_outcome(s_left, data)
    plain_outcome(o_left, data)
    Zdf = patsy.dmatrix(s_right, data, return_type="dataframe", NA_action="raise")
    s = pd.to_numeric(data[s_left], errors="coerce")
    if s.isna().any() or not set(s.unique()) <= {0, 1}:
        raise ValueError(f"The selection outcome {s_left!r} must be coded 0 and 1 with no missing values.")
    if s.min() == s.max():
        raise ValueError(f"{s_left!r} has the same value for every row, so there is no selection to model.")
    sel = s.to_numpy() == 1
    Xdf = patsy.dmatrix(o_right, data.loc[sel], return_type="dataframe", NA_action="raise")
    X = np.zeros((len(data), Xdf.shape[1]))
    X[sel] = Xdf.to_numpy()
    y = np.zeros(len(data))
    yv = pd.to_numeric(data.loc[sel, o_left], errors="coerce")
    if yv.isna().any():
        raise ValueError(f"{o_left!r} is missing for some rows where {s_left!r} is 1.")
    y[sel] = yv.to_numpy()
    model = Heckman(s, y, Zdf.to_numpy(), X, list(Zdf.columns), list(Xdf.columns))
    model.formula = outcome
    model.selection_formula = selection
    model.exclusion = sorted(set(Zdf.columns) - set(Xdf.columns))
    two = _heckman_two_step(model)
    if method == "two-step":
        return two
    rho0 = float(np.clip(two.rho, -0.9, 0.9))
    start = np.concatenate(
        [two.params.to_numpy()[: model.kz + model.kx], [np.log(two.sigma), np.arctanh(rho0)]]
    )
    res = model.fit(start_params=start, method="bfgs", maxiter=2000, disp=0)
    return _wrap(model.fit(start_params=res.params, method="newton", maxiter=200, disp=0))


def heckman_sigma_rho(result) -> dict[str, float]:
    """sigma and rho of a Heckman ML fit, with delta-method standard errors."""
    p = np.asarray(result.params, dtype=float)
    cov = np.asarray(result.cov_params(), dtype=float)
    sigma = float(np.exp(p[-2]))
    rho = float(np.tanh(p[-1]))
    return {
        "sigma": sigma,
        "sigma_se": float(sigma * np.sqrt(cov[-2, -2])),
        "rho": rho,
        "rho_se": float((1 - rho**2) * np.sqrt(cov[-1, -1])),
    }


# ---------------------------------------------------------------------------------------------
# Conditional moment tests for the Tobit model (Pagan & Vella, 1989)
# ---------------------------------------------------------------------------------------------

_TOBIT_NORMAL = Spec(
    key="tobit_normality",
    test=("Conditional moment test (Tobit normality)", "Uji momen bersyarat (normalitas Tobit)"),
    checks=(
        "Whether the hidden outcome behind the Tobit model follows a bell shape, as the model assumes. "
        "It compares the skewness and tail thickness implied by the data with those of a bell curve.",
        "Apakah hasil tersembunyi di balik model Tobit berbentuk lonceng, seperti yang diasumsikan model. Uji "
        "ini membandingkan kemencengan dan ketebalan ekor dari data dengan kurva lonceng.",
    ),
    outcomes={
        "problem": {
            "verdict": (
                "The hidden outcome does not look bell-shaped ({p}, below {alpha}).",
                "Hasil tersembunyi tidak tampak berbentuk lonceng ({p}, di bawah {alpha}).",
            ),
            "meaning": (
                "Unlike ordinary regression, a Tobit model relies on the bell shape for its coefficients, not "
                "just its p-values. When the shape is wrong, the coefficients can be biased (Arabmazar & "
                "Schmidt, 1982).",
                "Berbeda dengan regresi biasa, model Tobit bergantung pada bentuk lonceng untuk koefisiennya, "
                "bukan hanya p-value. Jika bentuknya keliru, koefisien bisa bias (Arabmazar & Schmidt, 1982).",
            ),
            "next_step": (
                "Try a log of a positive outcome (with the limit moved to match), or a method that does not "
                "need the bell shape, such as censored least absolute deviations (CLAD) or a two-part model "
                "(a logit for 'any' and a regression for 'how much').",
                "Coba log dari hasil yang positif (dengan batasnya disesuaikan), atau metode yang tidak memerlukan "
                "bentuk lonceng, seperti censored least absolute deviations (CLAD) atau model dua bagian (logit "
                "untuk 'ada atau tidak' dan regresi untuk 'berapa banyak').",
            ),
        },
        "ok": {
            "verdict": (
                "No clear sign that the hidden outcome departs from a bell shape ({p}, not below {alpha}).",
                "Tidak ada tanda jelas bahwa hasil tersembunyi menyimpang dari bentuk lonceng ({p}, tidak di "
                "bawah {alpha}).",
            ),
            "meaning": (
                "The Tobit model's key assumption looks reasonable, so its coefficients can be read as they are.",
                "Asumsi utama model Tobit tampak wajar, jadi koefisiennya bisa dibaca apa adanya.",
            ),
            "next_step": ("No change needed for this issue.", "Tidak perlu perubahan untuk masalah ini."),
        },
    },
    assumes=(
        "the hidden outcome follows a bell shape (normal errors)",
        "hasil tersembunyi berbentuk lonceng (galat normal)",
    ),
    writeup=(
        "chi2",
        "A conditional moment test rejected normality of the latent errors ({s}).",
        "A conditional moment test gave no clear sign against normality of the latent errors ({s}).",
    ),
)

_TOBIT_HET = Spec(
    key="tobit_heteroskedasticity",
    test=(
        "Conditional moment test (Tobit heteroskedasticity)",
        "Uji momen bersyarat (heteroskedastisitas Tobit)",
    ),
    checks=(
        "Whether the spread of the hidden outcome is the same for everyone, as the Tobit model assumes, or "
        "grows or shrinks with the predictors.",
        "Apakah sebaran hasil tersembunyi sama untuk semua orang, seperti yang diasumsikan model Tobit, atau "
        "membesar atau mengecil seiring prediktor.",
    ),
    outcomes={
        "problem": {
            "verdict": (
                "The spread of the hidden outcome changes with the predictors ({p}, below {alpha}).",
                "Sebaran hasil tersembunyi berubah seiring prediktor ({p}, di bawah {alpha}).",
            ),
            "meaning": (
                "In a Tobit model uneven spread does more than spoil the standard errors: it biases the "
                "coefficients themselves, and robust standard errors do not fix that.",
                "Pada model Tobit, sebaran yang tidak rata tidak hanya merusak standard error: koefisiennya pun "
                "menjadi bias, dan standard error robust tidak memperbaikinya.",
            ),
            "next_step": (
                "Model the spread as well (a heteroskedastic Tobit), take logs of a positive outcome, or use a "
                "method that does not assume equal spread, such as censored quantile regression or CLAD.",
                "Modelkan juga sebarannya (Tobit heteroskedastik), gunakan log dari hasil yang positif, atau metode "
                "yang tidak mengasumsikan sebaran sama, seperti regresi kuantil tersensor atau CLAD.",
            ),
        },
        "ok": {
            "verdict": (
                "No clear sign that the spread changes with the predictors ({p}, not below {alpha}).",
                "Tidak ada tanda jelas bahwa sebaran berubah seiring prediktor ({p}, tidak di bawah {alpha}).",
            ),
            "meaning": (
                "Equal spread, which the Tobit model needs, looks reasonable.",
                "Sebaran yang sama, yang dibutuhkan model Tobit, tampak wajar.",
            ),
            "next_step": ("No change needed for this issue.", "Tidak perlu perubahan untuk masalah ini."),
        },
    },
    assumes=(
        "the spread of the hidden outcome is the same for everyone",
        "sebaran hasil tersembunyi sama untuk semua orang",
    ),
    writeup=(
        "chi2",
        "A conditional moment test indicated heteroskedastic latent errors ({s}).",
        "A conditional moment test gave no clear sign of heteroskedastic latent errors ({s}).",
    ),
)

_TOBIT_RESET = Spec(
    key="tobit_reset",
    test=(
        "Conditional moment RESET test (Tobit model form)",
        "Uji RESET momen bersyarat (bentuk model Tobit)",
    ),
    checks=(
        "Whether the square and cube of the Tobit model's own prediction add anything. If they do, the model "
        "is missing a curve, an interaction or a predictor.",
        "Apakah pangkat dari prediksi model Tobit sendiri menambah informasi, yang berarti model melewatkan "
        "lengkungan, interaksi, atau prediktor.",
    ),
    outcomes={
        "problem": {
            "verdict": (
                "The model's form may be wrong ({p}, below {alpha}).",
                "Bentuk model mungkin keliru ({p}, di bawah {alpha}).",
            ),
            "meaning": (
                "Some predictor probably affects the outcome along a curve, or two predictors work together. "
                "The Tobit coefficients are then misleading.",
                "Kemungkinan ada prediktor yang memengaruhi hasil secara melengkung, atau dua prediktor bekerja "
                "bersama. Koefisien Tobit lalu menyesatkan.",
            ),
            "next_step": (
                "Try squared terms (I(x**2)), logs or interactions, guided by theory, then fit again.",
                "Coba suku kuadrat (I(x**2)), log, atau interaksi, dipandu teori, lalu estimasi ulang.",
            ),
        },
        "ok": {
            "verdict": (
                "No clear sign that the model's form is wrong ({p}, not below {alpha}).",
                "Tidak ada tanda jelas bahwa bentuk model keliru ({p}, tidak di bawah {alpha}).",
            ),
            "meaning": (
                "The predictors seem to enter in a reasonable way.",
                "Prediktor tampaknya masuk ke model dengan cara yang wajar.",
            ),
            "next_step": ("No change needed for this issue.", "Tidak perlu perubahan untuk masalah ini."),
        },
    },
    assumes=("the model's form is right", "bentuk model sudah benar"),
    writeup=(
        "chi2",
        "A conditional moment RESET test suggested functional form misspecification ({s}).",
        "A conditional moment RESET test gave no clear sign of functional form misspecification ({s}).",
    ),
)


def _tobit_parts(model):
    inner = getattr(model, "model", None)
    if type(inner).__name__ != "Tobit":
        raise TypeError("Expected a fitted Tobit model, for example pm.tobit('y ~ x1 + x2', data=df).")
    return inner


def _cm_inputs(model):
    """Recast a one-limit Tobit as censoring from below at 0, as the CM formulas expect."""
    inner = _tobit_parts(model)
    if inner.left is not None and inner.right is not None:
        raise ValueError("the conditional moment tests are written for a single limit; this model has two.")
    params = np.asarray(model.params, dtype=float)
    X = np.asarray(inner.exog, dtype=float)
    xb = X @ params[:-1]
    sigma = float(np.exp(params[-1]))
    y = np.asarray(inner.endog, dtype=float)
    if inner.left is not None:
        return np.maximum(y - inner.left, 0.0), xb - inner.left, X, sigma
    return np.maximum(inner.right - y, 0.0), inner.right - xb, -X, sigma


def _cm_stat(y, bX, X, sigma, test, XH=None):
    """Port of micsr's cmtest_tobit (analytic derivatives, Newey-Tauchen form)."""
    pos = (y > 0).astype(float)
    z = bX / sigma
    e = y - bX
    mls = _mills(-z)
    d_mls = -mls * (mls - z)  # derivative of the Mills ratio at -z
    # Score per observation, with respect to (beta, sigma).
    g_beta = (-sigma * mls * (1 - pos) + e * pos) / sigma**2
    g_sigma = (sigma * mls * bX * (1 - pos) + (-(sigma**2) + e**2) * pos) / sigma**3
    S = np.column_stack([X * g_beta[:, None], g_sigma])
    if test == "normality":
        psi3 = pos * e**3 - (1 - pos) * (z**2 + 2) * sigma**3 * mls
        m3_z = (
            -3 * pos * sigma * e**2
            - (1 - pos) * 2 * z * sigma**3 * mls
            + (1 - pos) * (z**2 + 2) * sigma**3 * d_mls
        )
        m3_s = -3 * pos * e**2 * z - 3 * (1 - pos) * (z**2 + 2) * sigma**2 * mls
        psi4 = pos * (e**4 - 3 * sigma**4) + (1 - pos) * (z**2 + 3) * sigma**4 * mls * z
        m4_z = (
            -4 * sigma * pos * e**3
            + (1 - pos) * (3 * z**2 + 3) * sigma**4 * mls
            - (1 - pos) * (z**3 + 3 * z) * sigma**4 * d_mls
        )
        m4_s = pos * (-4 * z * e**3 - 12 * sigma**3) + 4 * (1 - pos) * sigma**3 * (z**3 + 3 * z) * mls
        d3 = np.column_stack([X * (m3_z / sigma)[:, None], m3_z * (-z / sigma) + m3_s]).sum(axis=0)
        d4 = np.column_stack([X * (m4_z / sigma)[:, None], m4_z * (-z / sigma) + m4_s]).sum(axis=0)
        M = np.column_stack([psi3, psi4])
        W = np.column_stack([d3, d4])
    elif test == "heterosc":
        XH = X if XH is None else XH
        rho = pos * (e**2 - sigma**2) + (1 - pos) * sigma**2 * mls * z
        M = rho[:, None] * XH
        rho_z = pos * (-2 * e * sigma) + (1 - pos) * sigma**2 * (-z * d_mls + mls)
        rho_s = pos * (-2 * e * z - 2 * sigma) + (1 - pos) * (2 * sigma * mls * z)
        W = np.vstack(
            [
                X.T @ ((rho_z / sigma)[:, None] * XH),
                ((rho_z * (-z / sigma) + rho_s)[:, None] * XH).sum(axis=0),
            ]
        )
    else:  # reset
        Ys = np.column_stack([bX**2, bX**3])
        gres = pos * e - sigma * (1 - pos) * mls
        M = Ys * gres[:, None]
        gres_z = -pos * sigma + sigma * (1 - pos) * d_mls
        gres_s = -pos * z + (1 - pos) * mls
        W = np.vstack(
            [
                (X * (gres_z / sigma)[:, None]).T @ Ys,
                ((gres_s - gres_z * z / sigma)[:, None] * Ys).sum(axis=0),
            ]
        )
    # Hessian of the log-likelihood with respect to (beta, sigma).
    zero = y == 0
    X0, X1 = X[zero], X[~zero]
    m0 = mls[zero]
    z0 = z[zero]
    e1 = e[~zero]
    H_bb = (-(X0 * (m0 * (m0 - z0))[:, None]).T @ X0 - X1.T @ X1) / sigma**2
    H_bs = -2 / sigma**3 * (X1 * e1[:, None]).sum(axis=0) + 1 / sigma**2 * (
        X0 * (m0 * (1 + z0 * (m0 - z0)))[:, None]
    ).sum(axis=0)
    H_ss = (
        (~zero).sum() / sigma**2
        - 3 / sigma**4 * np.sum(e1**2)
        - 2 / sigma**3 * np.sum(m0 * bX[zero])
        - 1 / sigma**4 * np.sum(m0 * (m0 - z0) * bX[zero] ** 2)
    )
    H = np.block([[H_bb, H_bs[:, None]], [H_bs[None, :], np.array([[H_ss]])]])
    F = -H
    W = -W
    resid = M - S @ np.linalg.solve(F, W)
    Q = resid.T @ resid
    m = M.sum(axis=0)
    stat = float(m @ np.linalg.solve(Q, m))
    return stat, M.shape[1]


def _cm_result(spec, model, test, alpha):
    alpha = check_alpha(alpha)
    y, bX, X, sigma = _cm_inputs(model)
    XH = None
    if test == "heterosc":
        keep = ~np.all(X[0] == X, axis=0)
        XH = X[:, keep]
        if XH.shape[1] == 0:
            raise ValueError("the heteroskedasticity test needs at least one predictor besides the constant.")
    stat, df = _cm_stat(y, bX, X, sigma, test, XH)
    pval = float(stats.chi2.sf(stat, df))
    problem = pval < alpha
    return make_result(
        spec,
        "problem" if problem else "ok",
        params={"p": p_phrase(pval), "alpha": f"{alpha:g}"},
        statistic=stat,
        p_value=pval,
        alpha=alpha,
        problem=problem,
        statistic_name="chi-squared",
        details={"df": df},
    )


def tobit_normality(model, alpha: float = 0.05) -> Result:
    """Conditional moment test of normality for a Tobit model.

    Parameters
    ----------
    model : fitted Tobit (from :func:`tobit`) with one limit
    alpha : float, default 0.05

    Notes
    -----
    Tests that the third and fourth moments of the latent errors are those of
    a normal distribution (Pagan & Vella, 1989; Newey, 1985), using analytic
    derivatives. Matches ``micsr::cmtest(model, "normality")`` in R.
    """
    return _cm_result(_TOBIT_NORMAL, model, "normality", alpha)


def tobit_heteroskedasticity(model, alpha: float = 0.05) -> Result:
    """Conditional moment test of equal spread (homoskedasticity) for a Tobit model.

    The spread is allowed to depend on every predictor of the model. Matches
    ``micsr::cmtest(model, "heterosc")`` in R.
    """
    return _cm_result(_TOBIT_HET, model, "heterosc", alpha)


def tobit_reset(model, alpha: float = 0.05) -> Result:
    """Conditional moment RESET test of the Tobit model's form (squared and cubed prediction).

    Matches ``micsr::cmtest(model, "reset")`` in R.
    """
    return _cm_result(_TOBIT_RESET, model, "reset", alpha)


# ---------------------------------------------------------------------------------------------
# Heckman checks
# ---------------------------------------------------------------------------------------------

_SELECTION = Spec(
    key="selection_bias",
    test=("Selection bias test (Heckman rho)", "Uji bias seleksi (rho Heckman)"),
    checks=(
        "Whether the unseen reasons for being selected (for example, working) are linked to the unseen "
        "reasons for a high or low outcome (for example, the wage). If they are (rho is not zero), a plain "
        "regression on the selected rows would be biased.",
        "Apakah alasan tak teramati untuk terpilih (misalnya bekerja) terkait dengan alasan tak teramati untuk "
        "hasil yang tinggi atau rendah (misalnya upah). Jika terkait (rho tidak nol), regresi biasa pada baris "
        "yang terpilih akan bias.",
    ),
    outcomes={
        "problem": {
            "verdict": (
                "Selection matters: rho = {rho} is clearly not zero ({p}, below {alpha}).",
                "Seleksi berpengaruh: rho = {rho} jelas tidak nol ({p}, di bawah {alpha}).",
            ),
            "meaning": (
                "The rows you see are not a random part of the population for this outcome. {direction} A plain "
                "regression on the selected rows would be biased; the Heckman model corrects for this.",
                "Baris yang terlihat bukan bagian acak dari populasi untuk hasil ini. {direction_id} Regresi biasa "
                "pada baris yang terpilih akan bias; model Heckman mengoreksi hal ini.",
            ),
            "next_step": (
                "Keep the Heckman model and report rho with its test. Check that the selection equation has at "
                "least one variable that is not in the outcome equation.",
                "Pertahankan model Heckman dan laporkan rho beserta ujinya. Pastikan persamaan seleksi punya "
                "setidaknya satu variabel yang tidak ada di persamaan hasil.",
            ),
        },
        "ok": {
            "verdict": (
                "No clear sign of selection bias: rho = {rho} could be zero ({p}, not below {alpha}).",
                "Tidak ada tanda jelas bias seleksi: rho = {rho} bisa saja nol ({p}, tidak di bawah {alpha}).",
            ),
            "meaning": (
                "The unseen reasons for selection do not clearly affect the outcome, so a plain regression on "
                "the selected rows would give similar answers. This test has low power when selection is hard "
                "to predict.",
                "Alasan tak teramati untuk seleksi tidak jelas memengaruhi hasil, jadi regresi biasa pada baris yang "
                "terpilih akan memberi jawaban serupa. Uji ini lemah bila seleksi sulit diprediksi.",
            ),
            "next_step": (
                "You may report OLS on the selected rows and show the Heckman model as a robustness check.",
                "Anda bisa melaporkan OLS pada baris yang terpilih dan menampilkan model Heckman sebagai uji "
                "ketahanan.",
            ),
        },
    },
    assumes=(
        "there is no selection bias (rho = 0)",
        "tidak ada bias seleksi (rho = 0)",
    ),
    writeup=(
        "LR",
        "The test of the selection correlation showed significant sample selection bias ({s}).",
        "The test of the selection correlation gave no clear sign of sample selection bias ({s}).",
    ),
)

_IDENT = Spec(
    key="heckman_identification",
    test=(
        "Exclusion restriction and Mills ratio check (Heckman identification)",
        "Pemeriksaan restriksi eksklusi dan rasio Mills (identifikasi Heckman)",
    ),
    checks=(
        "Whether the data, not just the bell-curve assumption, pin down the Heckman model. The selection "
        "part should hold a variable that the outcome part does not. The correction term (the inverse Mills "
        "ratio) should not be a near copy of the outcome predictors.",
        "Apakah model Heckman teridentifikasi oleh data, bukan hanya oleh bentuk kurva lonceng: persamaan "
        "seleksi sebaiknya memuat variabel yang tidak ada di persamaan hasil, dan suku koreksi (inverse Mills "
        "ratio) tidak boleh hampir menjadi salinan prediktor hasil.",
    ),
    outcomes={
        "problem": {
            "verdict": ("{issue}", "{issue_id}"),
            "meaning": (
                "Without such a variable, the correction rests only on the assumed bell shape. The correction "
                "term is then almost a mix of the other predictors, so the estimates swing widely and their "
                "standard errors grow large (Puhani, 2000).",
                "Tanpa variabel seperti itu, koreksi hanya bertumpu pada bentuk lonceng yang diasumsikan, dan suku "
                "koreksi hampir merupakan kombinasi prediktor lain. Estimasi lalu bisa berayun lebar dan standard "
                "error-nya membengkak (Puhani, 2000).",
            ),
            "next_step": (
                "Add to the selection part a variable that affects whether a row is seen but not the outcome "
                "itself. For example, young children affect whether a woman works but not her wage. Say why "
                "your variable fits.",
                "Tambahkan ke persamaan seleksi variabel yang memengaruhi apakah baris terlihat tetapi tidak "
                "memengaruhi hasilnya (misalnya jumlah anak kecil untuk keputusan bekerja, bukan untuk upah), dan "
                "jelaskan alasannya.",
            ),
        },
        "ok": {
            "verdict": (
                "The selection part has a variable the outcome part does not ({names}). The correction term is "
                "not a near copy of the outcome predictors (VIF = {vif}).",
                "Persamaan seleksi memuat variabel yang tidak ada di persamaan hasil ({names}), dan suku koreksi "
                "bukan salinan dekat prediktor hasil (VIF = {vif}).",
            ),
            "meaning": (
                "The model is identified by data, not only by the bell-shape assumption. Whether these "
                "variables truly leave the outcome untouched is a matter of theory, not of this check.",
                "Model teridentifikasi oleh data, bukan hanya oleh asumsi bentuk lonceng. Apakah variabel-variabel "
                "itu benar-benar tidak memengaruhi hasil adalah soal teori, bukan pemeriksaan ini.",
            ),
            "next_step": (
                "Explain in your write-up why the excluded variables affect selection but not the outcome.",
                "Jelaskan dalam laporan mengapa variabel yang dikecualikan memengaruhi seleksi tetapi tidak "
                "memengaruhi hasil.",
            ),
        },
    },
    rule=(
        "the selection equation should hold at least one variable not in the outcome equation, and a VIF of the "
        "Mills ratio above 10 is a warning",
        "persamaan seleksi sebaiknya memuat setidaknya satu variabel yang tidak ada di persamaan hasil, dan VIF "
        "rasio Mills di atas 10 merupakan peringatan",
    ),
)


def _heckman_parts(model):
    inner = getattr(model, "model", None)
    if type(inner).__name__ != "Heckman":
        raise TypeError(
            "Expected a fitted Heckman model, for example pm.heckman('works ~ z + x', 'wage ~ x', data=df)."
        )
    return inner


def selection_test(model, alpha: float = 0.05) -> Result:
    """Is there selection bias? A test that rho, the selection correlation, is zero.

    For a maximum likelihood fit this is the likelihood ratio test against a
    separate probit and OLS on the selected rows (the "LR test of independent
    equations"). For a two-step fit it is the z test on the inverse Mills
    ratio's coefficient, with the corrected standard error.
    """
    import statsmodels.api as sm

    alpha = check_alpha(alpha)
    inner = _heckman_parts(model)
    if getattr(model, "method", "") == "two-step":
        b = float(model.params["lambda"])
        z = float(model.tvalues["lambda"])
        pval = float(model.pvalues["lambda"])
        rho = model.rho
        stat, stat_name, df, how = z, "z", 1, "z test on the Mills ratio coefficient"
    else:
        probit = sm.Probit(inner.s.astype(float), inner.Z).fit(disp=0, maxiter=200)
        ols = sm.OLS(inner.y[inner.s], inner.X[inner.s]).fit()
        n1 = int(inner.s.sum())
        ssr = float(ols.ssr)
        ll_ols = -n1 / 2 * (_LOG2PI + np.log(ssr / n1) + 1)
        stat = float(2 * (model.llf - probit.llf - ll_ols))
        pval = float(stats.chi2.sf(max(stat, 0.0), 1))
        rho = heckman_sigma_rho(model)["rho"]
        b = rho * heckman_sigma_rho(model)["sigma"]
        stat_name, df, how = "LR chi-squared", 1, "likelihood ratio test of independent equations"
    problem = pval < alpha
    if rho > 0:
        direction = (
            "Rows that are selected tend to have higher outcomes than unselected rows with the same "
            "predictors would have had (rho is positive)."
        )
        direction_id = (
            "Baris yang terpilih cenderung punya hasil lebih tinggi daripada yang akan dimiliki baris tak terpilih "
            "dengan prediktor yang sama (rho positif)."
        )
    else:
        direction = (
            "Rows that are selected tend to have lower outcomes than unselected rows with the same "
            "predictors would have had (rho is negative)."
        )
        direction_id = (
            "Baris yang terpilih cenderung punya hasil lebih rendah daripada yang akan dimiliki baris tak terpilih "
            "dengan prediktor yang sama (rho negatif)."
        )
    return make_result(
        _SELECTION,
        "problem" if problem else "ok",
        params={
            "p": p_phrase(pval),
            "alpha": f"{alpha:g}",
            "rho": format_number(rho),
            "direction": direction,
            "direction_id": direction_id,
        },
        statistic=stat,
        p_value=pval,
        alpha=alpha,
        problem=problem,
        statistic_name=stat_name,
        details={"rho": rho, "lambda": b, "df": df, "method": how},
    )


def heckman_identification(model) -> Result:
    """Check that a Heckman model is identified by an exclusion restriction, not only by the bell shape.

    Flags a problem when no variable in the selection equation is left out
    of the outcome equation, or when the inverse Mills ratio is nearly a
    linear combination of the outcome predictors (its VIF in the outcome
    equation is above 10; Leung & Yu, 1996; Puhani, 2000).
    """
    inner = _heckman_parts(model)
    params = np.asarray(model.params, dtype=float)
    zg = inner.Z @ params[: inner.kz]
    sel = inner.s
    imr = _mills(zg[sel])
    X = inner.X[sel]
    coef, *_ = np.linalg.lstsq(X, imr, rcond=None)
    resid = imr - X @ coef
    tss = float(np.sum((imr - imr.mean()) ** 2))
    r2 = 1 - float(resid @ resid) / tss if tss > 0 else 1.0
    vif = 1 / (1 - r2) if r2 < 1 else float("inf")
    excluded = list(getattr(inner, "exclusion", []))
    issues_en, issues_id = [], []
    if not excluded:
        issues_en.append(
            "Every selection variable is also in the outcome equation (no exclusion restriction)."
        )
        issues_id.append("Semua variabel seleksi juga ada di persamaan hasil (tidak ada restriksi eksklusi).")
    if vif > 10:
        issues_en.append(
            f"The correction term is nearly a copy of the outcome predictors (VIF = {format_number(vif)}, above 10)."
        )
        issues_id.append(
            f"Suku koreksi hampir merupakan salinan prediktor hasil (VIF = {format_number(vif)}, di atas 10)."
        )
    problem = bool(issues_en)
    return make_result(
        _IDENT,
        "problem" if problem else "ok",
        params={
            "issue": " ".join(issues_en),
            "issue_id": " ".join(issues_id),
            "names": ", ".join(excluded),
            "vif": format_number(vif),
        },
        statistic=vif,
        p_value=None,
        alpha=None,
        problem=problem,
        statistic_name="VIF of the Mills ratio",
        details={"excluded": excluded, "mills_vif": vif, "mills_r2": r2},
    )


# ---------------------------------------------------------------------------------------------
# Reading the models (used by plainmetrics.explain)
# ---------------------------------------------------------------------------------------------


def _n(x, digits=3):
    return format_number(x, digits)


def _evidence(p, alpha):
    from .categorical import _evidence as ev

    return ev(p, alpha)


def _ci(low, high, level):
    from .categorical import _ci_pair

    return _ci_pair(low, high, level)


def _null_llf(inner, cls, **kwargs) -> float:
    """Log-likelihood of the same model with only a constant."""
    ones = np.ones((inner.endog.size, 1))
    null = cls(np.asarray(inner.endog, dtype=float), ones, **kwargs)
    return float(null.fit().llf)


def _dummy(X, j):
    v = np.unique(X[:, j])
    return v.size == 2 and v[0] == 0 and v[1] == 1


_CONST = {"Intercept", "const", "intercept"}


def read_tobit(model, alpha: float) -> dict[str, Any]:
    """The plain-language reading of a Tobit model, in both languages."""
    from ._fitting import pseudo_r2_lines

    inner = _tobit_parts(model)
    names = list(inner.exog_names)
    params = np.asarray(model.params, dtype=float)
    pvals = np.asarray(model.pvalues, dtype=float)
    ci = np.asarray(model.conf_int(alpha=alpha), dtype=float)
    level = int(round((1 - alpha) * 100))
    X = np.asarray(inner.exog, dtype=float)
    beta, sigma = params[:-1], float(np.exp(params[-1]))
    xb = X @ beta
    a_lo = (inner.left - xb) / sigma if inner.left is not None else np.full(xb.size, -np.inf)
    a_hi = (inner.right - xb) / sigma if inner.right is not None else np.full(xb.size, np.inf)
    p_in = special.ndtr(a_hi) - special.ndtr(a_lo)
    dens = np.where(np.isfinite(a_lo), stats.norm.pdf(a_lo), 0.0) - np.where(
        np.isfinite(a_hi), stats.norm.pdf(a_hi), 0.0
    )
    y_name = str(inner.endog_names)
    coefs = []
    for k, name in enumerate(names[:-1]):
        if name in _CONST:
            continue
        b = beta[k]
        (ev_en, ev_id), clear = _evidence(pvals[k], alpha)
        ci_en, ci_id = _ci(ci[k, 0], ci[k, 1], level)
        mean_eff = float(b * p_in.mean())
        prob_eff = float(b / sigma * dens.mean())
        step_en = "going from 0 to 1" if _dummy(X, k) else "each one-unit increase"
        step_id = "berubah dari 0 ke 1" if _dummy(X, k) else "setiap kenaikan satu unit"
        dir_en = "higher" if b >= 0 else "lower"
        dir_id = "lebih tinggi" if b >= 0 else "lebih rendah"
        en = (
            f"{name}: {step_en} goes with a hidden (uncensored) {y_name} {_n(abs(b))} {dir_en}{ci_en}. On the "
            f"{y_name} you actually observe, limits included, the average change is {_n(mean_eff)}, and the "
            f"chance of being inside the limits changes by {_n(prob_eff * 100, 1)} percentage points.{ev_en}"
        )
        idn = (
            f"{name}: {step_id} disertai {y_name} tersembunyi (tanpa sensor) {_n(abs(b))} {dir_id}{ci_id}. Pada "
            f"{y_name} yang benar-benar teramati, termasuk nilai di batas, perubahan rata-ratanya {_n(mean_eff)}, "
            f"dan peluang berada di dalam batas berubah {_n(prob_eff * 100, 1)} poin persentase.{ev_id}"
        )
        coefs.append(
            {
                "name": name,
                "estimate": float(b),
                "low": float(ci[k, 0]),
                "high": float(ci[k, 1]),
                "p_value": float(pvals[k]),
                "clear": clear,
                "sentence": (en, idn),
                "effect": mean_eff,
                "effect_name": "average effect on the observed outcome",
                "details": {"effect_on_probability_uncensored": prob_eff},
            }
        )
    kwargs = {"left": inner.left, "right": inner.right}
    fit, _ = pseudo_r2_lines(float(model.llf), _null_llf(inner, Tobit, **kwargs), len(names) - 2, alpha)
    n = inner.endog.size
    parts_en, parts_id = [], []
    if inner.left is not None:
        k_lo = int(inner.is_left.sum())
        parts_en.append(
            f"{k_lo} of {n} rows ({_n(100 * k_lo / n, 0)}%) sit at the lower limit {inner.left:g}"
        )
        parts_id.append(
            f"{k_lo} dari {n} baris ({_n(100 * k_lo / n, 0)}%) berada di batas bawah {inner.left:g}"
        )
    if inner.right is not None:
        k_hi = int(inner.is_right.sum())
        parts_en.append(f"{k_hi} ({_n(100 * k_hi / n, 0)}%) at the upper limit {inner.right:g}")
        parts_id.append(f"{k_hi} ({_n(100 * k_hi / n, 0)}%) di batas atas {inner.right:g}")
    fit.insert(0, ("; ".join(parts_en) + ".", "; ".join(parts_id) + "."))
    fit.append(
        (
            f"The spread of the hidden outcome (sigma) is {_n(sigma)}.",
            f"Sebaran hasil tersembunyi (sigma) adalah {_n(sigma)}.",
        )
    )
    limits = " and ".join(
        f"{w} limit {v:g}" for w, v in (("a lower", inner.left), ("an upper", inner.right)) if v is not None
    )
    limits_id = " dan ".join(
        f"batas {w} {v:g}" for w, v in (("bawah", inner.left), ("atas", inner.right)) if v is not None
    )
    return {
        "name": ("Tobit model (censored regression)", "Model Tobit (regresi tersensor)"),
        "about": (
            f"Models an outcome that piles up at {limits}. It assumes a hidden outcome that can go past the "
            "limit; we only see the limit for those rows.",
            f"Memodelkan hasil yang menumpuk di {limits_id}. Model ini mengasumsikan hasil tersembunyi yang bisa "
            "melewati batas; untuk baris itu kita hanya melihat nilai batasnya.",
        ),
        "reading": (
            "Each coefficient is the effect on the hidden outcome. The effect on what you observe is smaller, "
            "because some rows stay at the limit; both are shown. The model leans on a bell-shaped hidden "
            "outcome with equal spread, which the checks below test.",
            "Setiap koefisien adalah efek pada hasil tersembunyi. Efek pada yang teramati lebih kecil, karena "
            "sebagian baris tetap di batas; keduanya ditampilkan. Model ini bergantung pada hasil tersembunyi "
            "yang berbentuk lonceng dengan sebaran sama, yang diuji pemeriksaan di bawah.",
        ),
        "fit": fit,
        "coefficients": coefs,
        "notes": [],
        "details": {"sigma": sigma, "left": inner.left, "right": inner.right},
    }


def read_truncated(model, alpha: float) -> dict[str, Any]:
    """The plain-language reading of a truncated regression, in both languages."""
    from ._fitting import pseudo_r2_lines

    inner = model.model
    names = list(inner.exog_names)
    params = np.asarray(model.params, dtype=float)
    pvals = np.asarray(model.pvalues, dtype=float)
    ci = np.asarray(model.conf_int(alpha=alpha), dtype=float)
    level = int(round((1 - alpha) * 100))
    X = np.asarray(inner.exog, dtype=float)
    beta, sigma = params[:-1], float(np.exp(params[-1]))
    xb = X @ beta
    lo, hi = inner._bounds(xb, sigma)
    P = special.ndtr(hi) - special.ndtr(lo)
    phi_lo = np.where(np.isfinite(lo), stats.norm.pdf(lo), 0.0)
    phi_hi = np.where(np.isfinite(hi), stats.norm.pdf(hi), 0.0)
    lo_phi = np.where(np.isfinite(lo), np.nan_to_num(lo) * phi_lo, 0.0)
    hi_phi = np.where(np.isfinite(hi), np.nan_to_num(hi) * phi_hi, 0.0)
    scale = 1 + (lo_phi - hi_phi) / P - ((phi_lo - phi_hi) / P) ** 2
    y_name = str(inner.endog_names)
    coefs = []
    for k, name in enumerate(names[:-1]):
        if name in _CONST:
            continue
        b = beta[k]
        (ev_en, ev_id), clear = _evidence(pvals[k], alpha)
        ci_en, ci_id = _ci(ci[k, 0], ci[k, 1], level)
        eff = float(b * scale.mean())
        dir_en = "higher" if b >= 0 else "lower"
        dir_id = "lebih tinggi" if b >= 0 else "lebih rendah"
        coefs.append(
            {
                "name": name,
                "estimate": float(b),
                "low": float(ci[k, 0]),
                "high": float(ci[k, 1]),
                "p_value": float(pvals[k]),
                "clear": clear,
                "sentence": (
                    f"{name}: in the whole population, before the cut, each one-unit increase goes with {y_name} "
                    f"{_n(abs(b))} {dir_en}{ci_en}. Among the kind of rows you can see, the average change is "
                    f"{_n(eff)}.{ev_en}",
                    f"{name}: pada seluruh populasi, sebelum dipotong, setiap kenaikan satu unit disertai {y_name} "
                    f"{_n(abs(b))} {dir_id}{ci_id}. Di antara baris yang bisa terlihat, perubahan rata-ratanya "
                    f"{_n(eff)}.{ev_id}",
                ),
                "effect": eff,
                "effect_name": "average effect within the truncated range",
                "details": {},
            }
        )
    kwargs = {"left": inner.left, "right": inner.right}
    fit, _ = pseudo_r2_lines(
        float(model.llf), _null_llf(inner, TruncatedRegression, **kwargs), len(names) - 2, alpha
    )
    fit.append(
        (
            f"The spread of the outcome in the whole population (sigma) is {_n(sigma)}.",
            f"Sebaran hasil pada seluruh populasi (sigma) adalah {_n(sigma)}.",
        )
    )
    return {
        "name": ("Truncated regression", "Regresi terpotong (truncated)"),
        "about": (
            "Models an outcome whose rows beyond a limit were never collected. It corrects for the missing part, "
            "so the coefficients describe the whole population, not only the rows you have.",
            "Memodelkan hasil yang barisnya di luar batas tidak pernah dikumpulkan. Model ini mengoreksi bagian "
            "yang hilang, sehingga koefisien menggambarkan seluruh populasi, bukan hanya baris yang Anda punya.",
        ),
        "reading": (
            "Each coefficient is the effect in the whole population. Within the range you can see, effects are "
            "smaller; both are shown. The correction relies on a bell-shaped outcome.",
            "Setiap koefisien adalah efek pada seluruh populasi. Di dalam rentang yang terlihat, efeknya lebih "
            "kecil; keduanya ditampilkan. Koreksinya bergantung pada hasil berbentuk lonceng.",
        ),
        "fit": fit,
        "coefficients": coefs,
        "notes": [],
        "details": {"sigma": sigma},
    }


def read_heckman(model, alpha: float) -> dict[str, Any]:
    """The plain-language reading of a Heckman selection model, in both languages."""
    inner = _heckman_parts(model)
    names = list(model.params.index)
    params = np.asarray(model.params, dtype=float)
    pvals = np.asarray(model.pvalues, dtype=float)
    ci = np.asarray(model.conf_int(alpha=alpha), dtype=float)
    level = int(round((1 - alpha) * 100))
    two_step = getattr(model, "method", "") == "two-step"
    if two_step:
        sigma, rho = model.sigma, model.rho
    else:
        sr = heckman_sigma_rho(model)
        sigma, rho = sr["sigma"], sr["rho"]
    zg = inner.Z @ params[: inner.kz]
    dens = stats.norm.pdf(zg)
    y_name = getattr(inner, "formula", "y ~").split("~")[0].strip()
    s_name = getattr(inner, "selection_formula", "selected ~").split("~")[0].strip()
    coefs = []
    for k in range(inner.kz + inner.kx):
        full = names[k]
        part, _, name = full.partition(": ")
        if name in _CONST:
            continue
        b = params[k]
        (ev_en, ev_id), clear = _evidence(pvals[k], alpha)
        ci_en, ci_id = _ci(ci[k, 0], ci[k, 1], level)
        if part == "select":
            ame = float(b * dens.mean())
            more_en = "more" if b >= 0 else "less"
            more_id = "lebih" if b >= 0 else "kurang"
            en = (
                f"{full}: each one-unit increase makes being selected ({s_name} = 1) about "
                f"{_n(abs(ame) * 100, 1)} percentage points {more_en} likely on average (probit coefficient "
                f"{_n(b)}).{ev_en}"
            )
            idn = (
                f"{full}: setiap kenaikan satu unit membuat terpilih ({s_name} = 1) sekitar {_n(abs(ame) * 100, 1)} "
                f"poin persentase {more_id} mungkin secara rata-rata (koefisien probit {_n(b)}).{ev_id}"
            )
            effect, effect_name = ame, "average marginal effect on selection"
        else:
            dir_en = "higher" if b >= 0 else "lower"
            dir_id = "lebih tinggi" if b >= 0 else "lebih rendah"
            en = (
                f"{full}: each one-unit increase goes with {y_name} {_n(abs(b))} {dir_en} for anyone in the "
                f"population, selected or not, once selection is allowed for{ci_en}.{ev_en}"
            )
            idn = (
                f"{full}: setiap kenaikan satu unit disertai {y_name} {_n(abs(b))} {dir_id} untuk siapa pun di "
                f"populasi, terpilih atau tidak, setelah seleksi diperhitungkan{ci_id}.{ev_id}"
            )
            effect, effect_name = None, ""
        coefs.append(
            {
                "name": full,
                "estimate": float(b),
                "low": float(ci[k, 0]),
                "high": float(ci[k, 1]),
                "p_value": float(pvals[k]),
                "clear": clear,
                "sentence": (en, idn),
                "effect": effect,
                "effect_name": effect_name,
                "details": {"equation": part},
            }
        )
    n, n1 = int(inner.s.size), int(inner.s.sum())
    fit = [
        (
            f"{n1} of {n} rows are selected and have an observed {y_name}.",
            f"{n1} dari {n} baris terpilih dan memiliki {y_name} yang teramati.",
        ),
        (
            f"rho, the link between the unseen reasons for selection and for the outcome, is {_n(rho)}; sigma, "
            f"the spread of the outcome, is {_n(sigma)}.",
            f"rho, kaitan antara alasan tak teramati untuk seleksi dan untuk hasil, adalah {_n(rho)}; sigma, sebaran "
            f"hasil, adalah {_n(sigma)}.",
        ),
    ]
    if two_step:
        lam = float(model.params["lambda"])
        fit.append(
            (
                f"The coefficient on the inverse Mills ratio (lambda = rho x sigma) is {_n(lam)}; its standard "
                "error is corrected for the first step.",
                f"Koefisien inverse Mills ratio (lambda = rho x sigma) adalah {_n(lam)}; standard error-nya sudah "
                "dikoreksi untuk tahap pertama.",
            )
        )
    else:
        fit.append(
            (
                f"The AIC is {_n(model.aic)} (log-likelihood {_n(model.llf)}). When you compare models of the same data, the one with the lower AIC fits better.",
                f"AIC-nya {_n(model.aic)} (log-likelihood {_n(model.llf)}). Saat membandingkan model untuk data yang sama, model dengan AIC lebih kecil lebih cocok.",
            )
        )
    method = (
        ("two-step Heckit", "Heckit dua tahap") if two_step else ("maximum likelihood", "maximum likelihood")
    )
    return {
        "name": (
            f"Heckman sample selection model ({method[0]})",
            f"Model seleksi sampel Heckman ({method[1]})",
        ),
        "about": (
            f"Models {y_name}, which is seen only for rows that are selected ({s_name} = 1), together with the "
            "selection itself. If the same unseen things drive both, a plain regression on the selected rows "
            "would be biased; this model corrects for that.",
            f"Memodelkan {y_name}, yang hanya terlihat untuk baris yang terpilih ({s_name} = 1), bersama dengan "
            "seleksinya. Jika hal tak teramati yang sama mendorong keduanya, regresi biasa pada baris terpilih akan "
            "bias; model ini mengoreksinya.",
        ),
        "reading": (
            "Outcome coefficients read like ordinary regression coefficients for the whole population. Selection "
            "coefficients say who is more likely to be seen. rho says how strongly the two are linked; the checks "
            "below test it and whether the model is identified by data.",
            "Koefisien hasil dibaca seperti koefisien regresi biasa untuk seluruh populasi. Koefisien seleksi "
            "menunjukkan siapa yang lebih mungkin terlihat. rho menunjukkan seberapa kuat keduanya terkait; "
            "pemeriksaan di bawah mengujinya dan menguji apakah model teridentifikasi oleh data.",
        ),
        "fit": fit,
        "coefficients": coefs,
        "notes": [],
        "details": {"rho": rho, "sigma": sigma, "selected": n1},
    }


def _checks_tobit(model, alpha, results, notes, run) -> None:
    inner = _tobit_parts(model)
    if inner.left is not None and inner.right is not None:
        notes.append(
            (
                "The conditional moment tests are written for one limit; this model has two, so they were not run.",
                "Uji momen bersyarat ditulis untuk satu batas; model ini punya dua, jadi uji tidak dijalankan.",
            )
        )
        return
    run(results, notes, "Tobit normality test", tobit_normality, model, alpha=alpha)
    run(results, notes, "Tobit heteroskedasticity test", tobit_heteroskedasticity, model, alpha=alpha)
    run(results, notes, "Tobit RESET test", tobit_reset, model, alpha=alpha)


def _checks_truncated(model, alpha, results, notes, run) -> None:
    notes.append(
        (
            "Truncated regression relies on a bell-shaped outcome with equal spread. plainmetrics has no formal "
            "test for that yet; plot the residuals and compare with an OLS fit as a robustness check.",
            "Regresi terpotong bergantung pada hasil berbentuk lonceng dengan sebaran sama. plainmetrics belum "
            "punya uji formal untuk itu; buat plot residual dan bandingkan dengan OLS sebagai uji ketahanan.",
        )
    )


def _checks_heckman(model, alpha, results, notes, run) -> None:
    run(results, notes, "Selection bias test", selection_test, model, alpha=alpha)
    run(results, notes, "Identification check", heckman_identification, model)
