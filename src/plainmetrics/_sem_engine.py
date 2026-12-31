"""The numbers behind :mod:`plainmetrics.sem`: model matrices, ML estimation and fit measures.

The model is held in RAM form (McArdle & McDonald, 1984): every variable, observed or latent,
has a row in ``A`` (directed paths, ``A[i, j]`` is the effect of ``j`` on ``i``) and in the
symmetric ``S`` (variances and covariances). With ``B = (I - A)^-1`` the implied covariance of
the observed variables is ``Sigma = F B S B' F'``. The rules for which parameters are free by
default follow lavaan 0.6 (``cfa()`` and ``sem()``): the first loading of each factor is fixed to
1 (or every factor variance to 1 with ``std_lv=True``), every residual variance is free,
exogenous factors covary, dependent variables that predict nothing covary, and observed
predictors keep their sample (co)variances (``fixed.x``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import linalg, optimize, stats

from ._sem_syntax import Definition, ModelSyntaxError, ParsedModel


@dataclass
class Param:
    lhs: str
    op: str
    rhs: str
    free: int  # index into theta, or -1 when fixed
    value: float  # fixed value (or start value when free)
    label: str = ""
    user: bool = True
    exo: bool = False  # a fixed.x (co)variance of observed predictors


@dataclass
class Spec:
    observed: list[str]
    latent: list[str]
    params: list[Param]
    definitions: list[Definition]
    ov_x: list[str]
    indicators: dict[str, list[str]]
    n_free: int
    std_lv: bool
    labels: dict[str, int] = field(default_factory=dict)  # label -> index in params (first)

    @property
    def names(self) -> list[str]:
        return self.observed + self.latent

    def index(self, name: str) -> int:
        return self.names.index(name)


def _pair(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a <= b else (b, a)


def build_spec(
    parsed: ParsedModel,
    columns: list[str],
    *,
    std_lv: bool,
    orthogonal: bool,
    auto_cov_y: bool,
) -> Spec:
    """Turn parsed statements into a full parameter table with lavaan's defaults."""
    latent: list[str] = []
    for st in parsed.statements:
        if st.op == "=~" and st.lhs not in latent:
            latent.append(st.lhs)
    order: list[str] = []
    for st in parsed.statements:
        for name in [st.lhs, *(t.var for t in st.terms)]:
            if name not in order:
                order.append(name)
    observed = [v for v in order if v not in latent]
    missing = [v for v in observed if v not in columns]
    if missing:
        shown = ", ".join(map(str, columns[:40])) + (" ..." if len(columns) > 40 else "")
        raise KeyError(
            f"The data has no column(s) {', '.join(map(repr, missing))}, which the model uses as observed "
            f"variables. Columns in the data: {shown}. Check the spelling (names are case-sensitive), or "
            "write a latent variable with =~ before you use it."
        )
    indicators: dict[str, list[str]] = {f: [] for f in latent}
    reg_lhs: list[str] = []
    reg_rhs: list[str] = []
    for st in parsed.statements:
        if st.op == "=~":
            for t in st.terms:
                if t.var == st.lhs:
                    raise ModelSyntaxError(f"Line {st.line}: {st.lhs!r} cannot be an indicator of itself.")
                indicators[st.lhs].append(t.var)
        elif st.op == "~":
            if st.lhs not in reg_lhs:
                reg_lhs.append(st.lhs)
            for t in st.terms:
                if t.var == st.lhs:
                    raise ModelSyntaxError(f"Line {st.line}: {st.lhs!r} cannot be regressed on itself.")
                if t.var not in reg_rhs:
                    reg_rhs.append(t.var)
    all_ind = {v for vs in indicators.values() for v in vs}
    for f, vs in indicators.items():
        dup = {v for v in vs if vs.count(v) > 1}
        if dup:
            raise ModelSyntaxError(f"{sorted(dup)} listed twice as indicators of {f!r}.")
    ov_x = [v for v in observed if v in reg_rhs and v not in reg_lhs and v not in all_ind]
    lv_x = [f for f in latent if f not in reg_lhs and f not in all_ind]
    lv_y = [f for f in latent if f in reg_lhs and f not in reg_rhs]
    ov_y = [v for v in observed if v in reg_lhs and v not in reg_rhs and v not in all_ind]

    params: list[Param] = []
    seen: dict[tuple[str, str, str], int] = {}

    def key(lhs: str, op: str, rhs: str) -> tuple[str, str, str]:
        if op == "~~":
            a, b = _pair(lhs, rhs)
            return (a, op, b)
        return (lhs, op, rhs)

    # user statements
    first: dict[str, bool] = {}
    for st in parsed.statements:
        for t in st.terms:
            k = key(st.lhs, st.op, t.var)
            if k in seen:
                raise ModelSyntaxError(
                    f"Line {st.line}: {st.lhs} {st.op} {t.var} is specified twice. Keep only one of them."
                )
            if st.op == "~~" and (st.lhs in latent) != (t.var in latent):
                raise ModelSyntaxError(
                    f"Line {st.line}: a covariance between the latent variable and the observed variable in "
                    f"{st.lhs} ~~ {t.var} is not supported. Covariances are between two latent or two "
                    "observed variables."
                )
            free = t.fixed is None
            value = t.fixed if t.fixed is not None else np.nan
            if st.op == "=~" and not first.get(st.lhs):
                first[st.lhs] = True
                if not std_lv and t.fixed is None and not t.free_forced:
                    free, value = False, 1.0
            seen[k] = len(params)
            params.append(
                Param(st.lhs, st.op, t.var, 0 if free else -1, float(value), label=t.label or "", user=True)
            )

    def add(lhs: str, op: str, rhs: str, free: bool, value: float = np.nan, exo: bool = False) -> None:
        k = key(lhs, op, rhs)
        if k in seen:
            return
        seen[k] = len(params)
        params.append(Param(lhs, op, rhs, 0 if free else -1, value, user=False, exo=exo))

    # variances
    for v in observed:
        if v in ov_x:
            continue
        add(v, "~~", v, True)
    for f in latent:
        add(f, "~~", f, not std_lv, 1.0 if std_lv else np.nan)
    # covariances among exogenous latent variables
    for i, a in enumerate(lv_x):
        for b in lv_x[i + 1 :]:
            add(a, "~~", b, not orthogonal, 0.0 if orthogonal else np.nan)
    if auto_cov_y:
        for group in (lv_y, ov_y):
            for i, a in enumerate(group):
                for b in group[i + 1 :]:
                    add(a, "~~", b, True)
    # fixed.x: the observed predictors keep their sample (co)variances
    for i, a in enumerate(ov_x):
        for b in ov_x[i:]:
            add(a, "~~", b, False, np.nan, exo=True)
    # a latent variable with no indicators
    for f in latent:
        if not indicators[f]:
            raise ModelSyntaxError(f"The latent variable {f!r} has no indicators.")  # pragma: no cover

    # number the free parameters; equal labels share one number
    n_free = 0
    labels: dict[str, int] = {}
    label_index: dict[str, int] = {}
    for i, p in enumerate(params):
        if p.label:
            if p.label in labels and params[labels[p.label]].free >= 0 and p.free >= 0:
                p.free = params[labels[p.label]].free
                continue
            labels.setdefault(p.label, i)
        if p.free >= 0:
            p.free = n_free
            if p.label:
                label_index[p.label] = n_free
            n_free += 1
    names = observed + latent
    for d in parsed.definitions:
        for nm in d.names:
            if nm not in labels and nm not in (dd.name for dd in parsed.definitions):
                raise ModelSyntaxError(
                    f"Line {d.line}: the defined parameter {d.name!r} uses {nm!r}, which is not a label. "
                    "Give the parameter a label first, like dem60 ~ a*ind60, then write ind := a*b."
                )
        if d.name in labels or d.name in names:
            raise ModelSyntaxError(f"Line {d.line}: the name {d.name!r} is already used in the model.")
    return Spec(
        observed=observed,
        latent=latent,
        params=params,
        definitions=list(parsed.definitions),
        ov_x=ov_x,
        indicators=indicators,
        n_free=n_free,
        std_lv=std_lv,
        labels=labels,
    )


# ---------------------------------------------------------------------------------------------------
# Matrices
# ---------------------------------------------------------------------------------------------------


@dataclass
class Matrices:
    A: np.ndarray
    S: np.ndarray
    B: np.ndarray
    C: np.ndarray  # covariance of all variables
    Sigma: np.ndarray


class Model:
    """A specified model tied to its sample covariance matrix."""

    def __init__(self, spec: Spec, sample_cov: np.ndarray) -> None:
        self.spec = spec
        self.p = len(spec.observed)
        self.m = len(spec.names)
        self.cov = sample_cov
        idx = {n: i for i, n in enumerate(spec.names)}
        self.entries: list[tuple[str, int, int, int, float]] = []  # (matrix, row, col, free, value)
        for par in spec.params:
            if par.op == "=~":
                mat, r, c = "A", idx[par.rhs], idx[par.lhs]
            elif par.op == "~":
                mat, r, c = "A", idx[par.lhs], idx[par.rhs]
            else:
                mat, r, c = "S", idx[par.lhs], idx[par.rhs]
                if par.exo:
                    par.value = float(sample_cov[r, c])
            self.entries.append((mat, r, c, par.free, par.value))

    def matrices(self, theta: np.ndarray) -> Matrices:
        A = np.zeros((self.m, self.m))
        S = np.zeros((self.m, self.m))
        for mat, r, c, free, value in self.entries:
            v = theta[free] if free >= 0 else value
            if mat == "A":
                A[r, c] = v
            else:
                S[r, c] = v
                S[c, r] = v
        B = np.linalg.inv(np.eye(self.m) - A)
        C = B @ S @ B.T
        return Matrices(A=A, S=S, B=B, C=C, Sigma=C[: self.p, : self.p].copy())

    def theta_values(self, theta: np.ndarray) -> list[float]:
        return [theta[f] if f >= 0 else v for _, _, _, f, v in self.entries]

    def dsigma(self, mats: Matrices) -> np.ndarray:
        """Derivatives of Sigma with respect to each free parameter, shape (q, p, p)."""
        p = self.p
        P = mats.B[:p, :]  # F B
        G = mats.C[:p, :]  # F B S B'
        out = np.zeros((self.spec.n_free, p, p))
        for mat, r, c, free, _ in self.entries:
            if free < 0:
                continue
            if mat == "A":
                d = np.outer(P[:, r], G[:, c])
                out[free] += d + d.T
            elif r == c:
                out[free] += np.outer(P[:, r], P[:, r])
            else:
                d = np.outer(P[:, r], P[:, c])
                out[free] += d + d.T
        return out

    def dsigma_entry(self, mats: Matrices, mat: str, r: int, c: int) -> np.ndarray:
        p = self.p
        P = mats.B[:p, :]
        G = mats.C[:p, :]
        if mat == "A":
            d = np.outer(P[:, r], G[:, c])
            return d + d.T
        if r == c:
            return np.outer(P[:, r], P[:, r])
        d = np.outer(P[:, r], P[:, c])
        return d + d.T


def f_ml(sigma: np.ndarray, cov: np.ndarray) -> float:
    """The ML discrepancy log|Sigma| + tr(S Sigma^-1) - log|S| - p (inf when Sigma is not positive definite)."""
    try:
        chol = linalg.cho_factor(sigma, lower=True)
    except linalg.LinAlgError:
        return np.inf
    logdet = 2.0 * np.sum(np.log(np.diag(chol[0])))
    tr = float(np.trace(linalg.cho_solve(chol, cov)))
    _, logdet_s = np.linalg.slogdet(cov)
    return float(logdet + tr - logdet_s - sigma.shape[0])


def information(model: Model, mats: Matrices) -> tuple[np.ndarray, np.ndarray]:
    """Expected information per observation for the free parameters, and the derivatives of Sigma."""
    inv = np.linalg.inv(mats.Sigma)
    d = model.dsigma(mats)
    M = np.einsum("ij,kjl->kil", inv, d)
    info = 0.5 * np.einsum("kij,lji->kl", M, M)
    return info, d


def gradient(mats: Matrices, d: np.ndarray, cov: np.ndarray) -> np.ndarray:
    inv = np.linalg.inv(mats.Sigma)
    W = inv - inv @ cov @ inv
    return np.einsum("ij,kji->k", W, d)


def start_values(model: Model) -> np.ndarray:
    """Simple, robust start values (the optimiser does the rest)."""
    spec = model.spec
    cov = model.cov
    names = spec.names
    theta = np.zeros(spec.n_free)
    got = np.zeros(spec.n_free, dtype=bool)
    # crude variance guess per variable
    obs_var = {v: float(cov[i, i]) for i, v in enumerate(spec.observed)}

    def latent_var(f: str, depth: int = 0) -> float:
        ind = spec.indicators.get(f, [])
        if not ind or depth > 5:
            return 1.0
        first = ind[0]
        base = obs_var[first] if first in obs_var else latent_var(first, depth + 1)
        return 0.5 * base if not spec.std_lv else 1.0

    for par, (_mat, r, c, free, _value) in zip(spec.params, model.entries, strict=True):
        if free < 0 or got[free]:
            continue
        got[free] = True
        if par.op == "=~":
            ind = spec.indicators[par.lhs]
            first = ind[0]
            v = par.rhs
            if v in obs_var and first in obs_var and not spec.std_lv:
                fi, vi = spec.observed.index(first), spec.observed.index(v)
                psi = latent_var(par.lhs)
                theta[free] = cov[vi, fi] / psi if psi > 0 else 1.0
                if not np.isfinite(theta[free]) or abs(theta[free]) > 10:
                    theta[free] = 1.0
            elif v in obs_var and spec.std_lv:
                vi = spec.observed.index(v)
                theta[free] = np.sqrt(0.5 * cov[vi, vi])
            else:
                theta[free] = 1.0
        elif par.op == "~":
            theta[free] = 0.0
        elif r == c:
            n = names[r]
            theta[free] = 0.5 * obs_var[n] if n in obs_var else 0.05
            if n in spec.latent:
                theta[free] = latent_var(n) if not spec.std_lv else 1.0
        else:
            theta[free] = 0.0
    return theta


@dataclass
class Estimate:
    theta: np.ndarray
    fmin: float  # F_ML (lavaan's fmin is half of this)
    converged: bool
    iterations: int
    message: str
    info: np.ndarray
    mats: Matrices


def estimate(model: Model, start: np.ndarray | None = None, max_iter: int = 500) -> Estimate:
    """Minimise F_ML by Fisher scoring with step halving, polished by BFGS if needed."""
    cov = model.cov
    theta = start_values(model) if start is None else start.copy()
    q = model.spec.n_free
    if q == 0:
        mats = model.matrices(theta)
        return Estimate(theta, f_ml(mats.Sigma, cov), True, 0, "no free parameters", np.zeros((0, 0)), mats)
    mats = model.matrices(theta)
    f = f_ml(mats.Sigma, cov)
    if not np.isfinite(f):
        # start from a diagonal-dominant guess
        for mat, r, c, free, _ in model.entries:
            if free >= 0 and mat == "S" and r == c:
                theta[free] = max(theta[free], 1.0)
        mats = model.matrices(theta)
        f = f_ml(mats.Sigma, cov)
    converged = False
    it = 0
    message = ""
    for it in range(1, max_iter + 1):  # noqa: B007 - used after the loop
        info, d = information(model, mats)
        g = gradient(mats, d, cov)
        if np.max(np.abs(g)) < 1e-9:
            converged = True
            break
        try:
            step = -0.5 * np.linalg.solve(info + 1e-12 * np.eye(q), g)
        except np.linalg.LinAlgError:
            step = -0.5 * np.linalg.lstsq(info, g, rcond=None)[0]
        t = 1.0
        improved = False
        for _ in range(30):
            cand = theta + t * step
            try:
                m2 = model.matrices(cand)
            except np.linalg.LinAlgError:
                t /= 2
                continue
            f2 = f_ml(m2.Sigma, cov)
            if np.isfinite(f2) and f2 <= f + 1e-12:
                theta, mats, f = cand, m2, f2
                improved = True
                break
            t /= 2
        if not improved:
            message = "step halving failed"
            break
    if not converged:

        def fun(th: np.ndarray) -> tuple[float, np.ndarray]:
            try:
                mm = model.matrices(th)
            except np.linalg.LinAlgError:
                return 1e10, np.zeros(q)
            val = f_ml(mm.Sigma, cov)
            if not np.isfinite(val):
                return 1e10, np.zeros(q)
            _, dd = information(model, mm)
            return val, gradient(mm, dd, cov)

        res = optimize.minimize(fun, theta, jac=True, method="BFGS", options={"gtol": 1e-10, "maxiter": 5000})
        theta = res.x
        mats = model.matrices(theta)
        f = f_ml(mats.Sigma, cov)
        info, d = information(model, mats)
        g = gradient(mats, d, cov)
        converged = bool(np.isfinite(f) and np.max(np.abs(g)) < 1e-5)
        message = message + "; " + str(res.message) if message else str(res.message)
        it += int(res.nit)
    info, _ = information(model, mats)
    return Estimate(theta, f, converged, it, message or "converged", info, mats)


# ---------------------------------------------------------------------------------------------------
# Standardising
# ---------------------------------------------------------------------------------------------------


def standardize(model: Model, theta: np.ndarray, kind: str) -> np.ndarray:
    """Standardised value of every row of the parameter table, as lavaan.

    ``kind`` is "std.lv" (latent variables only), "std.all" (every variable) or "std.nox" (every
    variable except the observed predictors kept fixed, ``fixed.x``).
    """
    mats = model.matrices(theta)
    sd = np.sqrt(np.clip(np.diag(mats.C), 0, None))
    p = model.p
    scale = sd.copy()
    ox = [model.spec.observed.index(v) for v in model.spec.ov_x]
    if kind == "std.lv":
        scale[:p] = 1.0
    elif kind == "std.nox":
        scale[ox] = 1.0
    vals = model.theta_values(theta)
    out = np.empty(len(vals))
    for i, ((mat, r, c, _f, _), v) in enumerate(zip(model.entries, vals, strict=True)):
        if mat == "A":
            out[i] = v * scale[c] / scale[r] if scale[r] > 0 else np.nan
        elif r == c:
            out[i] = v / scale[r] ** 2 if scale[r] > 0 else np.nan
        else:
            if (kind == "std.lv" and r < p) or (kind == "std.nox" and r in ox and c in ox):
                out[i] = v
            else:
                vr, vc = mats.S[r, r], mats.S[c, c]
                out[i] = v / np.sqrt(vr * vc) if vr > 0 and vc > 0 else np.nan
    return out


def numerical_jacobian(fun: Any, theta: np.ndarray, h: float = 1e-6) -> np.ndarray:
    """Central-difference Jacobian of a vector function of theta."""
    f0 = np.asarray(fun(theta), dtype=float)
    J = np.zeros((f0.size, theta.size))
    for k in range(theta.size):
        step = h * max(1.0, abs(theta[k]))
        tp = theta.copy()
        tm = theta.copy()
        tp[k] += step
        tm[k] -= step
        J[:, k] = (np.asarray(fun(tp), dtype=float) - np.asarray(fun(tm), dtype=float)) / (2 * step)
    return J


# ---------------------------------------------------------------------------------------------------
# Fit measures
# ---------------------------------------------------------------------------------------------------


def ncx2_cdf(x: float, df: float, nc: float) -> float:
    """Non-central chi-square CDF that never raises.

    Older SciPy (before 1.16) can overflow for very large non-centrality or chi-square values; there the
    normal approximation (mean df + nc, variance 2 (df + 2 nc)) is used, which is exact enough for the
    values involved (all close to 0 or 1).
    """
    if nc <= 0:
        return float(stats.chi2.cdf(x, df))
    try:
        with np.errstate(all="ignore"):
            val = float(stats.ncx2.cdf(x, df, nc))
        if np.isfinite(val):
            return min(max(val, 0.0), 1.0)
    except (OverflowError, FloatingPointError, ValueError):
        pass
    return float(stats.norm.cdf((x - df - nc) / np.sqrt(2 * (df + 2 * nc))))


def ncx2_sf(x: float, df: float, nc: float) -> float:
    """Upper tail of the non-central chi-square, as :func:`ncx2_cdf`."""
    if nc <= 0:
        return float(stats.chi2.sf(x, df))
    try:
        with np.errstate(all="ignore"):
            val = float(stats.ncx2.sf(x, df, nc))
        if np.isfinite(val):
            return min(max(val, 0.0), 1.0)
    except (OverflowError, FloatingPointError, ValueError):
        pass
    return float(stats.norm.sf((x - df - nc) / np.sqrt(2 * (df + 2 * nc))))


def _ncp_bound(chisq: float, df: float, target: float) -> float:
    """Non-centrality lambda with P(X2 <= chisq | df, lambda) = target (0 if none)."""

    def g(lam: float) -> float:
        return ncx2_cdf(chisq, df, lam) - target

    if g(0.0) < 0:
        return 0.0
    hi = max(chisq, 1.0)
    while g(hi) > 0:
        hi *= 2
        if hi > 1e8:  # pragma: no cover - absurd chi-squares only
            return np.nan
    return float(optimize.brentq(g, 0.0, hi, xtol=1e-12))


def baseline_fmin(cov: np.ndarray, ov_x_idx: list[int]) -> float:
    """F_ML of lavaan's independence model (observed predictors keep their covariances)."""
    p = cov.shape[0]
    sig = np.diag(np.diag(cov))
    for i in ov_x_idx:
        for j in ov_x_idx:
            sig[i, j] = cov[i, j]
    del p
    return f_ml(sig, cov)


def fit_measures(
    chisq: float,
    df: int,
    n: int,
    npar: int,
    base_chisq: float,
    base_df: int,
    cov: np.ndarray,
    sigma: np.ndarray,
    ndat: int,
    logl: float,
    logl_h1: float,
    ov_x_idx: list[int] | None = None,
) -> dict[str, float]:
    out: dict[str, float] = {}
    out["npar"] = float(npar)
    out["fmin"] = chisq / (2 * n)
    out["chisq"] = chisq
    out["df"] = float(df)
    out["pvalue"] = float(stats.chi2.sf(chisq, df)) if df > 0 else np.nan
    out["baseline.chisq"] = base_chisq
    out["baseline.df"] = float(base_df)
    out["baseline.pvalue"] = float(stats.chi2.sf(base_chisq, base_df)) if base_df > 0 else np.nan
    d_m = max(chisq - df, 0.0)
    d_b = max(base_chisq - base_df, 0.0)
    denom = max(d_m, d_b)
    out["cfi"] = 1.0 - d_m / denom if denom > 0 else 1.0
    if df > 0 and base_df > 0:
        tb = base_chisq / base_df
        tm = chisq / df
        out["tli"] = (tb - tm) / (tb - 1.0) if tb != 1 else np.nan
        out["rfi"] = (tb - tm) / tb if tb != 0 else np.nan
        out["pnfi"] = (df / base_df) * (base_chisq - chisq) / base_chisq
    else:
        out["tli"] = 1.0 if df == 0 else np.nan
        out["rfi"] = np.nan
        out["pnfi"] = np.nan
    out["nnfi"] = out["tli"]
    out["nfi"] = (base_chisq - chisq) / base_chisq if base_chisq > 0 else np.nan
    out["ifi"] = (base_chisq - chisq) / (base_chisq - df) if base_chisq != df else np.nan
    out["rni"] = 1.0 - (chisq - df) / (base_chisq - base_df) if base_chisq != base_df else np.nan
    out["logl"] = logl
    out["unrestricted.logl"] = logl_h1
    out["aic"] = -2 * logl + 2 * npar
    out["bic"] = -2 * logl + np.log(n) * npar
    out["ntotal"] = float(n)
    out["bic2"] = -2 * logl + np.log((n + 2) / 24) * npar
    if df > 0:
        out["rmsea"] = float(np.sqrt(max((chisq - df) / (n * df), 0.0)))
        out["rmsea.ci.lower"], out["rmsea.ci.upper"] = _rmsea_ci(chisq, df, n)
        out["rmsea.pvalue"] = float(ncx2_sf(chisq, df, n * df * 0.05**2))
        out["rmsea.notclose.pvalue"] = float(ncx2_cdf(chisq, df, n * df * 0.08**2))
    else:
        out["rmsea"] = 0.0
        out["rmsea.ci.lower"] = 0.0
        out["rmsea.ci.upper"] = 0.0
        out["rmsea.pvalue"] = np.nan
        out["rmsea.notclose.pvalue"] = np.nan
    p = cov.shape[0]
    low = np.tril_indices(p)
    off = np.tril_indices(p, -1)
    res = cov - sigma
    out["rmr"] = float(np.sqrt(np.mean(res[low] ** 2)))
    out["rmr_nomean"] = out["rmr"]
    sd = np.sqrt(np.diag(cov))
    std_res = res / np.outer(sd, sd)
    out["srmr"] = float(np.sqrt(np.mean(std_res[low] ** 2)))
    out["srmr_bentler"] = out["srmr"]
    out["srmr_bentler_nomean"] = out["srmr"]
    sds = np.sqrt(np.diag(sigma))
    cor_res = cov / np.outer(sd, sd) - sigma / np.outer(sds, sds)
    out["crmr"] = float(np.sqrt(np.mean(cor_res[off] ** 2))) if p > 1 else 0.0
    out["crmr_nomean"] = out["crmr"]
    if df > 0:
        out["cn_05"] = float(stats.chi2.ppf(0.95, df) / (chisq / n) + 1) if chisq > 0 else np.inf
        out["cn_01"] = float(stats.chi2.ppf(0.99, df) / (chisq / n) + 1) if chisq > 0 else np.inf
    # GFI with ML weights; like lavaan, the fixed (co)variances of observed predictors are left out
    inv = np.linalg.inv(sigma)
    a = inv @ (cov - sigma)
    s0 = cov.copy()
    for i in ov_x_idx or []:
        for j in ov_x_idx or []:
            s0[i, j] = 0.0
    b = inv @ s0
    out["gfi"] = float(1 - np.trace(a @ a) / np.trace(b @ b))
    out["mfi"] = float(np.exp(-0.5 * (chisq - df) / n))
    out["agfi"] = float(1 - (ndat / df) * (1 - out["gfi"])) if df > 0 else np.nan
    out["pgfi"] = float((df / ndat) * out["gfi"]) if ndat > 0 else np.nan
    out["ecvi"] = float(chisq / n + 2 * npar / n)
    return out


def loglik(sigma: np.ndarray, cov: np.ndarray, n: int) -> float:
    p = cov.shape[0]
    _, logdet = np.linalg.slogdet(sigma)
    tr = float(np.trace(np.linalg.solve(sigma, cov)))
    return float(-n / 2 * (p * np.log(2 * np.pi) + logdet + tr))


# ---------------------------------------------------------------------------------------------------
# Data checks
# ---------------------------------------------------------------------------------------------------


def mardia(x: np.ndarray) -> dict[str, float]:
    """Mardia's multivariate skewness and kurtosis, as psych::mardia (R): covariance with n - 1."""
    n, p = x.shape
    xc = x - x.mean(axis=0)
    s = xc.T @ xc / (n - 1)
    d = xc @ np.linalg.solve(s, xc.T)
    b1p = float(np.sum(d**3) / n**2)
    b2p = float(np.sum(np.diag(d) ** 2) / n)
    df = p * (p + 1) * (p + 2) / 6
    skew = n * b1p / 6
    k = (p + 1) * (n + 1) * (n + 3) / (n * ((n + 1) * (p + 1) - 6))
    small = n * k * b1p / 6
    kurt = (b2p - p * (p + 2)) * np.sqrt(n / (8 * p * (p + 2)))
    return {
        "b1p": b1p,
        "b2p": b2p,
        "skew": float(skew),
        "df": float(df),
        "p_skew": float(stats.chi2.sf(skew, df)),
        "small_skew": float(small),
        "p_small": float(stats.chi2.sf(small, df)),
        "kurtosis": float(kurt),
        "p_kurt": float(2 * stats.norm.sf(abs(kurt))),
        "n": float(n),
        "p": float(p),
    }


def as_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------
# Robust ML (MLR): Huber-White standard errors and the Yuan-Bentler scaled chi-square (Mplus variant)
# ---------------------------------------------------------------------------------------------------


def casewise_scores(xc: np.ndarray, sigma: np.ndarray, dsig: np.ndarray) -> np.ndarray:
    """Per-case derivatives of the normal log-likelihood with respect to each parameter, shape (n, q).

    ``xc`` holds the data centred at the sample means (lavaan's ML without a mean structure).
    """
    inv = np.linalg.inv(sigma)
    y = xc @ inv
    tr = np.einsum("ij,kji->k", inv, dsig)
    quad = np.einsum("ni,kij,nj->nk", y, dsig, y)
    return 0.5 * (quad - tr)


def gradient_entries(
    model: Model, entries: list[tuple[str, int, int, int, float]], theta: np.ndarray
) -> np.ndarray:
    """Gradient of F_ML with respect to the parameters of an (extended) list of matrix entries."""
    q = int(max([e[3] for e in entries] + [-1])) + 1
    m = len(model.spec.names)
    A = np.zeros((m, m))
    S = np.zeros((m, m))
    for mat, r, c, free, value in entries:
        v = theta[free] if free >= 0 else value
        if mat == "A":
            A[r, c] = v
        else:
            S[r, c] = v
            S[c, r] = v
    B = np.linalg.inv(np.eye(m) - A)
    C = B @ S @ B.T
    mats = Matrices(A=A, S=S, B=B, C=C, Sigma=C[: model.p, : model.p].copy())
    d = np.zeros((q, model.p, model.p))
    for mat, r, c, free, _ in entries:
        if free >= 0:
            d[free] += model.dsigma_entry(mats, mat, r, c)
    return gradient(mats, d, model.cov)


def observed_information(
    model: Model, theta: np.ndarray, entries: list[tuple[str, int, int, int, float]] | None = None
) -> np.ndarray:
    """Observed information per case: the Hessian of F_ML / 2 (numerical, from the analytic gradient)."""
    ent = model.entries if entries is None else entries
    q = theta.size
    H = np.zeros((q, q))
    for k in range(q):
        h = 1e-5 * max(1.0, abs(theta[k]))
        tp = theta.copy()
        tm = theta.copy()
        tp[k] += h
        tm[k] -= h
        H[:, k] = (gradient_entries(model, ent, tp) - gradient_entries(model, ent, tm)) / (2 * h)
    return 0.25 * (H + H.T)


def vech_derivatives(p: int, skip: set[int] | None = None) -> np.ndarray:
    """dSigma/dsigma for the free elements of an unrestricted covariance matrix (lower triangle)."""
    skip = skip or set()
    idx = [(i, j) for j in range(p) for i in range(j, p) if not (i in skip and j in skip)]
    out = np.zeros((len(idx), p, p))
    for a, (i, j) in enumerate(idx):
        out[a, i, j] = 1.0
        out[a, j, i] = 1.0
    return out


def h1_trace(xc: np.ndarray, cov: np.ndarray, skip: set[int] | None = None) -> tuple[float, int]:
    """tr(A1^-1 B1) of the unrestricted model (expected information and cross-products at S)."""
    d1 = vech_derivatives(cov.shape[0], skip)
    g = casewise_scores(xc, cov, d1)
    B1 = g.T @ g / xc.shape[0]
    inv = np.linalg.inv(cov)
    M = np.einsum("ij,kjl->kil", inv, d1)
    A1 = 0.5 * np.einsum("kij,lji->kl", M, M)
    return float(np.trace(np.linalg.solve(A1, B1))), d1.shape[0]


def _rmsea_ci(x2: float, df: float, n: int, c_hat: float = 1.0, level: float = 0.90) -> tuple[float, float]:
    """lavaan's lav_fit_rmsea_ci(): interval from the non-central chi-square, times c_hat.

    As in lavaan, both bounds are 0 when df < 1, and the upper bound is 0 when no non-centrality up to
    max(N, 4 * X2) brings the chi-square down to the lower percentile.
    """
    if df < 1:
        return 0.0, 0.0
    lo = _ncp_bound(x2, df, 1 - (1 - level) / 2)
    cap = max(n, 4 * x2)
    if ncx2_cdf(x2, df, cap) > (1 - level) / 2 or stats.chi2.cdf(x2, df) < (1 - level) / 2:
        hi = 0.0
    else:
        hi = _ncp_bound(x2, df, (1 - level) / 2)
    return float(np.sqrt(c_hat * lo / (n * df))), float(np.sqrt(c_hat * hi / (n * df)))


def robust_measures(
    chisq: float,
    df: int,
    base_chisq: float,
    base_df: int,
    c: float,
    cb: float,
    n: int,
    h1: float,
    h0: float,
) -> dict[str, float]:
    """Scaled and robust fit measures for MLR, named and computed as lavaan 0.6 fitMeasures()."""
    out: dict[str, float] = {}
    ts = chisq / c if c > 0 else np.nan
    tbs = base_chisq / cb if cb > 0 else np.nan
    out["chisq.scaled"] = ts
    out["df.scaled"] = float(df)
    out["pvalue.scaled"] = float(stats.chi2.sf(ts, df)) if df > 0 else np.nan
    out["chisq.scaling.factor"] = c
    out["baseline.chisq.scaled"] = tbs
    out["baseline.df.scaled"] = float(base_df)
    out["baseline.pvalue.scaled"] = float(stats.chi2.sf(tbs, base_df)) if base_df > 0 else np.nan
    out["baseline.chisq.scaling.factor"] = cb
    d_m = max(ts - df, 0.0)
    d_b = max(tbs - base_df, 0.0)
    out["cfi.scaled"] = 1 - d_m / max(d_m, d_b) if max(d_m, d_b) > 0 else 1.0
    if df > 0 and base_df > 0:
        tb, tm = tbs / base_df, ts / df
        out["tli.scaled"] = (tb - tm) / (tb - 1)
        out["rfi.scaled"] = (tb - tm) / tb
        out["pnfi.scaled"] = (df / base_df) * (tbs - ts) / tbs
        rb = (base_chisq - cb * base_df) / base_df
        rm = (chisq - c * df) / df
        out["tli.robust"] = 1 - rm / rb if rb != 0 else np.nan
    else:
        out["tli.scaled"] = out["rfi.scaled"] = out["pnfi.scaled"] = out["tli.robust"] = np.nan
    out["nnfi.scaled"] = out["tli.scaled"]
    out["nfi.scaled"] = (tbs - ts) / tbs
    out["ifi.scaled"] = (tbs - ts) / (tbs - df)
    out["rni.scaled"] = 1 - (ts - df) / (tbs - base_df)
    r_m = max(chisq - c * df, 0.0)
    r_b = max(base_chisq - cb * base_df, 0.0)
    out["cfi.robust"] = 1 - r_m / max(r_m, r_b) if max(r_m, r_b) > 0 else 1.0
    out["nnfi.robust"] = out["tli.robust"]
    out["rni.robust"] = 1 - (chisq - c * df) / (base_chisq - cb * base_df)
    out["scaling.factor.h1"] = h1
    out["scaling.factor.h0"] = h0
    if df > 0:
        # scaled: lavaan uses the ML chi-square with df * c (trace of UGamma)
        dfc = df * c
        out["rmsea.scaled"] = float(np.sqrt(max((chisq / n) / dfc - 1 / n, 0.0)))
        lo, hi = _rmsea_ci(chisq, dfc, n)
        out["rmsea.ci.lower.scaled"], out["rmsea.ci.upper.scaled"] = lo, hi
        out["rmsea.pvalue.scaled"] = float(ncx2_sf(chisq, dfc, n * dfc * 0.05**2))
        out["rmsea.notclose.pvalue.scaled"] = float(ncx2_cdf(chisq, dfc, n * dfc * 0.08**2))
        # robust: Brosseau-Liard, Savalei & Li (2012)
        out["rmsea.robust"] = float(np.sqrt(max((chisq / n) / df - c / n, 0.0)))
        lo, hi = _rmsea_ci(ts, df, n, c_hat=c)
        out["rmsea.ci.lower.robust"], out["rmsea.ci.upper.robust"] = lo, hi
        out["rmsea.pvalue.robust"] = float(ncx2_sf(ts, df, n * df / c * 0.05**2))
        out["rmsea.notclose.pvalue.robust"] = float(ncx2_cdf(ts, df, n * df / c * 0.08**2))
    return out


def _vech_index(p: int) -> tuple[np.ndarray, np.ndarray]:
    pairs = [(i, j) for j in range(p) for i in range(j, p)]
    return np.array([a for a, _ in pairs], dtype=int), np.array([b for _, b in pairs], dtype=int)


def gamma_nt(m: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Normal-theory asymptotic covariance of the sample covariances (lower triangle), times N."""
    i, j = rows[:, None], cols[:, None]
    k, l_ = rows[None, :], cols[None, :]
    return m[i, k] * m[j, l_] + m[i, l_] * m[j, k]


def gamma_adf(xc: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Distribution-free asymptotic covariance of the sample covariances (lavaan's NACOV, N divisor)."""
    d = xc[:, rows] * xc[:, cols]
    return np.cov(d.T, ddof=0)


def mlm_vcov(model: Model, mats: Matrices, xc: np.ndarray) -> np.ndarray:
    """lavaan's se = "robust.sem" (estimator = "MLM"): A^-1 Delta' W Gamma W Delta A^-1 / N.

    A is the expected information and W the normal-theory weight matrix, both at the model-implied
    covariance matrix; Gamma is the distribution-free covariance of the sample covariances.
    """
    rows, cols = _vech_index(model.p)
    w = np.linalg.inv(gamma_nt(mats.Sigma, rows, cols))
    d = model.dsigma(mats)[:, rows, cols].T
    a_inv = np.linalg.inv(d.T @ w @ d)
    wd = w @ d
    return a_inv @ wd.T @ gamma_adf(xc, rows, cols) @ wd @ a_inv / xc.shape[0]


def mlm_scaling(
    model: Model, mats: Matrices, xc: np.ndarray, cov: np.ndarray, df: int, base_df: int
) -> tuple[float, float]:
    """Satorra-Bentler scaling factors tr(U Gamma) / df of the model and of the baseline model."""
    rows, cols = _vech_index(model.p)
    gam = gamma_adf(xc, rows, cols)

    def trace_u(sigma: np.ndarray, d: np.ndarray) -> float:
        w = np.linalg.inv(gamma_nt(sigma, rows, cols))
        wd = w @ d
        u = w - wd @ np.linalg.solve(d.T @ wd, wd.T)
        return float(np.trace(u @ gam))

    d_model = model.dsigma(mats)[:, rows, cols].T
    c = trace_u(mats.Sigma, d_model) / df if df > 0 else np.nan
    d_base = (rows[:, None] == cols[:, None]) * (rows[:, None] == np.arange(model.p)[None, :]).astype(float)
    cb = trace_u(np.diag(np.diag(cov)), d_base) / base_df if base_df > 0 else np.nan
    return c, cb


# ---------------------------------------------------------------------------------------------------
# Full-information ML (FIML) for missing data, as lavaan's missing = "ml"
# ---------------------------------------------------------------------------------------------------


@dataclass
class Pattern:
    obs: np.ndarray  # indices of the observed variables in this pattern
    n: int
    mean: np.ndarray
    cov: np.ndarray  # divided by n, around the pattern mean
    rows: np.ndarray  # row positions in the data


def missing_patterns(x: np.ndarray) -> list[Pattern]:
    """Group the rows by which variables are observed (rows with nothing observed are excluded)."""
    mask = ~np.isnan(x)
    keys: dict[bytes, list[int]] = {}
    for i, row in enumerate(mask):
        if row.any():
            keys.setdefault(row.tobytes(), []).append(i)
    out = []
    for rows in keys.values():
        r = np.asarray(rows)
        obs = np.where(mask[r[0]])[0]
        xs = x[np.ix_(r, obs)]
        m = xs.mean(axis=0)
        xc = xs - m
        out.append(Pattern(obs=obs, n=len(r), mean=m, cov=xc.T @ xc / len(r), rows=r))
    return out


def fiml_loglik(sigma: np.ndarray, mu: np.ndarray, patterns: list[Pattern]) -> float:
    """Full-information log-likelihood (minus infinity when a block of Sigma is not positive definite)."""
    total = 0.0
    for pt in patterns:
        o = pt.obs
        s = sigma[np.ix_(o, o)]
        try:
            chol = linalg.cho_factor(s, lower=True)
        except linalg.LinAlgError:
            return -np.inf
        d = pt.mean - mu[o]
        c = pt.cov + np.outer(d, d)
        logdet = 2.0 * np.sum(np.log(np.diag(chol[0])))
        total += -0.5 * pt.n * (len(o) * np.log(2 * np.pi) + logdet + np.trace(linalg.cho_solve(chol, c)))
    return float(total)


def fiml_gradient(
    sigma: np.ndarray, mu: np.ndarray, dsig: np.ndarray, patterns: list[Pattern]
) -> tuple[np.ndarray, np.ndarray]:
    """Gradient of the log-likelihood with respect to the covariance parameters and the means."""
    g_theta = np.zeros(dsig.shape[0])
    g_mu = np.zeros(mu.size)
    for pt in patterns:
        o = pt.obs
        inv = np.linalg.inv(sigma[np.ix_(o, o)])
        d = pt.mean - mu[o]
        c = pt.cov + np.outer(d, d)
        W = inv - inv @ c @ inv
        g_theta += -0.5 * pt.n * np.einsum("ij,kji->k", W, dsig[:, o][:, :, o])
        g_mu[o] += pt.n * inv @ d
    return g_theta, g_mu


def fiml_expected_information(
    sigma: np.ndarray, dsig: np.ndarray, dmu: np.ndarray, patterns: list[Pattern]
) -> np.ndarray:
    """Expected information (total over cases) of FIML for parameters with dSigma ``dsig`` and dmu ``dmu``."""
    k = dsig.shape[0]
    info = np.zeros((k, k))
    for pt in patterns:
        o = pt.obs
        inv = np.linalg.inv(sigma[np.ix_(o, o)])
        M = np.einsum("ij,kjl->kil", inv, dsig[:, o][:, :, o])
        dm = dmu[:, o]
        info += pt.n * (0.5 * np.einsum("kij,lji->kl", M, M) + dm @ inv @ dm.T)
    return info


def em_saturated(
    x: np.ndarray, patterns: list[Pattern], tol: float = 1e-10, max_iter: int = 10000
) -> tuple[np.ndarray, np.ndarray]:
    """ML estimates of the unrestricted means and covariances with missing data (EM algorithm)."""
    p = x.shape[1]
    mu = np.nanmean(x, axis=0)
    sigma = np.diag(np.nanvar(x, axis=0))
    n = sum(pt.n for pt in patterns)
    for _ in range(max_iter):
        t1 = np.zeros(p)
        t2 = np.zeros((p, p))
        for pt in patterns:
            o = pt.obs
            m = np.setdiff1d(np.arange(p), o)
            xo = x[np.ix_(pt.rows, o)]
            if m.size:
                b = sigma[np.ix_(m, o)] @ np.linalg.inv(sigma[np.ix_(o, o)])
                xm = mu[m] + (xo - mu[o]) @ b.T
                cm = sigma[np.ix_(m, m)] - b @ sigma[np.ix_(o, m)]
            full = np.empty((pt.n, p))
            full[:, o] = xo
            if m.size:
                full[:, m] = xm
            t1 += full.sum(axis=0)
            t2 += full.T @ full
            if m.size:
                t2[np.ix_(m, m)] += pt.n * cm
        mu_new = t1 / n
        sigma_new = t2 / n - np.outer(mu_new, mu_new)
        done = np.max(np.abs(mu_new - mu)) < tol and np.max(np.abs(sigma_new - sigma)) < tol
        mu, sigma = mu_new, sigma_new
        if done:
            break
    return mu, sigma


@dataclass
class FimlEstimate:
    theta: np.ndarray
    mu: np.ndarray
    loglik: float
    converged: bool
    iterations: int
    mats: Matrices


def fiml_estimate(
    model: Model, patterns: list[Pattern], theta0: np.ndarray, mu0: np.ndarray, max_iter: int = 500
) -> FimlEstimate:
    """Maximise the FIML log-likelihood by Fisher scoring (expected information) with step halving."""
    q = theta0.size
    p = mu0.size
    n = sum(pt.n for pt in patterns)
    theta, mu = theta0.copy(), mu0.copy()
    mats = model.matrices(theta)
    ll = fiml_loglik(mats.Sigma, mu, patterns)
    converged = False
    it = 0
    eye_mu = np.zeros((p, p, p))
    for it in range(1, max_iter + 1):  # noqa: B007 - used after the loop
        dsig = model.dsigma(mats)
        g_t, g_m = fiml_gradient(mats.Sigma, mu, dsig, patterns)
        grad = np.concatenate([g_t, g_m])
        if np.max(np.abs(grad)) / n < 1e-10:
            converged = True
            break
        dsig_all = np.concatenate([dsig, eye_mu], axis=0)
        dmu_all = np.concatenate([np.zeros((q, p)), np.eye(p)], axis=0)
        info = fiml_expected_information(mats.Sigma, dsig_all, dmu_all, patterns)
        try:
            step = np.linalg.solve(info, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(info, grad, rcond=None)[0]
        t = 1.0
        improved = False
        for _ in range(30):
            cand_t = theta + t * step[:q]
            cand_m = mu + t * step[q:]
            try:
                m2 = model.matrices(cand_t)
            except np.linalg.LinAlgError:
                t /= 2
                continue
            ll2 = fiml_loglik(m2.Sigma, cand_m, patterns)
            if np.isfinite(ll2) and ll2 >= ll - 1e-12:
                theta, mu, mats, ll = cand_t, cand_m, m2, ll2
                improved = True
                break
            t /= 2
        if not improved:
            break
    if not converged:
        dsig = model.dsigma(mats)
        g_t, g_m = fiml_gradient(mats.Sigma, mu, dsig, patterns)
        converged = bool(np.max(np.abs(np.concatenate([g_t, g_m]))) / n < 1e-6)
    return FimlEstimate(theta, mu, ll, converged, it, mats)


def fiml_observed_information(
    model: Model, theta: np.ndarray, mu: np.ndarray, patterns: list[Pattern]
) -> np.ndarray:
    """Observed information (total over cases): the Hessian of minus the FIML log-likelihood."""
    full = np.concatenate([theta, mu])
    q = theta.size

    def grad(v: np.ndarray) -> np.ndarray:
        mm = model.matrices(v[:q])
        g_t, g_m = fiml_gradient(mm.Sigma, v[q:], model.dsigma(mm), patterns)
        return -np.concatenate([g_t, g_m])

    k = full.size
    H = np.zeros((k, k))
    for j in range(k):
        h = 1e-5 * max(1.0, abs(full[j]))
        vp = full.copy()
        vm = full.copy()
        vp[j] += h
        vm[j] -= h
        H[:, j] = (grad(vp) - grad(vm)) / (2 * h)
    return 0.5 * (H + H.T)


def fiml_baseline_loglik(x: np.ndarray) -> float:
    """Log-likelihood of the independence model with missing data (each variable on its own)."""
    total = 0.0
    for j in range(x.shape[1]):
        col = x[:, j]
        col = col[~np.isnan(col)]
        v = col.var()
        total += -0.5 * col.size * (np.log(2 * np.pi) + np.log(v) + 1.0)
    return float(total)


def mean_residual_measures(
    cov: np.ndarray, sigma: np.ndarray, mu1: np.ndarray, mu: np.ndarray
) -> dict[str, float]:
    """RMR, SRMR and CRMR with a mean structure (lavaan with missing = "ml"), from the EM moments.

    GFI, AGFI and PGFI are left out (lavaan weights the means differently; not reproduced).
    """
    p = cov.shape[0]
    low = np.tril_indices(p)
    off = np.tril_indices(p, -1)
    sd = np.sqrt(np.diag(cov))
    sds = np.sqrt(np.diag(sigma))
    dm = mu1 - mu
    res = cov - sigma
    std = res / np.outer(sd, sd)
    cor = cov / np.outer(sd, sd) - sigma / np.outer(sds, sds)
    rmr = float(np.sqrt((np.sum(res[low] ** 2) + np.sum(dm**2)) / (len(low[0]) + p)))
    srmr = float(np.sqrt((np.sum(std[low] ** 2) + np.sum((dm / sd) ** 2)) / (len(low[0]) + p)))
    crmr = float(np.sqrt((np.sum(cor[off] ** 2) + np.sum((dm / sd) ** 2)) / (len(off[0]) + p)))
    return {
        "rmr": rmr,
        "rmr_nomean": float(np.sqrt(np.mean(res[low] ** 2))),
        "srmr": srmr,
        "srmr_bentler": srmr,
        "srmr_bentler_nomean": float(np.sqrt(np.mean(std[low] ** 2))),
        "crmr": crmr,
        "crmr_nomean": float(np.sqrt(np.mean(cor[off] ** 2))) if p > 1 else 0.0,
        "gfi": float("nan"),
        "agfi": float("nan"),
        "pgfi": float("nan"),
    }
