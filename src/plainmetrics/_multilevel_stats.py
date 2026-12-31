"""Numbers behind :mod:`plainmetrics.multilevel`, computed from a statsmodels MixedLM fit.

Everything here works on a fitted ``MixedLMResults`` (and its ``model``), so it
serves both ``pm.multilevel(formula, data, groups)`` and an existing
statsmodels fit.

The variance parameters are written as ``psi``: the lower triangle of the
random-effects covariance matrix ``G`` (row by row), then one variance per
variance component (``vc_formula``), then the residual variance. With this
choice the covariance of the outcome within a group is linear in ``psi``,
``V = sum_i psi_i * M_i``, which keeps the derivatives simple.
"""

from __future__ import annotations

import copy
import math
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import stats


@dataclass
class VarPar:
    """The variance parameters of a fit and what they need for Satterthwaite and CIs."""

    names: list[tuple[str, str, str]]  # (kind, term_a, term_b): kind in {"var", "cov", "vc", "resid"}
    values: np.ndarray
    #: Asymptotic covariance of the variance parameters (2 * inverse Hessian of the deviance).
    acov: np.ndarray | None
    #: Covariance of the fixed effects, (X' V^-1 X)^-1.
    vcov_fe: np.ndarray
    #: Derivative of vcov_fe with respect to each variance parameter.
    dvcov: list[np.ndarray]


def re_names(model: Any) -> list[str]:
    """Names of the random-effect columns, with "(Intercept)" for statsmodels' "Group"."""
    names = list(getattr(model.data, "exog_re_names", []) or [])
    if model.k_re and not names:  # pragma: no cover - statsmodels always names them
        names = [f"re{i}" for i in range(model.k_re)]
    return ["(Intercept)" if n in ("Group", "Intercept") else str(n) for n in names[: model.k_re]]


def vc_names(model: Any) -> list[str]:
    return [str(n) for n in (model.exog_vc.names if model.k_vc else [])]


def _group_mats(model: Any, g: int) -> list[np.ndarray]:
    """The matrices M_i (dV/dpsi_i) for group g."""
    k = model.k_re
    n = len(model.endog_li[g])
    mats: list[np.ndarray] = []
    if k:
        z = np.asarray(model.exog_re_li[g], dtype=float)
        for a in range(k):
            for b in range(a + 1):
                if a == b:
                    mats.append(np.outer(z[:, a], z[:, a]))
                else:
                    m = np.outer(z[:, a], z[:, b])
                    mats.append(m + m.T)
    for j in range(model.k_vc):
        zj = np.asarray(model.exog_vc.mats[j][g], dtype=float)
        if zj.ndim == 1:  # pragma: no cover - statsmodels gives 2-D matrices
            zj = zj[:, None]
        mats.append(zj @ zj.T)
    mats.append(np.eye(n))
    return mats


def var_par_values(res: Any) -> tuple[list[tuple[str, str, str]], np.ndarray]:
    model = res.model
    names: list[tuple[str, str, str]] = []
    vals: list[float] = []
    rn = re_names(model)
    g = np.asarray(res.cov_re, dtype=float) if model.k_re else np.zeros((0, 0))
    for a in range(model.k_re):
        for b in range(a + 1):
            if a == b:
                names.append(("var", rn[a], rn[a]))
            else:
                names.append(("cov", rn[a], rn[b]))
            vals.append(float(g[a, b]))
    vcomp = np.atleast_1d(np.asarray(res.vcomp, dtype=float)) if model.k_vc else np.zeros(0)
    for j, nm in enumerate(vc_names(model)):
        names.append(("vc", nm, nm))
        vals.append(float(vcomp[j]))
    names.append(("resid", "Residual", "Residual"))
    vals.append(float(res.scale))
    return names, np.asarray(vals)


def is_reml(res: Any) -> bool:
    """Whether a fit used REML (read from the result, which keeps it even if the model is refitted)."""
    method = getattr(res, "method", None)
    if isinstance(method, str):
        return method.upper() == "REML"
    return bool(getattr(res.model, "reml", True))  # pragma: no cover - statsmodels always sets method


def var_par(res: Any) -> VarPar:
    """Variance parameters, their asymptotic covariance and the pieces for Satterthwaite's method.

    The Hessian of the deviance (-2 log-likelihood, REML or ML as fitted, with the
    fixed effects profiled out) is computed analytically at the estimates. Its
    inverse times 2 is the asymptotic covariance of the variance parameters,
    as in lmerTest (Kuznetsova et al., 2017).
    """
    model = res.model
    reml = is_reml(res)
    names, psi = var_par_values(res)
    m = len(psi)
    beta = np.asarray(res.fe_params, dtype=float)
    p = beta.size
    per_group = []
    xwx = np.zeros((p, p))
    for g in range(model.n_groups):
        mats = _group_mats(model, g)
        v = sum(psi[i] * mats[i] for i in range(m))
        w = np.linalg.inv(v)
        x = np.asarray(model.exog_li[g], dtype=float)
        y = np.asarray(model.endog_li[g], dtype=float)
        xwx += x.T @ w @ x
        per_group.append((mats, w, x, y))
    c = np.linalg.inv(xwx)
    a_mats = [np.zeros((p, p)) for _ in range(m)]
    u = [np.zeros(p) for _ in range(m)]
    tww = np.zeros((m, m))
    rvwvr = np.zeros((m, m))
    b_mats = [[np.zeros((p, p)) for _ in range(m)] for _ in range(m)]
    for mats, w, x, y in per_group:
        r = w @ (y - x @ beta)
        wx = w @ x
        wm = [w @ mi for mi in mats]  # W M_i
        vr = [mi @ r for mi in mats]  # M_i r
        for i in range(m):
            a_mats[i] += wx.T @ mats[i] @ wx
            u[i] += wx.T @ vr[i]
            for j in range(i, m):
                t = float(np.sum(wm[i] * wm[j].T))  # tr(W Mi W Mj)
                tww[i, j] += t
                q = float(vr[i] @ w @ vr[j])
                rvwvr[i, j] += q
                if reml:
                    b_mats[i][j] += wx.T @ mats[i] @ w @ mats[j] @ wx
    hess = np.zeros((m, m))
    for i in range(m):
        for j in range(i, m):
            quad = rvwvr[i, j] - float(u[i] @ c @ u[j])
            if reml:
                trace = (
                    tww[i, j]
                    - 2.0 * float(np.trace(c @ b_mats[i][j]))
                    + float(np.trace(c @ a_mats[i] @ c @ a_mats[j]))
                )
            else:
                trace = tww[i, j]
            hess[i, j] = hess[j, i] = -trace + 2.0 * quad
    acov: np.ndarray | None
    try:
        eig = np.linalg.eigvalsh(hess)
        acov = (
            2.0 * np.linalg.inv(hess)
            if float(np.min(eig)) > 1e-10 * max(1.0, abs(float(np.max(eig))))
            else None
        )
    except np.linalg.LinAlgError:  # pragma: no cover - eigvalsh rarely fails
        acov = None
    dvcov = [c @ a_mats[i] @ c for i in range(m)]
    return VarPar(names=names, values=psi, acov=acov, vcov_fe=c, dvcov=dvcov)


def satterthwaite_df(vp: VarPar) -> np.ndarray | None:
    """Satterthwaite degrees of freedom for each fixed effect (None if the Hessian is not usable)."""
    if vp.acov is None:
        return None
    p = vp.vcov_fe.shape[0]
    out = np.empty(p)
    for j in range(p):
        grad = np.array([d[j, j] for d in vp.dvcov])
        denom = float(grad @ vp.acov @ grad)
        out[j] = 2.0 * vp.vcov_fe[j, j] ** 2 / denom if denom > 0 else np.inf
    return out


def satterthwaite_f(vp: VarPar, beta: np.ndarray, cols: list[int]) -> tuple[float, int, float]:
    """Joint F test that the coefficients in ``cols`` are all 0, with Satterthwaite's denominator df.

    As lmerTest's ``contestMD`` (Kuznetsova et al., 2017): the contrast is rotated to the eigenvectors of
    its covariance, each rotated row gets its own Satterthwaite df nu_m, and the F statistic's
    denominator df is 2E / (E - q) with E = sum(nu_m / (nu_m - 2)). Returns (F, numerator df,
    denominator df); the denominator df is infinite when the Hessian is not usable (then F is a Wald
    chi-squared divided by q).
    """
    p = vp.vcov_fe.shape[0]
    lmat = np.zeros((len(cols), p))
    for r, c in enumerate(cols):
        lmat[r, c] = 1.0
    vl = lmat @ vp.vcov_fe @ lmat.T
    d, pvec = np.linalg.eigh(vl)
    keep = d > 1e-8 * max(float(d.max()), 1e-300)
    d, pvec = d[keep], pvec[:, keep]
    ptl = pvec.T @ lmat
    q = int(d.size)
    f_stat = float(np.sum((ptl @ beta) ** 2 / d) / q)
    if vp.acov is None:
        return f_stat, q, math.inf
    nus = []
    for m in range(q):
        grad = np.array([float(ptl[m] @ dv @ ptl[m]) for dv in vp.dvcov])
        denom = float(grad @ vp.acov @ grad)
        nus.append(2.0 * d[m] ** 2 / denom if denom > 0 else math.inf)
    nu = np.asarray(nus)
    if q == 1 or np.all(np.abs(nu - nu[0]) < 1e-8):
        return f_stat, q, float(nu[0])
    if np.any(nu <= 2):
        return f_stat, q, 2.0
    e = float(np.sum(nu / (nu - 2)))
    return f_stat, q, 2.0 * e / (e - q)


def variance_cis(vp: VarPar, level: float) -> dict[tuple[str, str, str], tuple[float, float]]:
    """Wald CIs on the log-SD scale (SDs) and Fisher-z scale (correlations), as nlme::intervals.

    Returns, for each variance parameter name, the interval of its SD (for
    variances) or of the correlation (for covariances). Missing when the
    variance is (near) zero or the Hessian is not usable.
    """
    out: dict[tuple[str, str, str], tuple[float, float]] = {}
    if vp.acov is None:
        return out
    z = float(stats.norm.ppf(0.5 + level / 2))
    names, psi = vp.names, vp.values
    var_of = {nm[1]: psi[i] for i, nm in enumerate(names) if nm[0] == "var"}
    idx = {nm: i for i, nm in enumerate(names)}
    for i, nm in enumerate(names):
        grad = np.zeros(len(psi))
        if nm[0] in ("var", "vc", "resid"):
            if psi[i] <= 0:
                continue
            est = 0.5 * math.log(psi[i])
            grad[i] = 0.5 / psi[i]
        else:  # covariance -> correlation on the atanh scale
            va, vb = var_of[nm[1]], var_of[nm[2]]
            if va <= 0 or vb <= 0:
                continue
            r = psi[i] / math.sqrt(va * vb)
            if abs(r) >= 1:
                continue
            ia, ib = idx[("var", nm[1], nm[1])], idx[("var", nm[2], nm[2])]
            dr = np.zeros(len(psi))
            dr[i] = 1 / math.sqrt(va * vb)
            dr[ia] = -0.5 * r / va
            dr[ib] = -0.5 * r / vb
            grad = dr / (1 - r * r)
            est = math.atanh(r)
        var = float(grad @ vp.acov @ grad)
        if not np.isfinite(var) or var < 0:  # pragma: no cover - acov is positive definite
            continue
        se = math.sqrt(var)
        if se > 30:  # a variance at the boundary: the log-scale interval is meaningless
            continue
        lo, hi = est - z * se, est + z * se
        if nm[0] == "cov":
            out[nm] = (math.tanh(lo), math.tanh(hi))
        else:
            out[nm] = (math.exp(lo), math.exp(hi))
    return out


def var_parts(res: Any) -> tuple[float, float, float]:
    """Fixed-effect, random-effect and residual variance (Nakagawa et al., 2017; as performance).

    The fixed-effect variance is the variance (n - 1 denominator) of the
    predictions from the fixed part. The random-effect variance is the mean,
    over rows, of z' G z plus the variance components times their squared
    design, so a random slope counts at the observed values of its predictor
    (Johnson, 2014).
    """
    model = res.model
    x = np.asarray(model.exog, dtype=float)
    fe = np.asarray(res.fe_params, dtype=float)
    var_f = float(np.var(x @ fe, ddof=1))
    total = 0.0
    n = 0
    g_mat = np.asarray(res.cov_re, dtype=float) if model.k_re else None
    vcomp = np.atleast_1d(np.asarray(res.vcomp, dtype=float)) if model.k_vc else np.zeros(0)
    for g in range(model.n_groups):
        ng = len(model.endog_li[g])
        n += ng
        if g_mat is not None:
            z = np.asarray(model.exog_re_li[g], dtype=float)
            total += float(np.sum((z @ g_mat) * z))
        for j in range(model.k_vc):
            zj = np.asarray(model.exog_vc.mats[j][g], dtype=float)
            total += float(vcomp[j] * np.sum(zj**2))
    return var_f, total / n, float(res.scale)


def ols_reml_llf(y: np.ndarray, x: np.ndarray) -> float:
    """REML log-likelihood of an ordinary regression, as R's logLik(lm, REML = TRUE)."""
    n, p = x.shape
    q, r = np.linalg.qr(x)
    beta = np.linalg.solve(r, q.T @ y)
    rss = float(np.sum((y - x @ beta) ** 2))
    n0 = n - p
    return float(
        -0.5 * n0 * (math.log(2 * math.pi) + 1 - math.log(n0) + math.log(rss))
        - np.sum(np.log(np.abs(np.diag(r))))
    )


def mixture_p(lr: float, df: int) -> float:
    """p-value of an LR test for one added random effect: 50:50 mix of chi2(df-1) and chi2(df).

    Self & Liang (1987); Stram & Lee (1994); Snijders & Bosker (2012).
    chi2(0) is a point mass at zero.
    """
    lr = max(float(lr), 0.0)
    upper = float(stats.chi2.sf(lr, df))
    lower = float(stats.chi2.sf(lr, df - 1)) if df > 1 else (0.0 if lr > 0 else 1.0)
    return 0.5 * lower + 0.5 * upper


def is_singular(res: Any, tol: float = 1e-4) -> bool:
    """Singular fit as lme4::isSingular: a diagonal of the relative Cholesky factor below tol."""
    model = res.model
    scale = float(res.scale)
    if model.k_re:
        g = np.asarray(res.cov_re, dtype=float) / scale
        try:
            low = np.linalg.cholesky(g)
            if np.min(np.abs(np.diag(low))) < tol:
                return True
        except np.linalg.LinAlgError:
            return True
    if model.k_vc:
        vc = np.atleast_1d(np.asarray(res.vcomp, dtype=float)) / scale
        if np.any(np.sqrt(np.clip(vc, 0, None)) < tol):
            return True
    return False


def fit_quietly(model: Any, reml: bool) -> tuple[Any, list[str]]:
    """Fit a MixedLM on a copy of the model, keep its warnings as text, and try harder when needed.

    statsmodels sets ``model.reml`` when it fits, so each fit uses a shallow copy and the caller's
    model is left as it was. When the default optimiser does not converge, BFGS, L-BFGS, Powell and
    Nelder-Mead are tried and the converged fit with the highest likelihood is kept. Last, a few BFGS
    steps with a tight tolerance polish the estimates, so the variances match lme4 closely
    (statsmodels' default stopping rule can leave them about 1e-4 away from the optimum).
    """
    caught: list[str] = []
    fits = []
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        fits.append(copy.copy(model).fit(reml=reml))
        if not fits[0].converged:
            for meth in ("bfgs", "lbfgs", "powell", "nm"):
                try:
                    fits.append(copy.copy(model).fit(reml=reml, method=meth))
                except Exception:  # noqa: BLE001, S112 - try the next optimiser
                    continue
    for w in rec:
        msg = str(w.message).strip()
        if msg and msg not in caught:
            caught.append(msg)
    ok = [f for f in fits if np.isfinite(f.llf)]
    res = max(ok or fits, key=lambda f: (bool(f.converged), float(f.llf) if np.isfinite(f.llf) else -np.inf))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            fine = copy.copy(model).fit(reml=reml, method="bfgs", gtol=1e-10, start_params=res.params_object)
            if fine.converged and np.isfinite(fine.llf) and fine.llf >= res.llf - 1e-9:
                res = fine
        except Exception:  # noqa: BLE001, S110 - polishing is optional; keep the fit we have
            pass
    return res, caught


def between_share(x: np.ndarray, groups: np.ndarray) -> tuple[float, np.ndarray]:
    """Share of the variation of x that lies between groups (eta squared), and the group means per row."""
    s = np.asarray(x, dtype=float)
    labels, inv = np.unique(groups, return_inverse=True)
    sums = np.bincount(inv, weights=s, minlength=labels.size)
    counts = np.bincount(inv, minlength=labels.size)
    means = (sums / counts)[inv]
    total = float(np.sum((s - s.mean()) ** 2))
    if total <= 0:
        return 0.0, means
    return float(np.sum((means - s.mean()) ** 2) / total), means


# ---------------------------------------------------------------------------------------------------
# Profile-likelihood confidence intervals (as lme4's confint(fit, method = "profile"))
# ---------------------------------------------------------------------------------------------------


class _Deviance:
    """ML deviance of a MixedLM with the fixed effects profiled out, as a function of the variance parameters.

    The variance parameters are written on an unconstrained scale ``phi``: log SD for each variance and
    the residual, atanh of each correlation. lme4 profiles this ML deviance, also for REML fits.
    """

    def __init__(self, res: Any, drop_fixed: int | None = None, fixed_value: float = 0.0) -> None:
        # V = sigma2 I + Z D Z' in each group, with Z all random-effect columns (random effects, then the
        # columns of each variance component, padded with zero columns to the same width). By the
        # Woodbury and Sylvester identities everything reduces to q x q matrices built once here.
        model = res.model
        self.names, psi = var_par_values(res)
        k = model.k_re
        n_vc = model.k_vc
        zs, owners, xys = [], [], []
        for g in range(model.n_groups):
            x = np.asarray(model.exog_li[g], dtype=float)
            y = np.asarray(model.endog_li[g], dtype=float)
            if drop_fixed is not None:
                y = y - x[:, drop_fixed] * fixed_value
                x = np.delete(x, drop_fixed, axis=1)
            cols = [np.asarray(model.exog_re_li[g], dtype=float)] if k else []
            own = [-1] * k
            for j in range(n_vc):
                zj = np.asarray(model.exog_vc.mats[j][g], dtype=float)
                cols.append(zj)
                own += [j] * zj.shape[1]
            zs.append(np.hstack(cols) if cols else np.zeros((len(y), 0)))
            owners.append(own)
            xys.append(np.column_stack([x, y]))
        q = max(z.shape[1] for z in zs)
        n_g = len(zs)
        p1 = xys[0].shape[1]
        self.ztz = np.zeros((n_g, q, q))
        self.ztxy = np.zeros((n_g, q, p1))
        self.xyxy = np.zeros((p1, p1))
        self.vc_mask = np.zeros((n_vc, n_g, q))
        self.n = 0
        for g, (z, own, xy) in enumerate(zip(zs, owners, xys, strict=True)):
            w = z.shape[1]
            self.ztz[g, :w, :w] = z.T @ z
            self.ztxy[g, :w] = z.T @ xy
            self.xyxy += xy.T @ xy
            self.n += xy.shape[0]
            for c, o in enumerate(own):
                if o >= 0:
                    self.vc_mask[o, g, c] = 1.0
        self.k = k
        self.q = q
        self.p = p1 - 1
        self.var_index = {nm[1]: i for i, nm in enumerate(self.names) if nm[0] == "var"}
        self.phi0 = self.to_phi(psi)

    def to_phi(self, psi: np.ndarray) -> np.ndarray:
        out = np.empty(len(psi))
        for i, nm in enumerate(self.names):
            if nm[0] == "cov":
                va, vb = psi[self.var_index[nm[1]]], psi[self.var_index[nm[2]]]
                r = psi[i] / math.sqrt(va * vb) if va > 0 and vb > 0 else 0.0
                out[i] = math.atanh(min(max(r, -0.999999), 0.999999))
            else:
                out[i] = 0.5 * math.log(max(psi[i], 1e-300))
        return out

    def to_psi(self, phi: np.ndarray) -> np.ndarray:
        out = np.empty(len(phi))
        for i, nm in enumerate(self.names):
            if nm[0] != "cov":
                out[i] = math.exp(2 * min(phi[i], 300.0))
        for i, nm in enumerate(self.names):
            if nm[0] == "cov":
                sa = math.sqrt(out[self.var_index[nm[1]]])
                sb = math.sqrt(out[self.var_index[nm[2]]])
                out[i] = math.tanh(phi[i]) * sa * sb
        return out

    def __call__(self, phi: np.ndarray) -> float:
        psi = self.to_psi(np.asarray(phi, dtype=float))
        k, q, p = self.k, self.q, self.p
        sigma2 = psi[-1]
        g_mat = np.zeros((k, k))
        i = 0
        for a in range(k):
            for b in range(a + 1):
                g_mat[a, b] = g_mat[b, a] = psi[i]
                i += 1
        d = np.zeros((self.ztz.shape[0], q, q))
        d[:, :k, :k] = g_mat
        for j in range(self.vc_mask.shape[0]):
            idx = np.arange(q)
            d[:, idx, idx] += psi[i + j] * self.vc_mask[j]
        a_mat = np.eye(q)[None] + d @ self.ztz / sigma2
        sign, ld = np.linalg.slogdet(a_mat)
        if np.any(sign <= 0) or sigma2 <= 0:
            return 1e300
        logdet = self.n * math.log(sigma2) + float(np.sum(ld))
        inner = np.linalg.solve(a_mat, d @ self.ztxy)  # A^-1 D Z'[X y]
        cross = (self.xyxy - np.einsum("gqi,gqj->ij", self.ztxy, inner) / sigma2) / sigma2
        xwx, xwy, ywy = cross[:p, :p], cross[:p, p], float(cross[p, p])
        quad = ywy - float(xwy @ np.linalg.solve(xwx, xwy)) if p else ywy
        return float(logdet + quad)


def _minimise(dev: _Deviance, phi: np.ndarray, fixed: int | None, value: float) -> tuple[float, np.ndarray]:
    from scipy import optimize

    free = [i for i in range(len(phi)) if i != fixed]

    def f(z: np.ndarray) -> float:
        full = np.array(phi, dtype=float)
        full[free] = z
        if fixed is not None:
            full[fixed] = value
        return dev(full)

    if not free:
        z = np.zeros(0)
        return f(z), _with(phi, free, z, fixed, value)
    best = optimize.minimize(f, np.asarray(phi, dtype=float)[free], method="BFGS", options={"gtol": 1e-6})
    z = best.x
    return float(best.fun), _with(phi, free, z, fixed, value)


def _with(phi: np.ndarray, free: list[int], z: np.ndarray, fixed: int | None, value: float) -> np.ndarray:
    full = np.array(phi, dtype=float)
    full[free] = z
    if fixed is not None:
        full[fixed] = value
    return full


def profile_cis(res: Any, level: float = 0.95) -> dict[tuple[str, str, str], tuple[float, float]]:
    """Profile-likelihood CIs of the SDs, correlations and fixed effects, as lme4 (ML deviance).

    For each parameter, the interval holds the values whose profile ML deviance is within the
    chi-squared(1) critical value of its minimum. An SD whose profile never reaches the cut-off on the
    low side gets 0 as its lower limit; a correlation gets -1 or 1. Keys are the variance-parameter
    names (SD for variances, correlation for covariances) and ("fixed", term, term) for fixed effects.
    """
    from scipy import optimize

    crit = float(stats.chi2.ppf(level, 1))
    dev = _Deviance(res)
    dmin, phi_hat = _minimise(dev, dev.phi0, None, 0.0)
    out: dict[tuple[str, str, str], tuple[float, float]] = {}
    vp_cis = variance_cis(var_par(res), 0.6827)  # one-SE Wald widths, to size the search steps
    for i, nm in enumerate(dev.names):
        est = float(phi_hat[i])
        step = 0.25
        if nm in vp_cis:
            lo1, hi1 = vp_cis[nm]
            scale = math.atanh if nm[0] == "cov" else math.log
            try:
                step = max(0.05, 0.5 * (scale(hi1) - scale(lo1)))
            except ValueError:  # pragma: no cover - limits are inside the domain
                step = 0.25
        warm = [phi_hat.copy()]

        def g(v: float, i: int = i, warm: list[np.ndarray] = warm) -> float:
            d, full = _minimise(dev, warm[0], i, v)
            warm[0] = full
            return d - dmin - crit

        ends = []
        for sign in (-1.0, 1.0):
            warm[0] = phi_hat.copy()
            a, b = est, est
            found = False
            for k in range(1, 40):
                b = est + sign * step * k
                if nm[0] == "cov" and abs(b) > 7.0:  # |correlation| > 0.999998
                    break
                if nm[0] != "cov" and b < est - 25:  # SD below e^-25 of its estimate: effectively 0
                    break
                if g(b) > 0:
                    found = True
                    break
                a = b
            if found:
                warm[0] = phi_hat.copy()
                root = optimize.brentq(g, min(a, b), max(a, b), xtol=1e-6)
                ends.append(math.tanh(root) if nm[0] == "cov" else math.exp(root))
            else:
                ends.append(
                    (-1.0 if sign < 0 else 1.0) if nm[0] == "cov" else (0.0 if sign < 0 else math.inf)
                )
        out[nm] = (ends[0], ends[1])
    # fixed effects
    model = res.model
    beta = np.asarray(res.fe_params, dtype=float)
    se = np.sqrt(np.diag(var_par(res).vcov_fe))
    names = [str(n) for n in model.exog_names]
    for j, term in enumerate(names):
        ends = []

        def h(b: float, j: int = j) -> float:
            dj = _Deviance(res, drop_fixed=j, fixed_value=b)
            d, _ = _minimise(dj, phi_hat, None, 0.0)
            return d - dmin - crit

        for sign in (-1.0, 1.0):
            a = float(beta[j])
            b = a + sign * 2.0 * se[j]
            k = 0
            while h(b) < 0 and k < 20:
                a, b = b, b + sign * 2.0 * se[j]
                k += 1
            ends.append(optimize.brentq(h, min(a, b), max(a, b), xtol=1e-7 * max(1.0, abs(beta[j]))))
        out[("fixed", term, term)] = (ends[0], ends[1])
    return out
