"""Numerical core of exploratory factor analysis (EFA), written to match R psych 2.4.1.

Everything here works on numpy arrays. The public functions, checks and plain
explanations live in :mod:`plainmetrics.efa`.

The steps follow ``psych::fa`` (Revelle, 2024) and the rotations follow
``GPArotation`` (Bernaards & Jennrich, 2005):

- correlations with pairwise or listwise deletion (``cor(x, use=...)``),
- squared multiple correlations (``psych::smc``),
- extraction by minimum residual / unweighted least squares, maximum
  likelihood or iterated principal axis (``psych:::fac``),
- rotation by varimax (``stats::varimax``), quartimax, oblimin, geomin
  (``GPArotation::GPForth``/``GPFoblq``) or promax (``psych::kaiser`` with
  ``psych::Promax``),
- fit statistics (``psych::fa.stats``) and factor scores
  (``psych::factor.scores``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize, stats

EPS = float(np.finfo(float).eps)

Array = np.ndarray


# ---------------------------------------------------------------------------------------------------
# Small matrix helpers
# ---------------------------------------------------------------------------------------------------


def eigh_desc(a: Array) -> tuple[Array, Array]:
    """Eigenvalues (largest first) and eigenvectors of a symmetric matrix."""
    vals, vecs = np.linalg.eigh((a + a.T) / 2.0)
    order = np.argsort(vals)[::-1]
    return vals[order], vecs[:, order]


def pinv(a: Array, tol: float = float(np.sqrt(EPS))) -> Array:
    """Moore-Penrose inverse with the tolerance of ``psych::Pinv``."""
    u, d, vt = np.linalg.svd(a)
    keep = d > max(tol * d[0], 0.0)
    return np.asarray((vt[keep].T / d[keep]) @ u[:, keep].T)


def cov2cor(a: Array) -> Array:
    s = np.sqrt(np.diag(a))
    return np.asarray(a / np.outer(s, s))


def cor_smooth(r: Array, eig_tol: float = 1e-12) -> tuple[Array, bool]:
    """``psych::cor.smooth``: make a matrix positive definite when it is not.

    Returns the matrix and whether it was changed.
    """
    vals, vecs = eigh_desc(r)
    if vals.min() >= EPS:
        return r, False
    vals = vals.copy()
    vals[vals < eig_tol] = 100 * eig_tol
    vals = vals * r.shape[0] / vals.sum()
    out = (vecs * vals) @ vecs.T
    return cov2cor(out), True


def mat_sqrt(a: Array) -> Array:
    vals, vecs = eigh_desc(a)
    vals = np.where(vals < 0, EPS, vals)
    return np.asarray((vecs * np.sqrt(vals)) @ vecs.T)


def inv_mat_sqrt(a: Array) -> Array:
    vals, vecs = eigh_desc(a)
    vals = np.where(vals < EPS, 100 * EPS, vals)
    return np.asarray((vecs / np.sqrt(vals)) @ vecs.T)


def is_correlation(x: Array) -> bool:
    """Same rule as ``psych::isCorrelation``: square, symmetric, unit diagonal, values in [-1, 1]."""
    if x.ndim != 2 or x.shape[0] != x.shape[1]:
        return False
    if np.isnan(x).any():
        return False
    return bool(
        np.allclose(x, x.T, atol=1e-8)
        and abs(float(np.prod(np.diag(x))) - 1.0) < 1.5e-8
        and x.min() >= -1
        and x.max() <= 1
    )


# ---------------------------------------------------------------------------------------------------
# Correlations
# ---------------------------------------------------------------------------------------------------


def pairwise_counts(x: Array) -> Array:
    """Number of rows where both columns are present (``psych::pairwiseCount``)."""
    ok = (~np.isnan(x)).astype(float)
    return np.asarray(ok.T @ ok)


def _pearson_pairwise(x: Array) -> Array:
    """Pearson correlations, each pair on the rows where both are present (R's ``use="pairwise"``)."""
    if not np.isnan(x).any():
        return np.asarray(np.corrcoef(x, rowvar=False))
    out = np.array(pd.DataFrame(x).corr(min_periods=2).to_numpy(), dtype=float)
    np.fill_diagonal(out, 1.0)
    return np.asarray(out)


def _rank_columns(x: Array) -> Array:
    out = np.full_like(x, np.nan)
    for j in range(x.shape[1]):
        ok = ~np.isnan(x[:, j])
        out[ok, j] = stats.rankdata(x[ok, j])
    return out


def correlation_matrix(x: Array, method: str = "pearson", missing: str = "pairwise") -> Array:
    """Correlations of the columns of ``x`` (rows with gaps handled by ``missing``).

    ``method="spearman"`` with pairwise deletion ranks each pair of columns on
    the rows they share, as R's ``cor(x, use="pairwise", method="spearman")``.
    """
    if missing == "listwise":
        x = x[~np.isnan(x).any(axis=1)]
    if method == "pearson":
        return _pearson_pairwise(x)
    # spearman
    if not np.isnan(x).any():
        return _pearson_pairwise(_rank_columns(x))
    p = x.shape[1]
    out = np.eye(p)
    for i in range(p):
        for j in range(i + 1, p):
            ok = ~(np.isnan(x[:, i]) | np.isnan(x[:, j]))
            if ok.sum() < 2:
                out[i, j] = out[j, i] = np.nan
                continue
            a = stats.rankdata(x[ok, i])
            b = stats.rankdata(x[ok, j])
            out[i, j] = out[j, i] = float(np.corrcoef(a, b)[0, 1])
    return out


def smc(r: Array) -> Array:
    """Squared multiple correlation of each variable with all the others (``psych::smc``)."""
    out = 1.0 - 1.0 / np.diag(pinv(r))
    return np.asarray(np.clip(out, 0.0, 1.0))


# ---------------------------------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------------------------------


@dataclass
class Extraction:
    loadings: Array  # unrotated, sign-corrected
    values: Array  # eigenvalues of the reduced matrix (psych's `values`)
    converged: bool
    iterations: int
    message: str = ""
    communality_iterations: list[float] = field(default_factory=list)


def _top_loadings(vals: Array, vecs: Array, nf: int) -> Array:
    return np.asarray(vecs[:, :nf] * np.sqrt(np.maximum(vals[:nf], 0.0)))


def _residual_fit(psi: Array, s: Array, nf: int, kind: str) -> float:
    """psych's ``fit.residuals`` for ``fm="minres"`` (off-diagonal) and ``fm="uls"`` (whole matrix)."""
    sm = s.copy()
    np.fill_diagonal(sm, 1.0 - psi)
    vals, vecs = eigh_desc(sm)
    vals = np.where(vals < EPS, 100 * EPS, vals)
    load = vecs[:, :nf] * np.sqrt(vals[:nf])
    resid = sm - load @ load.T
    if kind == "uls":
        return float((resid**2).sum())
    return float((resid[np.tril_indices(psi.size, -1)] ** 2).sum())


def _residual_grad(psi: Array, s: Array, nf: int) -> Array:
    """psych's ``FAgr.minres``: the diagonal of the reproduced minus the observed matrix."""
    vals, vecs = eigh_desc(s - np.diag(psi))
    load = _top_loadings(vals, vecs, nf)
    return np.asarray(np.diag(load @ load.T) + psi - np.diag(s))


def _ml_fn(psi: Array, s: Array, nf: int) -> float:
    """Maximum likelihood discrepancy (psych's ``FAfn``, as ``factanal``)."""
    sc = 1.0 / np.sqrt(psi)
    vals = np.linalg.eigvalsh(s * np.outer(sc, sc))[::-1]
    e = vals[nf:]
    return -(float(np.sum(np.log(e) - e)) - nf + s.shape[0])


def _ml_grad(psi: Array, s: Array, nf: int) -> Array:
    """Gradient of the ML discrepancy (psych's ``FAgr``)."""
    load = _ml_loadings(psi, s, nf)
    g = load @ load.T + np.diag(psi) - s
    return np.asarray(np.diag(g) / psi**2)


def _ml_loadings(psi: Array, s: Array, nf: int) -> Array:
    sc = 1.0 / np.sqrt(psi)
    sstar = s * np.outer(sc, sc)
    vals, vecs = eigh_desc(sstar)
    load = vecs[:, :nf] * np.sqrt(np.maximum(vals[:nf] - 1.0, 0.0))
    return np.asarray(np.sqrt(psi)[:, None] * load)


def _sign_columns(load: Array) -> Array:
    sign = np.sign(load.sum(axis=0))
    sign[sign == 0] = 1.0
    return np.asarray(load * sign)


def extract(
    r: Array, nf: int, method: str = "minres", max_iter: int = 50, min_err: float = 0.001
) -> Extraction:
    """Unrotated factor loadings, as ``psych:::fac`` (before rotation)."""
    p = r.shape[0]
    s_smc = smc(r)
    if method in ("minres", "uls", "ml"):
        upper = max(float(s_smc.max()), 1.0)
        start = np.clip(np.diag(r) - s_smc, 0.005, upper)
        # Same optimiser settings as psych's call to optim(method="L-BFGS-B"): parscale = 0.01,
        # factr = 1e7, pgtol = 0, lmm = 5, maxit = 100. This reproduces psych to about 1e-12.
        scale = 0.01
        if method == "ml":

            def fun(x: Array) -> float:
                return _ml_fn(x * scale, r, nf)

            def jac(x: Array) -> Array:
                return _ml_grad(x * scale, r, nf) * scale

        else:

            def fun(x: Array) -> float:
                return _residual_fit(x * scale, r, nf, method)

            def jac(x: Array) -> Array:
                return _residual_grad(x * scale, r, nf) * scale

        res = optimize.minimize(
            fun,
            start / scale,
            jac=jac,
            method="L-BFGS-B",
            bounds=[(0.005 / scale, upper / scale)] * p,
            options={"maxcor": 5, "ftol": 1e7 * EPS, "gtol": 0.0, "maxiter": 100},
        )
        res.x = res.x * scale
        psi = np.asarray(res.x)
        if method == "ml":
            load = _ml_loadings(psi, r, nf)
        else:
            vals, vecs = eigh_desc(r - np.diag(psi))
            load = _top_loadings(vals, vecs, nf)
        # psych never checks optim's convergence code; only hitting the iteration limit is a real failure
        # (a line-search stop happens at the optimum because psych's gradient is that of the full ULS fit).
        msg = str(res.message)
        conv = bool(res.success) or ("ITERATIONS" not in msg.upper() and int(res.nit) < 100)
        msg = "" if conv else msg
        iters = int(res.nit)
        model = load @ load.T
        s2 = r.copy()
        np.fill_diagonal(s2, np.diag(model))
        values = eigh_desc(s2)[0]
        comm_iter: list[float] = []
    elif method == "pa":
        rmat = r.copy()
        np.fill_diagonal(rmat, s_smc)
        comm = float(np.trace(rmat))
        err = comm
        i = 1
        comm_iter = []
        conv = True
        msg = ""
        vals = np.zeros(p)
        load = np.zeros((p, nf))
        while err > min_err:
            vals, vecs = eigh_desc(rmat)
            load = _top_loadings(vals, vecs, nf)
            new = np.diag(load @ load.T)
            comm1 = float(new.sum())
            np.fill_diagonal(rmat, new)
            err = abs(comm - comm1)
            if not np.isfinite(err):
                conv = False
                msg = "imaginary eigenvalue"
                break
            comm = comm1
            comm_iter.append(comm1)
            i += 1
            if i > max_iter:
                conv = err <= min_err
                if not conv:
                    msg = "maximum iteration exceeded"
                err = 0.0
        values = vals
        iters = i - 1
    else:  # pragma: no cover - checked by the caller
        raise ValueError(method)
    load = _sign_columns(load) if nf > 1 else (load if load.sum() >= 0 else -load)
    load = np.where(load == 0, 1e-15, load)
    return Extraction(
        loadings=np.asarray(load),
        values=np.asarray(values),
        converged=conv,
        iterations=iters,
        message=msg,
        communality_iterations=comm_iter,
    )


# ---------------------------------------------------------------------------------------------------
# Rotation
# ---------------------------------------------------------------------------------------------------


@dataclass
class Rotation:
    loadings: Array
    phi: Array | None
    rotmat: Array
    converged: bool
    iterations: int


def _vgq(name: str, lam: Array, delta: float = 0.01, gam: float = 0.0) -> tuple[Array, float]:
    if name == "oblimin":
        k = lam.shape[1]
        x = (lam**2) @ (1.0 - np.eye(k))
        if gam != 0:
            p = lam.shape[0]
            x = (np.eye(p) - gam / p) @ x
        return lam * x, float((lam**2 * x).sum() / 4.0)
    if name == "quartimax":
        return -(lam**3), float(-((lam**2) ** 2).sum() / 4.0)
    if name == "geomin":
        k = lam.shape[1]
        l2 = lam**2 + delta
        pro = np.exp(np.log(l2).sum(axis=1) / k)
        return (2.0 / k) * (lam / l2) * pro[:, None], float(pro.sum())
    raise ValueError(name)  # pragma: no cover


def gp_oblique(a: Array, criterion: str, eps: float = 1e-5, maxit: int = 1000, **args: float) -> Rotation:
    """``GPArotation::GPFoblq`` (oblique gradient projection), without normalisation."""
    tmat = np.eye(a.shape[1])
    al = 1.0
    lam = a @ np.linalg.inv(tmat).T
    gq, f = _vgq(criterion, lam, **args)
    g = -(lam.T @ gq @ np.linalg.inv(tmat)).T
    s = np.inf
    it = 0
    for it in range(maxit + 1):  # noqa: B007 - used after the loop
        gp = g - tmat @ np.diag(np.sum(tmat * g, axis=0))
        s = float(np.sqrt(np.sum(gp**2)))
        if s < eps:
            break
        al *= 2.0
        tmatt = tmat
        for _ in range(11):
            x = tmat - al * gp
            v = 1.0 / np.sqrt(np.sum(x**2, axis=0))
            tmatt = x * v
            lam = a @ np.linalg.inv(tmatt).T
            gq_t, f_t = _vgq(criterion, lam, **args)
            if f - f_t > 0.5 * s**2 * al:
                break
            al /= 2.0
        tmat = tmatt
        f = f_t
        g = -(lam.T @ gq_t @ np.linalg.inv(tmatt)).T
    return Rotation(
        loadings=np.asarray(lam),
        phi=np.asarray(tmat.T @ tmat),
        rotmat=np.asarray(np.linalg.inv(tmat).T),
        converged=s < eps,
        iterations=it,
    )


def gp_orthogonal(a: Array, criterion: str, eps: float = 1e-5, maxit: int = 1000, **args: float) -> Rotation:
    """``GPArotation::GPForth`` (orthogonal gradient projection), without normalisation."""
    tmat = np.eye(a.shape[1])
    al = 1.0
    lam = a @ tmat
    gq, f = _vgq(criterion, lam, **args)
    g = a.T @ gq
    s = np.inf
    it = 0
    for it in range(maxit + 1):  # noqa: B007 - used after the loop
        m = tmat.T @ g
        sym = (m + m.T) / 2.0
        gp = g - tmat @ sym
        s = float(np.sqrt(np.sum(gp**2)))
        if s < eps:
            break
        al *= 2.0
        tmatt = tmat
        for _ in range(11):
            x = tmat - al * gp
            u, _d, vt = np.linalg.svd(x)
            tmatt = u @ vt
            lam = a @ tmatt
            gq_t, f_t = _vgq(criterion, lam, **args)
            if f_t < f - 0.5 * s**2 * al:
                break
            al /= 2.0
        tmat = tmatt
        f = f_t
        g = a.T @ gq_t
    return Rotation(
        loadings=np.asarray(lam), phi=None, rotmat=np.asarray(tmat), converged=s < eps, iterations=it
    )


def varimax(x: Array, normalize: bool = True, eps: float = 1e-5) -> Rotation:
    """``stats::varimax`` (Kaiser normalisation on by default)."""
    nc = x.shape[1]
    p = x.shape[0]
    sc = np.sqrt((x**2).sum(axis=1)) if normalize else np.ones(p)
    xs = x / sc[:, None]
    tt = np.eye(nc)
    d = 0.0
    conv = False
    it = 0
    for it in range(1, 1001):  # noqa: B007 - used after the loop
        z = xs @ tt
        b = xs.T @ (z**3 - z @ np.diag((z**2).sum(axis=0)) / p)
        u, sv, vt = np.linalg.svd(b)
        tt = u @ vt
        dpast = d
        d = float(sv.sum())
        if d < dpast * (1 + eps):
            conv = True
            break
    z = (xs @ tt) * sc[:, None]
    return Rotation(loadings=np.asarray(z), phi=None, rotmat=np.asarray(tt), converged=conv, iterations=it)


def promax(x: Array, m: float = 4.0) -> Rotation:
    """``psych::kaiser(x, rotate="Promax")``: row-normalise, ``psych::Promax``, scale back."""
    h2 = (x**2).sum(axis=1)
    w = x / np.sqrt(h2)[:, None]
    vm = varimax(w)
    xv = vm.loadings
    q = xv * np.abs(xv) ** (m - 1)
    u = np.linalg.lstsq(xv, q, rcond=None)[0]
    d = np.diag(np.linalg.inv(u.T @ u))
    u = u * np.sqrt(d)
    z = xv @ u
    u_all = vm.rotmat @ u
    ui = np.linalg.inv(u_all)
    phi = ui @ ui.T
    return Rotation(
        loadings=np.asarray(z * np.sqrt(h2)[:, None]),
        phi=np.asarray(phi),
        rotmat=np.asarray(u_all),
        converged=vm.converged,
        iterations=vm.iterations,
    )


ORTHOGONAL = ("varimax", "quartimax", "geominT")
OBLIQUE = ("oblimin", "quartimin", "promax", "geominQ")


def rotate(load: Array, rotation: str) -> Rotation:
    """Rotate unrotated loadings the way ``psych::fa`` does for ``rotate=rotation``."""
    k = load.shape[1]
    if rotation == "none" or k < 2:
        return Rotation(loadings=load.copy(), phi=None, rotmat=np.eye(k), converged=True, iterations=0)
    if rotation == "varimax":
        return varimax(load)
    if rotation == "quartimax":
        return gp_orthogonal(load, "quartimax")
    if rotation == "geominT":
        return gp_orthogonal(load, "geomin", delta=0.01)
    if rotation in ("oblimin", "quartimin"):
        return gp_oblique(load, "oblimin", gam=0.0)
    if rotation == "geominQ":
        return gp_oblique(load, "geomin", delta=0.01)
    if rotation == "promax":
        return promax(load)
    raise ValueError(rotation)  # pragma: no cover


def order_and_sign(load: Array, phi: Array | None) -> tuple[Array, Array | None, Array]:
    """Flip each factor to a positive column sum, then order factors by variance explained (as psych)."""
    sign = np.sign(load.sum(axis=0))
    sign[sign == 0] = 1.0
    load = load * sign
    if phi is not None:
        phi = phi * np.outer(sign, sign)
    if load.shape[1] > 1:
        ev = np.diag(load.T @ load) if phi is None else np.diag(phi @ load.T @ load)
        order = np.argsort(-ev, kind="stable")
        load = load[:, order]
        if phi is not None:
            phi = phi[np.ix_(order, order)]
    else:
        order = np.array([0])
    return np.asarray(load), (None if phi is None else np.asarray(phi)), order


# ---------------------------------------------------------------------------------------------------
# Fit statistics (psych::fa.stats)
# ---------------------------------------------------------------------------------------------------


def _rmsea_bound(stat: float, df: float, target: float, n_obs: float) -> float:
    upper = max(n_obs, stat) + 2 * n_obs

    def fn(ncp: float) -> float:
        return float(stats.ncx2.cdf(stat, df, ncp) if ncp > 0 else stats.chi2.cdf(stat, df)) - target

    try:
        root = optimize.brentq(fn, 0.0, upper, xtol=1e-12)
    except ValueError:  # pragma: no cover - no sign change
        return float("nan")
    return float(np.sqrt(root / (n_obs - 1) / df))


def fit_stats(
    r: Array,
    load: Array,
    phi: Array | None,
    n_obs: float | None,
    np_obs: Array | None,
    alpha: float = 0.1,
) -> dict[str, Any]:
    """Every statistic ``psych::fa.stats`` reports (``alpha`` sets the RMSEA interval, 0.1 = 90%)."""
    p = r.shape[0]
    nf = load.shape[1]
    model = load @ load.T if phi is None else load @ phi @ load.T
    residual = r - model
    r2 = float((r * r).sum())
    rstar2 = float((residual * residual).sum())
    out: dict[str, Any] = {"residual": residual.copy()}
    dof = p * (p - 1) / 2 - p * nf + nf * (nf - 1) / 2
    out["dof"] = dof
    r2_off = r2 - float(np.trace(r))
    res0 = residual.copy()
    np.fill_diagonal(res0, 0.0)
    if np_obs is None:
        rstar_off = float((res0**2).sum())
        nobs = float("nan") if n_obs is None else float(n_obs)
        out["chi"] = rstar_off * nobs
        out["rms"] = float(np.sqrt(rstar_off / (p * (p - 1))))
        out["nh"] = nobs
        if dof > 0:
            out["EPVAL"] = float(stats.chi2.sf(out["chi"], dof))
            out["crms"] = float(np.sqrt(rstar_off / (2 * dof)))
            out["EBIC"] = out["chi"] - dof * np.log(nobs)
            out["ESABIC"] = out["chi"] - dof * np.log((nobs + 2) / 24)
    else:
        rstar_off = float((res0**2 * np_obs).sum())
        r2o = r * r * np_obs
        r2_off = float(r2o.sum() - np.trace(r2o))
        out["chi"] = rstar_off
        nh = float(1.0 / np.mean(1.0 / np_obs))
        out["nh"] = nh
        out["rms"] = float(np.sqrt(rstar_off / (nh * p * (p - 1))))
        if dof > 0:
            out["EPVAL"] = float(stats.chi2.sf(rstar_off, dof))
            out["crms"] = float(np.sqrt(rstar_off / (2 * nh * dof)))
            out["EBIC"] = rstar_off - dof * np.log(nh)
            out["ESABIC"] = rstar_off - dof * np.log((nh + 2) / 24)
    for key in ("EPVAL", "crms", "EBIC", "ESABIC"):
        out.setdefault(key, float("nan"))
    out["fit"] = 1 - rstar2 / r2
    out["fit_off"] = 1 - rstar_off / r2_off
    out["complexity"] = (load**2).sum(axis=1) ** 2 / (load**4).sum(axis=1)
    model2 = model.copy()
    np.fill_diagonal(model2, np.diag(r))
    model2, _ = cor_smooth(model2)
    rs, smoothed = cor_smooth(r)
    out["smoothed"] = smoothed
    try:
        minv_r = np.linalg.solve(model2, rs)
    except np.linalg.LinAlgError:  # pragma: no cover - singular model
        minv_r = np.eye(p)
    sign, logdet = np.linalg.slogdet(minv_r)
    objective = float(np.trace(minv_r) - logdet - p)
    out["objective"] = objective
    nm = None
    if n_obs is not None:
        nm = (n_obs - 1) - (2 * p + 5) / 6 - (2 * nf) / 3
        statistic = max(objective * nm, 0.0)
        out["STATISTIC"] = statistic
        out["PVAL"] = float(stats.chi2.sf(statistic, dof)) if dof > 0 else float("nan")
    else:
        out["STATISTIC"] = float("nan")
        out["PVAL"] = float("nan")
    s0, logdet0 = np.linalg.slogdet(rs)
    f0 = float(np.trace(rs) - logdet0 - p)
    out["null_model"] = f0
    out["null_dof"] = p * (p - 1) / 2
    out["null_chisq"] = float("nan")
    out["TLI"] = float("nan")
    out["RMSEA"] = (float("nan"), float("nan"), float("nan"))
    out["BIC"] = float("nan")
    out["SABIC"] = float("nan")
    if n_obs is not None and nm is not None:
        out["null_chisq"] = f0 * ((n_obs - 1) - (2 * p + 5) / 6)
        if dof > 0:
            mm = objective / dof
            m0 = f0 * 2 / (p * (p - 1))
            out["TLI"] = (m0 - mm) / (m0 - 1 / nm)
            chisq = out["STATISTIC"]
            rmsea = float(np.sqrt(max(chisq / (dof * n_obs) - 1 / (n_obs - 1), 0.0)))
            tail = alpha / 2
            lo = hi = 0.0
            if stats.chi2.cdf(chisq, dof) > tail:
                hi = _rmsea_bound(chisq, dof, tail, n_obs)
            if stats.chi2.cdf(chisq, dof) > 1 - tail:
                lo = _rmsea_bound(chisq, dof, 1 - tail, n_obs)
            if np.isfinite(hi) and hi < rmsea:
                hi = float("nan")
            if np.isfinite(lo) and lo > rmsea:  # pragma: no cover - numerical guard from psych
                lo = float("nan")
            out["RMSEA"] = (rmsea, lo, hi)
            out["BIC"] = chisq - dof * np.log(n_obs)
            out["SABIC"] = chisq - dof * np.log((n_obs + 2) / 24)
    # factor score adequacy (regression weights)
    struct = load if phi is None else load @ phi
    w = pinv(rs) @ struct
    r2_scores = np.diag(w.T @ struct)
    out["R2"] = r2_scores
    out["r_scores"] = cov2cor(w.T @ rs @ w)
    out["weights"] = w
    return out


# ---------------------------------------------------------------------------------------------------
# Factor scores (psych::factor.scores)
# ---------------------------------------------------------------------------------------------------


def score_weights(r: Array, load: Array, phi: Array | None, method: str) -> Array:
    """Weights that turn standardised item scores into factor scores."""
    nf = load.shape[1]
    ph = np.eye(nf) if phi is None else phi
    struct = load @ ph
    if method == "regression":
        try:
            return np.asarray(np.linalg.solve(r, struct))
        except np.linalg.LinAlgError:  # pragma: no cover - singular
            return np.asarray(pinv(r) @ struct)
    if method == "bartlett":
        h2 = np.diag(load @ ph @ load.T)
        inv_u2 = 1.0 / (1.0 - h2)
        fu = load * inv_u2[:, None]
        return np.asarray(fu @ np.linalg.inv(load.T @ fu))
    if method == "tenberge":
        lam = load @ mat_sqrt(ph)
        r5 = inv_mat_sqrt(r)
        rs, _ = cor_smooth(r)
        inv_r = np.linalg.inv(rs)
        c = r5 @ lam @ inv_mat_sqrt(lam.T @ inv_r @ lam)
        return np.asarray(r5 @ c @ mat_sqrt(ph))
    raise ValueError(method)  # pragma: no cover


def scale_columns(x: Array) -> Array:
    """R's ``scale(x)``: centre and divide by the sample SD, ignoring gaps."""
    mean = np.nanmean(x, axis=0)
    sd = np.nanstd(x, axis=0, ddof=1)
    return np.asarray((x - mean) / sd)


# ---------------------------------------------------------------------------------------------------
# KMO, Bartlett, MAP, parallel analysis
# ---------------------------------------------------------------------------------------------------


def kmo(r: Array) -> tuple[float, Array]:
    """Overall and per-variable measure of sampling adequacy (``psych::KMO``)."""
    try:
        q = np.linalg.inv(r)
    except np.linalg.LinAlgError:
        q = r.copy()
    q = cov2cor(q)
    np.fill_diagonal(q, 0.0)
    r0 = r.copy()
    np.fill_diagonal(r0, 0.0)
    s_r = float((r0**2).sum())
    s_q = float((q**2).sum())
    overall = s_r / (s_r + s_q)
    per = (r0**2).sum(axis=0) / ((r0**2).sum(axis=0) + (q**2).sum(axis=0))
    return overall, np.asarray(per)


def bartlett(r: Array, n: float) -> tuple[float, float, float]:
    """Bartlett's test that the correlation matrix is an identity (``psych::cortest.bartlett``)."""
    p = r.shape[0]
    r = r.copy()
    np.fill_diagonal(r, 1.0)
    sign, logdet = np.linalg.slogdet(r)
    stat = -logdet * (n - 1 - (2 * p + 5) / 6)
    df = p * (p - 1) / 2
    return float(stat), float(df), float(stats.chi2.sf(stat, df))


def velicer_map(r: Array, n: int = 8) -> tuple[Array, float]:
    """Velicer's minimum average partial (``psych::VSS(...)$map``), plus the step with no component removed."""
    p = r.shape[0]
    vals, vecs = eigh_desc(r)
    comp = vecs * np.sqrt(np.maximum(vals, 0.0))
    n1 = p - 1 if n >= p else n
    out = np.full(n, np.nan)
    for i in range(1, n1 + 1):
        c = r - comp[:, :i] @ comp[:, :i].T
        d = 1.0 / np.sqrt(np.diag(c))
        rstar = c * np.outer(d, d)
        np.fill_diagonal(rstar, 0.0)
        out[i - 1] = float((rstar**2).sum() / (p * (p - 1)))
    r0 = r.copy()
    np.fill_diagonal(r0, 0.0)
    step0 = float((r0**2).sum() / (p * (p - 1)))
    return out, step0


def fa_values(r: Array, method: str = "minres") -> Array:
    """Eigenvalues of the reduced correlation matrix after a one-factor fit (as ``fa.parallel``)."""
    return extract(r, 1, method).values


def first_not_above(observed: Array, threshold: Array) -> int:
    """How many leading values are above the threshold (psych's ``which(!(x > ci))[1] - 1``)."""
    above = observed > threshold
    if above.all():
        return int(above.size)
    return int(np.argmin(above))
