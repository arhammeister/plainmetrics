"""A small least-squares engine with clustered standard errors, shared by the
research-design estimators (difference-in-differences, event studies).

Clustered standard errors use the CR1 small-sample correction
``G/(G-1) * (N-1)/(N-K)``, where fixed effects nested inside the clusters are
left out of K. That is the default of R's ``fixest`` and of Stata's
``xtreg, fe vce(cluster)``. Inference uses the t distribution with G - 1
degrees of freedom.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class OLSFit:
    names: list[str]
    params: np.ndarray
    cov: np.ndarray
    df: float
    nobs: int
    n_clusters: int | None
    resid: np.ndarray
    r2: float
    k_used: int

    def se(self) -> np.ndarray:
        return np.sqrt(np.diag(self.cov))

    def row(self, name: str, alpha: float = 0.05) -> dict[str, float]:
        i = self.names.index(name)
        b = float(self.params[i])
        s = float(np.sqrt(self.cov[i, i]))
        tval = b / s if s > 0 else np.nan
        p = float(2 * stats.t.sf(abs(tval), self.df)) if np.isfinite(tval) else np.nan
        q = stats.t.ppf(1 - alpha / 2, self.df)
        return {"estimate": b, "se": s, "t": tval, "p_value": p, "low": b - q * s, "high": b + q * s}

    def wald(self, names: list[str]) -> tuple[float, float, int]:
        """F test that the named coefficients are all zero (F with q and df degrees of freedom)."""
        idx = [self.names.index(n) for n in names]
        b = self.params[idx]
        v = self.cov[np.ix_(idx, idx)]
        w = float(b @ np.linalg.solve(v, b))
        q = len(idx)
        f = w / q
        return f, float(stats.f.sf(f, q, self.df)), q


def fit_ols(
    y: np.ndarray,
    x: pd.DataFrame,
    fe: list[np.ndarray] | None = None,
    cluster: np.ndarray | None = None,
    nested_k: int = 0,
    weights: np.ndarray | None = None,
) -> OLSFit:
    """OLS of y on x plus dummy fixed effects, with clustered (or HC1) standard errors.

    ``nested_k`` is how many fixed-effect columns are nested in the clusters
    (they are left out of K in the small-sample correction).
    """
    blocks = [x.to_numpy(float)]
    names = list(x.columns)
    for codes in fe or []:
        levels, inv = np.unique(codes, return_inverse=True)
        d = np.zeros((len(codes), len(levels)))
        d[np.arange(len(codes)), inv] = 1.0
        blocks.append(d[:, 1:])  # drop one level per factor (the constant absorbs it)
        names += [f"_fe{len(names)}_{j}" for j in range(d.shape[1] - 1)]
    X = np.column_stack(blocks)
    w = np.ones(len(y)) if weights is None else np.asarray(weights, float)
    sw = np.sqrt(w)
    Xw = X * sw[:, None]
    yw = y * sw
    # Drop columns that are exact copies of others (rank check), keeping the first.
    q, r = np.linalg.qr(Xw)
    keep = np.abs(np.diag(r)) > 1e-9 * max(1.0, np.abs(np.diag(r)).max())
    Xk = Xw[:, keep]
    xtx_inv = np.linalg.pinv(Xk.T @ Xk)
    beta = xtx_inv @ Xk.T @ yw
    resid_w = yw - Xk @ beta
    n, k = Xk.shape
    if cluster is not None:
        levels, g = np.unique(cluster, return_inverse=True)
        G = len(levels)
        scores = np.zeros((G, k))
        np.add.at(scores, g, Xk * resid_w[:, None])
        meat = scores.T @ scores
        k_eff = k - nested_k
        adj = G / (G - 1) * (n - 1) / (n - k_eff)
        cov = adj * xtx_inv @ meat @ xtx_inv
        df = G - 1
    else:
        G = None
        meat = (Xk * (resid_w**2)[:, None]).T @ Xk
        cov = n / (n - k) * xtx_inv @ meat @ xtx_inv
        df = n - k
    full_b = np.full(X.shape[1], np.nan)
    full_b[keep] = beta
    full_cov = np.full((X.shape[1], X.shape[1]), np.nan)
    full_cov[np.ix_(keep, keep)] = cov
    yc = yw - np.average(y, weights=w) * sw
    r2 = 1 - float(resid_w @ resid_w) / float(yc @ yc) if float(yc @ yc) > 0 else np.nan
    return OLSFit(
        names=names,
        params=full_b,
        cov=full_cov,
        df=float(df),
        nobs=int(n),
        n_clusters=None if G is None else int(G),
        resid=resid_w / sw,
        r2=r2,
        k_used=int(k),
    )
