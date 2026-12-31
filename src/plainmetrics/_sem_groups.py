"""Multi-group CFA/SEM with a mean structure, for measurement invariance (as lavaan's ``group =``).

Every group has its own copy of the model. Parameters can be held equal across groups by type
(lavaan's ``group.equal``): ``"loadings"``, ``"intercepts"``, ``"residuals"``. As in lavaan, the
marker loading of each factor is fixed to 1 in every group, latent means are fixed to 0 in every
group unless the intercepts are held equal (then they are free in all groups but the first), and
the ML discrepancy adds the mean part ``(xbar - mu)' Sigma^-1 (xbar - mu)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from . import _sem_engine as E


@dataclass
class GroupFit:
    theta: np.ndarray
    converged: bool
    iterations: int
    chisq: float
    vcov: np.ndarray
    info_ok: bool
    sigmas: list[np.ndarray]
    mus: list[np.ndarray]
    entries: list[list[tuple[str, int, int, int, float]]]  # per group: (matrix, row, col, free, value)
    rows: list[list[tuple[str, str, str, str]]]  # per group: (lhs, op, rhs, kind) of each entry


class MultiGroupModel:
    """A model fitted to several groups at once, with equality constraints by parameter type."""

    def __init__(
        self,
        spec: E.Spec,
        covs: list[np.ndarray],
        means: list[np.ndarray],
        ns: list[int],
        equal: tuple[str, ...],
        partial: tuple[str, ...] = (),
    ) -> None:
        self.spec = spec
        self.covs, self.means, self.ns = covs, means, ns
        self.G = len(covs)
        self.p = len(spec.observed)
        self.m = len(spec.names)
        names = spec.names
        idx = {n: i for i, n in enumerate(names)}
        shared: dict[tuple[str, ...], int] = {}
        n_free = 0
        self.entries: list[list[tuple[str, int, int, int, float]]] = []
        self.rows: list[list[tuple[str, str, str, str]]] = []
        for g in range(self.G):
            ent: list[tuple[str, int, int, int, float]] = []
            rows: list[tuple[str, str, str, str]] = []
            for par in spec.params:
                if par.op == "=~":
                    mat, r, c, kind = "A", idx[par.rhs], idx[par.lhs], "loadings"
                elif par.op == "~":
                    mat, r, c, kind = "A", idx[par.lhs], idx[par.rhs], "regressions"
                else:
                    mat, r, c = "S", idx[par.lhs], idx[par.rhs]
                    if par.lhs == par.rhs:
                        kind = "residuals" if par.lhs in spec.observed else "lv.variances"
                    else:
                        kind = "residual.covariances" if par.lhs in spec.observed else "lv.covariances"
                same = kind in equal and f"{par.lhs}{par.op}{par.rhs}" not in partial
                if par.free < 0:
                    free = -1
                else:
                    key: tuple[str, ...] = ("p", str(par.free)) if same else ("g", str(g), str(par.free))
                    if par.label:
                        # as lavaan: one label in a multi-group model names the same parameter in every group
                        key = ("label", par.label)
                    if key not in shared:
                        shared[key] = n_free
                        n_free += 1
                    free = shared[key]
                ent.append((mat, r, c, free, par.value))
                rows.append((par.lhs, par.op, par.rhs, kind))
            for v in spec.observed:
                key = ("nu", v) if "intercepts" in equal and f"{v}~1" not in partial else ("nu", v, str(g))
                if key not in shared:
                    shared[key] = n_free
                    n_free += 1
                ent.append(("m", idx[v], 0, shared[key], np.nan))
                rows.append((v, "~1", "", "intercepts"))
            for f in spec.latent:
                if "intercepts" in equal and g > 0:
                    key = ("alpha", f, str(g))
                    shared[key] = n_free
                    n_free += 1
                    ent.append(("m", idx[f], 0, shared[key], np.nan))
                else:
                    ent.append(("m", idx[f], 0, -1, 0.0))
                rows.append((f, "~1", "", "means"))
            self.entries.append(ent)
            self.rows.append(rows)
        self.n_free = n_free

    # -- matrices ---------------------------------------------------------------------------------
    def implied(self, theta: np.ndarray, g: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        A = np.zeros((self.m, self.m))
        S = np.zeros((self.m, self.m))
        mv = np.zeros(self.m)
        for mat, r, c, free, value in self.entries[g]:
            v = theta[free] if free >= 0 else value
            if mat == "A":
                A[r, c] = v
            elif mat == "S":
                S[r, c] = v
                S[c, r] = v
            else:
                mv[r] = v
        B = np.linalg.inv(np.eye(self.m) - A)
        C = B @ S @ B.T
        return C[: self.p, : self.p], (B @ mv)[: self.p], B, mv

    def derivatives(self, theta: np.ndarray, g: int) -> tuple[np.ndarray, np.ndarray]:
        """dSigma (q, p, p) and dmu (q, p) of group g."""
        sigma, mu, B, mv = self.implied(theta, g)
        del sigma, mu
        p = self.p
        S = np.zeros((self.m, self.m))
        for mat, r, c, free, value in self.entries[g]:
            if mat == "S":
                v = theta[free] if free >= 0 else value
                S[r, c] = v
                S[c, r] = v
        C = B @ S @ B.T
        P = B[:p, :]
        Gm = C[:p, :]
        bm = B @ mv
        dS = np.zeros((self.n_free, p, p))
        dM = np.zeros((self.n_free, p))
        for mat, r, c, free, _ in self.entries[g]:
            if free < 0:
                continue
            if mat == "A":
                d = np.outer(P[:, r], Gm[:, c])
                dS[free] += d + d.T
                dM[free] += P[:, r] * bm[c]
            elif mat == "S":
                if r == c:
                    dS[free] += np.outer(P[:, r], P[:, r])
                else:
                    d = np.outer(P[:, r], P[:, c])
                    dS[free] += d + d.T
            else:
                dM[free] += P[:, r]
        return dS, dM

    def fmin(self, theta: np.ndarray) -> float:
        """Sum over groups of N_g * F_g (the chi-square at the optimum)."""
        total = 0.0
        for g in range(self.G):
            try:
                sigma, mu, _, _ = self.implied(theta, g)
            except np.linalg.LinAlgError:
                return np.inf
            f = E.f_ml(sigma, self.covs[g])
            if not np.isfinite(f):
                return np.inf
            d = self.means[g] - mu
            total += self.ns[g] * (f + float(d @ np.linalg.solve(sigma, d)))
        return total

    def score_info(self, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Score (-0.5 * gradient of the chi-square) and total expected information."""
        q = self.n_free
        score = np.zeros(q)
        info = np.zeros((q, q))
        for g in range(self.G):
            sigma, mu, _, _ = self.implied(theta, g)
            dS, dM = self.derivatives(theta, g)
            inv = np.linalg.inv(sigma)
            d = self.means[g] - mu
            # the mean part (xbar - mu)' Sigma^-1 (xbar - mu) also depends on Sigma
            W = inv - inv @ (self.covs[g] + np.outer(d, d)) @ inv
            n = self.ns[g]
            score += -0.5 * n * (np.einsum("ij,kji->k", W, dS) - 2 * dM @ (inv @ d))
            M = np.einsum("ij,kjl->kil", inv, dS)
            info += n * (0.5 * np.einsum("kij,lji->kl", M, M) + dM @ inv @ dM.T)
        return score, info


def fit_groups(model: MultiGroupModel, start: np.ndarray, max_iter: int = 1000) -> GroupFit:
    """Fisher scoring with step halving for a multi-group model."""
    theta = start.copy()
    f = model.fmin(theta)
    converged = False
    it = 0
    n = sum(model.ns)
    for it in range(1, max_iter + 1):  # noqa: B007 - used after the loop
        score, info = model.score_info(theta)
        if np.max(np.abs(score)) / n < 1e-10:
            converged = True
            break
        try:
            step = np.linalg.solve(info, score)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(info, score, rcond=None)[0]
        t = 1.0
        improved = False
        for _ in range(30):
            cand = theta + t * step
            f2 = model.fmin(cand)
            if np.isfinite(f2) and f2 <= f + 1e-10:
                theta, f = cand, f2
                improved = True
                break
            t /= 2
        if not improved:
            break
    score, info = model.score_info(theta)
    if not converged:
        converged = bool(np.max(np.abs(score)) / n < 1e-6)
    try:
        ev = np.linalg.eigvalsh(info)
        if ev.min() <= 1e-10 * max(1.0, ev.max()):
            raise np.linalg.LinAlgError
        vcov = np.linalg.inv(info)
        ok = True
    except np.linalg.LinAlgError:
        vcov = np.full_like(info, np.nan)
        ok = False
    sig, mus = [], []
    for g in range(model.G):
        s_, m_, _, _ = model.implied(theta, g)
        sig.append(s_)
        mus.append(m_)
    return GroupFit(theta, converged, it, f, vcov, ok, sig, mus, model.entries, model.rows)


def start_values(model: MultiGroupModel) -> np.ndarray:
    """Start from a single-group fit to the pooled within-group covariance matrix."""
    pooled = np.zeros_like(model.covs[0])
    for n, c in zip(model.ns, model.covs, strict=True):
        pooled += n * c
    pooled /= sum(model.ns)
    single = E.Model(model.spec, pooled)
    est = E.estimate(single)
    theta = np.zeros(model.n_free)
    for g in range(model.G):
        k = 0
        for (mat, r, _c, free, _), par in zip(
            model.entries[g], model.spec.params + [None] * 10**4, strict=False
        ):
            if free < 0:
                k += 1
                continue
            if mat in ("A", "S") and par is not None:
                theta[free] = est.theta[par.free] if par.free >= 0 else 0.0
            elif mat == "m":
                theta[free] = model.means[g][r] if r < model.p else 0.0
            k += 1
    return theta


def multigroup_fit_measures(model: MultiGroupModel, fit: GroupFit) -> dict[str, float]:
    """Fit measures of a multi-group model, as lavaan (RMSEA times sqrt(G), SRMR averaged by N)."""
    G, p, N = model.G, model.p, sum(model.ns)
    npar = model.n_free
    ndat = G * (p * (p + 1) // 2 + p)
    df = ndat - npar
    chisq = fit.chisq
    base = 0.0
    logl = 0.0
    logl_h1 = 0.0
    srmr = 0.0
    for g in range(G):
        cov, mean, n = model.covs[g], model.means[g], model.ns[g]
        base += n * E.f_ml(np.diag(np.diag(cov)), cov)
        sigma, mu = fit.sigmas[g], fit.mus[g]
        d = mean - mu
        logl += E.loglik(sigma, cov, n) - n / 2 * float(d @ np.linalg.solve(sigma, d))
        logl_h1 += E.loglik(cov, cov, n)
        sd = np.sqrt(np.diag(cov))
        low = np.tril_indices(p)
        std = (cov - sigma) / np.outer(sd, sd)
        srmr_g = np.sqrt((np.sum(std[low] ** 2) + np.sum((d / sd) ** 2)) / (len(low[0]) + p))
        srmr += n / N * srmr_g
    base_df = G * p * (p - 1) // 2
    out: dict[str, float] = {"npar": float(npar), "chisq": chisq, "df": float(df)}
    out["pvalue"] = float(stats.chi2.sf(chisq, df)) if df > 0 else np.nan
    out["baseline.chisq"] = base
    out["baseline.df"] = float(base_df)
    d_m, d_b = max(chisq - df, 0.0), max(base - base_df, 0.0)
    out["cfi"] = 1 - d_m / max(d_m, d_b) if max(d_m, d_b) > 0 else 1.0
    out["tli"] = ((base / base_df) - (chisq / df)) / ((base / base_df) - 1) if df > 0 else np.nan
    if df > 0:
        out["rmsea"] = float(np.sqrt(max((chisq / N) / df - 1 / N, 0.0)) * np.sqrt(G))
        lo, hi = E._rmsea_ci(chisq, df, N)
        out["rmsea.ci.lower"], out["rmsea.ci.upper"] = lo * np.sqrt(G), hi * np.sqrt(G)
        out["rmsea.pvalue"] = float(E.ncx2_sf(chisq, df, N * df * 0.05**2 / G))
    else:
        out["rmsea"] = out["rmsea.ci.lower"] = out["rmsea.ci.upper"] = 0.0
        out["rmsea.pvalue"] = np.nan
    out["srmr"] = float(srmr)
    out["logl"] = logl
    out["unrestricted.logl"] = logl_h1
    out["aic"] = -2 * logl + 2 * npar
    out["bic"] = -2 * logl + np.log(N) * npar
    return out
