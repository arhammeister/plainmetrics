"""Number crunching shared by the conjoint analyses: coding, least squares, conditional logit.

Private helpers for :mod:`plainmetrics.conjoint`. Nothing here prints text.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

CODINGS = ("effects", "dummy")


def _fmt_cols(columns: Any) -> str:
    return ", ".join(str(c) for c in columns)


def check_frame(data: Any, needed: list[str], what: str = "data") -> pd.DataFrame:
    """A DataFrame with all the needed columns, or a clear error."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError(
            f"{what} must be a pandas DataFrame with one row per rating or per alternative shown; "
            f"got {type(data).__name__}."
        )
    missing = [c for c in needed if c not in data.columns]
    if missing:
        raise KeyError(
            f"Column(s) {_fmt_cols(missing)} not found in {what}. The columns are: {_fmt_cols(data.columns)}."
        )
    return data


def check_coding(coding: str) -> str:
    if coding not in CODINGS:
        raise ValueError(
            f"coding must be 'effects' (part-worths of each attribute add up to zero) or 'dummy' "
            f"(the first level of each attribute is the zero baseline); got {coding!r}."
        )
    return coding


def _natural_levels(values: pd.Series) -> list[Any]:
    """Levels in a sensible order: categories as defined, numbers sorted, text in order of first use."""
    if isinstance(values.dtype, pd.CategoricalDtype):
        used = set(values.dropna().unique())
        return [c for c in values.cat.categories if c in used]
    vals = values.dropna()
    if pd.api.types.is_numeric_dtype(vals):
        return sorted(vals.unique().tolist())
    return list(dict.fromkeys(vals.tolist()))


@dataclass
class Coder:
    """Turns attribute columns into model columns and back into part-worths.

    ``params`` are the model coefficients without the constant. ``L`` maps them to
    the part-worth of every level (``partworths = L @ params``).
    """

    attributes: list[str]
    levels: dict[str, list[Any]]
    coding: str
    linear: list[str] = field(default_factory=list)
    columns: list[str] = field(default_factory=list)
    L: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    level_index: list[tuple[str, Any]] = field(default_factory=list)

    @classmethod
    def build(
        cls,
        data: pd.DataFrame,
        attributes: list[str],
        coding: str,
        levels: dict[str, list[Any]] | None = None,
        linear: list[str] | None = None,
    ) -> Coder:
        levels = dict(levels or {})
        linear = list(linear or [])
        for name in levels:
            if name not in attributes:
                raise KeyError(
                    f"levels= names {name!r}, which is not one of the attributes ({_fmt_cols(attributes)})."
                )
        for name in linear:
            if name not in attributes:
                raise KeyError(
                    f"linear= names {name!r}, which is not one of the attributes ({_fmt_cols(attributes)})."
                )
            if not pd.api.types.is_numeric_dtype(data[name]):
                raise TypeError(
                    f"Attribute {name!r} is treated as a number (linear), but its values are not numbers. "
                    "Remove it from linear= to treat each value as its own level."
                )
        out: dict[str, list[Any]] = {}
        for a in attributes:
            col = data[a]
            if col.isna().any():
                raise ValueError(
                    f"Attribute {a!r} has {int(col.isna().sum())} missing value(s). Every profile needs a level "
                    "for every attribute; fill them in or drop those rows."
                )
            used = _natural_levels(col)
            if a in levels:
                given = list(levels[a])
                unknown = [v for v in used if v not in given]
                if unknown:
                    raise ValueError(
                        f"Attribute {a!r} has value(s) {_fmt_cols(unknown)} that are not in levels[{a!r}] "
                        f"({_fmt_cols(given)}). Add them to the list."
                    )
                order = [v for v in given if v in used]
            else:
                order = used
            if a not in linear and len(order) < 2:
                raise ValueError(
                    f"Attribute {a!r} has only one level ({_fmt_cols(order)}), so it cannot affect preferences. "
                    "Drop it from attributes."
                )
            out[a] = order
        coder = cls(attributes=list(attributes), levels=out, coding=coding, linear=linear)
        coder._make_map()
        return coder

    def _make_map(self) -> None:
        cols: list[str] = []
        blocks: list[np.ndarray] = []
        index: list[tuple[str, Any]] = []
        for a in self.attributes:
            lv = self.levels[a]
            if a in self.linear:
                cols.append(a)
                blocks.append(np.array([[float(v)] for v in lv]))
                index += [(a, v) for v in lv]
                continue
            k = len(lv)
            if self.coding == "effects":
                m = np.vstack([np.eye(k - 1), -np.ones((1, k - 1))])
                cols += [f"{a}[{v}]" for v in lv[:-1]]
            else:
                m = np.vstack([np.zeros((1, k - 1)), np.eye(k - 1)])
                cols += [f"{a}[{v}]" for v in lv[1:]]
            blocks.append(m)
            index += [(a, v) for v in lv]
        p = sum(b.shape[1] for b in blocks)
        L = np.zeros((len(index), p))
        r = c = 0
        for b in blocks:
            L[r : r + b.shape[0], c : c + b.shape[1]] = b
            r += b.shape[0]
            c += b.shape[1]
        self.columns = cols
        self.L = L
        self.level_index = index

    @property
    def n_params(self) -> int:
        """Number of model coefficients, without the constant."""
        return len(self.columns)

    def attribute_rows(self, attribute: str) -> list[int]:
        return [i for i, (a, _) in enumerate(self.level_index) if a == attribute]

    def attribute_cols(self, attribute: str) -> list[int]:
        out: list[int] = []
        c = 0
        for a in self.attributes:
            width = 1 if a in self.linear else len(self.levels[a]) - 1
            if a == attribute:
                out = list(range(c, c + width))
            c += width
        return out

    def encode(self, frame: pd.DataFrame, what: str = "data") -> np.ndarray:
        """Model columns (without the constant) for each row of ``frame``."""
        check_frame(frame, self.attributes, what)
        parts: list[np.ndarray] = []
        for a in self.attributes:
            values = frame[a]
            if a in self.linear:
                if not pd.api.types.is_numeric_dtype(values):
                    raise TypeError(f"Attribute {a!r} must be numbers in {what}.")
                parts.append(values.to_numpy(dtype=float).reshape(-1, 1))
                continue
            lv = self.levels[a]
            pos = {v: i for i, v in enumerate(lv)}
            codes = []
            for v in values.tolist():
                if v not in pos:
                    raise ValueError(
                        f"In {what}, attribute {a!r} has the level {v!r}, which the analysis did not see. "
                        f"Known levels: {_fmt_cols(lv)}."
                    )
                codes.append(pos[v])
            block = self.L[self.attribute_rows(a)][:, self.attribute_cols(a)]
            parts.append(block[np.asarray(codes, dtype=int)])
        return np.hstack(parts) if parts else np.zeros((len(frame), 0))

    def partworths(self, params: np.ndarray) -> np.ndarray:
        return self.L @ np.asarray(params, dtype=float)


def ranges(coder: Coder, partworths: np.ndarray) -> np.ndarray:
    """Range (best minus worst part-worth) of each attribute. Works on a vector or a matrix of rows."""
    pw = np.atleast_2d(partworths)
    out = np.zeros((pw.shape[0], len(coder.attributes)))
    for j, a in enumerate(coder.attributes):
        rows = coder.attribute_rows(a)
        out[:, j] = pw[:, rows].max(axis=1) - pw[:, rows].min(axis=1)
    return out


def importance(coder: Coder, partworths: np.ndarray) -> np.ndarray:
    """Range share of each attribute in percent (rows of a matrix, or one vector)."""
    rg = ranges(coder, partworths)
    total = rg.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(total > 0, 100.0 * rg / total, np.nan)


# ---------------------------------------------------------------------------------------------------
# Least squares
# ---------------------------------------------------------------------------------------------------


@dataclass
class OLSFit:
    coef: np.ndarray
    cov: np.ndarray
    fitted: np.ndarray
    resid: np.ndarray
    rss: float
    tss: float
    n: int
    k: int
    rank: int

    @property
    def df_resid(self) -> int:
        return self.n - self.k

    @property
    def r2(self) -> float:
        return float(1 - self.rss / self.tss) if self.tss > 0 else float("nan")

    @property
    def adj_r2(self) -> float:
        if self.df_resid <= 0 or not self.tss > 0:
            return float("nan")
        return float(1 - (self.rss / self.df_resid) / (self.tss / (self.n - 1)))

    @property
    def sigma2(self) -> float:
        return self.rss / self.df_resid if self.df_resid > 0 else float("nan")


def ols(X: np.ndarray, y: np.ndarray, with_cov: bool = True) -> OLSFit:
    """Ordinary least squares with a constant already in ``X``'s first column."""
    n, k = X.shape
    coef, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    fitted = X @ coef
    resid = y - fitted
    rss = float(resid @ resid)
    tss = float(((y - y.mean()) ** 2).sum())
    ok = with_cov and n - k > 0 and rank == k
    cov = rss / (n - k) * np.linalg.inv(X.T @ X) if ok else np.full((k, k), np.nan)
    return OLSFit(coef=coef, cov=cov, fitted=fitted, resid=resid, rss=rss, tss=tss, n=n, k=k, rank=int(rank))


# ---------------------------------------------------------------------------------------------------
# Conditional logit (McFadden)
# ---------------------------------------------------------------------------------------------------


@dataclass
class LogitFit:
    coef: np.ndarray
    cov: np.ndarray
    cov_robust: np.ndarray | None
    loglik: float
    loglik0: float
    iterations: int
    converged: bool
    prob: np.ndarray


def _set_sums(values: np.ndarray, sets: np.ndarray, n_sets: int) -> np.ndarray:
    out = np.zeros((n_sets,) + values.shape[1:])
    np.add.at(out, sets, values)
    return out


def clogit(
    X: np.ndarray,
    chosen: np.ndarray,
    sets: np.ndarray,
    clusters: np.ndarray | None = None,
    tol: float = 1e-10,
    max_iter: int = 100,
) -> LogitFit:
    """McFadden's conditional logit by Newton-Raphson.

    ``sets`` holds the choice-set number (0..S-1) of each row; exactly one row per set
    is chosen. ``clusters`` (0..G-1, usually the respondent) gives the cluster-robust
    (sandwich) covariance as in ``survival::clogit(..., cluster = id)``.
    """
    n, k = X.shape
    n_sets = int(sets.max()) + 1
    sizes = np.bincount(sets, minlength=n_sets).astype(float)
    loglik0 = float(-np.log(sizes).sum())
    beta = np.zeros(k)
    converged = False
    iterations = 0
    ll = loglik0
    prob = 1.0 / sizes[sets]
    H = np.eye(k)
    for _ in range(max_iter):
        iterations += 1
        v = X @ beta
        vmax = _set_sums_max(v, sets, n_sets)
        e = np.exp(v - vmax[sets])
        denom = _set_sums(e, sets, n_sets)
        prob = e / denom[sets]
        ll = float((chosen * (v - vmax[sets])).sum() - np.log(denom).sum())
        xbar = _set_sums(prob[:, None] * X, sets, n_sets)
        resid_x = X - xbar[sets]
        grad = (chosen[:, None] * resid_x).sum(axis=0)
        H = (prob[:, None] * resid_x).T @ resid_x
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError as err:
            raise ValueError(
                "The choice model cannot be estimated: some attribute columns are perfectly related "
                "(for example a level that is never shown, or two attributes that always change together). "
                "Check the design."
            ) from err
        # halve the step while the log-likelihood falls
        new = beta + step
        for _ in range(30):
            vn = X @ new
            vmn = _set_sums_max(vn, sets, n_sets)
            dn = _set_sums(np.exp(vn - vmn[sets]), sets, n_sets)
            lln = float((chosen * (vn - vmn[sets])).sum() - np.log(dn).sum())
            if lln >= ll - 1e-12:
                break
            step = step / 2
            new = beta + step
        beta = new
        if float(np.abs(step).max()) < tol or abs(float(grad @ step)) < tol * 1e-2:
            converged = True
            break
    # final quantities at beta
    v = X @ beta
    vmax = _set_sums_max(v, sets, n_sets)
    e = np.exp(v - vmax[sets])
    denom = _set_sums(e, sets, n_sets)
    prob = e / denom[sets]
    ll = float((chosen * (v - vmax[sets])).sum() - np.log(denom).sum())
    xbar = _set_sums(prob[:, None] * X, sets, n_sets)
    resid_x = X - xbar[sets]
    H = (prob[:, None] * resid_x).T @ resid_x
    cov = np.linalg.inv(H)
    cov_robust = None
    if clusters is not None:
        # score of each set: x_chosen - xbar (the chosen row carries it)
        scores = chosen[:, None] * resid_x
        n_cl = int(clusters.max()) + 1
        g = np.zeros((n_cl, k))
        np.add.at(g, clusters, scores)
        meat = g.T @ g
        cov_robust = cov @ meat @ cov
    return LogitFit(
        coef=beta,
        cov=cov,
        cov_robust=cov_robust,
        loglik=ll,
        loglik0=loglik0,
        iterations=iterations,
        converged=converged,
        prob=prob,
    )


def _set_sums_max(v: np.ndarray, sets: np.ndarray, n_sets: int) -> np.ndarray:
    out = np.full(n_sets, -np.inf)
    np.maximum.at(out, sets, v)
    return out


# ---------------------------------------------------------------------------------------------------
# Designs
# ---------------------------------------------------------------------------------------------------


def orthonormal_contrasts(k: int) -> np.ndarray:
    """k x (k-1) contrasts, orthogonal to the constant, each with mean square 1 over the k levels."""
    m = np.vstack([np.eye(k - 1), -np.ones((1, k - 1))])
    m = m - m.mean(axis=0)
    q, _ = np.linalg.qr(m)
    return q[:, : k - 1] * np.sqrt(k)


def design_matrix(codes: np.ndarray, n_levels: list[int]) -> np.ndarray:
    """Constant plus orthonormal contrasts for integer level codes (rows x attributes)."""
    parts = [np.ones((codes.shape[0], 1))]
    for j, k in enumerate(n_levels):
        parts.append(orthonormal_contrasts(k)[codes[:, j]])
    return np.hstack(parts)


def d_efficiency(codes: np.ndarray, n_levels: list[int]) -> float:
    """D-efficiency in percent: 100 / (N * det((X'X)^-1)^(1/p)) with orthonormal coding (Kuhfeld et al., 1994)."""
    X = design_matrix(codes, n_levels)
    n, p = X.shape
    sign, logdet = np.linalg.slogdet(X.T @ X)
    if sign <= 0 or n < p:
        return 0.0
    return float(100.0 / (n * np.exp(-logdet / p)))


def fedorov(
    candidates: np.ndarray, n_levels: list[int], n_runs: int, seed: int = 0, n_starts: int = 20
) -> np.ndarray:
    """Rows of ``candidates`` (level codes) chosen by Fedorov exchange to maximise det(X'X)."""
    rng = np.random.default_rng(seed)
    C = design_matrix(candidates, n_levels)
    n_cand, p = C.shape
    best_idx: np.ndarray | None = None
    best_val = -np.inf
    for _ in range(n_starts):
        idx = rng.choice(n_cand, size=n_runs, replace=n_runs > n_cand)
        improved = True
        sweeps = 0
        while improved and sweeps < 100:
            improved = False
            sweeps += 1
            for i in range(n_runs):
                M = C[idx].T @ C[idx]
                sign, _ = np.linalg.slogdet(M)
                if sign <= 0:
                    M = M + 1e-6 * np.eye(p)
                Minv = np.linalg.inv(M)
                x = C[idx[i]]
                d_x = float(x @ Minv @ x)
                d_c = np.einsum("ij,jk,ik->i", C, Minv, C)
                d_xc = C @ (Minv @ x)
                # Fedorov (1972): det after swapping x out and c in, relative to det(M)
                delta = (1 + d_c) * (1 - d_x) + d_xc**2 - 1
                j = int(np.argmax(delta))
                if delta[j] > 1e-9:
                    idx[i] = j
                    improved = True
        val = _logdet(C[idx])
        if val > best_val + 1e-9:
            best_val = val
            best_idx = idx.copy()
    assert best_idx is not None  # noqa: S101 - n_starts >= 1
    return np.sort(best_idx)


def _logdet(X: np.ndarray) -> float:
    sign, logdet = np.linalg.slogdet(X.T @ X)
    return float(logdet) if sign > 0 else -np.inf
