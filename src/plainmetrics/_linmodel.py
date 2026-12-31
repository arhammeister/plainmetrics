"""Small linear-model engine for ANOVA, ANCOVA, MANOVA and repeated measures.

Design matrices are built here with numpy instead of formula strings, so
column names from a data file are never evaluated as code.

Factors use sum-to-zero coding (as R's ``contr.sum``), covariates enter as
numbers, and interactions are products of their parts' columns. Sums of
squares of Type I, II and III match ``car::Anova`` with ``contr.sum``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Term:
    name: str
    parts: tuple[str, ...]
    columns: np.ndarray  # n x df


def sum_code(values: pd.Series) -> tuple[np.ndarray, list[str]]:
    """Sum-to-zero dummy columns: level j gets 1, the last level gets -1."""
    levels = list(values.cat.categories) if hasattr(values, "cat") else list(pd.unique(values))
    if len(levels) < 2:
        raise ValueError(f"Factor {values.name!r} needs at least 2 levels; got {len(levels)}.")
    cols = np.zeros((len(values), len(levels) - 1))
    v = values.to_numpy()
    for j, level in enumerate(levels[:-1]):
        cols[:, j] = (v == level).astype(float)
    cols[v == levels[-1], :] = -1.0
    return cols, [str(x) for x in levels]


def build_terms(
    df: pd.DataFrame, factors: list[str], covariates: list[str], interactions: bool = True
) -> tuple[list[Term], dict[str, list[str]]]:
    """Main effects of factors and covariates, plus all interactions among factors."""
    base: dict[str, np.ndarray] = {}
    levels: dict[str, list[str]] = {}
    for f in factors:
        base[f], levels[f] = sum_code(df[f])
    for c in covariates:
        x = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float)
        base[c] = (x - x.mean()).reshape(-1, 1)
    terms = [Term(f, (f,), base[f]) for f in factors]
    if interactions and len(factors) > 1:
        from itertools import combinations

        for order in range(2, len(factors) + 1):
            for combo in combinations(factors, order):
                cols = base[combo[0]]
                for f in combo[1:]:
                    cols = np.einsum("ni,nj->nij", cols, base[f]).reshape(len(df), -1)
                terms.append(Term(":".join(combo), combo, cols))
    terms += [Term(c, (c,), base[c]) for c in covariates]
    return terms, levels


def design(terms: list[Term], n: int) -> np.ndarray:
    cols = [np.ones((n, 1))] + [t.columns for t in terms]
    return np.hstack(cols)


def rss(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Residual sum of squares (or SSCP matrix for several outcomes)."""
    Y = Y.reshape(Y.shape[0], -1)
    beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
    r = Y - X @ beta
    return r.T @ r


def rank(X: np.ndarray) -> int:
    return int(np.linalg.matrix_rank(X))


def hypothesis_sscp(
    terms: list[Term], Y: np.ndarray, typ: int
) -> tuple[dict[str, np.ndarray], np.ndarray, int]:
    """Hypothesis SSCP matrix for every term, the error SSCP, and error df.

    Works for one outcome (1 x 1 matrices) or several (MANOVA).
    """
    n = Y.shape[0]
    Y = Y.reshape(n, -1)
    full = design(terms, n)
    E = rss(full, Y)
    df_err = n - rank(full)
    H: dict[str, np.ndarray] = {}
    for i, t in enumerate(terms):
        if typ == 3:
            others = [u for u in terms if u is not t]
            H[t.name] = rss(design(others, n), Y) - E
        elif typ == 2:
            keep = [u for u in terms if not set(t.parts) <= set(u.parts)]
            H[t.name] = rss(design(keep, n), Y) - rss(design(keep + [t], n), Y)
        elif typ == 1:
            before = terms[:i]
            H[t.name] = rss(design(before, n), Y) - rss(design(before + [t], n), Y)
        else:
            raise ValueError("typ must be 1, 2 or 3.")
    return H, E, df_err


def term_df(t: Term) -> int:
    return int(np.linalg.matrix_rank(t.columns))


def helmert(k: int) -> np.ndarray:
    """k x (k-1) orthonormal contrasts (columns sum to zero)."""
    m = np.zeros((k, k - 1))
    for j in range(1, k):
        m[:j, j - 1] = 1.0
        m[j, j - 1] = -j
        m[:, j - 1] /= np.sqrt(j * (j + 1))
    return m
