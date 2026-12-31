"""Small shared helpers for the one-call model fitters added in 0.4.0.

They check inputs early and say plainly what is wrong, so a student sees
"column 'wage' is not in the data" instead of a long traceback.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

from ._hints import did_you_mean

_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")


def check_frame(data: Any, what: str = "data") -> pd.DataFrame:
    """Check that ``data`` is a non-empty pandas DataFrame."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError(f"{what} must be a pandas DataFrame, for example pd.read_csv('file.csv').")
    if data.empty:
        raise ValueError(f"{what} is empty.")
    return data


def check_formula(formula: Any) -> tuple[str, str]:
    """Split ``"y ~ x1 + x2"`` into ``("y", "x1 + x2")`` with clear errors."""
    if not isinstance(formula, str) or "~" not in formula:
        raise ValueError("formula must be text like 'y ~ x1 + x2'.")
    left, right = (part.strip() for part in formula.split("~", 1))
    if not left or not right:
        raise ValueError("formula needs an outcome on the left of ~ and predictors on the right.")
    return left, right


def check_column(data: pd.DataFrame, name: str, role: str) -> str:
    """Check that ``name`` is a column of ``data``."""
    if not isinstance(name, str) or name not in data.columns:
        cols = ", ".join(map(str, list(data.columns)[:12]))
        raise ValueError(
            f"The {role} column {name!r} is not in the data.{did_you_mean(name, data.columns)} Columns are: {cols}."
        )
    return name


def plain_outcome(left: str, data: pd.DataFrame) -> str:
    """The outcome must be one plain column name (no transformations)."""
    if not _NAME_RE.match(left):
        raise ValueError(
            f"Write the outcome as a plain column name, not {left!r}. Make a new column first, "
            "for example df['y2'] = np.log(df['y'])."
        )
    return check_column(data, left, "outcome")


def no_intercept(rhs: str) -> str:
    """The right-hand side without an intercept (for models that cannot have one)."""
    rhs = re.sub(r"(^|\+)\s*1\s*(?=\+|$)", r"\1", rhs).strip().strip("+").strip()
    if re.search(r"(^|\+|\s)(0|-\s*1)(\s|\+|$)", rhs):
        return rhs
    return "0 + " + rhs


def dummy_columns(X: np.ndarray) -> list[bool]:
    """Which columns of ``X`` hold only 0 and 1."""
    out = []
    for j in range(X.shape[1]):
        v = np.unique(X[:, j])
        out.append(bool(v.size == 2 and v[0] == 0 and v[1] == 1))
    return out


def average_effects(predict, X: np.ndarray, cols: list[int]) -> dict[int, np.ndarray]:
    """Average marginal effects of the columns ``cols`` of ``X``.

    ``predict(X)`` must return predictions, one row per case (a column per
    outcome category if there are several). For a 0/1 column the effect is the
    average change when it goes from 0 to 1; for other columns it is the
    average derivative, taken by central differences.
    """
    dummies = dummy_columns(X)
    out: dict[int, np.ndarray] = {}
    for j in cols:
        hi, lo = X.copy(), X.copy()
        if dummies[j]:
            hi[:, j], lo[:, j] = 1.0, 0.0
            step = 1.0
        else:
            h = 1e-5 * max(1.0, float(np.std(X[:, j])))
            hi[:, j] += h
            lo[:, j] -= h
            step = 2 * h
        diff = (np.asarray(predict(hi), dtype=float) - np.asarray(predict(lo), dtype=float)) / step
        out[j] = diff.mean(axis=0)
    return out


def pseudo_r2_lines(llf: float, llnull: float, df: int, alpha: float) -> tuple[list[tuple[str, str]], float]:
    """McFadden's pseudo R-squared and the likelihood ratio test, as (English, Indonesian) pairs."""
    from scipy import stats

    from ._result import format_number, p_phrase

    pr2 = 1.0 - llf / llnull if llnull else float("nan")
    lr = 2.0 * (llf - llnull)
    p = float(stats.chi2.sf(lr, df)) if df > 0 else float("nan")
    clear = p < alpha
    lines = [
        (
            f"McFadden's pseudo R-squared is {format_number(pr2)}. It runs lower than an OLS R-squared; "
            "values from 0.2 to 0.4 already indicate a very good fit (McFadden, 1979).",
            f"Pseudo R-kuadrat McFadden adalah {format_number(pr2)}. Nilainya lebih rendah daripada R-kuadrat "
            "OLS; nilai 0,2 sampai 0,4 sudah menandakan kecocokan yang sangat baik (McFadden, 1979).",
        ),
        (
            "Compared with a model with no predictors, these predictors "
            + ("clearly improve" if clear else "do not clearly improve")
            + f" the fit (likelihood ratio chi-squared = {format_number(lr)}, df = {df}, {p_phrase(p)}).",
            "Dibandingkan model tanpa prediktor, prediktor-prediktor ini "
            + ("jelas memperbaiki" if clear else "tidak jelas memperbaiki")
            + f" kecocokan model (rasio likelihood chi-kuadrat = {format_number(lr)}, df = {df}, {p_phrase(p)}).",
        ),
    ]
    return lines, pr2
