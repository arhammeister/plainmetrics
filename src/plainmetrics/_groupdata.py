"""Turn the ways people hold group data into clean arrays, with helpful errors.

Group tests accept data in three shapes, so students can use whatever they have:

- separate lists or arrays: ``pm.mann_whitney(a, b)``;
- a dict of name to values: ``pm.kruskal_wallis({"A": a, "B": b, "C": c})``;
- a long DataFrame with an outcome column and a group column:
  ``pm.kruskal_wallis(df, y="score", group="class")``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ._hints import did_you_mean

ALTERNATIVES = ("two-sided", "less", "greater")


def check_alternative(alternative: str) -> str:
    alt = {"two.sided": "two-sided", "two_sided": "two-sided"}.get(alternative, alternative)
    if alt not in ALTERNATIVES:
        raise ValueError(
            f"alternative must be one of {ALTERNATIVES}; got {alternative!r}. Use 'two-sided' unless you "
            "decided the direction before seeing the data."
        )
    return alt


def check_conf(conf_level: float) -> float:
    conf = float(conf_level)
    if not 0 < conf < 1:
        raise ValueError("conf_level must be between 0 and 1, for example 0.95.")
    return conf


def clean(x: Any, name: str = "values", minimum: int = 1) -> np.ndarray:
    """A 1-D float array with missing values dropped."""
    if isinstance(x, (pd.Series, pd.Index)):
        arr = pd.to_numeric(pd.Series(x), errors="coerce").to_numpy(dtype=float)
    else:
        try:
            arr = np.asarray(x, dtype=float).ravel()
        except (TypeError, ValueError) as err:
            raise TypeError(
                f"{name} must be numbers (a list, array or column). Text values such as group labels "
                "belong in group=, not in the values."
            ) from err
    arr = arr[np.isfinite(arr)]
    if arr.size < minimum:
        raise ValueError(f"{name} needs at least {minimum} non-missing values; got {arr.size}.")
    return arr


def samples_from(
    args: tuple, data: Any = None, y: str | None = None, group: str | None = None, minimum: int = 1
) -> tuple[list[str], list[np.ndarray]]:
    """Read k groups from arrays, a dict, or a DataFrame with ``y`` and ``group``."""
    if isinstance(data, pd.DataFrame) or (args and isinstance(args[0], pd.DataFrame)):
        df = data if isinstance(data, pd.DataFrame) else args[0]
        if y is None or group is None:
            raise ValueError(
                "With a DataFrame, name the outcome and the group columns, for example "
                "y='score', group='class'."
            )
        for col in (y, group):
            if col not in df.columns:
                raise KeyError(
                    f"Column {col!r} is not in the data.{did_you_mean(col, df.columns)} Columns: {list(df.columns)}."
                )
        sub = df[[y, group]].dropna()
        names, out = [], []
        levels = sub[group].cat.categories if hasattr(sub[group], "cat") else pd.unique(sub[group])
        for level in levels:
            vals = sub.loc[sub[group] == level, y]
            if len(vals) == 0:
                continue
            names.append(str(level))
            out.append(clean(vals, f"group {level!r}", minimum))
        return names, out
    if len(args) == 1 and isinstance(args[0], dict):
        d = args[0]
        return [str(k) for k in d], [clean(v, f"group {k!r}", minimum) for k, v in d.items()]
    if len(args) == 1 and isinstance(args[0], (list, tuple)) and args[0] and np.ndim(args[0][0]) == 1:
        args = tuple(args[0])
    names = [f"group {i + 1}" for i in range(len(args))]
    for i, a in enumerate(args):
        if isinstance(a, pd.Series) and a.name is not None:
            names[i] = str(a.name)
    if len(set(names)) < len(names):
        names = [f"group {i + 1}" for i in range(len(args))]
    return names, [clean(a, names[i], minimum) for i, a in enumerate(args)]


def need_groups(samples: list[np.ndarray], k_min: int, k_max: int | None, what: str) -> None:
    k = len(samples)
    if k < k_min or (k_max is not None and k > k_max):
        want = f"exactly {k_min}" if k_max == k_min else f"at least {k_min}"
        raise ValueError(f"{what} needs {want} groups; got {k}.")


def paired_from(
    x: Any, y: Any = None, data: Any = None, before: str | None = None, after: str | None = None
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Two matched measurements, with incomplete pairs dropped."""
    if isinstance(data, pd.DataFrame) or isinstance(x, pd.DataFrame):
        df = data if isinstance(data, pd.DataFrame) else x
        if before is None or after is None:
            raise ValueError(
                "With a DataFrame, name the two columns, for example before='pre', after='post'."
            )
        x, y = df[before], df[after]
        names = [str(before), str(after)]
    else:
        names = [
            str(getattr(x, "name", None) or "x"),
            str(getattr(y, "name", None) or "y"),
        ]
    if y is None:
        raise ValueError("A paired test needs two measurements of the same cases (x and y).")
    a = pd.to_numeric(pd.Series(np.asarray(x).ravel()), errors="coerce").to_numpy(dtype=float)
    b = pd.to_numeric(pd.Series(np.asarray(y).ravel()), errors="coerce").to_numpy(dtype=float)
    if a.size != b.size:
        raise ValueError(
            f"Paired data need the same number of values in both measurements; got {a.size} and {b.size}. "
            "If the groups are different people, use the independent-groups version instead."
        )
    keep = np.isfinite(a) & np.isfinite(b)
    if keep.sum() < 2:
        raise ValueError("A paired test needs at least 2 complete pairs.")
    return a[keep], b[keep], names


def blocks_from(
    data: Any,
    y: str | None = None,
    within: str | None = None,
    subject: str | None = None,
    minimum_blocks: int = 2,
    allow_missing: bool = False,
) -> tuple[np.ndarray, list[str], list[str]]:
    """A blocks-by-treatments matrix (rows: subjects or blocks; columns: conditions).

    Accepts a wide DataFrame or array (one row per block, one column per
    condition) or a long DataFrame with ``y``, ``within`` and ``subject``.
    Blocks with a missing value are dropped unless ``allow_missing``.
    """
    if isinstance(data, pd.DataFrame) and y is not None:
        if within is None or subject is None:
            raise ValueError("For long data, name y=, within= (the condition) and subject= (the block).")
        for col in (y, within, subject):
            if col not in data.columns:
                raise KeyError(
                    f"Column {col!r} is not in the data.{did_you_mean(col, data.columns)} "
                    f"Columns: {list(data.columns)}."
                )
        dup = data.duplicated([subject, within])
        if dup.any():
            raise ValueError(
                "Some subjects have more than one value for the same condition. Average them first, "
                "for example df.groupby([subject, within], as_index=False)[y].mean()."
            )
        wide = data.pivot(index=subject, columns=within, values=y)
    elif isinstance(data, pd.DataFrame):
        wide = data
    else:
        wide = pd.DataFrame(np.asarray(data, dtype=float))
        wide.columns = [f"condition {i + 1}" for i in range(wide.shape[1])]
    wide = wide.apply(pd.to_numeric, errors="coerce")
    wide = wide.dropna() if not allow_missing else wide.dropna(how="all")
    if wide.shape[1] < 2:
        raise ValueError("Repeated or blocked data need at least 2 conditions (columns).")
    if wide.shape[0] < minimum_blocks:
        raise ValueError(
            f"Need at least {minimum_blocks} complete subjects or blocks; got {wide.shape[0]}. "
            "Rows with a missing value are left out."
        )
    return (
        wide.to_numpy(dtype=float),
        [str(c) for c in wide.columns],
        [str(i) for i in wide.index],
    )


def describe(names: list[str], samples: list[np.ndarray]) -> pd.DataFrame:
    """n, mean, SD, median and IQR per group."""
    rows = []
    for n, s in zip(names, samples, strict=True):
        q1, med, q3 = np.percentile(s, [25, 50, 75]) if s.size else (np.nan, np.nan, np.nan)
        rows.append(
            {
                "group": n,
                "n": int(s.size),
                "mean": float(np.mean(s)) if s.size else np.nan,
                "sd": float(np.std(s, ddof=1)) if s.size > 1 else np.nan,
                "median": float(med),
                "iqr": float(q3 - q1),
            }
        )
    return pd.DataFrame(rows)
