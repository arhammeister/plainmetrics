"""Shared building blocks for the engineering, operations and logistics tools (added in 0.5.0).

Every calculator in :mod:`plainmetrics.spc`, :mod:`plainmetrics.capability`,
:mod:`plainmetrics.inventory` and the other 0.5.0 operations modules returns an
:class:`OpsReport`: a :class:`~plainmetrics.MethodReport` (readable sections and
tables in English and Bahasa Indonesia, plus any checks) with the key numbers in
``report.values`` and an optional ``report.plot()``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ._advice_core import Msg
from ._methods_core import MethodReport, Section, Text
from ._msgresult import MsgResult
from ._result import Result, format_number

__all__ = [
    "OpsReport",
    "OpsCheck",
    "ops_check",
    "Section",
    "Msg",
    "ops_report",
    "numbers",
    "positive",
    "probability",
    "fmt",
    "check_choice",
]

#: Largest number of values any calculator accepts, so a wrong file cannot exhaust memory.
MAX_VALUES = 5_000_000


@dataclass
class OpsReport(MethodReport):
    """The result of an engineering, operations or logistics calculation.

    It reads like any :class:`~plainmetrics.MethodReport` (``print(report)``,
    ``report.explain(language="id")``, ``report.to_markdown()``) and adds:

    Attributes
    ----------
    values : dict
        The key numbers by name, for example ``report.values["eoq"]``.
    """

    values: dict[str, Any] = field(default_factory=dict)
    _plotter: Callable[..., Any] | None = field(default=None, repr=False)

    def value(self, name: str) -> Any:
        """One key number by name, with a helpful error when the name is wrong."""
        if name not in self.values:
            names = ", ".join(self.values) or "none"
            raise KeyError(f"No value called {name!r}. This report has: {names}.")
        return self.values[name]

    def plot(self, ax: Any = None, language: str | None = None) -> Any:
        """Draw the report's chart with matplotlib (``pip install plainmetrics[plots]``)."""
        if self._plotter is None:
            raise ValueError("This report has no chart. Read its tables with report.tables instead.")
        try:
            import matplotlib.pyplot as plt
        except ImportError as exc:  # pragma: no cover - matplotlib is installed in the test setup
            raise ImportError("Charts need matplotlib: pip install plainmetrics[plots]") from exc
        if ax is None:
            _, ax = plt.subplots(figsize=(8, 4.5))
        from . import _config

        check: Callable[[str], str] = _config.check_language
        self._plotter(ax, check(language or _config.language))
        return ax


@dataclass
class OpsCheck(MsgResult):
    """A two-language check whose whole-number statistics print without decimals ("flagged points = 2")."""

    def numbers_line(self, language: str | None = None) -> str:
        line = super().numbers_line(language)
        st = self.statistic
        if st is not None and float(st).is_integer() and abs(st) < 1e9:
            line = line.replace(f"= {format_number(st)}", f"= {int(st)}", 1)
        return line


def ops_check(
    *,
    key: str,
    name: Msg,
    checks: Msg,
    verdict: Msg,
    meaning: Msg,
    next_step: Msg,
    statistic: float | None,
    problem: bool | None,
    p_value: float | None = None,
    alpha: float | None = None,
    statistic_name: str = "statistic",
    outcome: str = "",
    details: dict[str, Any] | None = None,
    mark_text: str = "",
) -> OpsCheck:
    """Build an :class:`OpsCheck`; the plain string fields hold the English text."""
    msgs = {"name": name, "checks": checks, "verdict": verdict, "meaning": meaning, "next_step": next_step}
    return OpsCheck(
        test=name.render("en"),
        checks=checks.render("en"),
        statistic=statistic,
        p_value=p_value,
        alpha=alpha,
        problem=problem,
        verdict=verdict.render("en"),
        meaning=meaning.render("en"),
        next_step=next_step.render("en"),
        details=dict(details or {}),
        statistic_name=statistic_name,
        key=key,
        outcome=outcome,
        msgs=msgs,
        mark_text=mark_text,
    )


def ops_report(
    *,
    method: Text,
    about: Text,
    sections: list[Section],
    values: dict[str, Any],
    tables: dict[str, pd.DataFrame] | None = None,
    results: list[Result] | None = None,
    notes: list[str] | None = None,
    plotter: Callable[..., Any] | None = None,
    fitted: Any = None,
) -> OpsReport:
    """Build an :class:`OpsReport`."""
    return OpsReport(
        title="Checks",
        results=list(results or []),
        notes=list(notes or []),
        method=method,
        about=about,
        sections=sections,
        tables=dict(tables or {}),
        fitted=fitted,
        title_id="Pemeriksaan",
        values={k: _plain(v) for k, v in values.items()},
        _plotter=plotter,
    )


def _plain(v: Any) -> Any:
    """Plain Python numbers in ``values`` (no numpy scalars), so they print and serialise cleanly."""
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return type(v)(_plain(x) for x in v)
    return v


def numbers(
    x: Any,
    name: str = "values",
    *,
    min_size: int = 1,
    allow_nan: bool = False,
    nonnegative: bool = False,
    strictly_positive: bool = False,
) -> np.ndarray:
    """Turn a list, Series or array into a clean 1-D float array, with plain error messages."""
    if isinstance(x, pd.DataFrame):
        if x.shape[1] != 1:
            raise ValueError(f"{name} must be one column of numbers; got a table with {x.shape[1]} columns.")
        x = x.iloc[:, 0]
    if isinstance(x, (str, bytes)):
        raise TypeError(f"{name} must be numbers, not text.")
    try:
        arr = np.asarray(
            pd.to_numeric(pd.Series(np.ravel(np.asarray(x, dtype=object))), errors="raise"), dtype=float
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{name} must contain only numbers. Check for text or symbols in the column."
        ) from exc
    if arr.size > MAX_VALUES:
        raise ValueError(f"{name} has {arr.size:,} values; the limit is {MAX_VALUES:,}.")
    if not allow_nan and np.isnan(arr).any():
        raise ValueError(f"{name} has missing values. Remove or fill them first.")
    if np.isinf(arr).any():
        raise ValueError(f"{name} has infinite values.")
    if arr.size < min_size:
        raise ValueError(f"{name} needs at least {min_size} values; got {arr.size}.")
    clean = arr[~np.isnan(arr)]
    if strictly_positive and (clean <= 0).any():
        raise ValueError(f"{name} must all be greater than 0.")
    if nonnegative and (clean < 0).any():
        raise ValueError(f"{name} cannot be negative.")
    return arr


def positive(x: Any, name: str, *, allow_zero: bool = False) -> float:
    """A single number that must be positive (or zero, when allowed)."""
    try:
        v = float(x)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a number; got {x!r}.") from exc
    if not np.isfinite(v):
        raise ValueError(f"{name} must be a finite number; got {x!r}.")
    if v < 0 or (v == 0 and not allow_zero):
        raise ValueError(f"{name} must be {'zero or more' if allow_zero else 'greater than 0'}; got {x!r}.")
    return v


def probability(x: Any, name: str, *, open_interval: bool = True) -> float:
    """A single probability between 0 and 1."""
    try:
        v = float(x)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a number between 0 and 1; got {x!r}.") from exc
    bad = not (0 < v < 1) if open_interval else not (0 <= v <= 1)
    if bad or not np.isfinite(v):
        where = "between 0 and 1 (not 0 or 1)" if open_interval else "from 0 to 1"
        raise ValueError(f"{name} must be {where}; got {x!r}. For a percentage, divide by 100.")
    return v


def check_choice(value: str, name: str, choices: Iterable[str]) -> str:
    """A text option that must be one of ``choices``."""
    options = list(choices)
    if not isinstance(value, str) or value.lower() not in options:
        raise ValueError(f"{name} must be one of {', '.join(repr(c) for c in options)}; got {value!r}.")
    return value.lower()


def fmt(x: float, digits: int = 2) -> str:
    """Format a number for a sentence."""
    return format_number(x, digits)


def labels(n: int, given: Sequence[Any] | None, name: str) -> list[str]:
    """Names for ``n`` items: the given ones (checked) or 1, 2, 3, ..."""
    if given is None:
        return [str(i + 1) for i in range(n)]
    out = [str(g) for g in given]
    if len(out) != n:
        raise ValueError(f"{name} has {len(out)} names but there are {n} items.")
    if len(set(out)) != len(out):
        raise ValueError(f"{name} has repeated names; each must be different.")
    return out
