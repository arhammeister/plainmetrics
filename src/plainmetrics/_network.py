"""Reading a project's activity list and walking its network (added in 0.5.0).

Every project tool (CPM, PERT, crashing, Monte Carlo schedule risk, resource levelling and
critical chain) starts from the same table: one row per activity with its name, the activities
that must finish before it starts, and its duration(s). This module reads that table safely,
checks it with helpful errors, and does the forward and backward passes once for everyone.

Links are finish-to-start: an activity starts when all its predecessors have finished.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

#: The most activities one network may have. Keeps a mistaken or hostile file from using all memory.
MAX_ACTIVITIES = 5000

#: Column names that are understood, in English and Bahasa Indonesia (lower case, spaces as "_").
ALIASES: dict[str, tuple[str, ...]] = {
    "activity": (
        "activity",
        "activities",
        "task",
        "name",
        "id",
        "code",
        "aktivitas",
        "kegiatan",
        "tugas",
        "kode",
    ),
    "predecessors": (
        "predecessors",
        "predecessor",
        "depends_on",
        "after",
        "pred",
        "preds",
        "pendahulu",
        "kegiatan_pendahulu",
        "setelah",
    ),
    "duration": (
        "duration",
        "time",
        "days",
        "weeks",
        "durasi",
        "waktu",
        "lama",
        "normal_time",
        "normal_duration",
    ),
    "optimistic": ("optimistic", "a", "o", "optimis", "tercepat"),
    "most_likely": ("most_likely", "m", "likely", "paling_mungkin", "mungkin"),
    "pessimistic": ("pessimistic", "b", "p", "pesimis", "terlama"),
    "crash_duration": ("crash_duration", "crash_time", "durasi_crash", "waktu_crash"),
    "cost": ("cost", "normal_cost", "biaya", "biaya_normal"),
    "crash_cost": ("crash_cost", "biaya_crash"),
    "cost_low": ("cost_low", "cost_optimistic", "biaya_rendah"),
    "cost_likely": ("cost_likely", "cost_most_likely", "biaya_mungkin"),
    "cost_high": ("cost_high", "cost_pessimistic", "biaya_tinggi"),
}

_EMPTY = {"", "-", "--", "none", "nan", "na", "start", "mulai", "tidak_ada", "tidak ada"}


def _norm(name: object) -> str:
    return re.sub(r"[\s\-]+", "_", str(name).strip().lower())


def find_column(df: pd.DataFrame, role: str, func: str, required: bool = True) -> str | None:
    """The column of ``df`` that plays ``role`` (for example "duration"), matched by its known names."""
    names = {_norm(c): c for c in df.columns}
    for alias in ALIASES[role]:
        if alias in names:
            return str(names[alias])
    if required:
        nice = ", ".join(repr(a) for a in ALIASES[role][:4])
        raise ValueError(
            f"{func} needs a column for '{role}' (for example {nice}). "
            f"Your columns are: {', '.join(map(str, df.columns))}. "
            f"Rename the column, or tell {func} its name with {role}='your column name'."
        )
    return None


def as_frame(activities: Any, func: str) -> pd.DataFrame:
    """Accept a DataFrame, a list of dicts or a dict of columns, and return a copy as a DataFrame."""
    if isinstance(activities, pd.DataFrame):
        df = activities.copy()
    elif isinstance(activities, Mapping):
        df = pd.DataFrame(dict(activities))
    elif isinstance(activities, Iterable) and not isinstance(activities, (str, bytes)):
        df = pd.DataFrame(list(activities))
    else:
        raise TypeError(
            f"{func} needs a table of activities: a pandas DataFrame, a list of dictionaries or a "
            "dictionary of columns (for example from pm.load('project.xlsx'))."
        )
    if df.empty:
        raise ValueError(f"{func} needs at least one activity; the table is empty.")
    if len(df) > MAX_ACTIVITIES:
        raise ValueError(f"{func} handles up to {MAX_ACTIVITIES:,} activities; got {len(df):,}.")
    return df


def parse_predecessors(value: Any) -> list[str]:
    """ "A, B" or "A;B" or ["A", "B"] or "" -> list of names."""
    if value is None:
        return []
    if isinstance(value, (float, np.floating)):
        if math.isnan(value):
            return []
        # A column of numbers with some empty cells becomes floats in pandas: 3.0 means activity "3".
        if float(value).is_integer():
            return [str(int(value))]
    if isinstance(value, (list, tuple, set)):
        items = [str(v).strip() for v in value]
    else:
        items = [p.strip() for p in re.split(r"[,;/]+", str(value))]
    return [p for p in items if p and p.lower() not in _EMPTY and _norm(p) not in _EMPTY]


def numbers(df: pd.DataFrame, col: str, func: str, *, allow_zero: bool = True) -> np.ndarray:
    """A column as floats, with a clear error for text, missing or negative values."""
    if col not in df.columns:
        raise ValueError(
            f"{func}: there is no column {col!r}. Your columns are: {', '.join(map(str, df.columns))}."
        )
    vals = np.asarray(pd.to_numeric(df[col], errors="coerce"), dtype=float)
    bad = ~np.isfinite(vals)
    if bad.any():
        rows = ", ".join(str(i + 1) for i in np.flatnonzero(bad)[:5])
        raise ValueError(f"{func}: column {col!r} must hold numbers; row(s) {rows} do not.")
    if (vals < 0).any() or (not allow_zero and (vals == 0).any()):
        word = "above 0" if not allow_zero else "0 or more"
        raise ValueError(f"{func}: every value in {col!r} must be {word}.")
    return vals


def finite_number(value: Any, name: str, func: str) -> float:
    """One ordinary number (not text, not NaN, not infinite), with a clear error otherwise."""
    try:
        x = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{func}: {name} must be a number; got {value!r}.") from None
    if not math.isfinite(x):
        raise ValueError(f"{func}: {name} must be an ordinary number (not NaN or infinite); got {value!r}.")
    return x


@dataclass
class Network:
    """A checked activity network in a safe order (every activity after its predecessors)."""

    names: list[str]
    preds: list[list[int]]
    succs: list[list[int]]
    order: list[int]

    @property
    def size(self) -> int:
        return len(self.names)


def build_network(
    df: pd.DataFrame, func: str, activity: str | None = None, predecessors: str | None = None
) -> Network:
    """Read names and predecessors, check them, and sort the activities so predecessors come first."""
    for given in (activity, predecessors):
        if given is not None and given not in df.columns:
            raise ValueError(
                f"{func}: there is no column {given!r}. Your columns are: {', '.join(map(str, df.columns))}."
            )
    act_col = activity or find_column(df, "activity", func)
    pred_col = predecessors or find_column(df, "predecessors", func, required=False)
    assert act_col is not None  # noqa: S101 - find_column raises when required
    names = [str(v).strip() for v in df[act_col]]
    if any(n == "" or _norm(n) in ("nan", "none") for n in names):
        raise ValueError(f"{func}: every activity needs a name; some names are empty.")
    dupes = sorted(n for n, k in Counter(names).items() if k > 1)
    if dupes:
        raise ValueError(f"{func}: activity names must be different; repeated: {', '.join(dupes)}.")
    index = {n: i for i, n in enumerate(names)}
    preds: list[list[int]] = []
    for i, raw in enumerate(df[pred_col] if pred_col else [None] * len(names)):
        row = []
        for p in parse_predecessors(raw):
            if p not in index:
                raise ValueError(
                    f"{func}: activity {names[i]!r} comes after {p!r}, but there is no activity called {p!r}. "
                    "Check the spelling (names are matched exactly)."
                )
            if index[p] == i:
                raise ValueError(f"{func}: activity {names[i]!r} cannot come after itself.")
            if index[p] not in row:
                row.append(index[p])
        preds.append(row)
    succs: list[list[int]] = [[] for _ in names]
    for i, row in enumerate(preds):
        for q in row:
            succs[q].append(i)
    # Kahn's method: a safe order, or a clear message about a loop.
    waiting = [len(r) for r in preds]
    ready = [i for i, w in enumerate(waiting) if w == 0]
    order: list[int] = []
    while ready:
        i = ready.pop(0)
        order.append(i)
        for s in succs[i]:
            waiting[s] -= 1
            if waiting[s] == 0:
                ready.append(s)
    if len(order) != len(names):
        stuck = [names[i] for i in range(len(names)) if waiting[i] > 0]
        raise ValueError(
            f"{func}: the predecessors go round in a loop, so no schedule is possible. "
            f"Activities caught in it (or waiting on it): {', '.join(stuck[:10])}."
        )
    return Network(names=names, preds=preds, succs=succs, order=order)


@dataclass
class Passes:
    """Results of the forward and backward passes."""

    es: np.ndarray
    ef: np.ndarray
    ls: np.ndarray
    lf: np.ndarray
    total_float: np.ndarray
    free_float: np.ndarray
    duration: float

    def critical(self, tol: float = 1e-9) -> np.ndarray:
        return np.asarray(self.total_float <= tol * max(1.0, self.duration))


def passes(net: Network, d: np.ndarray, finish: float | None = None) -> Passes:
    """Early and late start/finish, total and free float, for durations ``d``."""
    n = net.size
    es = np.zeros(n)
    ef = np.zeros(n)
    for i in net.order:
        es[i] = max((ef[p] for p in net.preds[i]), default=0.0)
        ef[i] = es[i] + d[i]
    duration = float(np.max(ef))
    end = duration if finish is None else float(finish)
    lf = np.full(n, end)
    ls = np.zeros(n)
    for i in reversed(net.order):
        lf[i] = min((ls[s] for s in net.succs[i]), default=end)
        ls[i] = lf[i] - d[i]
    total = ls - es
    free = np.array([min((es[s] for s in net.succs[i]), default=end) - ef[i] for i in range(n)])
    # Remove floating-point dust like 1e-16.
    total[np.abs(total) < 1e-9] = 0.0
    free[np.abs(free) < 1e-9] = 0.0
    return Passes(es=es, ef=ef, ls=ls, lf=lf, total_float=total, free_float=free, duration=duration)


def critical_paths(net: Network, p: Passes, limit: int = 20) -> list[list[str]]:
    """Every chain of critical activities from a start to the end (up to ``limit`` of them)."""
    crit = p.critical()
    tol = 1e-9 * max(1.0, p.duration)
    starts = [i for i in net.order if crit[i] and not any(crit[q] for q in net.preds[i]) and p.es[i] <= tol]
    out: list[list[str]] = []
    # Depth-first walk with an explicit stack (a long chain of activities would overflow Python's
    # recursion limit). Paths come out in the same order as a recursive walk would give them.
    stack: list[list[int]] = [[s] for s in reversed(starts)]
    while stack and len(out) < limit:
        path = stack.pop()
        i = path[-1]
        nxt = [s for s in net.succs[i] if crit[s] and abs(p.es[s] - p.ef[i]) <= tol]
        if not nxt:
            if abs(p.ef[i] - p.duration) <= tol:
                out.append([net.names[k] for k in path])
            continue
        stack.extend([*path, s] for s in reversed(nxt))
    return out


def path_text(paths: Sequence[Sequence[str]]) -> str:
    return "; ".join(" -> ".join(p) for p in paths)


def vector_forward(net: Network, d: np.ndarray) -> np.ndarray:
    """Forward pass for many draws at once: ``d`` has shape (draws, activities); returns early finishes."""
    ef = np.zeros_like(d)
    for i in net.order:
        start = ef[:, net.preds[i]].max(axis=1) if net.preds[i] else np.zeros(d.shape[0])
        ef[:, i] = start + d[:, i]
    return ef


def vector_critical(net: Network, d: np.ndarray, ef: np.ndarray) -> np.ndarray:
    """Which activities are critical in each draw (boolean array, draws x activities)."""
    end = ef.max(axis=1)
    lf = np.zeros_like(d)
    for i in reversed(net.order):
        if net.succs[i]:
            lf[:, i] = (lf[:, net.succs[i]] - d[:, net.succs[i]]).min(axis=1)
        else:
            lf[:, i] = end
    tol = 1e-9 * np.maximum(1.0, end)[:, None]
    return np.asarray(lf - ef <= tol)
