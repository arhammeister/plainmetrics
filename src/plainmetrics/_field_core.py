"""Shared building blocks for the engineering-field, geology and geophysics methods (added in 0.5.0).

Every public function in those modules returns a :class:`FieldReport`: a
:class:`~plainmetrics.MethodReport` (EN + ID reading, ``.tables``, ``.explain()``,
``.to_markdown()``) with two extras:

- ``.values``: the key numbers by name (``report.values["kappa"]``), so code never
  has to read them out of a table;
- ``.plot()``: a picture of the result, when matplotlib is installed.

Inputs are treated as untrusted: every array goes through :func:`numbers`, which
turns it into clean finite floats and explains in both languages what is wrong.
Nothing here reads files, runs code from data or touches the network.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ._advice_core import Msg
from ._methods_core import MethodReport, Text
from ._methods_core import Section as _Section
from ._result import Result, format_number
from .easy import DataProblem
from .easy import Text as TwoText

__all__ = [
    "FieldReport",
    "Section",
    "fmt",
    "make_report",
    "numbers",
    "problem",
    "same_length",
]

#: Largest array the field methods accept, a guard against memory exhaustion from untrusted input.
MAX_VALUES = 5_000_000


def fmt(x: float | None, digits: int = 3) -> str:
    """A number written for people (see :func:`plainmetrics._result.format_number`)."""
    return format_number(x, digits)


def problem(en: str, idn: str) -> DataProblem:
    """A :class:`~plainmetrics.DataProblem` that explains itself in English and Bahasa Indonesia."""
    return DataProblem(TwoText(en, idn))


def numbers(
    x: Any,
    name: str = "values",
    *,
    min_n: int = 1,
    positive: bool = False,
    nonnegative: bool = False,
    drop_missing: bool = True,
) -> np.ndarray:
    """Turn ``x`` into a clean 1-D array of finite floats, or explain what is wrong.

    Parameters
    ----------
    x : array-like
        A list, NumPy array or pandas Series of numbers.
    name : str
        What the numbers are, used in the error message (for example "rainfall").
    min_n : int
        The fewest values the method needs.
    positive, nonnegative : bool
        Require every value to be above 0 (or at least 0).
    drop_missing : bool
        Drop missing values (NaN) instead of refusing them.
    """
    if isinstance(x, (str, bytes)):
        raise problem(
            f"{name} must be numbers, not text. Pass a column, a list or an array.",
            f"{name} harus berupa angka, bukan teks. Berikan kolom, list, atau array.",
        )
    try:
        arr = np.asarray(pd.to_numeric(pd.Series(np.asarray(x, dtype=object).ravel()), errors="raise"), float)
    except (TypeError, ValueError) as exc:
        raise problem(
            f"{name} must contain only numbers. Remove text such as units or notes first.",
            f"{name} hanya boleh berisi angka. Hapus dulu teks seperti satuan atau catatan.",
        ) from exc
    if arr.size > MAX_VALUES:
        raise problem(
            f"{name} has {arr.size:,} values; the limit is {MAX_VALUES:,}. Use a sample of the data.",
            f"{name} berisi {arr.size:,} nilai; batasnya {MAX_VALUES:,}. Gunakan sampel data.",
        )
    if np.isinf(arr).any():
        raise problem(
            f"{name} contains an infinite value. Check for a division by zero.",
            f"{name} berisi nilai tak hingga. Periksa pembagian dengan nol.",
        )
    if drop_missing:
        arr = arr[~np.isnan(arr)]
    elif np.isnan(arr).any():
        raise problem(
            f"{name} has missing values. Fill them in or remove those rows first.",
            f"{name} memiliki nilai kosong. Isi atau hapus baris tersebut terlebih dahulu.",
        )
    if arr.size < min_n:
        raise problem(
            f"{name} needs at least {min_n} values; got {arr.size}.",
            f"{name} memerlukan paling sedikit {min_n} nilai; yang ada {arr.size}.",
        )
    if positive and (arr <= 0).any():
        raise problem(
            f"Every value of {name} must be above 0.",
            f"Setiap nilai {name} harus lebih dari 0.",
        )
    if nonnegative and (arr < 0).any():
        raise problem(
            f"{name} cannot be negative.",
            f"{name} tidak boleh negatif.",
        )
    return arr


def trapezoid(y: np.ndarray, x: np.ndarray) -> float:
    """Area under y(x) by the trapezoid rule (works with every NumPy version)."""
    yy, xx = np.asarray(y, dtype=float), np.asarray(x, dtype=float)
    return float(np.sum((yy[1:] + yy[:-1]) * np.diff(xx)) / 2)


def same_length(**arrays: np.ndarray) -> int:
    """Check that the arrays have the same length and return it."""
    sizes = {k: int(np.size(v)) for k, v in arrays.items()}
    if len(set(sizes.values())) > 1:
        text = ", ".join(f"{k} has {n}" for k, n in sizes.items())
        raise problem(
            f"These inputs must have the same length: {text}.",
            "Input berikut harus sama panjang: "
            + ", ".join(f"{k} berisi {n}" for k, n in sizes.items())
            + ".",
        )
    return next(iter(sizes.values()))


def positive_number(value: Any, name: str, *, allow_zero: bool = False) -> float:
    """A single finite number above 0 (or at least 0), or a helpful error."""
    try:
        v = float(value)
    except (TypeError, ValueError) as exc:
        raise problem(f"{name} must be a number.", f"{name} harus berupa angka.") from exc
    if not np.isfinite(v) or v < 0 or (v == 0 and not allow_zero):
        word = "at least 0" if allow_zero else "above 0"
        kata = "paling sedikit 0" if allow_zero else "lebih dari 0"
        raise problem(f"{name} must be {word}.", f"{name} harus {kata}.")
    return v


def probability(value: Any, name: str) -> float:
    """A single number strictly between 0 and 1, or a helpful error."""
    try:
        v = float(value)
    except (TypeError, ValueError) as exc:
        raise problem(f"{name} must be a number.", f"{name} harus berupa angka.") from exc
    if not 0 < v < 1:
        raise problem(
            f"{name} must be between 0 and 1, for example 0.95.",
            f"{name} harus antara 0 dan 1, misalnya 0,95.",
        )
    return v


def choice(value: str, options: Sequence[str], name: str) -> str:
    """``value`` lower-cased if it is one of ``options``; otherwise a helpful error."""
    from ._hints import did_you_mean

    v = str(value).strip().lower()
    if v not in options:
        hint = did_you_mean(v, options)
        listed = ", ".join(repr(o) for o in options)
        raise problem(
            f"{name} must be one of {listed}; got {value!r}.{hint}",
            f"{name} harus salah satu dari {listed}; yang diberikan {value!r}.{hint}",
        )
    return v


@dataclass
class FieldReport(MethodReport):
    """The result of an engineering-field, geology or geophysics method.

    Attributes (on top of :class:`~plainmetrics.MethodReport`)
    ----------------------------------------------------------
    values : dict
        The key numbers by name, for example ``report.values["b_value"]``.
    """

    values: dict[str, Any] = field(default_factory=dict)
    plotter: Callable[..., Any] | None = field(default=None, repr=False)

    def __getitem__(self, key: Any) -> Any:
        """``report["kappa"]`` reads a value; ``report[0]`` still reads a check, as in any Report."""
        if isinstance(key, str):
            if key not in self.values:
                names = ", ".join(self.values) or "none"
                raise KeyError(f"No value called {key!r}. This result has: {names}.")
            return self.values[key]
        return self.results[key]

    def plot(self, ax: Any = None, **kwargs: Any) -> Any:
        """Draw the result (needs matplotlib: ``pip install plainmetrics[plots]``).

        Returns the matplotlib Axes, so you can add a title or save the figure.
        """
        if self.plotter is None:
            raise problem(
                "This result has no picture. Print it to read the numbers.",
                "Hasil ini tidak memiliki gambar. Cetak hasilnya untuk membaca angkanya.",
            )
        try:
            import matplotlib.pyplot as plt
        except ImportError as exc:  # pragma: no cover - matplotlib is in the test extras
            raise problem(
                "Pictures need matplotlib. Install it with: pip install plainmetrics[plots]",
                "Gambar memerlukan matplotlib. Pasang dengan: pip install plainmetrics[plots]",
            ) from exc
        if ax is None:
            _, ax = plt.subplots(figsize=kwargs.pop("figsize", (6, 4)))
        self.plotter(ax, **kwargs)
        return ax


def Section(  # noqa: N802 - looks like the class it builds, so modules read naturally
    title: Text,
    lines: Sequence[Text | Msg] = (),
    table: pd.DataFrame | None = None,
    table_id_columns: dict[str, str] | None = None,
    digits: int = 3,
) -> _Section:
    """A report section (heading, sentences, optional table); accepts any sequence of sentences."""
    return _Section(title, list(lines), table, dict(table_id_columns or {}), digits)


def make_report(
    method: Text,
    about: Text,
    sections: Iterable[_Section],
    *,
    values: dict[str, Any],
    tables: dict[str, pd.DataFrame] | None = None,
    results: list[Result] | None = None,
    fitted: Any = None,
    plotter: Callable[..., Any] | None = None,
) -> FieldReport:
    """Build a :class:`FieldReport`. Numpy scalars in ``values`` become plain Python numbers."""
    clean: dict[str, Any] = {}
    for k, v in values.items():
        if isinstance(v, np.generic):
            clean[k] = v.item()
        else:
            clean[k] = v
    return FieldReport(
        title="Checks",
        results=list(results or []),
        method=method,
        about=about,
        sections=list(sections),
        tables=dict(tables or {}),
        fitted=fitted,
        title_id="Pemeriksaan",
        values=clean,
        plotter=plotter,
    )


def line(en: str, idn: str, **params: Any) -> Msg:
    """A sentence for a :class:`Section` in both languages, with ``{placeholders}`` filled in."""
    return Msg(en, idn, **params)
