"""Results for calculators: tools that work something out rather than test an idea (added in 0.5.0).

A project schedule, a reserve or a premium is not a "yes or no" test. Its result is a few key
figures, one or more tables and a plain reading of what they mean. :class:`CalcResult` holds that,
with every sentence written in English and Bahasa Indonesia (as :class:`~plainmetrics._advice_core.Msg`
pairs), so a translation can never fall behind the English text.

Marks: ``[=]`` for a plain answer, ``[!!]`` when the answer is a warning (for example a project that
will probably miss its deadline) and ``[ok]`` when the answer is good news.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from html import escape
from typing import Any, cast

import numpy as np
import pandas as pd

from . import _dual
from ._advice_core import Msg
from ._result import _md_escape, _wrap, format_number
from ._twolang import TestResult, lang

__all__ = ["CalcResult", "Figure", "M", "calc", "num", "money", "pct", "unit_msgs", "add_columns"]

M = Msg

_MARKS = {True: "[!!]", False: "[ok]", None: "[=]"}

_LABELS: dict[str, tuple[str, str]] = {
    "Checks": ("Works out", "Menghitung"),
    "Numbers": ("Key figures", "Angka utama"),
    "Verdict": ("Answer", "Jawaban"),
    "What it means": ("What it means", "Artinya"),
    "Next step": ("Next step", "Langkah berikutnya"),
    "Warning": ("Warning", "Peringatan"),
    "Good news": ("Good news", "Kabar baik"),
    "Answer": ("Answer", "Jawaban"),
}

#: Indonesian names for table columns. English names stay the column names in the DataFrames, so
#: code that reads a table never changes; only what is shown is translated.
COLUMNS_ID: dict[str, str] = {}


def add_columns(names: Mapping[str, str]) -> None:
    """Register Indonesian display names for table columns (English name -> Indonesian name)."""
    COLUMNS_ID.update(names)


def _lab(key: str, language: str) -> str:
    en, idn = _LABELS[key]
    return idn if language == "id" else en


def num(x: float | None, digits: int = 3) -> str:
    """A number for people: 1,234 or 0.457 or 15 (no trailing zeros) or n/a."""
    text = format_number(x, digits)
    if "." in text and "e" not in text and text[-1:].isdigit():
        text = text.rstrip("0").rstrip(".")
    return text


#: Time units in Bahasa Indonesia (plural English -> Indonesian; Indonesian has no plural).
_UNITS_ID = {
    "days": "hari",
    "day": "hari",
    "weeks": "minggu",
    "week": "minggu",
    "months": "bulan",
    "month": "bulan",
    "years": "tahun",
    "year": "tahun",
    "hours": "jam",
    "hour": "jam",
    "periods": "periode",
    "period": "periode",
}


def unit_msgs(unit: str) -> tuple[Msg, Msg]:
    """The time unit as two-language messages: (plural, singular), for example ("weeks", "week")."""
    plural = unit
    single = unit[:-1] if unit.endswith("s") and len(unit) > 1 else unit
    idn = _UNITS_ID.get(unit.lower(), unit)
    return Msg("{u}", "{u}", u=Msg(plural, idn)), Msg("{u}", "{u}", u=Msg(single, idn))


def money(x: float | None) -> str:
    """An amount of money with thousands separators and no currency sign (the reader's own currency)."""
    if x is None or not math.isfinite(float(x)):
        return "n/a"
    x = float(x)
    if abs(x) >= 100:
        return f"{x:,.0f}"
    return f"{x:,.2f}"


def pct(x: float | None, digits: int = 1) -> str:
    """A share as a percentage: 0.4567 -> 45.7%."""
    if x is None or not math.isfinite(float(x)):
        return "n/a"
    return f"{100 * float(x):.{digits}f}%"


@dataclass
class Figure:
    """One key figure: a two-language label, its value and how to show it."""

    label: Msg
    value: float | None
    shown: str | Msg = ""

    def _text(self, language: str) -> str:
        if isinstance(self.shown, Msg):
            return self.shown.render(language)
        return self.shown or num(self.value)

    def render(self, language: str) -> str:
        return f"{self.label.render(language)} = {self._text(language)}"

    def to_dict(self) -> dict[str, Any]:
        return {"label": self.label.render("en"), "value": self.value, "shown": self._text("en")}


def _cell(v: Any, language: str = "en") -> str:
    if isinstance(v, (bool, np.bool_)):
        if language == "id":
            return "ya" if v else "tidak"
        return "yes" if v else "no"
    if isinstance(v, (float, np.floating)):
        return num(float(v))
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}" if abs(int(v)) >= 10000 else str(int(v))
    return str(v)


def _shown(df: pd.DataFrame, language: str) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        out[col] = [_cell(v, language) for v in out[col]]
    if language == "id":
        out = out.rename(columns={c: COLUMNS_ID.get(str(c), str(c)) for c in out.columns})
    return out


@dataclass
class CalcResult(TestResult):
    """The answer of a calculator, with its tables and a plain reading in two languages.

    Extra attributes
    ----------------
    figures : list of Figure
        The key figures shown on the "Key figures" line.
    tables : dict of str to pandas.DataFrame
        Every table, by name. ``table`` is the main one (the first).
    table_titles : dict of str to Msg
        A two-language title for each table.
    values : dict
        The key numbers by name, for code (``result.values["duration"]``).
    """

    figures: list[Figure] = field(default_factory=list)
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    table_titles: dict[str, Msg] = field(default_factory=dict, repr=False)
    values: dict[str, Any] = field(default_factory=dict)
    plotter: Callable[..., Any] | None = field(default=None, repr=False, compare=False)

    @property
    def mark(self) -> str:
        return _MARKS[self.problem]

    def numbers_line(self, language: str | None = None) -> str:
        language = lang(language)
        if self.figures:
            return "; ".join(f.render(language) for f in self.figures)
        return super().numbers_line(language)

    def _rows(self, level: str | None = None, language: str | None = None) -> list[tuple[str, str]]:
        from . import _config

        check_level = cast(Callable[[str], str], _config.check_level)  # _config is not annotated yet
        level = check_level(level or _config.level)
        language = lang(language)
        rows = []
        if level != "researcher":
            rows.append((_lab("Checks", language), self.text("checks", language)))
        rows.append((_lab("Numbers", language), self.numbers_line(language)))
        rows.append((_lab("Verdict", language), self.text("verdict", language)))
        if level != "researcher":
            rows.append((_lab("What it means", language), self.text("meaning", language)))
        rows.append((_lab("Next step", language), self.text("next_step", language)))
        return rows

    def table_named(self, name: str) -> pd.DataFrame:
        """One table by its name (see ``result.tables`` for the names)."""
        if name not in self.tables:
            raise KeyError(f"No table called {name!r}. The tables are: {', '.join(self.tables)}.")
        return self.tables[name]

    def _title(self, name: str, language: str) -> str:
        msg = self.table_titles.get(name)
        return msg.render(language) if msg is not None else name

    def explain(self, level: str | None = None, language: str | None = None) -> str:
        language = lang(language)
        lines = [f"{self.mark} {self.name(language)}"]
        for lb, text in self._rows(level, language):
            lines.append(_wrap(lb, text))
        for name, df in self.tables.items():
            if df is None or len(df) == 0:
                continue
            lines.append("")
            lines.append(f"{self._title(name, language)}:")
            lines += ["  " + row for row in _shown(df, language).to_string(index=False).splitlines()]
        return "\n".join(lines)

    def summary(self, language: str | None = None) -> str:
        """One line: mark, name and answer."""
        return self.short(language)

    def to_markdown(self, level: str | None = None, language: str | None = None) -> str:
        language = lang(language)
        out = [f"**{_md_escape(self.mark)} {_md_escape(self.name(language))}**", ""]
        for lb, text in self._rows(level, language):
            out.append(f"- **{lb}:** {_md_escape(text)}")
        for name, df in self.tables.items():
            if df is None or len(df) == 0:
                continue
            shown = _shown(df, language)
            out += ["", f"*{_md_escape(self._title(name, language))}*", ""]
            out.append("| " + " | ".join(_md_escape(str(c)) for c in shown.columns) + " |")
            out.append("| " + " | ".join("---" for _ in shown.columns) + " |")
            for row in shown.itertuples(index=False):
                out.append("| " + " | ".join(_md_escape(str(v)) for v in row) + " |")
        return "\n".join(out)

    def _repr_html_(self) -> str:
        language = lang(None)
        colour = {True: "#b45309", False: "#047857", None: "#1d4ed8"}[self.problem]
        word = {True: "Warning", False: "Good news", None: "Answer"}[self.problem]
        body = "".join(
            f"<tr><th style='text-align:left;vertical-align:top;padding:2px 8px 2px 0'>{escape(lb)}</th>"
            f"<td style='text-align:left;padding:2px 0'>{escape(text)}</td></tr>"
            for lb, text in self._rows(None, language)
        )
        tables = "".join(
            f"<p style='margin:6px 0 2px 0'><em>{escape(self._title(name, language))}</em></p>"
            + _shown(df, language).to_html(index=False, border=0, escape=True)
            for name, df in self.tables.items()
            if df is not None and len(df)
        )
        return (
            f"<div style='border-left:4px solid {colour};padding:4px 10px;margin:6px 0'>"
            f"<div><strong>{escape(self.name(language))}</strong> "
            f"<span style='color:{colour}'>{escape(_lab(word, language))}</span></div>"
            f"<table style='border:none;margin-top:4px'>{body}</table>{tables}</div>"
        )

    def to_dict(self) -> dict[str, Any]:
        out = super().to_dict()
        out["figures"] = [f.to_dict() for f in self.figures]
        out["values"] = {k: _plain(v) for k, v in self.values.items()}
        out["tables"] = {k: v.to_dict(orient="records") for k, v in self.tables.items()}
        out.pop("table", None)
        return out

    def plot(self, ax: Any = None, **kwargs: Any) -> Any:
        """Draw the result's chart (needs matplotlib: ``pip install plainmetrics[plots]``)."""
        if self.plotter is None:
            raise ValueError(f"{self.test} has no chart.")
        return self.plotter(self, ax=ax, **kwargs)

    def __str__(self) -> str:
        return self.explain()


def _plain(v: Any) -> Any:
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, pd.DataFrame):
        return v.to_dict(orient="records")
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return v


def calc(
    *,
    name: Msg,
    key: str,
    works_out: Msg,
    answer: Msg,
    meaning: Msg,
    next_step: Msg,
    figures: list[Figure] | None = None,
    tables: dict[str, pd.DataFrame] | None = None,
    table_titles: dict[str, Msg] | None = None,
    values: dict[str, Any] | None = None,
    warning: bool | None = None,
    plotter: Callable[..., Any] | None = None,
    details: dict[str, Any] | None = None,
) -> CalcResult:
    """Build a :class:`CalcResult`. ``warning`` is True for bad news, False for good news, None otherwise."""
    tables = dict(tables or {})
    first = next(iter(tables.values()), None)
    vals = dict(values or {})
    main = next((v for v in vals.values() if isinstance(v, (int, float, np.floating, np.integer))), None)
    return CalcResult(
        test=name.render("en"),
        checks="",
        statistic=None if main is None else float(main),
        p_value=None,
        alpha=None,
        problem=warning,
        verdict="",
        meaning="",
        next_step="",
        details=dict(details or {}),
        key=key,
        outcome={True: "warning", False: "good", None: "answer"}[warning],
        msgs={"checks": works_out, "verdict": answer, "meaning": meaning, "next_step": next_step},
        name_id=name.render("id"),
        table=first,
        kind="calc",
        figures=list(figures or []),
        tables=tables,
        table_titles=dict(table_titles or {}),
        values=vals,
        plotter=plotter,
    )


def need_matplotlib() -> Any:
    """Import matplotlib's pyplot, or explain how to get it."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - matplotlib is installed in the test environment
        raise ImportError("Charts need matplotlib: pip install plainmetrics[plots]") from exc
    return plt


# Two-language mode (pm.language("both")) wraps each class's own text methods. This module may be
# imported after the package has done that, so it wraps its own class here.
_dual.install_class(CalcResult)
