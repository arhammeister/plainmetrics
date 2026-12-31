"""Shared building blocks for whole-method analyses added in 0.4.0.

PLS-SEM, multilevel models, factor analysis, cluster analysis and the other
methods added in 0.4.0 each return a :class:`MethodReport`. It is a
:class:`~plainmetrics.Report` (so ``.results``, ``.problems``, ``.summary()``
and :func:`plainmetrics.advise` work as before) with readable sections and
tables on top, in English and Bahasa Indonesia.

Module authors use three helpers:

- :func:`bi_result` builds a :class:`BiResult`, a :class:`~plainmetrics.Result`
  that carries its own Indonesian text, so a new check needs no entry in the
  shared translation catalogue.
- :class:`Section` holds a heading, sentences and an optional table.
- :func:`register_advice` adds a family of checks to :func:`plainmetrics.advise`
  without editing the advisor.
"""

from __future__ import annotations

import textwrap
from collections.abc import Callable
from dataclasses import dataclass, field
from html import escape
from typing import Any

import pandas as pd

from . import _config
from ._advice_core import Msg
from ._result import WIDTH, Report, Result, _md_escape, _wrap

Text = tuple[str, str]
"""A piece of text as (English, Bahasa Indonesia)."""


def pick(text: Text | Msg | str, language: str | None = None) -> str:
    """The text in the chosen language. Plain strings are returned as they are."""
    language = _config.check_language(language or _config.language)
    if isinstance(text, Msg):
        return text.render(language)
    if isinstance(text, tuple):
        return text[1] if language == "id" and text[1] else text[0]
    return str(text)


@dataclass
class BiResult(Result):
    """A :class:`~plainmetrics.Result` that carries its own Bahasa Indonesia text.

    ``texts`` maps a language code to a dict with any of the keys ``test``,
    ``checks``, ``verdict``, ``meaning``, ``next_step`` and ``how_to_read``.
    English lives in the normal fields; ``how_to_read`` in English is stored
    under ``texts["en"]``.
    """

    texts: dict[str, dict[str, str]] = field(default_factory=dict)

    def text(self, field: str, language: str | None = None) -> str:
        language = _config.check_language(language or _config.language)
        own = self.texts.get(language, {}).get(field)
        if own:
            return own
        return getattr(self, field)

    def name(self, language: str | None = None) -> str:
        language = _config.check_language(language or _config.language)
        return self.texts.get(language, {}).get("test") or self.test

    def _rows(self, level: str | None = None, language: str | None = None) -> list[tuple[str, str]]:
        rows = super()._rows(level, language)
        level = _config.check_level(level or _config.level)
        language = _config.check_language(language or _config.language)
        hint = self.texts.get(language, {}).get("how_to_read") or self.texts.get("en", {}).get("how_to_read")
        if level == "student" and hint:
            from ._i18n import label

            lab = label("How to read it", language)
            rows = [r for r in rows if r[0] != lab]
            verdict = label("Verdict", language)
            at = next((i for i, r in enumerate(rows) if r[0] == verdict), len(rows) - 1) + 1
            rows.insert(at, (lab, hint))
        return rows


def bi_result(
    *,
    key: str,
    outcome: str,
    test: Text,
    checks: Text,
    verdict: Text,
    meaning: Text,
    next_step: Text,
    problem: bool | None,
    statistic: float | None = None,
    p_value: float | None = None,
    alpha: float | None = None,
    statistic_name: str = "statistic",
    how_to_read: Text | None = None,
    details: dict[str, Any] | None = None,
    params: dict[str, Any] | None = None,
) -> BiResult:
    """Build a check result with English and Bahasa Indonesia text.

    Every text argument is a pair ``(english, indonesian)``.
    """
    texts = {
        "id": {
            "test": test[1],
            "checks": checks[1],
            "verdict": verdict[1],
            "meaning": meaning[1],
            "next_step": next_step[1],
        },
        "en": {},
    }
    if how_to_read is not None:
        texts["en"]["how_to_read"] = how_to_read[0]
        texts["id"]["how_to_read"] = how_to_read[1]
    return BiResult(
        test=test[0],
        checks=checks[0],
        statistic=statistic,
        p_value=p_value,
        alpha=alpha,
        problem=problem,
        verdict=verdict[0],
        meaning=meaning[0],
        next_step=next_step[0],
        details=dict(details or {}),
        statistic_name=statistic_name,
        key=key,
        outcome=outcome,
        params=dict(params or {}),
        texts=texts,
    )


@dataclass
class Section:
    """One part of a :class:`MethodReport`: a heading, sentences and an optional table."""

    title: Text
    lines: list[Text | Msg] = field(default_factory=list)
    table: pd.DataFrame | None = None
    #: Column names of the table in Bahasa Indonesia, when they differ.
    table_id_columns: dict[str, str] = field(default_factory=dict)
    #: Number of decimals used when the table is printed.
    digits: int = 3


def _table_text(sec: Section, language: str) -> str:
    assert sec.table is not None  # noqa: S101 - only called when a table exists
    tab = sec.table
    if language == "id" and sec.table_id_columns:
        tab = tab.rename(columns=sec.table_id_columns)
    with pd.option_context("display.width", WIDTH + 40, "display.max_columns", 30, "display.max_rows", 200):
        return tab.round(sec.digits).to_string()


@dataclass
class MethodReport(Report):
    """The result of a whole analysis, such as PLS-SEM or a multilevel model.

    It is a :class:`~plainmetrics.Report`: ``.results`` holds the checks (each
    a :class:`~plainmetrics.Result`), so :func:`plainmetrics.advise` can weigh
    them. On top it has a plain reading of the analysis.

    Attributes
    ----------
    method : (str, str)
        Name of the method in English and Bahasa Indonesia.
    about : (str, str)
        What the method is for, in one or two sentences.
    sections : list of Section
        The reading: each section has a heading, sentences and maybe a table.
    tables : dict of DataFrame
        Every table by name, for your own use (``report.tables["loadings"]``).
    fitted : object
        The fitted analysis object, with all the numbers.
    """

    method: Text = ("", "")
    about: Text = ("", "")
    sections: list[Section] = field(default_factory=list)
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    fitted: Any = None
    #: Title of the list of checks in Bahasa Indonesia (``title`` holds the English).
    title_id: str = ""

    def table(self, name: str) -> pd.DataFrame:
        """One table by name."""
        if name not in self.tables:
            names = ", ".join(self.tables) or "none"
            raise KeyError(f"No table called {name!r}. This report has: {names}.")
        return self.tables[name]

    def reading_text(self, language: str | None = None) -> str:
        """The method, what it is for, and every section, without the checks."""
        language = _config.check_language(language or _config.language)
        lines = [pick(self.method, language), ""]
        about = pick(self.about, language)
        if about:
            lines += [textwrap.fill(about, width=WIDTH), ""]
        for sec in self.sections:
            lines.append(pick(sec.title, language) + ":")
            for t in sec.lines:
                lines.append(
                    textwrap.fill(
                        pick(t, language), width=WIDTH, initial_indent="  - ", subsequent_indent="    "
                    )
                )
            if sec.table is not None and len(sec.table):
                lines.append(textwrap.indent(_table_text(sec, language), "    "))
            lines.append("")
        return "\n".join(lines).rstrip()

    def summary(self, language: str | None = None) -> str:
        """The reading, then one line per check."""
        reading = self.reading_text(language)
        if not self.results and not self.notes:
            return reading
        language = _config.check_language(language or _config.language)
        english = self.title
        if language == "id" and self.title_id:
            self.title = self.title_id
        try:
            checks = super().summary(language)
        finally:
            self.title = english
        return reading + "\n\n" + "-" * WIDTH + "\n" + checks

    def explain(self, level: str | None = None, language: str | None = None) -> str:
        """The reading, then every check explained in full."""
        blocks = [self.summary(language)]
        for r in self.results:
            blocks.append(r.explain(level, language))
        return ("\n\n" + "-" * WIDTH + "\n").join(blocks)

    def to_markdown(self, level: str | None = None, language: str | None = None) -> str:
        language = _config.check_language(language or _config.language)
        parts = [f"### {_md_escape(pick(self.method, language))}", ""]
        about = pick(self.about, language)
        if about:
            parts += [_md_escape(about), ""]
        for sec in self.sections:
            parts += [f"**{_md_escape(pick(sec.title, language))}**", ""]
            for t in sec.lines:
                parts.append(f"- {_md_escape(pick(t, language))}")
            if sec.table is not None and len(sec.table):
                parts += ["", "```", _table_text(sec, language), "```"]
            parts.append("")
        if self.results or self.notes:
            parts.append(super().to_markdown(level, language))
        return "\n".join(parts).rstrip()

    def _repr_html_(self) -> str:
        out = [f"<div><h4 style='margin:4px 0'>{escape(pick(self.method))}</h4>"]
        about = pick(self.about)
        if about:
            out.append(f"<p>{escape(about)}</p>")
        for sec in self.sections:
            out.append(f"<p><strong>{escape(pick(sec.title))}</strong></p><ul>")
            out += [f"<li>{escape(pick(t))}</li>" for t in sec.lines]
            out.append("</ul>")
            if sec.table is not None and len(sec.table):
                out.append(sec.table.round(sec.digits).to_html())
        out.append("</div>")
        if self.results or self.notes:
            out.append(super()._repr_html_())
        return "".join(out)

    def __str__(self) -> str:
        return self.explain()


def wrap_line(label: str, text: str) -> str:
    """A labelled, wrapped line, as used in check explanations."""
    return _wrap(label, text)


# ---------------------------------------------------------------------------------------------------
# Hooks into advise() and explain()
# ---------------------------------------------------------------------------------------------------

#: family name -> handler(results, ctx) returning a Decision or None
ADVICE_HANDLERS: dict[str, Callable[..., Any]] = {}
#: result key -> family name
ADVICE_KEYS: dict[str, str] = {}
#: families in the order they are shown, after the built-in ones
ADVICE_ORDER: list[str] = []


def register_advice(family: str, keys: list[str] | tuple[str, ...], handler: Callable[..., Any]) -> None:
    """Make :func:`plainmetrics.advise` weigh results with these ``key`` values.

    ``handler(results, ctx)`` gets the results of that family (and the
    advisor's context, with ``ctx.alpha``, ``ctx.goal`` and ``ctx.model``)
    and returns a :class:`~plainmetrics.Decision`, or ``None`` when all is
    clear.
    """
    ADVICE_HANDLERS[family] = handler
    for k in keys:
        ADVICE_KEYS[k] = family
    if family not in ADVICE_ORDER:
        ADVICE_ORDER.append(family)


def is_method(obj: Any) -> bool:
    """True for fitted analyses from the 0.4.0 methods (they know how to explain themselves)."""
    return callable(getattr(obj, "_pm_report", None))
