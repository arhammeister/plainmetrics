"""Result objects that turn test numbers into plain-English explanations."""

from __future__ import annotations

import textwrap
from dataclasses import dataclass, field
from html import escape
from typing import Any

from . import _config

WIDTH = 78

_MARKS = {True: "[!!]", False: "[ok]", None: "[??]"}


def format_number(x: float | None, digits: int = 3) -> str:
    """Format a number for people, not machines."""
    if x is None:
        return "n/a"
    try:
        x = float(x)
    except (TypeError, ValueError):
        return str(x)
    if x != x:  # NaN
        return "n/a"
    if x == float("inf"):
        return "infinite"
    if abs(x) >= 1000:
        return f"{x:,.0f}"
    if abs(x) < 0.001 and x != 0:
        return f"{x:.3g}"
    return f"{x:.{digits}f}"


def format_p(p: float | None) -> str:
    """Format a p-value the way it is usually reported."""
    if p is None:
        return "n/a"
    p = float(p)
    if p != p:
        return "n/a"
    if p < 0.001:
        return "< 0.001"
    return f"{p:.3f}"


def p_phrase(p: float | None) -> str:
    """Write a p-value inside a sentence: "p = 0.034" or "p < 0.001"."""
    text = format_p(p)
    return f"p {text}" if text.startswith("<") else f"p = {text}"


def _md_escape(text: str) -> str:
    """Escape the characters that Markdown would treat as formatting."""
    for ch in ("\\", "*", "_", "`", "[", "]", "<", ">", "|"):
        text = text.replace(ch, "\\" + ch)
    return text


def _wrap(label: str, text: str) -> str:
    prefix = f"{label}: "
    return textwrap.fill(
        text,
        width=WIDTH,
        initial_indent=prefix,
        subsequent_indent=" " * len(prefix),
    )


@dataclass
class Result:
    """The outcome of one test, with the numbers and what they mean.

    Attributes
    ----------
    test : str
        Name of the test, for example ``"Breusch-Pagan test"``.
    checks : str
        What the test looks for, in one plain sentence.
    statistic : float or None
        The test statistic.
    p_value : float or None
        The p-value, when the test has one.
    alpha : float or None
        The significance level used to reach the verdict, or ``None`` for
        rules of thumb that do not use one.
    problem : bool or None
        ``True`` if the test points to a problem, ``False`` if it does not,
        ``None`` if the result is unclear. For cointegration tests, a
        "problem" means no long-run link was found, so a regression in
        levels is risky.
    verdict : str
        One-sentence answer.
    meaning : str
        What the verdict means for your analysis.
    next_step : str
        What to do next.
    guide : dict or None
        Optional link to a longer step-by-step guide on the topic.
    details : dict
        Extra numbers (critical values, lags, per-variable values).
    """

    test: str
    checks: str
    statistic: float | None
    p_value: float | None
    alpha: float | None
    problem: bool | None
    verdict: str
    meaning: str
    next_step: str
    guide: dict[str, str] | None = None
    details: dict[str, Any] = field(default_factory=dict)
    statistic_name: str = "statistic"
    #: Identifies the message set, so the explanation can be shown in other
    #: languages (see ``set_options(language=...)``).
    key: str = ""
    outcome: str = ""
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        # Keep plain Python types, so `result.problem is True` works and
        # results serialise cleanly (numpy returns np.bool_ and np.float64).
        if self.problem is not None:
            self.problem = bool(self.problem)
        if self.statistic is not None:
            self.statistic = float(self.statistic)
        if self.p_value is not None:
            self.p_value = float(self.p_value)

    def text(self, field: str, language: str | None = None) -> str:
        """One part of the explanation ("checks", "verdict", "meaning" or
        "next_step") in the chosen language, falling back to English."""
        language = _config.check_language(language or _config.language)
        if language != "en":
            # Results can carry their own translations (added in 0.4.0).
            own = self.params.get("_text", {}).get(language, {}).get(field)
            if own:
                return own
            from ._i18n import translate

            out = translate(self, field, language)
            if out is not None:
                return out
        return getattr(self, field)

    def name(self, language: str | None = None) -> str:
        """The test's name in the chosen language."""
        language = _config.check_language(language or _config.language)
        own = self.params.get("_name", {}).get(language)
        if own:
            return own
        from ._i18n import test_name

        return test_name(self.test, language)

    @property
    def mark(self) -> str:
        """A short marker: ``[ok]``, ``[!!]`` (problem) or ``[??]`` (unclear)."""
        return _MARKS[self.problem]

    def numbers_line(self, language: str | None = None) -> str:
        from ._i18n import label

        language = _config.check_language(language or _config.language)
        parts = []
        if self.statistic is not None:
            stat_name = label(self.statistic_name, language)
            parts.append(f"{stat_name} = {format_number(self.statistic)}")
        if self.p_value is not None:
            text = format_p(self.p_value)
            parts.append(f"p-value {text}" if text.startswith("<") else f"p-value = {text}")
        if self.alpha is not None:
            parts.append(f"alpha = {format_number(self.alpha, 2)}")
        return ", ".join(parts)

    def short(self, language: str | None = None) -> str:
        """One line: mark, test, verdict."""
        return f"{self.mark} {self.name(language)}: {self.text('verdict', language)}"

    def explain(self, level: str | None = None, language: str | None = None) -> str:
        """Return the plain-English explanation as text.

        Parameters
        ----------
        level : {"student", "standard", "researcher"}, optional
            How much to say. Defaults to the package setting
            (``set_options(level=...)``), which starts as "standard".
            "student" adds how the verdict follows from the numbers;
            "researcher" gives the verdict, numbers and next step only.
        language : {"en", "id"}, optional
            Language of the text. Defaults to ``set_options(language=...)``.
        """
        lines = [f"{self.mark} {self.name(language)}"]
        for lab, text in self._rows(level, language):
            lines.append(_wrap(lab, text))
        return "\n".join(lines)

    def _rows(self, level: str | None = None, language: str | None = None):
        from ._i18n import label

        level = _config.check_level(level or _config.level)
        language = _config.check_language(language or _config.language)
        rows = []
        if level != "researcher":
            rows.append(("Checks", self.text("checks", language)))
        rows.append(("Numbers", self.numbers_line(language)))
        rows.append(("Verdict", self.text("verdict", language)))
        if level == "student":
            hint = None
            if language != "en":
                from ._i18n import how_to_read as how_to_read_i18n

                hint = how_to_read_i18n(self, language)
            if hint is None:
                from ._glossary import how_to_read

                hint = how_to_read(self)
            if hint:
                rows.append(("How to read it", hint))
        if level != "researcher":
            rows.append(("What it means", self.text("meaning", language)))
        rows.append(("Next step", self.text("next_step", language)))
        if self.guide and _config.show_guide_links and level != "researcher":
            rows.append(("Longer guide", f"{self.guide['title']}: {self.guide['url']}"))
        return [(label(lab, language), text) for lab, text in rows]

    def to_markdown(self, level: str | None = None, language: str | None = None) -> str:
        """The explanation as Markdown, for notebooks, reports or a README."""
        lines = [f"**{_md_escape(self.mark)} {_md_escape(self.name(language))}**", ""]
        for label, text in self._rows(level, language):
            lines.append(f"- **{label}:** {_md_escape(text)}")
        return "\n".join(lines)

    def _repr_html_(self) -> str:
        colour = {True: "#b45309", False: "#047857", None: "#4b5563"}[self.problem]
        word = {True: "Problem found", False: "No problem found", None: "See verdict"}[self.problem]
        body = "".join(
            f"<tr><th style='text-align:left;vertical-align:top;padding:2px 8px 2px 0'>{escape(label)}</th>"
            f"<td style='text-align:left;padding:2px 0'>{escape(text)}</td></tr>"
            for label, text in self._rows()
        )
        return (
            f"<div style='border-left:4px solid {colour};padding:4px 10px;margin:6px 0'>"
            f"<div><strong>{escape(self.name())}</strong> "
            f"<span style='color:{colour}'>{word}</span></div>"
            f"<table style='border:none;margin-top:4px'>{body}</table></div>"
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the result as a plain dictionary (handy for tables or JSON)."""
        return {
            "test": self.test,
            "checks": self.checks,
            "statistic": None if self.statistic is None else float(self.statistic),
            "p_value": None if self.p_value is None else float(self.p_value),
            "alpha": self.alpha,
            "problem": self.problem,
            "verdict": self.verdict,
            "meaning": self.meaning,
            "next_step": self.next_step,
            "guide": dict(self.guide) if self.guide else None,
            "details": dict(self.details),
            "statistic_name": self.statistic_name,
        }

    def __str__(self) -> str:
        return self.explain()


@dataclass
class Report:
    """A group of results, for example from :func:`plainmetrics.diagnose`."""

    title: str
    results: list[Result]
    notes: list[str] = field(default_factory=list)

    @property
    def problems(self) -> list[Result]:
        """Results that point to a problem."""
        return [r for r in self.results if r.problem is True]

    @property
    def unclear(self) -> list[Result]:
        """Results that could not give a clear answer."""
        return [r for r in self.results if r.problem is None]

    def summary(self, language: str | None = None) -> str:
        """A short overview: one line per test."""
        from ._i18n import label, report_text

        language = _config.check_language(language or _config.language)
        lines = [report_text(self.title, language), ""]
        for r in self.results:
            lines.append(textwrap.fill(r.short(language), width=WIDTH, subsequent_indent="     "))
        n = len(self.problems)
        lines.append("")
        if not self.results:
            lines.append(
                label("no checks", language)
                if language != "en"
                else "No checks were run. See the notes below."
            )
        elif n == 0:
            lines.append(
                label("none", language) if language != "en" else "No problems found by these checks."
            )
        elif n == 1:
            lines.append(
                label("one", language) if language != "en" else "1 check points to a problem. Details below."
            )
        else:
            lines.append(
                label("many", language).format(n=n)
                if language != "en"
                else f"{n} checks point to a problem. Details below."
            )
        note_word = label("Note", language)
        for note in self.notes:
            text = report_text(note, language)
            lines.append(
                textwrap.fill(
                    f"{note_word}: {text}", width=WIDTH, subsequent_indent=" " * (len(note_word) + 2)
                )
            )
        return "\n".join(lines)

    def explain(self, level: str | None = None, language: str | None = None) -> str:
        """The summary followed by the explanation of every test."""
        blocks = [self.summary(language)]
        for r in self.results:
            blocks.append(r.explain(level, language))
        return ("\n\n" + "-" * WIDTH + "\n").join(blocks)

    def to_markdown(self, level: str | None = None, language: str | None = None) -> str:
        """The whole report as Markdown."""
        from ._i18n import label, report_text

        language = _config.check_language(language or _config.language)
        parts = [f"### {_md_escape(report_text(self.title, language))}", ""]
        for r in self.results:
            parts.append(f"- {_md_escape(r.short(language))}")
        for note in self.notes:
            parts.append(f"- *{label('Note', language)}: {_md_escape(report_text(note, language))}*")
        for r in self.results:
            parts += ["", r.to_markdown(level, language)]
        return "\n".join(parts)

    def _repr_html_(self) -> str:
        n = len(self.problems)
        head = (
            "No problems found by these checks."
            if n == 0
            else ("1 check points to a problem." if n == 1 else f"{n} checks point to a problem.")
        )
        notes = "".join(f"<li><em>{escape(x)}</em></li>" for x in self.notes)
        return (
            f"<div><h4 style='margin:4px 0'>{escape(self.title)}</h4><p>{escape(head)}</p>"
            + "".join(r._repr_html_() for r in self.results)
            + (f"<ul>{notes}</ul>" if notes else "")
            + "</div>"
        )

    def write_up(self) -> str:
        """A methods paragraph describing these checks, ready to edit into a thesis or paper."""
        from .writeup import write_up

        return write_up(self)

    def to_frame(self):
        """Return the results as a pandas DataFrame, one row per test."""
        import pandas as pd

        rows = []
        for r in self.results:
            rows.append(
                {
                    "test": r.test,
                    "statistic": r.statistic,
                    "p_value": r.p_value,
                    "problem": r.problem,
                    "verdict": r.verdict,
                }
            )
        return pd.DataFrame(rows)

    def __iter__(self):
        return iter(self.results)

    def __len__(self) -> int:
        return len(self.results)

    def __getitem__(self, i):
        return self.results[i]

    def __str__(self) -> str:
        return self.explain()
