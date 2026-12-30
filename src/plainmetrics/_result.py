"""Result objects that turn test numbers into plain-English explanations."""

from __future__ import annotations

import textwrap
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from . import _config

WIDTH = 78

_MARKS = {True: "[!!]", False: "[ok]", None: "[??]"}


def format_number(x: Optional[float], digits: int = 3) -> str:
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


def format_p(p: Optional[float]) -> str:
    """Format a p-value the way it is usually reported."""
    if p is None:
        return "n/a"
    p = float(p)
    if p != p:
        return "n/a"
    if p < 0.001:
        return "< 0.001"
    return f"{p:.3f}"


def p_phrase(p: Optional[float]) -> str:
    """Write a p-value inside a sentence: "p = 0.034" or "p < 0.001"."""
    text = format_p(p)
    return f"p {text}" if text.startswith("<") else f"p = {text}"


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
    statistic: Optional[float]
    p_value: Optional[float]
    alpha: Optional[float]
    problem: Optional[bool]
    verdict: str
    meaning: str
    next_step: str
    guide: Optional[Dict[str, str]] = None
    details: Dict[str, Any] = field(default_factory=dict)
    statistic_name: str = "statistic"

    def __post_init__(self):
        # Keep plain Python types, so `result.problem is True` works and
        # results serialise cleanly (numpy returns np.bool_ and np.float64).
        if self.problem is not None:
            self.problem = bool(self.problem)
        if self.statistic is not None:
            self.statistic = float(self.statistic)
        if self.p_value is not None:
            self.p_value = float(self.p_value)

    @property
    def mark(self) -> str:
        """A short marker: ``[ok]``, ``[!!]`` (problem) or ``[??]`` (unclear)."""
        return _MARKS[self.problem]

    def numbers_line(self) -> str:
        parts = []
        if self.statistic is not None:
            parts.append(f"{self.statistic_name} = {format_number(self.statistic)}")
        if self.p_value is not None:
            text = format_p(self.p_value)
            parts.append(f"p-value {text}" if text.startswith("<") else f"p-value = {text}")
        if self.alpha is not None:
            parts.append(f"alpha = {format_number(self.alpha, 2)}")
        return ", ".join(parts)

    def explain(self) -> str:
        """Return the full plain-English explanation as text."""
        lines = [
            f"{self.mark} {self.test}",
            _wrap("Checks", self.checks),
            _wrap("Numbers", self.numbers_line()),
            _wrap("Verdict", self.verdict),
            _wrap("What it means", self.meaning),
            _wrap("Next step", self.next_step),
        ]
        if self.guide and _config.show_guide_links:
            lines.append(
                _wrap("Longer guide", f"{self.guide['title']}: {self.guide['url']}")
            )
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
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
    results: List[Result]
    notes: List[str] = field(default_factory=list)

    @property
    def problems(self) -> List[Result]:
        """Results that point to a problem."""
        return [r for r in self.results if r.problem is True]

    @property
    def unclear(self) -> List[Result]:
        """Results that could not give a clear answer."""
        return [r for r in self.results if r.problem is None]

    def summary(self) -> str:
        """A short overview: one line per test."""
        lines = [self.title, ""]
        for r in self.results:
            lines.append(
                textwrap.fill(
                    f"{r.mark} {r.test}: {r.verdict}",
                    width=WIDTH,
                    subsequent_indent="     ",
                )
            )
        n = len(self.problems)
        lines.append("")
        if n == 0:
            lines.append("No problems found by these checks.")
        elif n == 1:
            lines.append("1 check points to a problem. Details below.")
        else:
            lines.append(f"{n} checks point to a problem. Details below.")
        for note in self.notes:
            lines.append(textwrap.fill(f"Note: {note}", width=WIDTH, subsequent_indent="      "))
        return "\n".join(lines)

    def explain(self) -> str:
        """The summary followed by the full explanation of every test."""
        blocks = [self.summary()]
        for r in self.results:
            blocks.append(r.explain())
        return ("\n\n" + "-" * WIDTH + "\n").join(blocks)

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
