"""Shared pieces for the estimators added in 0.4.0 (survival, research designs,
spatial and gravity models).

Each estimator returns an :class:`EstimateReport`: a :class:`ModelReport`
whose reading of the model is written in English and Bahasa Indonesia, with
the main numbers in ``.estimates`` and any tables (balance, life table, event
study) in ``.tables``. Each check is a :class:`Result` built by
:func:`bi_result`, which carries its own Indonesian text.
"""

from __future__ import annotations

import textwrap
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from . import _config
from ._model_report import Coefficient, ModelReport, _fill
from ._result import WIDTH, Result

Text = tuple[str, str]


def pick(text: Text | str, language: str | None = None) -> str:
    """The English or Indonesian half of a pair of texts."""
    if isinstance(text, str):
        return text
    language = _config.check_language(language or _config.language)
    return text[1] if language == "id" else text[0]


def bi_result(
    *,
    test: Text,
    key: str,
    checks: Text,
    statistic: float | None,
    p_value: float | None,
    alpha: float | None,
    problem: bool | None,
    verdict: Text,
    meaning: Text,
    next_step: Text,
    outcome: str = "",
    details: dict[str, Any] | None = None,
    statistic_name: str = "statistic",
) -> Result:
    """A :class:`Result` with its English text and its own Indonesian translation."""
    return Result(
        test=test[0],
        checks=checks[0],
        statistic=None if statistic is None else float(statistic),
        p_value=None if p_value is None else float(p_value),
        alpha=alpha,
        problem=problem,
        verdict=verdict[0],
        meaning=meaning[0],
        next_step=next_step[0],
        details=dict(details or {}),
        statistic_name=statistic_name,
        key=key,
        outcome=outcome,
        params={
            "_name": {"id": test[1]},
            "_text": {
                "id": {
                    "checks": checks[1],
                    "verdict": verdict[1],
                    "meaning": meaning[1],
                    "next_step": next_step[1],
                }
            },
        },
    )


def coef(
    name: str,
    estimate: float,
    low: float | None,
    high: float | None,
    p_value: float | None,
    alpha: float,
    sentence: Text,
    effect: float | None = None,
    effect_name: str = "",
    **details: Any,
) -> Coefficient:
    """A :class:`Coefficient` whose sentence is written in both languages."""
    clear = None if p_value is None or not np.isfinite(p_value) else bool(p_value < alpha)
    d = dict(details)
    d["sentence_id"] = sentence[1]
    return Coefficient(
        name=name,
        estimate=float(estimate),
        low=None if low is None else float(low),
        high=None if high is None else float(high),
        p_value=None if p_value is None else float(p_value),
        clear=clear,
        sentence=sentence[0],
        effect=None if effect is None else float(effect),
        effect_name=effect_name,
        details=d,
    )


_HEAD = {
    "coefs": ("What the estimates say:", "Apa kata estimasinya:"),
    "reading": ("How to read them", "Cara membacanya"),
    "fit": ("How well it fits:", "Seberapa cocok modelnya:"),
    "note": ("Note", "Catatan"),
}


@dataclass
class EstimateReport(ModelReport):
    """The result of an estimator in plainmetrics: the reading of the model and its checks.

    Everything a :class:`ModelReport` has, plus:

    Attributes
    ----------
    estimates : dict
        The main numbers by name (for example ``"att"``, ``"se"``, ``"p_value"``).
    tables : dict of pandas DataFrame
        Tables that go with the estimate, for example a balance table or the
        event-study coefficients.
    fitted : object
        The underlying fitted model, when there is one (for example the
        statsmodels regression behind a difference-in-differences estimate).
    """

    estimates: dict[str, Any] = field(default_factory=dict)
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    fitted: Any = None
    model_id: str = ""
    about_id: str = ""
    reading_id: str = ""
    fit_id: list[str] = field(default_factory=list)
    notes_id: list[str] = field(default_factory=list)
    plot_data: dict[str, Any] = field(default_factory=dict)

    # -- reading in either language ---------------------------------------------------------------
    def _part(self, en, id_, language):
        language = _config.check_language(language or _config.language)
        return id_ if (language == "id" and id_) else en

    def reading_text(self, language: str | None = None) -> str:
        language = _config.check_language(language or _config.language)
        lines = [self._part(self.model, self.model_id, language), ""]
        about = self._part(self.about, self.about_id, language)
        if about:
            lines += [textwrap.fill(about, width=WIDTH), ""]
        if self.coefficients:
            lines.append(pick(_HEAD["coefs"], language))
            for c in self.coefficients:
                s = c.details.get("sentence_id") if language == "id" else None
                lines.append(_fill(f"- {s or c.sentence}"))
            lines.append("")
        reading = self._part(self.reading, self.reading_id, language)
        if reading:
            lines.append(
                textwrap.fill(
                    f"{pick(_HEAD['reading'], language)}: {reading}", width=WIDTH, subsequent_indent="  "
                )
            )
            lines.append("")
        fit = self.fit_id if (language == "id" and self.fit_id) else self.fit
        if fit:
            lines.append(pick(_HEAD["fit"], language))
            for f in fit:
                lines.append(_fill(f"- {f}"))
        return "\n".join(lines).rstrip()

    def summary(self, language: str | None = None) -> str:
        from ._result import Report

        language = _config.check_language(language or _config.language)
        head = self.reading_text(language)
        notes = self.notes_id if (language == "id" and self.notes_id) else self.notes
        if not self.results:
            if not notes:
                return head
            word = pick(_HEAD["note"], language)
            body = "\n".join(
                textwrap.fill(f"{word}: {n}", width=WIDTH, subsequent_indent=" " * (len(word) + 2))
                for n in notes
            )
            return head + "\n\n" + "-" * WIDTH + "\n" + body
        shadow = Report(title=self.title, results=self.results, notes=list(notes))
        return head + "\n\n" + "-" * WIDTH + "\n" + shadow.summary(language)

    def to_dict(self) -> dict[str, Any]:
        out = super().to_dict()
        out["estimates"] = {k: _plain(v) for k, v in self.estimates.items()}
        out["tables"] = {k: v.to_dict(orient="records") for k, v in self.tables.items()}
        return out

    def plot(self, ax=None):
        """Draw the picture that suits this result (survival curves, hazard check, event study or
        balance plot). Needs matplotlib. Returns the matplotlib Figure."""
        from ._estimate_plots import plot_report

        return plot_report(self, ax=ax)

    def table(self, name: str) -> pd.DataFrame:
        """One of the tables by name (see ``.tables``)."""
        if name not in self.tables:
            have = ", ".join(self.tables) or "none"
            raise KeyError(f"No table called {name!r}. This report has: {have}.")
        return self.tables[name]


def _plain(v):
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    return v


# ---------------------------------------------------------------------------------------------------
# Input helpers with helpful errors
# ---------------------------------------------------------------------------------------------------


def need_frame(data, func: str) -> pd.DataFrame:
    if not isinstance(data, pd.DataFrame):
        raise TypeError(
            f"{func}() needs your data as a pandas DataFrame, for example pd.read_csv('file.csv'); "
            f"got {type(data).__name__}."
        )
    return data


def need_columns(data: pd.DataFrame, cols, func: str) -> None:
    missing = [c for c in cols if c is not None and c not in data.columns]
    if missing:
        have = ", ".join(map(str, list(data.columns)[:15]))
        raise KeyError(
            f"{func}(): column(s) {missing} not found. Check the spelling; the data has: {have}"
            + ("..." if data.shape[1] > 15 else ".")
        )


def as_binary(x: pd.Series, name: str, func: str) -> pd.Series:
    """Turn a 0/1, True/False or two-valued column into 0/1, with a helpful error otherwise."""
    s = pd.Series(x)
    if s.dtype == bool:
        return s.astype(int)
    vals = sorted(pd.unique(s.dropna()))
    if set(vals) <= {0, 1}:
        return s.astype(float).astype("Int64").astype(float)
    raise ValueError(
        f"{func}(): '{name}' must be 0/1 (or True/False), where 1 means yes; it has the values "
        f"{vals[:6]}{'...' if len(vals) > 6 else ''}."
    )


def ci_level(alpha: float) -> int:
    return int(round(100 * (1 - alpha)))
