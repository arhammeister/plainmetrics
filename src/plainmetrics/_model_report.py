"""A report that reads a whole fitted model: what it is, what each coefficient
says, how well it fits, and the checks that suit it."""

from __future__ import annotations

import textwrap
from dataclasses import dataclass, field
from html import escape
from typing import Any

from ._result import WIDTH, Report, _md_escape


@dataclass
class Coefficient:
    """What one coefficient says, in numbers and in words.

    Attributes
    ----------
    name : str
        The predictor's name, as the model calls it.
    estimate : float
        The coefficient (or, for a Bayesian model, the posterior mean).
    low, high : float or None
        Ends of the confidence interval (or, for a Bayesian model, the
        credible interval).
    p_value : float or None
        p-value for "the true coefficient is zero". Bayesian models have none.
    clear : bool or None
        True if the evidence that the effect is not zero is clear, False if
        it is not, None if the model gives no way to tell (for example lasso).
    sentence : str
        The plain-English reading of the coefficient.
    effect : float or None
        The coefficient on an easier scale, when there is one: an odds ratio,
        a rate ratio, a percentage change or an average marginal effect.
    effect_name : str
        What ``effect`` is, for example "odds ratio".
    details : dict
        Extra numbers, such as the probability of direction for a Bayesian
        coefficient.
    """

    name: str
    estimate: float
    low: float | None
    high: float | None
    p_value: float | None
    clear: bool | None
    sentence: str
    effect: float | None = None
    effect_name: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "estimate": self.estimate,
            "low": self.low,
            "high": self.high,
            "p_value": self.p_value,
            "clear": self.clear,
            "effect": self.effect,
            "effect_name": self.effect_name,
            "sentence": self.sentence,
            "details": dict(self.details),
        }


def _fill(text: str, indent: str = "  ") -> str:
    return textwrap.fill(text, width=WIDTH, initial_indent=indent, subsequent_indent=indent + "  ")


@dataclass
class ModelReport(Report):
    """The result of :func:`plainmetrics.explain`.

    It is a :class:`Report` (so ``.results``, ``.problems``, ``.summary()``
    and ``.write_up()`` work as before) with a reading of the model on top.

    Attributes
    ----------
    model : str
        The kind of model, for example "Logistic regression (logit)".
    about : str
        What this kind of model is for, in one or two sentences.
    reading : str
        How to read its coefficients.
    fit : list of str
        Sentences on how well the model fits.
    coefficients : list of Coefficient
        One entry per predictor, constant left out.
    """

    model: str = ""
    about: str = ""
    reading: str = ""
    fit: list[str] = field(default_factory=list)
    coefficients: list[Coefficient] = field(default_factory=list)

    def coefficient(self, name: str) -> Coefficient:
        """The entry for one predictor, by name."""
        for c in self.coefficients:
            if c.name == name:
                return c
        names = ", ".join(c.name for c in self.coefficients) or "none"
        raise KeyError(f"No coefficient called {name!r}. The model has: {names}.")

    def reading_text(self) -> str:
        """What the model is, what each coefficient says and how well it fits."""
        lines = [self.model, ""]
        if self.about:
            lines.append(textwrap.fill(self.about, width=WIDTH))
            lines.append("")
        if self.coefficients:
            lines.append("What the coefficients say:")
            for c in self.coefficients:
                lines.append(_fill(f"- {c.sentence}"))
            lines.append("")
        if self.reading:
            lines.append(
                textwrap.fill(f"How to read them: {self.reading}", width=WIDTH, subsequent_indent="  ")
            )
            lines.append("")
        if self.fit:
            lines.append("How well it fits:")
            for f in self.fit:
                lines.append(_fill(f"- {f}"))
        return "\n".join(lines).rstrip()

    def summary(self, language: str | None = None) -> str:
        """The reading of the model, then one line per check."""
        if not self.results and not self.notes:
            return self.reading_text()
        if not self.results:
            notes = "\n".join(
                textwrap.fill(f"Note: {n}", width=WIDTH, subsequent_indent="      ") for n in self.notes
            )
            return self.reading_text() + "\n\n" + "-" * WIDTH + "\n" + notes
        return self.reading_text() + "\n\n" + "-" * WIDTH + "\n" + super().summary(language)

    def coefficients_frame(self):
        """The coefficients as a pandas DataFrame, one row per predictor."""
        import pandas as pd

        return pd.DataFrame(
            [
                {
                    "name": c.name,
                    "estimate": c.estimate,
                    "low": c.low,
                    "high": c.high,
                    "p_value": c.p_value,
                    "clear": c.clear,
                    "effect": c.effect,
                    "effect_name": c.effect_name,
                    "sentence": c.sentence,
                }
                for c in self.coefficients
            ]
        )

    def to_dict(self) -> dict[str, Any]:
        """The whole report as a plain dictionary (handy for JSON)."""
        return {
            "title": self.title,
            "model": self.model,
            "about": self.about,
            "reading": self.reading,
            "fit": list(self.fit),
            "coefficients": [c.to_dict() for c in self.coefficients],
            "checks": [r.to_dict() for r in self.results],
            "notes": list(self.notes),
        }

    def to_markdown(self, level: str | None = None, language: str | None = None) -> str:
        parts = [f"### {_md_escape(self.model)}", ""]
        if self.about:
            parts += [_md_escape(self.about), ""]
        if self.coefficients:
            parts += ["**What the coefficients say**", ""]
            parts += [f"- {_md_escape(c.sentence)}" for c in self.coefficients]
            parts.append("")
        if self.reading:
            parts += [f"*How to read them: {_md_escape(self.reading)}*", ""]
        if self.fit:
            parts += ["**How well it fits**", ""]
            parts += [f"- {_md_escape(f)}" for f in self.fit]
            parts.append("")
        if self.results or self.notes:
            parts.append(super().to_markdown(level, language))
        return "\n".join(parts).rstrip()

    def _repr_html_(self) -> str:
        coefs = "".join(f"<li>{escape(c.sentence)}</li>" for c in self.coefficients)
        fit = "".join(f"<li>{escape(f)}</li>" for f in self.fit)
        head = f"<h4 style='margin:4px 0'>{escape(self.model)}</h4>"
        if self.about:
            head += f"<p>{escape(self.about)}</p>"
        if coefs:
            head += f"<p><strong>What the coefficients say</strong></p><ul>{coefs}</ul>"
        if self.reading:
            head += f"<p><em>How to read them: {escape(self.reading)}</em></p>"
        if fit:
            head += f"<p><strong>How well it fits</strong></p><ul>{fit}</ul>"
        checks = super()._repr_html_() if (self.results or self.notes) else ""
        return f"<div>{head}{checks}</div>"
