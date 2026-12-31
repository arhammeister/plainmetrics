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
    sentence_id : str
        The reading in Bahasa Indonesia, when there is one (added in 0.4.0).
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
    sentence_id: str = field(default="", repr=False, compare=False)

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
    sections : list of (str, list of str)
        Extra headed parts, such as forecasts, impulse responses or the
        long-run link of a time series model (added in 0.4.0).
    translations : dict
        The reading in other languages, keyed by language code. Each entry
        may hold "model", "about", "reading", "fit", "coefficients" (one
        sentence per coefficient) and "sections". Missing parts fall back
        to English (added in 0.4.0).
    """

    model: str = ""
    about: str = ""
    reading: str = ""
    fit: list[str] = field(default_factory=list)
    coefficients: list[Coefficient] = field(default_factory=list)
    sections: list[tuple[str, list[str]]] = field(default_factory=list)
    translations: dict[str, dict[str, Any]] = field(default_factory=dict)

    def _lang_part(self, name: str, language: str | None) -> Any:
        """One part of the reading in ``language``, falling back to English."""
        from . import _config

        language = _config.check_language(language or _config.language)
        default = getattr(self, name)
        if language == "en":
            return default
        got = self.translations.get(language, {}).get(name)
        if got is None:
            return default
        if name == "coefficients":
            return (
                list(got) if len(got) == len(self.coefficients) else [c.sentence for c in self.coefficients]
            )
        return got

    def _sentences(self, language: str | None) -> list[str]:
        got = self._lang_part("coefficients", language)
        if got is self.coefficients:
            return [c.sentence for c in self.coefficients]
        return list(got)

    @staticmethod
    def _heads(language: str | None) -> dict[str, str]:
        from . import _config

        language = _config.check_language(language or _config.language)
        if language == "id":
            return {
                "coefs": "Apa kata koefisiennya:",
                "read": "Cara membacanya:",
                "fit": "Seberapa cocok modelnya:",
            }
        return {
            "coefs": "What the coefficients say:",
            "read": "How to read them:",
            "fit": "How well it fits:",
        }

    def coefficient(self, name: str) -> Coefficient:
        """The entry for one predictor, by name."""
        for c in self.coefficients:
            if c.name == name:
                return c
        names = ", ".join(c.name for c in self.coefficients) or "none"
        raise KeyError(f"No coefficient called {name!r}. The model has: {names}.")

    def reading_text(self, language: str | None = None) -> str:
        """What the model is, what each coefficient says and how well it fits."""
        heads = self._heads(language)
        about = self._lang_part("about", language)
        reading = self._lang_part("reading", language)
        fit = self._lang_part("fit", language)
        lines = [self._lang_part("model", language), ""]
        if about:
            lines.append(textwrap.fill(about, width=WIDTH))
            lines.append("")
        if self.coefficients:
            lines.append(heads["coefs"])
            for sentence in self._sentences(language):
                lines.append(_fill(f"- {sentence}"))
            lines.append("")
        if reading:
            lines.append(textwrap.fill(f"{heads['read']} {reading}", width=WIDTH, subsequent_indent="  "))
            lines.append("")
        if fit:
            lines.append(heads["fit"])
            for f in fit:
                lines.append(_fill(f"- {f}"))
            lines.append("")
        for head, items in self._lang_part("sections", language):
            lines.append(f"{head}:")
            for item in items:
                lines.append(_fill(f"- {item}"))
            lines.append("")
        return "\n".join(lines).rstrip()

    def summary(self, language: str | None = None) -> str:
        """The reading of the model, then one line per check."""
        if not self.results and not self.notes:
            return self.reading_text(language)
        if not self.results:
            from . import _config
            from ._i18n import label, report_text

            lang = _config.check_language(language or _config.language)
            word = label("Note", lang)
            notes = "\n".join(
                textwrap.fill(f"{word}: {report_text(n, lang)}", width=WIDTH, subsequent_indent="      ")
                for n in self.notes
            )
            return self.reading_text(language) + "\n\n" + "-" * WIDTH + "\n" + notes
        return self.reading_text(language) + "\n\n" + "-" * WIDTH + "\n" + super().summary(language)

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
            "sections": [{"heading": h, "items": list(items)} for h, items in self.sections],
            "checks": [r.to_dict() for r in self.results],
            "notes": list(self.notes),
        }

    def to_markdown(self, level: str | None = None, language: str | None = None) -> str:
        heads = {k: v.rstrip(":") for k, v in self._heads(language).items()}
        about = self._lang_part("about", language)
        reading = self._lang_part("reading", language)
        fit = self._lang_part("fit", language)
        parts = [f"### {_md_escape(self._lang_part('model', language))}", ""]
        if about:
            parts += [_md_escape(about), ""]
        if self.coefficients:
            parts += [f"**{heads['coefs']}**", ""]
            parts += [f"- {_md_escape(s)}" for s in self._sentences(language)]
            parts.append("")
        if reading:
            parts += [f"*{heads['read']}: {_md_escape(reading)}*", ""]
        if fit:
            parts += [f"**{heads['fit']}**", ""]
            parts += [f"- {_md_escape(f)}" for f in fit]
            parts.append("")
        for head, items in self._lang_part("sections", language):
            parts += [f"**{_md_escape(head)}**", ""]
            parts += [f"- {_md_escape(x)}" for x in items]
            parts.append("")
        if self.results or self.notes:
            parts.append(super().to_markdown(level, language))
        return "\n".join(parts).rstrip()

    def _repr_html_(self) -> str:
        heads = {k: v.rstrip(":") for k, v in self._heads(None).items()}
        about = self._lang_part("about", None)
        reading = self._lang_part("reading", None)
        coefs = "".join(f"<li>{escape(s)}</li>" for s in self._sentences(None))
        fit = "".join(f"<li>{escape(f)}</li>" for f in self._lang_part("fit", None))
        head = f"<h4 style='margin:4px 0'>{escape(self._lang_part('model', None))}</h4>"
        if about:
            head += f"<p>{escape(about)}</p>"
        if coefs:
            head += f"<p><strong>{heads['coefs']}</strong></p><ul>{coefs}</ul>"
        if reading:
            head += f"<p><em>{heads['read']} {escape(reading)}</em></p>"
        if fit:
            head += f"<p><strong>{heads['fit']}</strong></p><ul>{fit}</ul>"
        for sec, items in self._lang_part("sections", None):
            lis = "".join(f"<li>{escape(x)}</li>" for x in items)
            head += f"<p><strong>{escape(sec)}</strong></p><ul>{lis}</ul>"
        checks = super()._repr_html_() if (self.results or self.notes) else ""
        return f"<div>{head}{checks}</div>"
