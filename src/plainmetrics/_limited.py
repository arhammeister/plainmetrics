"""How :func:`plainmetrics.explain` reads the models added in 0.4.0.

Categorical outcomes (ordered, multinomial, conditional logit), limited
outcomes (Tobit, truncated, Heckman), proportions (beta, fractional), counts
with many zeros (zero-inflated, hurdle) and repeated outcomes (GEE, random
effects logit and probit). Each reading is written in English and Bahasa
Indonesia; ``set_options(language="id")`` switches the whole report.
"""

from __future__ import annotations

import textwrap
from dataclasses import dataclass, field
from html import escape
from importlib import import_module
from typing import Any

import numpy as np

from . import _config
from ._bilingual import pick
from ._model_report import Coefficient, ModelReport
from ._result import WIDTH, Report, Result, _md_escape

# kind -> (module, reader function, checks function)
_READERS: dict[str, tuple[str, str, str]] = {
    "ordered": ("categorical", "read_ordered", "_checks_ordered"),
    "multinomial": ("categorical", "read_multinomial", "_checks_multinomial"),
    "conditional_logit": ("categorical", "read_conditional", ""),
    "tobit": ("censored", "read_tobit", "_checks_tobit"),
    "truncated": ("censored", "read_truncated", "_checks_truncated"),
    "heckman": ("censored", "read_heckman", "_checks_heckman"),
    "beta": ("proportions", "read_beta", "_checks_beta"),
    "fractional": ("proportions", "read_fractional", "_checks_fractional"),
    "zero_inflated": ("zeros", "read_zero_model", "_checks_zero_model"),
    "hurdle": ("zeros", "read_zero_model", "_checks_zero_model"),
    "gee": ("longitudinal", "read_gee", "_checks_gee"),
    "re_binary": ("longitudinal", "read_re_binary", "_checks_re_binary"),
}

LIMITED_KINDS = tuple(_READERS)

_CLASS_KIND = {
    "OrderedModel": "ordered",
    "MNLogit": "multinomial",
    "ConditionalLogit": "conditional_logit",
    "Tobit": "tobit",
    "TruncatedRegression": "truncated",
    "Heckman": "heckman",
    "BetaModel": "beta",
    "ZeroInflatedPoisson": "zero_inflated",
    "ZeroInflatedNegativeBinomialP": "zero_inflated",
    "ZeroInflatedGeneralizedPoisson": "zero_inflated",
    "Hurdle": "hurdle",
    "GEE": "gee",
    "RandomEffectsBinary": "re_binary",
}


def _is_fractional_glm(inner) -> bool:
    if type(inner).__name__ != "GLM" or type(getattr(inner, "family", None)).__name__ != "Binomial":
        return False
    if getattr(inner, "pm_fractional", False):
        return True
    for attr in ("var_weights", "freq_weights", "n_trials"):
        w = getattr(inner, attr, None)
        if w is not None and not np.allclose(np.asarray(w, dtype=float), 1.0):
            return False
    y = np.asarray(inner.endog, dtype=float)
    if y.ndim != 1:
        return False
    return bool(np.all((y >= 0) & (y <= 1)) and np.any((y > 0) & (y < 1)))


def limited_kind(model) -> str | None:
    """The 0.4.0 kind of ``model``, or None if it is not one of them."""
    inner = getattr(model, "model", None)
    if inner is None:
        return None
    kind = _CLASS_KIND.get(type(inner).__name__)
    if kind is not None:
        return kind
    if _is_fractional_glm(inner):
        return "fractional"
    return None


@dataclass
class LimitedReport(ModelReport):
    """A :class:`ModelReport` whose reading is written in English and Bahasa Indonesia.

    The ``model``, ``about``, ``reading`` and ``fit`` attributes hold the
    English text, as in every :class:`ModelReport`; ``summary(language="id")``
    and ``set_options(language="id")`` show the Indonesian text.
    """

    pairs: dict[str, Any] = field(default_factory=dict)
    kind: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def _lang(self, language: str | None) -> str:
        return _config.check_language(language or _config.language)

    def _coef_text(self, c: Coefficient, language: str) -> str:
        if language == "id" and "sentence_id" in c.details:
            return str(c.details["sentence_id"])
        return c.sentence

    def reading_text(self, language: str | None = None) -> str:
        """What the model is, what each coefficient says and how well it fits."""
        lang = self._lang(language)
        p = self.pairs
        lines = [pick(p["name"], lang), ""]
        lines.append(textwrap.fill(pick(p["about"], lang), width=WIDTH))
        lines.append("")
        if self.coefficients:
            lines.append("Apa kata koefisiennya:" if lang == "id" else "What the coefficients say:")
            for c in self.coefficients:
                lines.append(
                    textwrap.fill(
                        f"- {self._coef_text(c, lang)}",
                        width=WIDTH,
                        initial_indent="  ",
                        subsequent_indent="    ",
                    )
                )
            lines.append("")
        head = "Cara membacanya" if lang == "id" else "How to read them"
        lines.append(
            textwrap.fill(f"{head}: {pick(p['reading'], lang)}", width=WIDTH, subsequent_indent="  ")
        )
        lines.append("")
        if p["fit"]:
            lines.append("Seberapa cocok modelnya:" if lang == "id" else "How well it fits:")
            for f in p["fit"]:
                lines.append(
                    textwrap.fill(
                        f"- {pick(f, lang)}", width=WIDTH, initial_indent="  ", subsequent_indent="    "
                    )
                )
        return "\n".join(lines).rstrip()

    def _checks_report(self, lang: str) -> Report:
        notes = [pick(n, lang) for n in self.pairs.get("notes", [])]
        notes += [n for n in self.notes if n not in {pick(x, "en") for x in self.pairs.get("notes", [])}]
        return Report(title=self.title, results=self.results, notes=notes)

    def summary(self, language: str | None = None) -> str:
        """The reading of the model, then one line per check."""
        lang = self._lang(language)
        text = self.reading_text(lang)
        rep = self._checks_report(lang)
        if not rep.results and not rep.notes:
            return text
        word = "Catatan" if lang == "id" else "Note"
        if not rep.results:
            notes = "\n".join(
                textwrap.fill(f"{word}: {n}", width=WIDTH, subsequent_indent="      ") for n in rep.notes
            )
            return text + "\n\n" + "-" * WIDTH + "\n" + notes
        return text + "\n\n" + "-" * WIDTH + "\n" + rep.summary(lang)

    def explain(self, level: str | None = None, language: str | None = None) -> str:
        """The reading, the summary of checks and the explanation of every check."""
        blocks = [self.summary(language)]
        for r in self.results:
            blocks.append(r.explain(level, language))
        return ("\n\n" + "-" * WIDTH + "\n").join(blocks)

    def to_markdown(self, level: str | None = None, language: str | None = None) -> str:
        lang = self._lang(language)
        p = self.pairs
        parts = [f"### {_md_escape(pick(p['name'], lang))}", "", _md_escape(pick(p["about"], lang)), ""]
        if self.coefficients:
            parts += ["**Apa kata koefisiennya**" if lang == "id" else "**What the coefficients say**", ""]
            parts += [f"- {_md_escape(self._coef_text(c, lang))}" for c in self.coefficients]
            parts.append("")
        head = "Cara membacanya" if lang == "id" else "How to read them"
        parts += [f"*{head}: {_md_escape(pick(p['reading'], lang))}*", ""]
        if p["fit"]:
            parts += ["**Seberapa cocok modelnya**" if lang == "id" else "**How well it fits**", ""]
            parts += [f"- {_md_escape(pick(f, lang))}" for f in p["fit"]]
            parts.append("")
        rep = self._checks_report(lang)
        if rep.results or rep.notes:
            parts.append(rep.to_markdown(level, lang))
        return "\n".join(parts).rstrip()

    def _repr_html_(self) -> str:
        lang = self._lang(None)
        p = self.pairs
        coefs = "".join(f"<li>{escape(self._coef_text(c, lang))}</li>" for c in self.coefficients)
        fit = "".join(f"<li>{escape(pick(f, lang))}</li>" for f in p["fit"])
        head = f"<h4 style='margin:4px 0'>{escape(pick(p['name'], lang))}</h4><p>{escape(pick(p['about'], lang))}</p>"
        if coefs:
            head += f"<ul>{coefs}</ul>"
        head += f"<p><em>{escape(pick(p['reading'], lang))}</em></p>"
        if fit:
            head += f"<ul>{fit}</ul>"
        rep = self._checks_report(lang)
        checks = rep._repr_html_() if (rep.results or rep.notes) else ""
        return f"<div>{head}{checks}</div>"

    def to_dict(self) -> dict[str, Any]:
        out = super().to_dict()
        out["kind"] = self.kind
        out["details"] = dict(self.extra)
        return out


def _run(results: list[Result], notes: list[str], name: str, fn, *args, **kwargs) -> None:
    try:
        results.append(fn(*args, **kwargs))
    except (ValueError, TypeError, ZeroDivisionError, ArithmeticError, np.linalg.LinAlgError) as err:
        notes.append(f"{name} was skipped: {err}")
    except Exception as err:  # noqa: BLE001 - numerical failures inside statsmodels
        notes.append(f"{name} could not run ({type(err).__name__}: {err}).")


def _binary_columns(model) -> set[str]:
    """Names of 0/1 predictors in any design matrix the model holds."""
    inner: Any = getattr(model, "model", None)
    out: set[str] = set()
    pairs = []
    for mat, names in (("exog", "exog_names"), ("exog_infl", "zero_names"), ("X", None), ("Z", None)):
        X = getattr(inner, mat, None)
        if X is None:
            continue
        cols = getattr(inner, names, None) if names else None
        pairs.append((X, cols))
    if hasattr(inner, "kz") and hasattr(inner, "exog_names"):
        allnames = [str(n).split(": ")[-1] for n in inner.exog_names]
        pairs = [(inner.Z, allnames[: inner.kz]), (inner.X, allnames[inner.kz : inner.kz + inner.kx])]
    for X, cols in pairs:
        try:
            A = np.asarray(X, dtype=float)
        except (TypeError, ValueError):
            continue
        if A.ndim != 2 or cols is None:
            continue
        cols = [str(c).replace("inflate_", "", 1) for c in list(cols)[: A.shape[1]]]
        for j, name in enumerate(cols):
            v = np.unique(A[:, j])
            if v.size == 2 and v[0] == 0 and v[1] == 1:
                out.add(name)
    return out


def explain_limited(model, kind: str, alpha: float, checks: bool = True) -> LimitedReport:
    """Read a 0.4.0 model and run the checks that suit it."""
    mod_name, reader, checker = _READERS[kind]
    mod = import_module(f".{mod_name}", __package__)
    r = getattr(mod, reader)(model, alpha)
    binary = _binary_columns(model)
    coefs = []
    for c in r["coefficients"]:
        base = str(c.get("details", {}).get("predictor", c["name"])).split(": ")[-1].split(" (")[0]
        if base in binary:
            en, idn = c["sentence"]
            c = dict(c)
            c["sentence"] = (
                en.replace("each one-unit increase", "going from 0 to 1", 1),
                idn.replace("setiap kenaikan satu unit", "perubahan dari 0 ke 1", 1),
            )
        details = dict(c.get("details", {}))
        details["sentence_id"] = c["sentence"][1]
        est = c["estimate"]
        coefs.append(
            Coefficient(
                name=c["name"],
                estimate=float(est) if est is not None else float("nan"),
                low=c.get("low"),
                high=c.get("high"),
                p_value=c.get("p_value"),
                clear=c.get("clear"),
                sentence=c["sentence"][0],
                effect=c.get("effect"),
                effect_name=c.get("effect_name", ""),
                details=details,
            )
        )
    results: list[Result] = []
    notes: list[Any] = []
    if checks and checker:
        getattr(mod, checker)(model, alpha, results, notes, _run)
    note_pairs = list(r.get("notes", [])) + [n for n in notes if isinstance(n, tuple)]
    notes = [n for n in notes if not isinstance(n, tuple)]
    english_notes = [pick(n, "en") for n in note_pairs]
    nobs = getattr(model, "nobs", None)
    title = "Checks for this model" + (f" (n = {int(nobs)})" if nobs is not None else "")
    return LimitedReport(
        title=title,
        results=results,
        notes=english_notes + notes,
        model=pick(r["name"], "en"),
        about=pick(r["about"], "en"),
        reading=pick(r["reading"], "en"),
        fit=[pick(f, "en") for f in r["fit"]],
        coefficients=coefs,
        pairs={
            "name": r["name"],
            "about": r["about"],
            "reading": r["reading"],
            "fit": r["fit"],
            "notes": note_pairs,
        },
        kind=kind,
        extra=r.get("details", {}),
    )
