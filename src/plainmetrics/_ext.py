"""Shared helpers for the model readers added in 0.4.0.

Every new reader writes each sentence in English and Bahasa Indonesia at
once (with :class:`~plainmetrics._advice_core.Msg`), so a report can be shown
in either language. New checks are ordinary :class:`~plainmetrics.Result`
objects; :func:`make_result` also registers their Indonesian text, so
``set_options(language="id")`` works for them like for the older tests.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import _glossary, _i18n
from ._advice_core import Msg
from ._model_report import Coefficient, ModelReport
from ._result import Result, format_number, p_phrase

M = Msg

_GENERIC = {
    "verdict": "{verdict_id}",
    "meaning": "{meaning_id}",
    "next_step": "{next_id}",
}


def note(en: str, id_: str) -> str:
    """A note in English whose Indonesian text is registered for reports; returns the English text."""
    import re

    table = _i18n._REPORT_TEXT.setdefault("id", [])
    pattern = "^" + re.escape(en) + "$"
    if not any(p == pattern for p, _ in table):
        # Insert before the catch-all "X was skipped" rule, which must stay last.
        table.insert(max(0, len(table) - 1), (pattern, id_.replace("\\", "\\\\")))
    return en


def register_report_pattern(pattern: str, replacement: str) -> None:
    """Register a regular expression that translates a report title or note into Indonesian."""
    table = _i18n._REPORT_TEXT.setdefault("id", [])
    if not any(p == pattern for p, _ in table):
        table.insert(max(0, len(table) - 1), (pattern, replacement))


register_report_pattern(r"^Checks for this model \(n = (\d+)\)$", r"Pemeriksaan untuk model ini (n = \1)")
register_report_pattern(r"^Checks for this model$", "Pemeriksaan untuk model ini")
register_report_pattern(r"^(.+) could not run \((.*)\)\.$", r"\1 tidak bisa dijalankan (\2).")


def num(x: Any, digits: int = 3) -> str:
    """A number for people (same rules as the rest of the package)."""
    return format_number(x, digits)


def num_id(x: Any, digits: int = 3) -> str:
    """A number in Indonesian style: comma for decimals, dot for thousands."""
    text = format_number(x, digits)
    return text.replace(",", "\x00").replace(".", ",").replace("\x00", ".")


def pp(p: float | None) -> str:
    return p_phrase(p)


def pct(x: float, digits: int = 1) -> str:
    return f"{format_number(100 * x, digits)}%"


def finite(x: Any) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def register_test(
    key: str,
    test_en: str,
    test_id: str,
    start_en: str | None = None,
    start_id: str | None = None,
    rule_en: str | None = None,
    rule_id: str | None = None,
) -> None:
    """Register the Indonesian name and the "how to read it" text for a new test."""
    entry = {"checks": "{checks_id}", "problem": _GENERIC, "ok": _GENERIC, "unclear": _GENERIC}
    _i18n.CATALOG.setdefault("id", {})[key] = entry
    _i18n.TEST_NAMES.setdefault("id", {})[test_en] = test_id
    if start_en:
        _glossary.STARTING_ASSUMPTION.setdefault(test_en, start_en)
    if start_id:
        _i18n.STARTING_ASSUMPTION.setdefault("id", {})[key] = start_id
    if rule_en:
        _glossary.RULE_OF_THUMB.setdefault(test_en, rule_en)
    if rule_id:
        _i18n.RULE_OF_THUMB.setdefault("id", {})[key] = rule_id


def make_result(
    *,
    test: str,
    key: str,
    checks: Msg,
    verdict: Msg,
    meaning: Msg,
    next_step: Msg,
    statistic: float | None,
    p_value: float | None,
    alpha: float | None,
    problem: bool | None,
    statistic_name: str = "statistic",
    details: dict[str, Any] | None = None,
    guide: dict[str, str] | None = None,
) -> Result:
    """Build a Result whose four texts exist in English and Indonesian."""
    outcome = "unclear" if problem is None else ("problem" if problem else "ok")
    return Result(
        test=test,
        checks=checks.render("en"),
        statistic=finite(statistic) if statistic is not None else None,
        p_value=finite(p_value) if p_value is not None else None,
        alpha=alpha,
        problem=problem,
        verdict=verdict.render("en"),
        meaning=meaning.render("en"),
        next_step=next_step.render("en"),
        guide=guide,
        details=dict(details or {}),
        statistic_name=statistic_name,
        key=key,
        outcome=outcome,
        params={
            "checks_id": checks.render("id"),
            "verdict_id": verdict.render("id"),
            "meaning_id": meaning.render("id"),
            "next_id": next_step.render("id"),
        },
    )


def coef(
    name: str,
    estimate: float,
    low: float | None,
    high: float | None,
    p: float | None,
    alpha: float,
    sentence: Msg,
    effect: float | None = None,
    effect_name: str = "",
    details: dict[str, Any] | None = None,
) -> tuple[Coefficient, str]:
    """A Coefficient with its evidence sentence added, plus the Indonesian sentence."""
    p = finite(p)
    if p is None:
        ev = M("", "")
        clear = None
    elif p < alpha:
        ev = M(
            " The evidence that it is not zero is clear ({p}).",
            " Bukti bahwa nilainya bukan nol jelas ({p}).",
            p=pp(p),
        )
        clear = True
    else:
        ev = M(
            " The evidence is not clear: zero is still a plausible value ({p}).",
            " Buktinya belum jelas: nol masih nilai yang masuk akal ({p}).",
            p=pp(p),
        )
        clear = False
    full = M("{a}{b}", "{a}{b}", a=sentence, b=ev)
    c = Coefficient(
        name=str(name),
        estimate=float(estimate),
        low=finite(low),
        high=finite(high),
        p_value=p,
        clear=clear,
        sentence=full.render("en"),
        effect=finite(effect) if effect is not None else None,
        effect_name=effect_name,
        details=dict(details or {}),
    )
    return c, full.render("id")


def ci_msg(low: float | None, high: float | None, alpha: float) -> Msg:
    lo, hi = finite(low), finite(high)
    if lo is None or hi is None:
        return M("", "")
    level = int(round((1 - alpha) * 100))
    return M(
        " ({lv}% confidence interval {a} to {b})",
        " (selang kepercayaan {lv}%: {ai} sampai {bi})",
        lv=level,
        a=num(lo),
        b=num(hi),
        ai=num_id(lo),
        bi=num_id(hi),
    )


def report(
    *,
    model: Msg,
    about: Msg,
    reading: Msg,
    fit: list[Msg],
    coefs: list[tuple[Coefficient, str]],
    results: list[Result],
    notes: list[str],
    title: str,
    sections: list[tuple[Msg, list[Msg]]] | None = None,
) -> ModelReport:
    """Assemble a bilingual ModelReport."""
    sections = sections or []
    rep = ModelReport(
        title=title,
        results=results,
        notes=notes,
        model=model.render("en"),
        about=about.render("en"),
        reading=reading.render("en"),
        fit=[f.render("en") for f in fit],
        coefficients=[c for c, _ in coefs],
        sections=[(h.render("en"), [x.render("en") for x in items]) for h, items in sections],
    )
    rep.translations["id"] = {
        "model": model.render("id"),
        "about": about.render("id"),
        "reading": reading.render("id"),
        "fit": [f.render("id") for f in fit],
        "coefficients": [s for _, s in coefs],
        "sections": [(h.render("id"), [x.render("id") for x in items]) for h, items in sections],
    }
    return rep


def run(results: list[Result], notes: list[str], label: str, fn, *args, **kwargs) -> None:
    """Run one check, turning a failure into a note instead of an error."""
    try:
        out = fn(*args, **kwargs)
    except (ValueError, TypeError, ZeroDivisionError, ArithmeticError, np.linalg.LinAlgError) as err:
        notes.append(f"{label} was skipped: {err}")
        return
    except Exception as err:  # noqa: BLE001 - numerical failures inside statsmodels or arch
        notes.append(f"{label} could not run ({type(err).__name__}: {err}).")
        return
    if isinstance(out, Result):
        results.append(out)
    elif out is not None:
        results.extend(out)


class Residuals:
    """Wrap residuals so the older checks read them as a model's errors, not as a raw series."""

    def __init__(self, values) -> None:
        arr = np.asarray(values, dtype=float).ravel()
        self.resid = arr[np.isfinite(arr)]
        self.model = None


def default_lags(n: int, seasonal: int = 0) -> int:
    """Lags for residual checks: 2 seasons for seasonal data, else min(10, n/5) (Hyndman & Athanasopoulos, 2021)."""
    if seasonal and seasonal > 1:
        return max(1, min(2 * seasonal, n // 5))
    return max(1, min(10, n // 5))
