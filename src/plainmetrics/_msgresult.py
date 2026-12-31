"""A :class:`Result` whose text is written in English and Bahasa Indonesia side by side.

The tests added from 0.4.0 on (reliability, mediation, moderation, context
advice, dummies and power) write every sentence as a :class:`Msg` pair, so a
translation can never fall behind the English text.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from . import _config
from ._advice_core import Msg
from ._result import Result

__all__ = ["MsgResult", "make_result", "M"]


def M(en: str, id: str, **params: Any) -> Msg:  # noqa: A002, N802 - short name used across modules
    """Shorthand for a two-language message."""
    return Msg(en, id, **params)


@dataclass
class MsgResult(Result):
    """A :class:`Result` with its text in both languages.

    ``msgs`` maps "name", "checks", "verdict", "meaning" and "next_step" to
    :class:`Msg` objects. The plain string fields hold the English text, so
    code that reads ``result.verdict`` keeps working.
    """

    msgs: dict[str, Msg] = field(default_factory=dict)
    #: A mark that replaces [ok]/[!!]/[??], for findings that are not checks (for example "[->]" for an effect).
    mark_text: str = ""

    @property
    def mark(self) -> str:
        return self.mark_text or super().mark

    def text(self, field: str, language: str | None = None) -> str:  # noqa: A002 - same name as the parent
        language = _config.check_language(language or _config.language)
        msg = self.msgs.get(field)
        if msg is not None:
            return msg.render(language)
        return super().text(field, language)

    def name(self, language: str | None = None) -> str:
        language = _config.check_language(language or _config.language)
        msg = self.msgs.get("name")
        if msg is not None:
            return msg.render(language)
        return super().name(language)


def make_result(
    *,
    key: str,
    name: Msg,
    checks: Msg,
    verdict: Msg,
    meaning: Msg,
    next_step: Msg,
    statistic: float | None,
    problem: bool | None,
    p_value: float | None = None,
    alpha: float | None = None,
    statistic_name: str = "statistic",
    outcome: str = "",
    details: dict[str, Any] | None = None,
    mark_text: str = "",
) -> MsgResult:
    """Build a :class:`MsgResult`; the string fields are filled with the English text."""
    msgs = {"name": name, "checks": checks, "verdict": verdict, "meaning": meaning, "next_step": next_step}
    return MsgResult(
        test=name.render("en"),
        checks=checks.render("en"),
        statistic=statistic,
        p_value=p_value,
        alpha=alpha,
        problem=problem,
        verdict=verdict.render("en"),
        meaning=meaning.render("en"),
        next_step=next_step.render("en"),
        details=dict(details or {}),
        statistic_name=statistic_name,
        key=key,
        outcome=outcome,
        msgs=msgs,
        mark_text=mark_text,
    )
