"""Write a check's explanation once, in English and Bahasa Indonesia side by side.

The 0.4.0 model families (categorical, censored, proportions, zeros and
longitudinal outcomes) describe each result with a :class:`Spec`: the test's
name and every sentence, each as an ``(English, Indonesian)`` pair with
``{placeholders}``. :func:`make_result` fills in the English text and registers
the Indonesian text with the translation tables, so ``set_options(language="id")``
and ``result.explain(language="id")`` work with no extra step.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ._result import Result

Pair = tuple[str, str]


class _Safe(dict):
    def __missing__(self, key):
        return "{" + key + "}"


@dataclass
class Spec:
    """Every sentence a check can show, in both languages.

    Attributes
    ----------
    key : str
        Identifies the message set (``Result.key``).
    test : Pair
        The test's name.
    checks : Pair
        What the test looks for.
    outcomes : dict
        For each outcome ("problem", "ok", "unclear" or another word), a dict
        with "verdict", "meaning" and "next_step" pairs.
    assumes : Pair or None
        The starting assumption (null hypothesis), for the "student" level.
    rule : Pair or None
        A rule of thumb, for checks that have no p-value.
    writeup : tuple or None
        ``(symbol, sentence if problem, sentence if not)`` for
        :meth:`Report.write_up`; ``{s}`` is replaced by the numbers.
    """

    key: str
    test: Pair
    checks: Pair
    outcomes: dict[str, dict[str, Pair]]
    assumes: Pair | None = None
    rule: Pair | None = None
    writeup: tuple[str, str, str] | None = None
    registered: bool = field(default=False, repr=False)

    def register(self) -> None:
        """Add the Indonesian text to the package's translation tables (once)."""
        if self.registered:
            return
        from . import _glossary, _i18n, writeup

        _i18n.TEST_NAMES["id"][self.test[0]] = self.test[1]
        entry: dict[str, Any] = {"checks": self.checks[1]}
        for outcome, parts in self.outcomes.items():
            entry[outcome] = {f: pair[1] for f, pair in parts.items()}
        _i18n.CATALOG["id"][self.key] = entry
        if self.assumes is not None:
            _glossary.STARTING_ASSUMPTION.setdefault(self.test[0], self.assumes[0])
            _i18n.STARTING_ASSUMPTION["id"][self.key] = self.assumes[1]
        if self.rule is not None:
            _glossary.RULE_OF_THUMB.setdefault(self.test[0], self.rule[0])
            _i18n.RULE_OF_THUMB["id"][self.key] = self.rule[1]
        if self.writeup is not None:
            writeup._TEMPLATES.setdefault(self.test[0], self.writeup)
        self.registered = True


def make_result(
    spec: Spec,
    outcome: str,
    *,
    params: dict[str, Any],
    statistic: float | None,
    p_value: float | None,
    alpha: float | None,
    problem: bool | None,
    statistic_name: str = "statistic",
    details: dict[str, Any] | None = None,
    test_params: dict[str, Any] | None = None,
) -> Result:
    """Build a :class:`Result` from ``spec`` for ``outcome``, with ``params`` filled in."""
    spec.register()
    values = _Safe(dict(params.items()))
    parts = spec.outcomes[outcome]
    return Result(
        test=spec.test[0].format_map(_Safe(test_params or {})),
        checks=spec.checks[0].format_map(values),
        statistic=statistic,
        p_value=p_value,
        alpha=alpha,
        problem=problem,
        verdict=parts["verdict"][0].format_map(values),
        meaning=parts["meaning"][0].format_map(values),
        next_step=parts["next_step"][0].format_map(values),
        details=details or {},
        statistic_name=statistic_name,
        key=spec.key,
        outcome=outcome,
        params=dict(params),
    )


def _register_report_titles() -> None:
    from . import _i18n

    pattern = (r"^Checks for this model \(n = (\d+)\)$", r"Pemeriksaan untuk model ini (n = \1)")
    table = _i18n._REPORT_TEXT.setdefault("id", [])
    if pattern not in table:
        table.insert(0, pattern)
    pattern2 = (r"^Checks for this model$", "Pemeriksaan untuk model ini")
    if pattern2 not in table:
        table.insert(0, pattern2)


_register_report_titles()


def add_labels(labels: dict[str, str]) -> None:
    """Register Indonesian names for statistics, for example ``{"z": "z"}``."""
    from . import _i18n

    for en, idn in labels.items():
        _i18n.LABELS["id"].setdefault(en, idn)


def pick(pair: Pair, language: str) -> str:
    """The text of ``pair`` in ``language``."""
    return pair[1] if language == "id" else pair[0]
