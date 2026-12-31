"""Results that carry their own English and Bahasa Indonesia text.

Used by the group tests, nonparametric tests and post-hoc tests added in
0.4.0. Each explanation is written once as a :class:`~plainmetrics._advice_core.Msg`
holding both languages, so a test never shows English when the reader chose
Bahasa Indonesia. The class adds three things to :class:`Result`:

- an effect size with its confidence interval on the "Numbers" line,
- an optional table (for example every pair in a post-hoc test),
- marks that fit a comparison: ``[sig]`` for a clear difference or link,
  ``[ns]`` for none, instead of the ``[!!]`` used for problems.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from html import escape
from typing import Any

from . import _config
from ._advice_core import Msg
from ._result import Result, _md_escape, _wrap, format_number, format_p

#: Marks for results that compare groups or look for a link.
FINDING_MARKS = {True: "[sig]", False: "[ns]", None: "[??]"}

_LABELS = {
    "Effect size": ("Effect size", "Ukuran efek"),
    "Table": ("Table", "Tabel"),
    "Clear finding": ("Clear difference or link", "Perbedaan atau hubungan jelas"),
    "No clear finding": ("No clear difference or link", "Tidak ada perbedaan atau hubungan jelas"),
    "Problem found": ("Assumption not met", "Asumsi tidak terpenuhi"),
    "No problem found": ("Assumption met", "Asumsi terpenuhi"),
    "See verdict": ("See verdict", "Lihat kesimpulan"),
}

SIZE_WORDS = {
    "negligible": ("negligible", "sangat kecil"),
    "small": ("small", "kecil"),
    "medium": ("medium", "sedang"),
    "large": ("large", "besar"),
    "very large": ("very large", "sangat besar"),
}


def lab(key: str, language: str) -> str:
    en, id_ = _LABELS.get(key, (key, key))
    return id_ if language == "id" else en


def lang(language: str | None) -> str:
    return _config.check_language(language or _config.language)


def num(x: float | None, digits: int = 3) -> str:
    return format_number(x, digits)


def pp(p: float | None) -> str:
    """The p-value in a sentence, the same in both languages."""
    text = format_p(p)
    return f"p {text}" if text.startswith("<") else f"p = {text}"


@dataclass
class EffectSize:
    """An effect size with its confidence interval and a plain size word."""

    name: str
    value: float
    ci: tuple[float, float] | None = None
    conf_level: float = 0.95
    size: str | None = None
    name_id: str = ""

    def render(self, language: str = "en") -> str:
        name = self.name_id if (language == "id" and self.name_id) else self.name
        out = f"{name} = {num(self.value)}"
        if self.ci is not None and all(c is not None and math.isfinite(c) for c in self.ci):
            c = int(round(self.conf_level * 100))
            lo, hi = num(self.ci[0]), num(self.ci[1])
            out += f" (SK {c}% {lo} sampai {hi})" if language == "id" else f" ({c}% CI {lo} to {hi})"
        if self.size:
            en, id_ = SIZE_WORDS[self.size]
            out += f", {id_ if language == 'id' else en}"
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value": self.value,
            "ci": None if self.ci is None else (float(self.ci[0]), float(self.ci[1])),
            "conf_level": self.conf_level,
            "size": self.size,
        }


def size_word(value: float, cuts: tuple[float, float, float], labels=("small", "medium", "large")) -> str:
    """Name an effect size by the usual cut-offs (absolute value)."""
    v = abs(value)
    if v < cuts[0]:
        return "negligible"
    if v < cuts[1]:
        return labels[0]
    if v < cuts[2]:
        return labels[1]
    return labels[2]


@dataclass
class TestResult(Result):
    """A :class:`Result` with English and Bahasa Indonesia text built in.

    Extra attributes
    ----------------
    effect : EffectSize or None
        The main effect size, shown on the "Numbers" line.
    effects : list of EffectSize
        Further effect sizes (for example eta squared and omega squared).
    table : pandas.DataFrame or None
        A table of numbers, for example one row per pair of groups.
    kind : {"finding", "assumption"}
        "finding" for a comparison or a link (marks [sig] / [ns]);
        "assumption" for an assumption check (marks [!!] / [ok]).
    """

    msgs: dict[str, Msg] = field(default_factory=dict, repr=False)
    name_id: str = ""
    effect: EffectSize | None = None
    effects: list[EffectSize] = field(default_factory=list)
    table: Any = None
    kind: str = "finding"
    stat_label_id: str = ""

    def __post_init__(self):
        super().__post_init__()
        # Keep the English text in the plain fields too, so to_dict() and older
        # code see the same words.
        for part in ("checks", "verdict", "meaning", "next_step"):
            if part in self.msgs:
                setattr(self, part, self.msgs[part].render("en"))

    # -- text -------------------------------------------------------------------------------
    def text(self, field: str, language: str | None = None) -> str:
        language = lang(language)
        msg = self.msgs.get(field)
        if msg is not None:
            return msg.render(language)
        return super().text(field, language)

    def name(self, language: str | None = None) -> str:
        if lang(language) == "id" and self.name_id:
            return self.name_id
        return self.test

    @property
    def mark(self) -> str:
        if self.kind == "finding":
            return FINDING_MARKS[self.problem]
        return super().mark

    @property
    def significant(self) -> bool | None:
        """True when the test found a clear difference or link (p below alpha)."""
        return self.problem if self.kind == "finding" else None

    def numbers_line(self, language: str | None = None) -> str:
        language = lang(language)
        parts = []
        if self.statistic is not None:
            name = self.stat_label_id if (language == "id" and self.stat_label_id) else self.statistic_name
            parts.append(f"{name} = {num(self.statistic)}")
        if self.p_value is not None:
            text = format_p(self.p_value)
            parts.append(f"p-value {text}" if text.startswith("<") else f"p-value = {text}")
        if self.alpha is not None:
            parts.append(f"alpha = {num(self.alpha, 2)}")
        if self.effect is not None:
            parts.append(self.effect.render(language))
        return ", ".join(parts)

    def _rows(self, level: str | None = None, language: str | None = None):
        from ._i18n import label

        level = _config.check_level(level or _config.level)
        language = lang(language)
        rows = []
        if level != "researcher":
            rows.append(("Checks", self.text("checks", language)))
        rows.append(("Numbers", self.numbers_line(language)))
        if self.effects and level != "researcher":
            rows.append(
                (lab("Effect size", language), "; ".join(e.render(language) for e in self.effects))
            )
        rows.append(("Verdict", self.text("verdict", language)))
        if level == "student":
            hint = self._how_to_read(language)
            if hint:
                rows.append(("How to read it", hint))
        if level != "researcher":
            rows.append(("What it means", self.text("meaning", language)))
        rows.append(("Next step", self.text("next_step", language)))
        if self.guide and _config.show_guide_links and level != "researcher":
            rows.append(("Longer guide", f"{self.guide['title']}: {self.guide['url']}"))
        return [(label(lb, language), text) for lb, text in rows]

    def _how_to_read(self, language: str) -> str | None:
        null = self.msgs.get("null")
        if null is None:
            return None
        start = null.render(language)
        if self.p_value is None or self.alpha is None:
            return None
        a = f"{self.alpha:g}"
        if language == "id":
            return (
                f"Uji ini berangkat dari anggapan bahwa {start}. p-value di bawah {a} berarti data seperti "
                "milik Anda jarang muncul jika anggapan itu benar, sehingga anggapan itu ditolak. p-value yang "
                "lebih besar berarti data tidak memberi cukup bukti untuk menolaknya, dan itu tidak sama dengan "
                "membuktikannya."
            )
        return (
            f"The test starts by assuming {start}. A p-value below {a} means data like yours would be "
            "rare if that were true, so the assumption is rejected. A larger p-value means the data do "
            "not give enough evidence against it, which is not the same as proving it."
        )

    # -- output -----------------------------------------------------------------------------
    def table_text(self) -> str:
        """The table as aligned text, or an empty string."""
        if self.table is None or len(self.table) == 0:
            return ""
        df = self.table.copy()
        for col in df.columns:
            if df[col].dtype.kind == "f":
                if "p" in col.split("_") or col in ("p", "p_adj", "p_value", "p_raw"):
                    df[col] = [format_p(v) for v in df[col]]
                else:
                    df[col] = [num(v) for v in df[col]]
        return df.to_string(index=False)

    def explain(self, level: str | None = None, language: str | None = None) -> str:
        lines = [f"{self.mark} {self.name(language)}"]
        for lb, text in self._rows(level, language):
            lines.append(_wrap(lb, text))
        table = self.table_text()
        if table:
            lines.append(f"{lab('Table', lang(language))}:")
            lines += ["  " + row for row in table.splitlines()]
        return "\n".join(lines)

    def to_markdown(self, level: str | None = None, language: str | None = None) -> str:
        out = super().to_markdown(level, language)
        if self.table is not None and len(self.table):
            df = self.table
            head = "| " + " | ".join(_md_escape(str(c)) for c in df.columns) + " |"
            sep = "| " + " | ".join("---" for _ in df.columns) + " |"
            rows = []
            for _, row in df.iterrows():
                cells = []
                for c in df.columns:
                    v = row[c]
                    cells.append(_md_escape(num(v) if isinstance(v, float) else str(v)))
                rows.append("| " + " | ".join(cells) + " |")
            out += "\n\n" + "\n".join([head, sep, *rows])
        return out

    def _repr_html_(self) -> str:
        language = lang(None)
        colour = {True: "#1d4ed8", False: "#4b5563", None: "#4b5563"}[self.problem]
        if self.kind == "finding":
            word = {True: "Clear finding", False: "No clear finding", None: "See verdict"}[self.problem]
        else:
            colour = {True: "#b45309", False: "#047857", None: "#4b5563"}[self.problem]
            word = {True: "Problem found", False: "No problem found", None: "See verdict"}[self.problem]
        body = "".join(
            f"<tr><th style='text-align:left;vertical-align:top;padding:2px 8px 2px 0'>{escape(lb)}</th>"
            f"<td style='text-align:left;padding:2px 0'>{escape(text)}</td></tr>"
            for lb, text in self._rows()
        )
        table = ""
        if self.table is not None and len(self.table):
            table = self.table.to_html(index=False, float_format=lambda v: num(v), border=0)
        return (
            f"<div style='border-left:4px solid {colour};padding:4px 10px;margin:6px 0'>"
            f"<div><strong>{escape(self.name(language))}</strong> "
            f"<span style='color:{colour}'>{escape(lab(word, language))}</span></div>"
            f"<table style='border:none;margin-top:4px'>{body}</table>{table}</div>"
        )

    def to_dict(self) -> dict[str, Any]:
        out = super().to_dict()
        out["effect"] = None if self.effect is None else self.effect.to_dict()
        out["effects"] = [e.to_dict() for e in self.effects]
        out["kind"] = self.kind
        if self.table is not None:
            out["table"] = self.table.to_dict(orient="records")
        out["details"] = {k: v for k, v in out["details"].items() if k != "table"}
        return out


def make(
    *,
    test: str,
    test_id: str,
    key: str,
    statistic: float | None,
    p_value: float | None,
    alpha: float | None,
    significant: bool | None,
    checks: Msg,
    verdict: Msg,
    meaning: Msg,
    next_step: Msg,
    null: Msg | None = None,
    statistic_name: str = "statistic",
    statistic_name_id: str = "",
    effect: EffectSize | None = None,
    effects: list[EffectSize] | None = None,
    table: Any = None,
    details: dict[str, Any] | None = None,
    kind: str = "finding",
    guide: dict[str, str] | None = None,
) -> TestResult:
    """Build a :class:`TestResult` from two-language messages."""
    msgs = {"checks": checks, "verdict": verdict, "meaning": meaning, "next_step": next_step}
    if null is not None:
        msgs["null"] = null
    return TestResult(
        test=test,
        checks="",
        statistic=statistic,
        p_value=p_value,
        alpha=alpha,
        problem=significant,
        verdict="",
        meaning="",
        next_step="",
        guide=guide,
        details=dict(details or {}),
        statistic_name=statistic_name,
        key=key,
        outcome=("problem" if significant else "ok") if significant is not None else "unclear",
        msgs=msgs,
        name_id=test_id,
        effect=effect,
        effects=list(effects or []),
        table=table,
        kind=kind,
        stat_label_id=statistic_name_id,
    )


M = Msg
