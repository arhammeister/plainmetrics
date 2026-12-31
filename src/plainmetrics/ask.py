"""Ask a research question in plain words: ``pm.ask(data, "does price affect loyalty?")`` (added in 0.4.0).

:func:`ask` reads the question, finds the column names in it, works out
which column is the outcome (Y), which are the predictors (X), and whether
you asked about a mediator, a moderator or a group comparison. Then it runs
:func:`plainmetrics.analyze` and says what it understood, so you can check.

It never guesses quietly. If a word fits two columns, if it cannot tell the
outcome from the predictors, or if no column is named, it runs nothing and
lists the choices, each as a line of code to copy.

It works by simple word rules, in English and Bahasa Indonesia. Nothing is
sent over the internet and the question is never run as code.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd

from .easy import Analysis, DataProblem, Text, _t, analyze

#: Longest question that :func:`ask` reads, in characters.
MAX_QUESTION = 500

# Words that tie the columns together. Each phrase is matched as whole words, longest first.
_CUES: dict[str, tuple[str, ...]] = {
    # "price affects loyalty": the outcome comes after these words.
    "active": (
        "affect",
        "affects",
        "influence",
        "influences",
        "impact",
        "impacts",
        "predict",
        "predicts",
        "explain",
        "explains",
        "drive",
        "drives",
        "determine",
        "determines",
        "increase",
        "increases",
        "decrease",
        "decreases",
        "reduce",
        "reduces",
        "improve",
        "improves",
        "lead to",
        "leads to",
        "cause",
        "causes",
        "on",
        "terhadap",
        "memengaruhi",
        "mempengaruhi",
        "berpengaruh pada",
        "berdampak pada",
        "menjelaskan",
        "memprediksi",
        "meningkatkan",
        "menurunkan",
        "menentukan",
    ),
    # "loyalty is affected by price": the outcome comes before these words.
    "passive": (
        "affected by",
        "influenced by",
        "explained by",
        "predicted by",
        "driven by",
        "determined by",
        "dipengaruhi oleh",
        "dipengaruhi",
        "dijelaskan oleh",
        "ditentukan oleh",
    ),
    "mediator_after": (
        "through",
        "via",
        "mediated by",
        "melalui",
        "lewat",
        "dimediasi oleh",
        "dimediasi",
    ),
    "mediator_before": ("mediate", "mediates", "mediating", "memediasi"),
    "moderator_after": (
        "moderated by",
        "depends on",
        "depend on",
        "depending on",
        "dimoderasi oleh",
        "dimoderasi",
        "tergantung pada",
        "tergantung",
        "bergantung pada",
    ),
    "moderator_before": ("moderate", "moderates", "moderating", "memoderasi"),
    "group": (
        "by",
        "across",
        "between",
        "among",
        "based on",
        "according to",
        "berdasarkan",
        "menurut",
        "antara",
        "antar",
    ),
    # Phrases that hold a linking word but link nothing ("on average" is not "the effect on").
    "filler": ("on average", "rata rata"),
    "compare": (
        "differ",
        "differs",
        "different",
        "difference",
        "differences",
        "compare",
        "berbeda",
        "beda",
        "perbedaan",
        "bandingkan",
        "membandingkan",
    ),
    "relation": (
        "relationship",
        "relation",
        "related",
        "correlation",
        "correlated",
        "link",
        "association",
        "hubungan",
        "berhubungan",
        "korelasi",
        "berkorelasi",
    ),
}

# Words that never count as part of a column name when a question word is matched to one word of a name.
_STOP = {word for phrases in _CUES.values() for phrase in phrases for word in phrase.split()} | {
    "the",
    "a",
    "an",
    "and",
    "or",
    "of",
    "in",
    "is",
    "are",
    "do",
    "does",
    "what",
    "which",
    "how",
    "to",
    "for",
    "with",
    "yang",
    "dan",
    "atau",
    "apakah",
    "apa",
    "di",
    "ke",
    "dari",
    "untuk",
    "dengan",
    "pengaruh",
    "effect",
    "effects",
    "score",
    "level",
    "total",
    "value",
    "skor",
    "nilai",
}


@dataclass
class _Mention:
    column: str
    start: int
    end: int


def _normal(text: str) -> str:
    """Lower case, with everything but letters, digits and spaces turned into spaces."""
    return " " + re.sub(r"[^0-9a-z]+", " ", text.lower()).strip() + " "


def _find(phrase: str, text: str) -> list[tuple[int, int]]:
    pattern = r"(?<= )" + re.escape(phrase) + r"(?= )"
    return [(m.start(), m.end()) for m in re.finditer(pattern, text)]


def _cues(text: str) -> list[tuple[str, int, int]]:
    """Every cue phrase in ``text`` as (kind, start, end), longest first, without overlaps."""
    found: list[tuple[str, int, int]] = []
    taken: list[tuple[int, int]] = []
    phrases = sorted(((p, k) for k, ps in _CUES.items() for p in ps), key=lambda pk: -len(pk[0]))
    for phrase, kind in phrases:
        for start, end in _find(phrase, text):
            if all(end <= a or start >= b for a, b in taken):
                found.append((kind, start, end))
                taken.append((start, end))
    return sorted(found, key=lambda c: c[1])


def _variants(word: str) -> set[str]:
    out = {word}
    for tail in ("nya", "s"):
        if word.endswith(tail) and len(word) - len(tail) >= 3:
            out.add(word[: -len(tail)])
    return out


def _mentions(
    text: str, columns: Sequence[str], blocked: list[tuple[int, int]]
) -> tuple[list[_Mention], dict[str, list[str]]]:
    """The columns named in ``text`` and the words that fit more than one column."""
    mentions: list[_Mention] = []
    taken = list(blocked)

    def free(start: int, end: int) -> bool:
        return all(end <= a or start >= b for a, b in taken)

    # 1. Whole names, written with spaces or underscores, longest first.
    aliases = sorted(
        {(_normal(c).strip(), c) for c in columns if _normal(c).strip()}, key=lambda ac: -len(ac[0])
    )
    for alias, column in aliases:
        for start, end in _find(alias, text):
            if free(start, end):
                mentions.append(_Mention(column, start, end))
                taken.append((start, end))
    # 2. One word of a longer name ("loyalty" for "customer_loyalty"), only when it fits one column.
    parts: dict[str, set[str]] = {}
    for column in columns:
        for part in _normal(column).split():
            if len(part) >= 3 and part not in _STOP:
                parts.setdefault(part, set()).add(column)
    unclear: dict[str, list[str]] = {}
    for m in re.finditer(r"[0-9a-z]+", text):
        if not free(m.start(), m.end()) or m.group() in _STOP:
            continue
        fits: set[str] = set()
        for variant in _variants(m.group()):
            fits |= parts.get(variant, set())
        if len(fits) == 1:
            mentions.append(_Mention(fits.pop(), m.start(), m.end()))
        elif len(fits) > 1:
            unclear[m.group()] = sorted(fits)
    return sorted(mentions, key=lambda x: x.start), unclear


@dataclass
class _Roles:
    y: str | None
    xs: list[str]
    mediators: list[str]
    moderators: list[str]
    group: str | None
    relation: bool


def _roles(text: str, mentions: list[_Mention], cues: list[tuple[str, int, int]]) -> _Roles:
    kinds = {k for k, _, _ in cues}
    used: set[int] = set()

    def after(pos: int) -> int | None:
        for i, m in enumerate(mentions):
            if i not in used and m.start >= pos:
                return i
        return None

    def before(pos: int) -> int | None:
        for i in range(len(mentions) - 1, -1, -1):
            if i not in used and mentions[i].end <= pos:
                return i
        return None

    def take(i: int | None) -> str | None:
        if i is None:
            return None
        used.add(i)
        return mentions[i].column

    mediators: list[str] = []
    moderators: list[str] = []
    group = None
    y = None
    for kind, start, end in cues:
        if kind == "mediator_after":
            mediators += [c for c in [take(after(end))] if c]
        elif kind == "mediator_before":
            mediators += [c for c in [take(before(start))] if c]
        elif kind == "moderator_after":
            moderators += [c for c in [take(after(end))] if c]
        elif kind == "moderator_before":
            moderators += [c for c in [take(before(start))] if c]
    if "compare" in kinds:
        for kind, _start, end in cues:
            if kind == "group" and group is None:
                group = take(after(end))
    for kind, start, end in cues:
        if y is not None:
            break
        if kind == "passive":
            y = take(before(start))
        elif kind == "active":
            y = take(after(end))
    rest = [m.column for i, m in enumerate(mentions) if i not in used]
    if y is None and group is not None and len(set(rest)) == 1:
        y = rest[0]
    xs: list[str] = []
    for column in rest:
        if column != y and column not in xs and column not in mediators + moderators and column != group:
            xs.append(column)
    return _Roles(y, xs, mediators, moderators, group, "relation" in kinds)


def _call(roles: _Roles) -> str:
    def names(values: list[str]) -> str:
        return repr(values[0]) if len(values) == 1 else repr(values)

    parts = [f"data, y={roles.y!r}"]
    if roles.group:
        parts.append(f"group={roles.group!r}")
    if roles.xs:
        parts.append(f"x={names(roles.xs)}")
    if roles.mediators:
        parts.append(f"mediator={names(roles.mediators)}")
    if roles.moderators:
        parts.append(f"moderator={names(roles.moderators)}")
    return "pm.analyze(" + ", ".join(parts) + ")"


def _understood(roles: _Roles) -> str:
    en = [f"outcome (Y) = {roles.y}"]
    idn = [f"variabel terikat (Y) = {roles.y}"]
    if roles.xs:
        en.append("predictor (X) = " + ", ".join(roles.xs))
        idn.append("prediktor (X) = " + ", ".join(roles.xs))
    if roles.group:
        en.append(f"groups = {roles.group}")
        idn.append(f"kelompok = {roles.group}")
    if roles.mediators:
        en.append("mediator = " + ", ".join(roles.mediators))
        idn.append("mediator = " + ", ".join(roles.mediators))
    if roles.moderators:
        en.append("moderator = " + ", ".join(roles.moderators))
        idn.append("moderator = " + ", ".join(roles.moderators))
    return _t("; ".join(en) + ".", "; ".join(idn) + ".")


def _not_run(question: str, why: str, options: list[str], columns: Sequence[str]) -> Analysis:
    shown = ", ".join(columns[:30]) + (" ..." if len(columns) > 30 else "")
    if options:
        listing = _t("Run the one you mean:", "Jalankan yang Anda maksud:")
        listing += "\n" + "\n".join(f"  {o}" for o in options)
    else:
        listing = _t(
            "Ask again and name the columns, for example:\n"
            '  pm.ask(data, "does price affect loyalty?")\n'
            '  pm.ask(data, "does loyalty differ by gender?")\n'
            '  pm.ask(data, "does price affect loyalty through trust?")',
            "Tanyakan lagi dengan menyebut nama kolomnya, misalnya:\n"
            '  pm.ask(data, "apakah harga memengaruhi loyalitas?")\n'
            '  pm.ask(data, "apakah loyalitas berbeda menurut gender?")\n'
            '  pm.ask(data, "apakah harga memengaruhi loyalitas melalui kepercayaan?")',
        )
    report = Text(
        _in_en(listing) + f"\n\nThe columns in your data: {shown}.",
        _in_id(listing) + f"\n\nKolom dalam data Anda: {shown}.",
    )
    return Analysis(
        method=_t("Not run yet: one more detail needed", "Belum dijalankan: perlu satu keterangan lagi"),
        why=why,
        notes=[],
        report=report,
        title=_t(f"Your question: {question}", f"Pertanyaan Anda: {question}"),
        question=question,
        options=options,
    )


def _in_en(text: str) -> str:
    return text.en if isinstance(text, Text) else text


def _in_id(text: str) -> str:
    return text.idn if isinstance(text, Text) else text


def _spare_words(text: str, mentions: list[_Mention], cues: list[tuple[str, int, int]]) -> list[str]:
    """Words of the question that are neither a column, a cue nor a common word (to show the student)."""
    spans = [(m.start, m.end) for m in mentions] + [(a, b) for _, a, b in cues]
    out = []
    for m in re.finditer(r"[0-9a-z]+", text):
        inside = any(a <= m.start() and m.end() <= b for a, b in spans)
        if not inside and m.group() not in _STOP and len(m.group()) >= 3 and m.group() not in out:
            out.append(m.group())
    return out[:5]


def ask(data: pd.DataFrame, question: str, *, alpha: float = 0.05) -> Analysis:
    """Answer a research question written in plain words, in English or Bahasa Indonesia.

    Name your columns in the question, the way you would say them. ``ask`` works out the outcome
    (Y), the predictors (X) and any mediator, moderator or groups, shows what it understood, and
    runs :func:`plainmetrics.analyze`. When it is not sure, it runs nothing and lists the choices.

    Parameters
    ----------
    data : pandas.DataFrame
        Your table, for example from :func:`plainmetrics.load`.
    question : str
        For example ``"does price affect loyalty?"``, ``"does trust mediate the effect of price on
        loyalty?"``, ``"does loyalty differ by gender?"`` or ``"apakah harga memengaruhi loyalitas
        melalui kepercayaan?"``. Words joined by spaces match names joined by ``_``
        (``"customer loyalty"`` finds ``customer_loyalty``).
    alpha : float, default 0.05
        The significance level.

    Returns
    -------
    Analysis
        The same result as :func:`plainmetrics.analyze`, with ``.understood`` (how the question
        was read) and ``.question``. If nothing was run, ``.options`` lists the calls to choose from.

    Raises
    ------
    DataProblem
        If ``data`` is not a table or the question is empty or too long.

    Examples
    --------
    >>> import plainmetrics as pm
    >>> data = pm.load("sample", show=False)
    >>> result = pm.ask(data, "does income affect card spending?")
    >>> result.understood
    'outcome (Y) = card_spending; predictor (X) = income.'
    """
    if not isinstance(data, pd.DataFrame):
        raise DataProblem(
            _t(
                "The first thing inside pm.ask() must be your table. Read it first: data = pm.load('file.xlsx').",
                "Isian pertama pm.ask() harus tabel Anda. Baca dulu: data = pm.load('file.xlsx').",
            )
        )
    if not isinstance(question, str) or not question.strip():
        raise DataProblem(
            _t(
                'Write your question in quotes, for example pm.ask(data, "does price affect loyalty?").',
                'Tulis pertanyaan Anda dalam tanda kutip, misalnya pm.ask(data, "apakah harga memengaruhi loyalitas?").',
            )
        )
    if len(question) > MAX_QUESTION:
        raise DataProblem(
            _t(
                f"The question is longer than {MAX_QUESTION} characters. Ask one short question at a time.",
                f"Pertanyaannya lebih dari {MAX_QUESTION} karakter. Ajukan satu pertanyaan singkat setiap kali.",
            )
        )
    question = " ".join(question.split())
    columns = [str(c) for c in data.columns]
    text = _normal(question)
    cues = _cues(text)
    mentions, unclear = _mentions(text, columns, [(a, b) for _, a, b in cues])
    if unclear:
        word, fits = next(iter(unclear.items()))
        options = [
            "pm.ask(data, " + repr(re.sub(rf"\b{re.escape(word)}\b", f, question, count=1, flags=re.I)) + ")"
            for f in fits
        ]
        return _not_run(
            question,
            _t(
                f"The word {word!r} fits more than one column: {', '.join(fits)}. Which one do you mean?",
                f"Kata {word!r} cocok dengan lebih dari satu kolom: {', '.join(fits)}. Yang mana maksud Anda?",
            ),
            options,
            columns,
        )
    if not mentions:
        return _not_run(
            question,
            _t(
                "I could not find any of your column names in the question.",
                "Saya tidak menemukan nama kolom Anda di dalam pertanyaan.",
            ),
            [],
            columns,
        )
    roles = _roles(text, mentions, cues)
    named = list(dict.fromkeys(m.column for m in mentions))
    if roles.y is None:
        if len(named) == 2:
            a, b = named
            options = [f"pm.analyze(data, y={b!r}, x={a!r})", f"pm.analyze(data, y={a!r}, x={b!r})"]
            why = _t(
                f"You named {a} and {b}, but not which one is the outcome (Y): the one you want to explain.",
                f"Anda menyebut {a} dan {b}, tetapi belum jelas mana variabel terikatnya (Y): yang ingin dijelaskan.",
            )
        else:
            options = [
                f"pm.analyze(data, y={c!r}, x={[n for n in named if n != c]!r})"
                for c in named
                if len(named) > 1
            ]
            why = _t(
                "I could not tell which column is the outcome (Y). Say it with words like "
                '"does price affect loyalty" or "the effect of price on loyalty".',
                "Saya tidak bisa menentukan kolom mana yang menjadi variabel terikat (Y). Sebutkan dengan kata "
                'seperti "apakah harga memengaruhi loyalitas" atau "pengaruh harga terhadap loyalitas".',
            )
        spare = _spare_words(text, mentions, cues)
        if spare:
            why += _t(
                f" Words that match no column: {', '.join(spare)}.",
                f" Kata yang tidak cocok dengan kolom mana pun: {', '.join(spare)}.",
            )
        return _not_run(question, why, options, columns)
    if not (roles.xs or roles.group):
        others = [c for c in columns if c != roles.y][:5]
        options = [f"pm.analyze(data, y={roles.y!r}, x={others!r})"] if others else []
        return _not_run(
            question,
            _t(
                f"I found the outcome, {roles.y}, but no predictor. Name what you think explains it.",
                f"Saya menemukan variabel terikatnya, {roles.y}, tetapi belum ada prediktor. Sebutkan apa yang "
                "menurut Anda menjelaskannya.",
            ),
            options,
            columns,
        )
    result = analyze(
        data,
        y=roles.y,
        x=roles.xs or None,
        group=roles.group,
        mediator=roles.mediators or None,
        moderator=roles.moderators or None,
        alpha=alpha,
    )
    result.understood = _understood(roles)
    result.question = question
    result.code = _call(roles)
    return result
