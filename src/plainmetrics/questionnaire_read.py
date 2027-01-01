"""From a questionnaire or its answers to the methods that fit: :func:`read_questionnaire` (added in 0.5.0).

Give it the answers (a Google Forms export, an Excel or CSV file, or a table)
or the questionnaire itself as a Word file. It works out what each question
is (agree-disagree scale, yes/no, categories, numbers, ranking, tick-all,
open text, time stamps, personal data), groups the scale statements into
constructs, and lists the methods that fit, what each still needs, and the
plainmetrics code to run.

>>> import plainmetrics as pm
>>> plan = pm.questionnaire("regression", "price, trust, loyalty")
>>> reading = pm.read_questionnaire(plan.practice_data(120))
>>> sorted(reading.constructs)
['loyalty', 'price', 'trust']

Words on the answer scale are turned into numbers ("Sangat setuju" is 5),
so the answers are ready to analyse in ``reading.data``.

Safety: files are only read from the listed formats and size, never run as
code. A Word file is a zip archive: its parts are counted and measured before
anything is unpacked, so a "zip bomb" is refused, and its XML is read without
resolving entities. Names that reach generated code are plain identifiers.
"""

from __future__ import annotations

import io
import re
import warnings
import zipfile
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .easy import DataProblem, _check_suffix, _file_bytes, _read_bytes, _t, _to_number
from .questionnaire import (
    QuestionnairePlan,
    _identifier,
    _lang,
    _norm,
    _pick,
    inverse_square_root,
    render_html,
    render_markdown,
    render_text,
)

Pair = tuple[str, str]

__all__ = ["QuestionnaireReading", "ReadOption", "read_questionnaire"]

#: Largest total size of the unpacked parts of a Word file, in megabytes.
MAX_UNPACKED_MB = 200
#: Most parts a Word file may hold.
MAX_PARTS = 2000

_SAFE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[A-Za-z]{2,}$")
_GRID = re.compile(r"^(?P<stem>.+?)\s*\[(?P<item>[^\]]+)\]\s*$")
_CODE = re.compile(r"^(?P<stem>[a-z][a-z0-9_]{0,40}?)_?(?P<num>\d{1,3})(?P<rev>_r|_rev|r)?$")
_LEADING_NUMBER = re.compile(r"^\s*(\d{1,2})\s*(?:[-.:=)(]|$)")
_GENERIC_STEMS = {
    "q",
    "p",
    "item",
    "items",
    "no",
    "question",
    "pertanyaan",
    "soal",
    "butir",
    "x",
    "y",
    "v",
    "var",
    "k",
    "s",
}

# Answer-scale words, by position on a 5-point scale and on a 7-point scale.
_FIVE: dict[str, int] = {
    "strongly disagree": 1,
    "sangat tidak setuju": 1,
    "sts": 1,
    "disagree": 2,
    "tidak setuju": 2,
    "ts": 2,
    "neutral": 3,
    "neither agree nor disagree": 3,
    "undecided": 3,
    "netral": 3,
    "ragu ragu": 3,
    "ragu": 3,
    "rr": 3,
    "n": 3,
    "kurang setuju": 3,
    "ks": 3,
    "cukup setuju": 3,
    "cs": 3,
    "agree": 4,
    "setuju": 4,
    "s": 4,
    "strongly agree": 5,
    "sangat setuju": 5,
    "ss": 5,
    "very dissatisfied": 1,
    "sangat tidak puas": 1,
    "dissatisfied": 2,
    "tidak puas": 2,
    "neither satisfied nor dissatisfied": 3,
    "cukup puas": 3,
    "biasa saja": 3,
    "satisfied": 4,
    "puas": 4,
    "very satisfied": 5,
    "sangat puas": 5,
    "never": 1,
    "tidak pernah": 1,
    "rarely": 2,
    "jarang": 2,
    "sometimes": 3,
    "kadang kadang": 3,
    "kadang": 3,
    "often": 4,
    "sering": 4,
    "always": 5,
    "selalu": 5,
}
_SEVEN: dict[str, int] = {
    "strongly disagree": 1,
    "sangat tidak setuju": 1,
    "disagree": 2,
    "tidak setuju": 2,
    "somewhat disagree": 3,
    "slightly disagree": 3,
    "agak tidak setuju": 3,
    "neutral": 4,
    "neither agree nor disagree": 4,
    "netral": 4,
    "somewhat agree": 5,
    "slightly agree": 5,
    "agak setuju": 5,
    "agree": 6,
    "setuju": 6,
    "strongly agree": 7,
    "sangat setuju": 7,
}
_SEVEN_ONLY = {
    "somewhat disagree",
    "slightly disagree",
    "agak tidak setuju",
    "somewhat agree",
    "slightly agree",
    "agak setuju",
}
_YES = {"yes", "ya", "y", "true", "benar", "pernah", "sudah", "iya"}
_NO = {"no", "tidak", "t", "false", "salah", "belum", "belum pernah", "tidak pernah", "bukan"}

KINDS: dict[str, Pair] = {
    "likert": ("agree-disagree scale", "skala setuju-tidak setuju"),
    "yes_no": ("yes/no (two answers)", "ya/tidak (dua jawaban)"),
    "category": ("categories", "kategori"),
    "number": ("number", "angka"),
    "ranking": ("ranking", "peringkat"),
    "multi_select": ("tick all that apply", "centang semua yang sesuai"),
    "open_text": ("open answer (text)", "jawaban terbuka (teks)"),
    "timestamp": ("time stamp", "cap waktu"),
    "id": ("respondent number", "nomor responden"),
    "personal": ("personal data", "data pribadi"),
    "empty": ("empty", "kosong"),
}


def _words(text: object) -> str:
    return _norm(str(text))


# ---------------------------------------------------------------------------------------------------
# What kind of question is each column?
# ---------------------------------------------------------------------------------------------------


@dataclass
class _Column:
    header: str
    name: str
    kind: str
    detail: Pair
    values: pd.Series
    stem: str | None = None
    statement: str = ""
    reverse: bool = False


def _yes_number(word: str) -> float:
    return 1.0 if word in _YES else 0.0


def _dates(text: pd.Series) -> pd.Series:
    """Text read as dates where it can be (any common format); the rest become NaT."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return pd.to_datetime(text, errors="coerce", format="mixed", dayfirst=True)
        except (TypeError, ValueError):  # pragma: no cover - pandas before 2.0 has no format="mixed"
            return pd.to_datetime(text, errors="coerce", dayfirst=True)


def _likert_map(values: pd.Series) -> tuple[pd.Series | None, int]:
    """Words on an answer scale as numbers, or None when they are not scale words."""
    text = values.dropna().astype(str)
    if text.empty:
        return None, 0
    lead = text.str.extract(_LEADING_NUMBER, expand=False)
    if lead.notna().mean() >= 0.9:
        nums = pd.to_numeric(values.astype(str).str.extract(_LEADING_NUMBER, expand=False), errors="coerce")
        top = int(nums.max()) if nums.notna().any() else 0
        return nums.where(values.notna()), top
    norm = text.map(_words)
    seven = bool(set(norm) & _SEVEN_ONLY)
    table = _SEVEN if seven else _FIVE
    mapped = norm.map(table)
    if mapped.notna().mean() < 0.9 or norm.nunique() < 2:
        return None, 0
    out = values.astype(object).where(values.isna(), values.astype(str).map(_words).map(table))
    return pd.to_numeric(out, errors="coerce"), (7 if seven else 5)


def _classify(header: str, raw: pd.Series) -> _Column:
    values = raw
    nonmissing = values.dropna()
    head = _words(header)
    name = header if _SAFE.match(header) else _identifier(header)
    if nonmissing.empty:
        return _Column(header, name, "empty", ("no answers", "tidak ada jawaban"), values)
    if any(w in head for w in ("timestamp", "cap waktu", "stempel waktu", "tanggal", "waktu", "date")):
        parsed = _dates(nonmissing.astype(str))
        if parsed.notna().mean() >= 0.8:
            return _Column(
                header, name, "timestamp", ("when the form was sent", "kapan formulir dikirim"), values
            )
    text = nonmissing.astype(str)
    if (
        any(
            w in head
            for w in ("email", "e mail", "surel", "phone", "telepon", "whatsapp", "no hp", "nomor hp")
        )
        or head in ("name", "nama", "full name", "nama lengkap", "nama responden")
        or text.str.match(_EMAIL).mean() >= 0.5
    ):
        return _Column(
            header,
            name,
            "personal",
            ("names, e-mail or phone numbers", "nama, e-mail atau nomor telepon"),
            values,
        )
    numeric = values if pd.api.types.is_numeric_dtype(values) else _to_number(values)
    if pd.api.types.is_bool_dtype(numeric):
        numeric = numeric.astype(float)
    if pd.api.types.is_numeric_dtype(numeric) and numeric.notna().sum() == nonmissing.size:
        nums = numeric.dropna().astype(float)
        uniq = set(np.unique(nums))
        if uniq <= {0.0, 1.0} and len(uniq) == 2:
            return _Column(header, name, "yes_no", ("coded 0 and 1", "dikode 0 dan 1"), numeric)
        whole = bool(np.all(np.isclose(nums, np.round(nums))))
        id_words = (
            "id",
            "no",
            "nomor",
            "number",
            "respondent",
            "responden",
            "kode responden",
            "respondent id",
        )
        if (
            whole
            and nums.is_unique
            and len(nums) >= 10
            and (head in id_words or list(nums) == list(range(1, len(nums) + 1)))
        ):
            return _Column(
                header,
                name,
                "id",
                ("a different number for each person", "nomor berbeda untuk setiap orang"),
                numeric,
            )
        lo, hi = float(nums.min()), float(nums.max())
        if whole and lo in (0.0, 1.0) and 3 <= hi - lo + 1 <= 11 and len(uniq) >= 2 and hi <= 10:
            return _Column(
                header, name, "likert", (f"numbers {lo:g} to {hi:g}", f"angka {lo:g} sampai {hi:g}"), numeric
            )
        return _Column(
            header, name, "number", (f"from {lo:g} to {hi:g}", f"dari {lo:g} sampai {hi:g}"), numeric
        )
    mapped, points = _likert_map(values)
    if mapped is not None:
        return _Column(
            header,
            name,
            "likert",
            (
                f"words on a {points}-point scale, read as 1 to {points}",
                f"kata pada skala {points} poin, dibaca 1 sampai {points}",
            ),
            mapped,
        )
    norm = text.map(_words)
    uniq_words = set(norm)
    if len(uniq_words) == 2 and uniq_words <= (_YES | _NO) and uniq_words & _YES and uniq_words & _NO:
        coded = values.astype(object).where(values.isna(), values.astype(str).map(_words).map(_yes_number))
        return _Column(
            header,
            name,
            "yes_no",
            ("yes = 1, no = 0", "ya = 1, tidak = 0"),
            pd.to_numeric(coded, errors="coerce"),
        )
    multi = text.str.contains(r"[;,]\s*\S").mean()
    if multi >= 0.2:
        parts = pd.Series([p.strip() for v in text for p in re.split(r"[;,]", v) if p.strip()])
        if parts.nunique() <= max(12, len(text) // 3):
            return _Column(
                header,
                name,
                "multi_select",
                (f"{parts.nunique()} choices", f"{parts.nunique()} pilihan"),
                values,
            )
    n_unique = text.nunique()
    if n_unique <= max(12, int(0.2 * len(text))) and text.str.len().mean() < 40:
        return _Column(header, name, "category", (f"{n_unique} groups", f"{n_unique} kelompok"), values)
    return _Column(
        header, name, "open_text", (f"{n_unique} different answers", f"{n_unique} jawaban berbeda"), values
    )


def _stem(col: _Column) -> None:
    grid = _GRID.match(col.header)
    if grid:
        col.stem = grid.group("stem").strip()
        col.statement = grid.group("item").strip()
        return
    ident = _identifier(col.header)
    code = _CODE.match(ident)
    if code and code.group("stem") not in _GENERIC_STEMS:
        col.stem = code.group("stem")
        col.reverse = code.group("rev") is not None
    if "(r)" in col.header.lower() or "(reverse" in col.header.lower():
        col.reverse = True


def _rankings(cols: list[_Column]) -> None:
    by_stem: dict[str, list[_Column]] = {}
    for c in cols:
        if c.stem and c.kind in ("likert", "number"):
            by_stem.setdefault(c.stem, []).append(c)
    for group in by_stem.values():
        k = len(group)
        if k < 3:
            continue
        mat = pd.concat([c.values for c in group], axis=1).dropna()
        if mat.empty:
            continue
        want = list(range(1, k + 1))
        perm = float(np.mean([sorted(row) == want for row in mat.to_numpy().tolist()]))
        if perm >= 0.8:
            for c in group:
                c.kind = "ranking"
                c.detail = (f"rank 1 to {k}", f"peringkat 1 sampai {k}")


def _match_plan(cols: list[_Column], plan: QuestionnairePlan) -> None:
    """Rename columns to the plan's codes when their text or name matches a planned statement."""
    import difflib

    texts: dict[str, tuple[str, str, bool]] = {}
    for con in plan.constructs:
        for item in con.items:
            for t in (item.en, item.idn, item.code):
                texts[_words(t)] = (item.code, con.ident, item.reverse)
    for q in plan.questions:
        for t in (q.en, q.idn, q.code):
            texts[_words(t)] = (q.code, "", False)
    keys = list(texts)
    for c in cols:
        probe = [_words(c.statement), _words(c.statement.split("\n")[0]), _words(c.header), _words(c.name)]
        hit = None
        for p in probe:
            if p and p in texts:
                hit = texts[p]
                break
            close = difflib.get_close_matches(p, keys, n=1, cutoff=0.85) if p else []
            if close:
                hit = texts[close[0]]
                break
        if hit:
            c.name = hit[0]
            if hit[1]:
                c.stem = hit[1]
                c.reverse = hit[2]


def _unique_names(cols: list[_Column]) -> None:
    used: set[str] = set()
    counters: dict[str, int] = {}
    for c in cols:
        if c.stem and not _SAFE.match(c.header) and c.name == _identifier(c.header):
            base = _identifier(c.stem)
            counters[base] = counters.get(base, 0) + 1
            c.name = f"{base}_{counters[base]}"
        name = c.name
        n = 2
        while name in used:
            name = f"{c.name}_{n}"
            n += 1
        c.name = name
        used.add(name)


# ---------------------------------------------------------------------------------------------------
# Word questionnaires
# ---------------------------------------------------------------------------------------------------


def _check_zip(raw: bytes, name: str) -> None:
    try:
        archive = zipfile.ZipFile(io.BytesIO(raw))
    except zipfile.BadZipFile as err:
        raise DataProblem(
            _t(
                f"{name!r} is not a Word (.docx) file. Open it in Word and save it again as .docx.",
                f"{name!r} bukan file Word (.docx). Buka di Word lalu simpan ulang sebagai .docx.",
            )
        ) from err
    infos = archive.infolist()
    total = sum(i.file_size for i in infos)
    ratio = max((i.file_size / max(i.compress_size, 1) for i in infos), default=0)
    if len(infos) > MAX_PARTS or total > MAX_UNPACKED_MB * 1024 * 1024 or ratio > 1000:
        raise DataProblem(
            _t(
                f"{name!r} unpacks to far more than a questionnaire needs, so it was not opened (it may be damaged or "
                "unsafe). Save the questionnaire again from Word.",
                f"{name!r} terbuka jauh lebih besar dari yang dibutuhkan kuesioner, jadi tidak dibuka (mungkin rusak "
                "atau tidak aman). Simpan ulang kuesioner dari Word.",
            )
        )


_QUESTION = re.compile(r"^\s*(?:(?P<code>[A-Za-z][A-Za-z0-9_]{0,30}|\d{1,3})[.)]\s+)(?P<text>.+)$", re.S)
_OPTION = re.compile(
    r"^\s*(?:[\u2610\u2611\u25a1\u25cb\u25ef\u26aao\-\*\u2022]|\(\s*\)|\[\s*\]|[a-hA-H][.)])\s*(?P<text>.+)$"
)
_PART = re.compile(
    r"^\s*(?:part|bagian|section|seksi)(?:\s*/\s*(?:part|bagian|section|seksi))?\s+[A-Z0-9]+\s*[:.\-]\s*",
    re.IGNORECASE,
)


def _heading_name(text: str) -> str:
    """The construct name in a heading: no "Part B:", only the English half of "English / Indonesia", no "(...)"."""
    name = _PART.sub("", text).strip()
    name = name.split(" / ")[0]
    return re.sub(r"\s*\([^)]*\)\s*", " ", name).strip() or text


def _iter_body(doc: Any) -> list[tuple[str, Any]]:
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    out: list[tuple[str, Any]] = []
    for child in doc.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            out.append(("p", Paragraph(child, doc)))
        elif tag == "tbl":
            out.append(("t", Table(child, doc)))
    return out


def _is_scale_header(cells: list[str]) -> bool:
    digits = [c for c in cells if re.fullmatch(r"\d{1,2}", c.strip())]
    if len(digits) >= 3 and [int(d) for d in digits] == list(
        range(int(digits[0]), int(digits[0]) + len(digits))
    ):
        return True
    words = [c for c in cells if _words(c) in _FIVE or _words(c) in _SEVEN]
    return len(words) >= 3


def _read_docx(raw: bytes, name: str) -> list[_Column]:
    _check_zip(raw, name)
    try:
        import docx
    except ImportError as err:  # pragma: no cover - python-docx is installed with the report extra
        raise DataProblem(
            _t(
                'Reading a Word file needs python-docx: run  %pip install "plainmetrics[report]"',
                'Membaca file Word memerlukan python-docx: jalankan  %pip install "plainmetrics[report]"',
            )
        ) from err
    try:
        doc = docx.Document(io.BytesIO(raw))
    except Exception as err:
        raise DataProblem(
            _t(
                f"{name!r} could not be read as a Word file. Open it in Word and save it again as .docx.",
                f"{name!r} tidak bisa dibaca sebagai file Word. Buka di Word lalu simpan ulang sebagai .docx.",
            )
        ) from err
    cols: list[_Column] = []
    heading = ""
    empty = pd.Series([], dtype=object)
    pending: tuple[str, str] | None = None
    options: list[str] = []

    def close_question() -> None:
        nonlocal pending, options
        if pending is None:
            return
        code, text = pending
        header = text
        words = {_words(o.split(" / ")[0]) for o in options}
        if len(options) == 2 and words & _YES and words & _NO:
            kind, detail = "yes_no", ("yes/no", "ya/tidak")
        elif options:
            kind, detail = "category", (f"{len(options)} choices", f"{len(options)} pilihan")
        else:
            kind, detail = "open_text", ("no answer options given", "tidak ada pilihan jawaban")
        col = _Column(header, code if _SAFE.match(code) else _identifier(text)[:30], kind, detail, empty)
        cols.append(col)
        pending, options = None, []

    for what, obj in _iter_body(doc):
        if what == "p":
            text = obj.text.strip()
            if not text:
                continue
            style = (obj.style.name if obj.style is not None else "") or ""
            if style.lower().startswith(("heading", "title")):
                close_question()
                if _words(text).startswith(("for the researcher", "khusus peneliti")):
                    break  # the codebook page that pm.questionnaire adds for the researcher
                heading = _heading_name(text)
                continue
            opt = _OPTION.match(text)
            if pending is not None and (opt or "list" in style.lower()):
                options.append(opt.group("text").strip() if opt else text)
                continue
            q = _QUESTION.match(text)
            if q or text.endswith("?"):
                close_question()
                code = q.group("code") if q else ""
                body = q.group("text") if q else text
                body = re.sub(r"\s*\([^)]*(?:tick|centang)[^)]*\)\s*$", "", body, flags=re.IGNORECASE)
                pending = (code, body.strip().split("\n")[0])
            continue
        close_question()
        rows = [[c.text.strip() for c in r.cells] for r in obj.rows]
        if not rows or not _is_scale_header(rows[0]):
            continue
        points = sum(1 for c in rows[0] if re.fullmatch(r"\d{1,2}", c.strip())) or 5
        for r in rows[1:]:
            code = next(
                (c for c in r if re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,15}\d+(?:_?R)?", c.strip())), ""
            )
            statement = max(r, key=len) if r else ""
            if not statement:
                continue
            stem = heading or "scale"
            col = _Column(
                f"{stem} [{statement}]",
                code if code else _identifier(statement)[:30],
                "likert",
                (f"{points}-point scale", f"skala {points} poin"),
                empty,
                stem=stem,
                statement=statement,
                reverse=code.upper().endswith("R") and "_" in code,
            )
            cols.append(col)
    close_question()
    if not cols:
        raise DataProblem(
            _t(
                f"No questions were found in {name!r}. Number the questions (1. 2. 3.) and put scale statements in a "
                "table with the answer numbers (1 2 3 4 5) in the first row.",
                f"Tidak ditemukan pertanyaan di {name!r}. Beri nomor pada pertanyaan (1. 2. 3.) dan taruh pernyataan "
                "skala dalam tabel dengan angka jawaban (1 2 3 4 5) di baris pertama.",
            )
        )
    return cols


# ---------------------------------------------------------------------------------------------------
# Methods that fit
# ---------------------------------------------------------------------------------------------------


@dataclass
class ReadOption:
    """A method that fits the questionnaire: why, whether the sample is big enough, and the code."""

    key: str
    name: Pair
    why: Pair
    needs: int
    code: str
    ready: bool
    missing: list[Pair] = field(default_factory=list)


def _power_n(f2: float, predictors: int) -> int:
    from .questionnaire import _power_regression_n

    return _power_regression_n(f2, max(1, predictors))


def _options(
    n: int,
    constructs: dict[str, list[str]],
    cols: list[_Column],
) -> list[ReadOption]:
    multi = {k: v for k, v in constructs.items() if len(v) >= 2}
    names = list(multi)
    cats = [c for c in cols if c.kind == "category"]
    yesno = [c for c in cols if c.kind == "yes_no"]
    loose = [c.name for c in cols if c.kind == "likert" and not c.stem]
    ranks = [c.name for c in cols if c.kind == "ranking"]
    numbers = [c.name for c in cols if c.kind == "number"]
    opts: list[ReadOption] = []

    def add(
        key: str, name: Pair, why: Pair, needs: int, code: str, missing: list[Pair] | None = None
    ) -> None:
        miss = list(missing or [])
        ready = n >= needs
        if not ready:
            miss.append(
                (
                    f"You have {n} answers; this needs at least {needs}.",
                    f"Anda punya {n} jawaban; metode ini memerlukan minimal {needs}.",
                )
            )
        opts.append(ReadOption(key, name, why, needs, code, ready and not missing, miss))

    if multi:
        add(
            "reliability",
            ("Reliability and validity of each scale", "Reliabilitas dan validitas setiap skala"),
            (
                f"{len(multi)} construct(s) measured by several statements: check they hang together first.",
                f"{len(multi)} konstruk diukur dengan beberapa pernyataan: cek dulu konsistensinya.",
            ),
            30,
            f"print(pm.reliability(data, {multi!r}))",
        )
    if len(names) >= 2:
        y, xs = names[-1], names[:-1]
        thin = [k for k, v in multi.items() if len(v) < 3]
        thin_note: list[Pair] = (
            [
                (
                    f"{thin} have only 2 statements; 3 or more are better for SEM.",
                    f"{thin} hanya punya 2 pernyataan; 3 atau lebih lebih baik untuk SEM.",
                )
            ]
            if thin
            else []
        )
        pls_needs = max(inverse_square_root(0.2), _power_n(0.15, len(xs)))
        add(
            "pls_sem",
            ("PLS-SEM", "PLS-SEM"),
            (
                f"Several constructs; {y} is taken as the outcome (the last one). Change the paths to your own model.",
                f"Beberapa konstruk; {y} dianggap sebagai hasil (yang terakhir). Ubah jalurnya sesuai model Anda.",
            ),
            pls_needs,
            f"model = pm.pls_sem(data, measurement={multi!r}, structural={{{y!r}: {xs!r}}})\nprint(model)",
            thin_note,
        )
        k = sum(len(v) for v in multi.values())
        q = 2 * k + len(multi) * (len(multi) - 1) // 2
        lav = "\\n".join(f"{c} =~ " + " + ".join(v) for c, v in multi.items())
        add(
            "cfa",
            ("CFA / CB-SEM", "CFA / CB-SEM"),
            (
                "Test whether the statements measure the constructs as planned (needs a larger sample).",
                "Menguji apakah pernyataan mengukur konstruk sesuai rencana (perlu sampel lebih besar).",
            ),
            max(200, 10 * q),
            f'print(pm.cfa("{lav}", data))',
            thin_note,
        )
        add(
            "regression",
            ("Regression on construct scores", "Regresi dengan skor konstruk"),
            (
                f"Average each construct's statements, then explain {y} with {xs}.",
                f"Rata-ratakan pernyataan setiap konstruk, lalu jelaskan {y} dengan {xs}.",
            ),
            max(_power_n(0.15, len(xs)), 50 + 8 * len(xs)),
            f'result = pm.analyze(data, y="{y}", x={xs!r})\nprint(result)',
        )
    if len(names) >= 3:
        add(
            "mediation",
            ("Mediation", "Mediasi"),
            (
                f"Does {names[0]} work through {names[1:-1]} to {names[-1]}? The order is a guess: use your theory.",
                f"Apakah {names[0]} bekerja melalui {names[1:-1]} terhadap {names[-1]}? Urutannya hanya tebakan: pakai teori Anda.",
            ),
            max(_power_n(0.15, len(names) - 1), 50 + 8 * (len(names) - 1)),
            f'result = pm.analyze(data, y="{names[-1]}", x="{names[0]}", mediator={names[1:-1]!r})\nprint(result)',
        )
    if multi or loose:
        target = names[0] if names else loose[0]
        for c in cats:
            groups = int(c.values.dropna().nunique())
            if groups < 2 or groups > 10:
                continue
            if groups == 2:
                from .power import power_ttest

                per = int(np.ceil(float(power_ttest(0.5, power=0.8).details["n"]) - 1e-9))
                key, nm = "ttest", ("Compare two groups (t-test)", "Bandingkan dua kelompok (uji t)")
                needs = 2 * per
            else:
                from .power import power_anova

                per = int(np.ceil(float(power_anova(0.25, power=0.8, groups=groups).details["n"]) - 1e-9))
                key, nm = "anova", ("Compare groups (ANOVA)", "Bandingkan kelompok (ANOVA)")
                needs = groups * per
            add(
                f"{key}:{c.name}",
                nm,
                (
                    f"{c.name} splits people into {groups} groups: compare {target} between them.",
                    f"{c.name} membagi orang menjadi {groups} kelompok: bandingkan {target} antar kelompok.",
                ),
                needs,
                f'result = pm.analyze(data, y="{target}", group="{c.name}")\nprint(result)',
            )
        for c in yesno:
            xs = names or loose[:5]
            add(
                f"logistic:{c.name}",
                ("Logistic regression (yes/no outcome)", "Regresi logistik (hasil ya/tidak)"),
                (
                    f"{c.name} is a yes/no answer: explain it with {xs}.",
                    f"{c.name} adalah jawaban ya/tidak: jelaskan dengan {xs}.",
                ),
                int(np.ceil(10 * len(xs) / 0.5)),
                f'result = pm.analyze(data, y="{c.name}", x={xs!r})\nprint(result)',
            )
    if len(cats) >= 2:
        a, b = cats[0].name, cats[1].name
        add(
            "chi_square",
            ("Chi-square test of two category questions", "Uji chi-square dua pertanyaan kategori"),
            (f"Are {a} and {b} related?", f"Apakah {a} dan {b} berhubungan?"),
            max(20, 5 * int(cats[0].values.nunique()) * int(cats[1].values.nunique())),
            f'print(pm.chi_square(data=data, x="{a}", y="{b}"))',
        )
    if len(loose) >= 6:
        add(
            "efa",
            ("Exploratory factor analysis", "Analisis faktor eksploratori"),
            (
                f"{len(loose)} scale statements are not grouped by name: let EFA find the groups.",
                f"{len(loose)} pernyataan skala tidak dikelompokkan lewat nama: biarkan EFA menemukan kelompoknya.",
            ),
            max(100, 5 * len(loose)),
            f"print(pm.efa(data[{loose!r}]))",
        )
    if len(ranks) >= 3:
        add(
            "friedman",
            ("Friedman test of the rankings", "Uji Friedman untuk peringkat"),
            (
                "Do people rank some options higher than others?",
                "Apakah orang memberi peringkat lebih tinggi pada pilihan tertentu?",
            ),
            20,
            f"print(pm.friedman(data[{ranks!r}]))",
        )
    if len(numbers) >= 2 and not names:
        y, xs = numbers[-1], numbers[:-1]
        add(
            "regression_numbers",
            ("Regression with the number questions", "Regresi dengan pertanyaan angka"),
            (f"Explain {y} with {xs}.", f"Jelaskan {y} dengan {xs}."),
            max(_power_n(0.15, len(xs)), 50 + 8 * len(xs)),
            f'result = pm.analyze(data, y="{y}", x={xs!r})\nprint(result)',
        )
    return opts


# ---------------------------------------------------------------------------------------------------
# The reading
# ---------------------------------------------------------------------------------------------------


@dataclass
class QuestionnaireReading:
    """What :func:`read_questionnaire` returns: each question, the constructs, the methods that fit and the code.

    Attributes
    ----------
    source : str
        Where it came from.
    kind : str
        ``"answers"`` (a table of answers) or ``"form"`` (a Word questionnaire with no answers yet).
    questions : DataFrame
        One row per question: its column name, the original question, the kind, details, its construct and
        whether it is reverse-worded.
    constructs : dict
        Construct name to its statement columns.
    data : DataFrame
        The answers ready to analyse: scale words are numbers, yes/no is 1/0, column names are plain.
    options : list of ReadOption
        Methods that fit, best first.
    missing : list of (str, str)
        What the questionnaire or the answers still lack.
    """

    source: str
    kind: str
    questions: pd.DataFrame
    constructs: dict[str, list[str]]
    data: pd.DataFrame
    options: list[ReadOption]
    missing: list[Pair]
    _reverse: list[str] = field(default_factory=list, repr=False)
    _scale_max: dict[str, float] = field(default_factory=dict, repr=False)

    @property
    def n(self) -> int:
        """How many people answered."""
        return int(len(self.data))

    def scores(self, *, flip: bool = True) -> pd.DataFrame:
        """The answers with one score column per construct (the average of its statements) added.

        With ``flip=True`` reverse-worded statements (names ending in ``_R`` or marked in the plan) are
        flipped first (new = lowest + highest - answer), so a high score always means more of the construct.
        """
        out = self.data.copy()
        if flip:
            for col in self._reverse:
                if col in out.columns:
                    lo, hi = 1.0, self._scale_max.get(col, float(out[col].max()))
                    out[col] = lo + hi - out[col]
        for con, cols in self.constructs.items():
            if con in out.columns:
                continue
            out[con] = out[cols].mean(axis=1)
        return out

    @property
    def code(self) -> str:
        """Code to read the answers and run the methods that fit (change the file name)."""
        lines = [
            "import plainmetrics as pm",
            "",
            f"reading = pm.read_questionnaire({self.source!r})",
            "data = reading.scores()   # adds one score per construct",
        ]
        for opt in self.options:
            lines += ["", f"# {opt.name[0]}", opt.code]
        return "\n".join(lines) + "\n"

    def which_method_code(self) -> str:
        """A :func:`plainmetrics.which_method` call that describes this questionnaire, for a second opinion."""
        multi = [k for k, v in self.constructs.items() if len(v) >= 2]
        if len(multi) >= 2:
            return (
                f'pm.which_method("rating", latent=True, predictors={len(multi) - 1}, '
                f'y="{multi[-1]}", x={multi[:-1]!r}, n={self.n or None})'
            )
        return "pm.which_method(ask=True)"

    # ---- text ------------------------------------------------------------------------------------

    def sections(self, language: str | None = None) -> list[tuple[str, list[str]]]:
        lang = _lang(language)

        def p(pair: Pair) -> str:
            return _pick(pair, lang)

        out: list[tuple[str, list[str]]] = []
        counts = self.questions["kind"].value_counts()
        what = [
            p(
                (
                    f"{self.n} people answered {len(self.questions)} questions."
                    if self.kind == "answers"
                    else f"A questionnaire with {len(self.questions)} questions and no answers yet.",
                    f"{self.n} orang menjawab {len(self.questions)} pertanyaan."
                    if self.kind == "answers"
                    else f"Kuesioner berisi {len(self.questions)} pertanyaan dan belum ada jawaban.",
                )
            )
        ]
        what += [f"- {p(KINDS[k])}: {int(v)}" for k, v in counts.items()]
        out.append((p(("What was read", "Yang terbaca")), what))
        cons = []
        for con, cols in self.constructs.items():
            rev = [c for c in cols if c in self._reverse]
            extra = p((f" (reverse-worded: {rev})", f" (pernyataan terbalik: {rev})")) if rev else ""
            cons.append(f"- {con}: {', '.join(cols)}{extra}")
        if not cons:
            cons.append(
                p(("No groups of scale statements were found.", "Tidak ditemukan kelompok pernyataan skala."))
            )
        out.append((p(("Constructs (groups of statements)", "Konstruk (kelompok pernyataan)")), cons))
        table = []
        for row in self.questions.itertuples(index=False):
            label = row.question if len(str(row.question)) <= 70 else str(row.question)[:67] + "..."
            table.append(f"- {row.column}: {p(KINDS[row.kind])}, {p(row.detail)} | {label}")
        out.append((p(("Each question", "Setiap pertanyaan")), table))
        fits = []
        for i, opt in enumerate(self.options, start=1):
            mark = "[ok]" if opt.ready else "[..]"
            fits.append(
                f"{i}. {mark} {p(opt.name)}: {p(opt.why)}"
                + p((f" Needs n >= {opt.needs}.", f" Perlu n >= {opt.needs}."))
            )
            fits += [f"   - {p(m)}" for m in opt.missing]
        if not fits:
            fits.append(
                p(
                    (
                        "No method fits yet. Add scale statements (3 or more per construct) or a question that splits people into groups.",
                        "Belum ada metode yang cocok. Tambahkan pernyataan skala (3 atau lebih per konstruk) atau pertanyaan yang membagi orang ke dalam kelompok.",
                    )
                )
            )
        out.append((p(("Methods that fit", "Metode yang cocok")), fits))
        if self.missing:
            out.append(
                (
                    p(("Still missing or worth fixing", "Masih kurang atau perlu diperbaiki")),
                    [f"- {p(m)}" for m in self.missing],
                )
            )
        out.append(
            (
                p(("What to do next", "Langkah berikutnya")),
                [
                    p(
                        (
                            "1. print(reading.code) shows the code for every method above; run the ones that fit your question.",
                            "1. print(reading.code) menampilkan kode untuk setiap metode di atas; jalankan yang sesuai pertanyaan Anda.",
                        )
                    ),
                    p(
                        (
                            f"2. For a second opinion on the method: {self.which_method_code()}",
                            f"2. Untuk pendapat kedua soal metode: {self.which_method_code()}",
                        )
                    ),
                    p(
                        (
                            "3. data = reading.scores() gives the answers with one score per construct, ready for pm.analyze().",
                            "3. data = reading.scores() memberi jawaban dengan satu skor per konstruk, siap untuk pm.analyze().",
                        )
                    ),
                ],
            )
        )
        return out

    def explain(self, language: str | None = None) -> str:
        lang = _lang(language)
        return render_text(
            self.sections(lang), _pick(("Questionnaire reading", "Hasil membaca kuesioner"), lang)
        )

    def summary(self, language: str | None = None) -> str:
        lang = _lang(language)
        secs = self.sections(lang)
        keep = [s for i, s in enumerate(secs) if i != 2]
        return render_text(keep, _pick(("Questionnaire reading", "Hasil membaca kuesioner"), lang))

    def to_markdown(self, language: str | None = None) -> str:
        lang = _lang(language)
        return render_markdown(
            self.sections(lang), _pick(("Questionnaire reading", "Hasil membaca kuesioner"), lang)
        )

    def _repr_html_(self) -> str:
        lang = _lang(None)
        return render_html(
            self.sections(lang), _pick(("Questionnaire reading", "Hasil membaca kuesioner"), lang)
        )

    def __str__(self) -> str:
        return self.explain()

    __repr__ = __str__


def _missing(
    cols: list[_Column], constructs: dict[str, list[str]], data: pd.DataFrame, kind: str
) -> list[Pair]:
    out: list[Pair] = []
    flipped = {c.name for c in cols if c.reverse}
    personal = [c.name for c in cols if c.kind == "personal"]
    if personal:
        out.append(
            (
                f"{personal} hold names, e-mail addresses or phone numbers. Delete these columns before you share or "
                "upload the data, and never put them in your thesis.",
                f"{personal} berisi nama, alamat e-mail atau nomor telepon. Hapus kolom ini sebelum data dibagikan "
                "atau diunggah, dan jangan pernah dimasukkan ke skripsi.",
            )
        )
    opens = [c.name for c in cols if c.kind == "open_text"]
    if opens and kind == "answers":
        out.append(
            (
                f"{opens} are open answers. plainmetrics does not analyse free text: read them and group them by theme "
                "(thematic analysis), or quote a few in your discussion.",
                f"{opens} adalah jawaban terbuka. plainmetrics tidak menganalisis teks bebas: baca dan kelompokkan "
                "menurut tema (analisis tematik), atau kutip beberapa di pembahasan.",
            )
        )
    singles = [k for k, v in constructs.items() if len(v) == 1]
    if singles:
        out.append(
            (
                f"{singles} are measured by one statement only. Reliability cannot be checked; use 3 or more next time.",
                f"{singles} hanya diukur dengan satu pernyataan. Reliabilitas tidak bisa dicek; pakai 3 atau lebih lain kali.",
            )
        )
    if not any(c.kind == "category" for c in cols):
        out.append(
            (
                "No question splits people into groups (for example gender or branch), so groups cannot be compared.",
                "Tidak ada pertanyaan yang membagi orang ke dalam kelompok (misalnya jenis kelamin atau cabang), jadi kelompok tidak bisa dibandingkan.",
            )
        )
    if kind == "answers" and not data.empty:
        for con, items in constructs.items():
            if len(items) < 3:
                continue
            block = data[items].astype(float)
            for item in items:
                if item in flipped:
                    block[item] = block[item].min() + block[item].max() - block[item]
            for item in items:
                rest = block.drop(columns=item).mean(axis=1)
                ok = block[item].notna() & rest.notna()
                if ok.sum() >= 10 and block[item][ok].std() > 0 and rest[ok].std() > 0:
                    r = float(np.corrcoef(block[item][ok], rest[ok])[0, 1])
                    if r < 0 and item in flipped:
                        out.append(
                            (
                                f"{item} is marked reverse-worded but still goes against {con} after flipping "
                                f"(r = {r:.2f}). Check whether it was already flipped, or check its wording.",
                                f"{item} ditandai sebagai pernyataan terbalik tetapi tetap berlawanan dengan {con} "
                                f"setelah dibalik (r = {r:.2f}). Cek apakah sudah dibalik sebelumnya, atau cek kalimatnya.",
                            )
                        )
                    elif r < 0:
                        out.append(
                            (
                                f"{item} goes against the other statements of {con} (r = {r:.2f} with their average). If "
                                "it is reverse-worded, flip it before analysis; if not, check its wording.",
                                f"{item} berlawanan dengan pernyataan lain dari {con} (r = {r:.2f} dengan rata-ratanya). "
                                "Jika pernyataan terbalik, balik skornya sebelum analisis; jika bukan, cek kalimatnya.",
                            )
                        )
        gaps = data.isna().mean()
        heavy = [str(c) for c, share in gaps.items() if share > 0.1]
        if heavy:
            out.append(
                (
                    f"More than 10% of answers are empty in {heavy}. Check that these questions were required.",
                    f"Lebih dari 10% jawaban kosong di {heavy}. Pastikan pertanyaan ini wajib diisi.",
                )
            )
    return out


def read_questionnaire(
    source: str | PathLike[str] | pd.DataFrame,
    *,
    sheet: int | str = 0,
    plan: QuestionnairePlan | None = None,
) -> QuestionnaireReading:
    """Read a questionnaire or its answers and say which methods fit, what is missing, and the code to run.

    Parameters
    ----------
    source : file name or DataFrame
        The answers: a Google Forms export (download the responses as .csv, or open them in Google Sheets
        and download as .xlsx), an Excel or CSV file, or a table you already have. Or the questionnaire
        itself as a Word file (``.docx``), before any answers come in.
    sheet : int or str, default 0
        For Excel files: which sheet.
    plan : QuestionnairePlan, optional
        The plan from :func:`plainmetrics.questionnaire`, if you made one. Questions are then matched to
        its codes and constructs, even when Google Forms used the full statements as column names.

    Returns
    -------
    QuestionnaireReading
        Print it. ``.data`` holds the answers ready to analyse, ``.scores()`` adds one score per construct,
        ``.code`` the code for each method that fits.

    Raises
    ------
    DataProblem
        With the fix: a missing file (with the closest name), a file type that cannot be read, a Word file
        with no questions found, or a damaged file.
    """
    if isinstance(source, pd.DataFrame):
        frame, name, kind = source.copy(), "answers.xlsx", "answers"
        frame.columns = [str(c) for c in frame.columns]
        cols = [_classify(str(h), frame[h]) for h in frame.columns]
    elif isinstance(source, (str, PathLike)):
        path = Path(source)
        name = path.name
        if path.suffix.lower() == ".docx":
            kind = "form"
            cols = _read_docx(_file_bytes(path), name)
        else:
            kind = "answers"
            frame, _notes = _read_bytes(_file_bytes(path), _check_suffix(name), name, sheet)
            frame = frame.dropna(how="all").dropna(axis=1, how="all").reset_index(drop=True)
            frame.columns = [str(c).strip() for c in frame.columns]
            if frame.empty:
                raise DataProblem(_t(f"{name!r} has no answers in it.", f"{name!r} tidak berisi jawaban."))
            cols = [_classify(h, frame[h]) for h in frame.columns]
    else:
        raise DataProblem(
            _t(
                'Give a file name in quotes, like pm.read_questionnaire("answers.xlsx"), or a table.',
                'Beri nama file dalam tanda kutip, seperti pm.read_questionnaire("jawaban.xlsx"), atau tabel.',
            )
        )
    for c in cols:
        if c.stem is None:
            _stem(c)
    if plan is not None:
        _match_plan(cols, plan)
    _rankings(cols)
    _unique_names(cols)
    constructs: dict[str, list[str]] = {}
    for c in cols:
        if c.kind == "likert" and c.stem:
            constructs.setdefault(_identifier(c.stem), []).append(c.name)
    if kind == "answers":
        data = pd.DataFrame({c.name: c.values.reset_index(drop=True) for c in cols})
    else:
        data = pd.DataFrame(columns=[c.name for c in cols])
    construct_of = {col: con for con, items in constructs.items() for col in items}
    questions = pd.DataFrame(
        {
            "column": [c.name for c in cols],
            "question": [c.statement or c.header for c in cols],
            "kind": [c.kind for c in cols],
            "detail": [c.detail for c in cols],
            "construct": [construct_of.get(c.name, "") for c in cols],
            "reverse": [c.reverse for c in cols],
        }
    )
    scale_max: dict[str, float] = {}
    for c in cols:
        if c.kind == "likert":
            m = re.search(r"(\d+)-point|to (\d+)|sampai (\d+)", c.detail[0])
            nums = [g for g in (m.groups() if m else ()) if g]
            scale_max[c.name] = float(nums[0]) if nums else float(plan.scale_points if plan else 5)
    if plan is not None:
        for c in cols:
            if c.kind == "likert":
                scale_max[c.name] = float(plan.scale_points)
    n = len(data) if kind == "answers" else 0
    reading = QuestionnaireReading(
        source=name,
        kind=kind,
        questions=questions,
        constructs=constructs,
        data=data,
        options=_options(n, constructs, cols),
        missing=_missing(cols, constructs, data, kind),
        _reverse=[c.name for c in cols if c.reverse and c.kind == "likert"],
        _scale_max=scale_max,
    )
    return reading
