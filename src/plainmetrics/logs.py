"""Machine logs and messy exports into neat tables (added in 0.5.0).

A machine operator saves the log of a machine, a PLC or a sensor (CSV, TSV, text with spaces,
fixed-width text, ``key=value`` lines, JSON, JSON lines, Excel), or a table inside a PDF, a Google
Forms export, or a WhatsApp chat where readings were typed. :func:`read_log` turns it into a neat
table, shows what it read and what looks wrong, and waits for you to confirm before any analysis:

>>> import plainmetrics as pm
>>> log = pm.read_log("machine3.csv")          # doctest: +SKIP
>>> log.confirm()                               # doctest: +SKIP
>>> print(log.suggest())                        # doctest: +SKIP
>>> log.save_word("machine3_report.docx")       # doctest: +SKIP
>>> log.save_recipe("machine3_recipe.json")     # doctest: +SKIP

What it finds by itself: the separator, the header row (skipping lines such as "Exported by ..."
above it), the date-time column(s) and their format (also two columns "date" and "time", Unix
seconds, time zones such as ``+07:00``), units written in column names (``Temp [°C]``), the
machine/sensor column, the status or event-code column, and number columns (also with a
decimal comma). The settings it used are a **recipe**: save it once per machine, and the next log
of that machine is read the same way (``pm.read_log(file, recipe="machine3_recipe.json")``).

The long ("tidy") form has one row per reading: ``time, source, variable, value, unit, status``.

Safety: a log file is treated as untrusted. Only local files are read (never web addresses),
size and row counts are capped (:data:`MAX_LOG_MB`, :data:`MAX_ROWS`), zip files are opened in
memory with limits on members, total size and compression ratio (no zip bombs, nothing is
written to disk), Excel files are size-checked the same way before reading, JSON nesting is
capped, PDF pages are capped, recipes are plain JSON or YAML read with a safe loader, and nothing
in a file is ever run as code.
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
import re
import tempfile
import zipfile
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from os import PathLike
from pathlib import Path
from typing import Any, NoReturn

import numpy as np
import pandas as pd

from . import _config
from .easy import DataProblem, _clean_names, _in, _t

#: File types :func:`read_log` reads.
LOG_TYPES = (
    ".csv",
    ".tsv",
    ".txt",
    ".log",
    ".dat",
    ".json",
    ".jsonl",
    ".ndjson",
    ".xlsx",
    ".xlsm",
    ".xls",
    ".pdf",
    ".zip",
)

#: Largest file :func:`read_log` reads, in megabytes.
MAX_LOG_MB = 100

#: Most rows (lines) :func:`read_log` reads from one file.
MAX_ROWS = 2_000_000

#: Limits for zip files (and Excel files, which are zip files inside).
MAX_ZIP_MEMBERS = 2_000
MAX_UNZIPPED_MB = 300
MAX_ZIP_RATIO = 200

#: Most pages read from a PDF.
MAX_PDF_PAGES = 50

#: Deepest JSON nesting read.
MAX_JSON_DEPTH = 40

_TIME_WORDS = (
    "time",
    "timestamp",
    "datetime",
    "date",
    "waktu",
    "tanggal",
    "jam",
    "ts",
    "tgl",
    "epoch",
    "logged",
    "recorded",
)
_STATUS_WORDS = (
    "status",
    "state",
    "event",
    "code",
    "alarm",
    "mode",
    "kondisi",
    "keadaan",
    "fault",
    "error",
    "kode",
)
_SOURCE_WORDS = (
    "machine",
    "source",
    "sensor",
    "device",
    "line",
    "mesin",
    "unit",
    "station",
    "tag",
    "alat",
    "asset",
)
_STOP_WORDS = (
    "stop",
    "stopped",
    "down",
    "fault",
    "alarm",
    "error",
    "err",
    "off",
    "fail",
    "failure",
    "breakdown",
    "trip",
    "mati",
    "berhenti",
    "rusak",
    "gangguan",
    "macet",
)
_RUN_WORDS = (
    "run",
    "running",
    "on",
    "ok",
    "up",
    "normal",
    "produksi",
    "production",
    "jalan",
    "hidup",
    "auto",
    "nyala",
)
_UNIT = re.compile(r"^(.*?)[\s_]*[\[(]\s*([^\])]{1,12})\s*[\])]\s*$")
_KEY_VALUE = re.compile(r"([A-Za-z_][\w.\-]*)=(\"[^\"]*\"|'[^']*'|[^\s,;]+)")
_WHATSAPP = re.compile(
    r"^\u200e?\[?(\d{1,4}[/.-]\d{1,2}[/.-]\d{1,4})[,\s]+(\d{1,2}[:.]\d{2}(?:[:.]\d{2})?)\s*"
    r"([AaPp]\.?\s?[Mm]\.?)?\]?\s*(?:-\s*)?([^:\n]{1,60}?):\s?(.*)$"
)
_READING = re.compile(
    r"([A-Za-z][A-Za-z _\-]{0,30}?)\s*[:=]\s*(-?\d+(?:[.,]\d+)?)\s*(%|°C|°F|[A-Za-z/]{1,6})?(?![\w])"
)
_URL = re.compile(r"^[a-z][a-z0-9+.\-]*://", re.IGNORECASE)


class LogProblem(DataProblem):
    """A problem reading a log or export, explained in plain words with the fix."""


# ---------------------------------------------------------------------------------------------------
# The recipe
# ---------------------------------------------------------------------------------------------------


@dataclass
class Recipe:
    """How to read the logs of one machine. Every setting is optional: what is left out is found.

    Save it with :meth:`save` (``.json``, or ``.yaml`` with PyYAML) and use it with
    ``pm.read_log(file, recipe="machine3_recipe.json")``.

    Attributes
    ----------
    name : str
        A name for the machine or the export ("Packing line 2").
    format : str
        "auto", "delimited", "whitespace", "fixed", "keyvalue", "json", "jsonl", "excel", "pdf" or "whatsapp".
    delimiter : str or None
        The separator for "delimited" (``","``, ``";"``, ``"\\t"``, ``"|"``).
    skip_rows : int or None
        Lines above the header (such as "Exported by PLC 3").
    header : bool or None
        Whether the first row read holds the column names.
    widths : list of int or None
        Column widths for "fixed" (fixed-width text).
    comment : str or None
        Lines starting with this are skipped (``"#"``).
    decimal : str
        "auto", "." or ",".
    sheet : int or str
        The Excel sheet.
    time : list of str
        The date-time column(s) (two for a date column and a time column), by their tidied names.
    time_format : str or None
        A format such as ``"%d/%m/%Y %H:%M:%S"``; ``None`` finds it.
    day_first : bool or None
        For dates such as 03/04/2027: ``True`` reads 3 April, ``False`` March 4. ``None`` finds it.
    epoch : str or None
        "s" or "ms" when the time is Unix seconds or milliseconds.
    timezone : str or None
        Time zone of the clock, such as "Asia/Jakarta" (WIB). Times with their own offset are
        converted to it.
    source : str or None
        The machine/sensor column.
    status : str or None
        The status or event-code column.
    units : dict
        Column -> unit, added to the units found in the column names.
    limits : dict
        Column -> [lowest, highest] possible value; readings outside are flagged as impossible.
    stop_states, run_states : list of str
        Status values that mean the machine is stopped / running (found by words when empty).
    """

    name: str = ""
    format: str = "auto"
    delimiter: str | None = None
    skip_rows: int | None = None
    header: bool | None = None
    widths: list[int] | None = None
    comment: str | None = None
    decimal: str = "auto"
    sheet: int | str = 0
    time: list[str] = field(default_factory=list)
    time_format: str | None = None
    day_first: bool | None = None
    epoch: str | None = None
    timezone: str | None = None
    source: str | None = None
    status: str | None = None
    units: dict[str, str] = field(default_factory=dict)
    limits: dict[str, list[float | None]] = field(default_factory=dict)
    stop_states: list[str] = field(default_factory=list)
    run_states: list[str] = field(default_factory=list)

    _FORMATS = (
        "auto",
        "delimited",
        "whitespace",
        "fixed",
        "keyvalue",
        "json",
        "jsonl",
        "excel",
        "pdf",
        "whatsapp",
    )

    def settings(self) -> dict[str, Any]:
        """The settings as a dictionary (copies of lists and dictionaries)."""
        return {f.name: _copy(getattr(self, f.name)) for f in fields(self)}

    def to_dict(self) -> dict[str, Any]:
        """The recipe as a plain dictionary (what :meth:`save` writes)."""
        out = asdict(self)
        out["plainmetrics_recipe"] = 1
        return out

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> Recipe:
        """A recipe from a dictionary, with every setting checked."""
        if not isinstance(values, Mapping):
            raise LogProblem(
                _t("A recipe must be a set of settings.", "Resep harus berupa kumpulan pengaturan.")
            )
        known = {f.name for f in fields(cls)}
        clean = {k: v for k, v in values.items() if k != "plainmetrics_recipe"}
        unknown = sorted(set(clean) - known)
        if unknown:
            raise LogProblem(
                _t(
                    f"Unknown recipe setting(s): {unknown}. Known settings: {sorted(known)}.",
                    f"Pengaturan resep tidak dikenal: {unknown}. Pengaturan yang ada: {sorted(known)}.",
                )
            )
        recipe = cls(**clean)
        recipe.validate()
        return recipe

    def validate(self) -> None:
        """Check every setting; raise :class:`LogProblem` with the fix when one is wrong."""

        def bad(name: str, wanted_en: str, wanted_id: str) -> LogProblem:
            return LogProblem(
                _t(
                    f"Recipe setting {name!r} must be {wanted_en}.",
                    f"Pengaturan resep {name!r} harus {wanted_id}.",
                )
            )

        if self.format not in self._FORMATS:
            raise bad("format", f"one of {self._FORMATS}", f"salah satu dari {self._FORMATS}")
        for name in ("name", "delimiter", "comment", "time_format", "timezone", "source", "status", "epoch"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, str):
                raise bad(name, "text", "teks")
        if not isinstance(self.name, str):
            raise bad("name", "text", "teks")
        if self.delimiter is not None and len(self.delimiter) != 1:
            raise bad("delimiter", "one character", "satu karakter")
        if self.epoch not in (None, "s", "ms"):
            raise bad("epoch", '"s" or "ms"', '"s" atau "ms"')
        if self.decimal not in ("auto", ".", ","):
            raise bad("decimal", '"auto", "." or ","', '"auto", "." atau ","')
        if self.skip_rows is not None and (not isinstance(self.skip_rows, int) or self.skip_rows < 0):
            raise bad("skip_rows", "a whole number, 0 or more", "bilangan bulat, 0 atau lebih")
        for name in ("header", "day_first"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, bool):
                raise bad(name, "true or false", "true atau false")
        if not isinstance(self.sheet, (int, str)):
            raise bad("sheet", "a number or a name", "angka atau nama")
        if self.widths is not None and (
            not isinstance(self.widths, list) or not all(isinstance(w, int) and w > 0 for w in self.widths)
        ):
            raise bad("widths", "a list of positive whole numbers", "daftar bilangan bulat positif")
        for name in ("time", "stop_states", "run_states"):
            value = getattr(self, name)
            if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
                raise bad(name, "a list of texts", "daftar teks")
        if not isinstance(self.units, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in self.units.items()
        ):
            raise bad("units", "column -> unit texts", "kolom -> satuan (teks)")
        if not isinstance(self.limits, dict):
            raise bad("limits", "column -> [lowest, highest]", "kolom -> [terendah, tertinggi]")
        for key, pair in self.limits.items():
            if (
                not isinstance(key, str)
                or not isinstance(pair, (list, tuple))
                or len(pair) != 2
                or not all(
                    v is None or (isinstance(v, (int, float)) and not isinstance(v, bool)) for v in pair
                )
            ):
                raise bad("limits", "column -> [lowest, highest]", "kolom -> [terendah, tertinggi]")

    def save(self, path: str | PathLike[str]) -> Path:
        """Save the recipe as ``.json`` (or ``.yaml``/``.yml`` with PyYAML) and return the path."""
        target = Path(path)
        suffix = target.suffix.lower()
        if suffix == ".json":
            content = json.dumps(self.to_dict(), indent=2, ensure_ascii=False)
        elif suffix in (".yaml", ".yml"):
            yaml = _yaml()
            content = yaml.safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True)
        else:
            raise LogProblem(
                _t(
                    "Give a recipe file name that ends in .json (or .yaml).",
                    "Beri nama file resep yang berakhiran .json (atau .yaml).",
                )
            )
        _write_text(target, content)
        return target

    @classmethod
    def load(cls, path: str | PathLike[str]) -> Recipe:
        """Read a recipe saved with :meth:`save`."""
        source = Path(path)
        raw = _file_bytes(source, limit_mb=1)
        text = raw.decode("utf-8-sig", errors="replace")
        try:
            if source.suffix.lower() in (".yaml", ".yml"):
                values = _yaml().safe_load(text)
            else:
                values = json.loads(text)
        except (ValueError, RecursionError) as err:
            raise LogProblem(
                _t(
                    f"{source.name!r} is not a readable recipe. Save it again with log.save_recipe(...).",
                    f"{source.name!r} bukan resep yang bisa dibaca. Simpan ulang dengan log.save_recipe(...).",
                )
            ) from err
        except Exception as err:  # yaml errors are not ValueErrors
            raise LogProblem(
                _t(
                    f"{source.name!r} is not a readable recipe: {err}",
                    f"{source.name!r} bukan resep yang bisa dibaca: {err}",
                )
            ) from err
        return cls.from_dict(values)


def _copy(value: Any) -> Any:
    if isinstance(value, list):
        return list(value)
    if isinstance(value, dict):
        return dict(value)
    return value


def _yaml() -> Any:
    try:
        import yaml
    except ImportError as err:
        raise LogProblem(
            _t(
                "YAML recipes need PyYAML: run  %pip install pyyaml  (or save the recipe as .json).",
                "Resep YAML memerlukan PyYAML: jalankan  %pip install pyyaml  (atau simpan resep sebagai .json).",
            )
        ) from err
    return yaml


def _write_text(target: Path, content: str) -> None:
    if not target.parent.exists():
        raise LogProblem(
            _t(f"The folder {target.parent} does not exist.", f"Folder {target.parent} tidak ada.")
        )
    handle, temp = tempfile.mkstemp(suffix=target.suffix, dir=target.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as out:
            out.write(content)
        os.replace(temp, target)
    finally:
        if os.path.exists(temp):
            os.remove(temp)


# ---------------------------------------------------------------------------------------------------
# Reading bytes safely
# ---------------------------------------------------------------------------------------------------


def _file_bytes(path: Path, limit_mb: float | None = None) -> bytes:
    limit_mb = MAX_LOG_MB if limit_mb is None else limit_mb
    if _URL.match(str(path)):
        _refuse_url()
    if not path.is_file():
        raise LogProblem(
            _t(
                f"File {str(path)!r} was not found. Check the spelling, or upload it in the Colab folder panel.",
                f"File {str(path)!r} tidak ditemukan. Periksa ejaannya, atau unggah di panel folder Colab.",
            )
        )
    if path.stat().st_size > limit_mb * 1024 * 1024:
        raise LogProblem(
            _t(
                f"{path.name!r} is larger than {limit_mb:g} MB. Split the log (for example one file per week).",
                f"{path.name!r} lebih besar dari {limit_mb:g} MB. Pecah lognya (misalnya satu file per minggu).",
            )
        )
    return path.read_bytes()


def _refuse_url() -> NoReturn:
    raise LogProblem(
        _t(
            "plainmetrics reads files on your computer or in Colab, never web addresses. Download the file "
            "first, then give its name.",
            "plainmetrics membaca file di komputer Anda atau di Colab, bukan alamat web. Unduh dulu filenya, "
            "lalu tulis namanya.",
        )
    )


def _check_zip(archive: zipfile.ZipFile, name: str) -> list[zipfile.ZipInfo]:
    members = archive.infolist()
    if len(members) > MAX_ZIP_MEMBERS:
        raise LogProblem(
            _t(
                f"{name!r} holds more than {MAX_ZIP_MEMBERS} files. Unzip it and pick the one you need.",
                f"{name!r} berisi lebih dari {MAX_ZIP_MEMBERS} file. Ekstrak dan pilih yang diperlukan.",
            )
        )
    total = sum(m.file_size for m in members)
    packed = sum(m.compress_size for m in members) or 1
    if total > MAX_UNZIPPED_MB * 1024 * 1024 or total / packed > MAX_ZIP_RATIO:
        raise LogProblem(
            _t(
                f"{name!r} unpacks to far more than it holds, which is how harmful zip files look. It was not "
                "opened. Unzip it yourself and upload the file inside.",
                f"{name!r} membengkak jauh saat diekstrak, ciri file zip berbahaya. File tidak dibuka. Ekstrak "
                "sendiri lalu unggah file di dalamnya.",
            )
        )
    return members


def _open_zip(raw: bytes, name: str) -> zipfile.ZipFile:
    try:
        return zipfile.ZipFile(io.BytesIO(raw))
    except zipfile.BadZipFile as err:
        raise LogProblem(
            _t(
                f"{name!r} is not a readable zip or Excel file.",
                f"{name!r} bukan file zip atau Excel yang terbaca.",
            )
        ) from err


def _decode(raw: bytes) -> str:
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16", errors="replace")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")


def _depth(value: Any, level: int = 0) -> int:
    if level > MAX_JSON_DEPTH:
        return level
    if isinstance(value, dict):
        return max([_depth(v, level + 1) for v in value.values()] or [level + 1])
    if isinstance(value, list):
        return max([_depth(v, level + 1) for v in value[:1000]] or [level + 1])
    return level


# ---------------------------------------------------------------------------------------------------
# Raw tables from each format
# ---------------------------------------------------------------------------------------------------


@dataclass
class _Raw:
    frame: pd.DataFrame
    format: str
    bad_lines: list[tuple[int, str]] = field(default_factory=list)
    meta: dict[str, str] = field(default_factory=dict)
    skipped: int = 0
    delimiter: str | None = None
    header: bool = True
    notes: list[str] = field(default_factory=list)


def _is_number(token: str) -> bool:
    token = token.strip().replace(",", ".")
    if not token:
        return False
    try:
        float(token)
    except ValueError:
        return False
    return True


def _split(line: str, delimiter: str | None) -> list[str]:
    if delimiter is None:
        return line.split()
    return next(csv.reader([line], delimiter=delimiter))


def _sniff_delimiter(lines: list[str]) -> str | None:
    best: tuple[float, str | None] = (0.0, None)
    sample = lines[:200]
    for delimiter in (",", ";", "\t", "|"):
        counts = [len(_split(line, delimiter)) for line in sample]
        if not counts:
            continue
        mode, freq = Counter(counts).most_common(1)[0]
        if mode < 2:
            continue
        score = freq / len(counts) * (1 + math.log(mode))
        if score > best[0]:
            best = (score, delimiter)
    if best[1] is not None and best[0] >= 0.6:
        return best[1]
    counts = [len(line.split()) for line in sample]
    mode, freq = Counter(counts).most_common(1)[0]
    if mode >= 2 and freq / len(counts) >= 0.6:
        return None  # whitespace-separated
    raise LogProblem(
        _t(
            "I could not find how the columns are separated. Save the log as CSV, or give the separator: "
            "pm.read_log(file, delimiter=';').",
            "Saya tidak menemukan pemisah kolomnya. Simpan log sebagai CSV, atau sebutkan pemisahnya: "
            "pm.read_log(file, delimiter=';').",
        )
    )


def _table_from_lines(lines: list[str], recipe: Recipe, fmt: str) -> _Raw:
    comment = recipe.comment
    numbered = [
        (i + 1, line)
        for i, line in enumerate(lines)
        if line.strip() and not (comment and line.lstrip().startswith(comment))
    ]
    if not numbered:
        raise LogProblem(_t("The file has no lines with data.", "File ini tidak berisi baris data."))
    texts = [line for _, line in numbered]
    if fmt == "fixed" or recipe.widths:
        return _fixed(numbered, recipe)
    if recipe.delimiter is not None:
        delimiter: str | None = recipe.delimiter
    elif fmt == "whitespace":
        delimiter = None
    else:
        delimiter = _sniff_delimiter(
            texts[: min(len(texts), 400)] if recipe.skip_rows is None else texts[recipe.skip_rows :]
        )
    counts = [len(_split(line, delimiter)) for line in texts]
    if recipe.skip_rows is not None:
        start = recipe.skip_rows
        width = counts[start] if start < len(counts) else 0
    else:
        width = Counter(counts[: min(len(counts), 2000)]).most_common(1)[0][0]
        filled = [sum(1 for t in _split(line, delimiter) if t.strip()) for line in texts]
        start = next(
            (i for i, c in enumerate(counts) if c == width and 2 * (width - filled[i]) < width),
            next(i for i, c in enumerate(counts) if c == width),
        )
    meta: dict[str, str] = {}
    for _, line in numbered[:start]:
        key, sep, value = line.partition(":")
        if sep and key.strip() and len(key) <= 40:
            meta[key.strip()] = value.strip()
    rows = [_split(line, delimiter) for line in texts[start:]]
    header = recipe.header
    if header is None:
        first = rows[0]
        second = rows[1] if len(rows) > 1 else rows[0]
        header = sum(_is_number(t) for t in first) < sum(_is_number(t) for t in second) or not any(
            _is_number(t) for t in first
        )
        if len(rows) == 1:
            header = False
    names = [t.strip() for t in rows[0]] if header else [f"column_{k + 1}" for k in range(width)]
    body = rows[1:] if header else rows
    body_numbers = [n for n, _ in numbered[start + (1 if header else 0) :]]
    good: list[list[str]] = []
    bad: list[tuple[int, str]] = []
    for number, row, raw in zip(body_numbers, body, texts[start + (1 if header else 0) :], strict=True):
        if len(row) == len(names):
            good.append([t.strip() for t in row])
        elif delimiter is None and len(row) > len(names) and len(names) >= 1:
            # whitespace logs: the last column (a message) may hold spaces
            good.append([*[t.strip() for t in row[: len(names) - 1]], " ".join(row[len(names) - 1 :])])
        else:
            bad.append((number, raw.rstrip("\n")[:200]))
    frame = pd.DataFrame(good, columns=_unique(names), dtype="object")
    return _Raw(
        frame,
        "whitespace" if delimiter is None else "delimited",
        bad,
        meta,
        skipped=start,
        delimiter=delimiter,
        header=bool(header),
    )


def _unique(names: Sequence[str]) -> list[str]:
    out: list[str] = []
    for i, name in enumerate(names):
        base = name or f"column_{i + 1}"
        new, k = base, 2
        while new in out:
            new = f"{base}_{k}"
            k += 1
        out.append(new)
    return out


def _fixed(numbered: list[tuple[int, str]], recipe: Recipe) -> _Raw:
    texts = [line.rstrip("\n") for _, line in numbered]
    start = recipe.skip_rows or 0
    if recipe.widths:
        edges = np.cumsum([0, *recipe.widths]).tolist()
        cut = [
            [line[a:b].strip() for a, b in zip(edges[:-1], edges[1:], strict=True)] for line in texts[start:]
        ]
    else:
        frame = pd.read_fwf(io.StringIO("\n".join(texts[start:])), header=None, dtype=str)
        cut = frame.fillna("").astype(str).values.tolist()
    header = recipe.header if recipe.header is not None else not any(_is_number(t) for t in cut[0])
    names = _unique([str(t) for t in cut[0]]) if header else [f"column_{k + 1}" for k in range(len(cut[0]))]
    body = cut[1:] if header else cut
    return _Raw(
        pd.DataFrame(body, columns=names, dtype="object"), "fixed", skipped=start, header=bool(header)
    )


def _key_value(lines: list[str]) -> _Raw:
    records: list[dict[str, str]] = []
    bad: list[tuple[int, str]] = []
    for number, line in enumerate(lines, start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        pairs = _KEY_VALUE.findall(line)
        if not pairs:
            bad.append((number, line[:200]))
            continue
        record: dict[str, str] = {}
        prefix = line[: line.find(pairs[0][0] + "=")].strip(" \t[]-|,;")
        if prefix:
            record["time"] = prefix
        for key, value in pairs:
            record[key] = value.strip("\"'")
        records.append(record)
    return _Raw(pd.DataFrame(records, dtype="object"), "keyvalue", bad)


def _looks_key_value(lines: list[str]) -> bool:
    sample = [line for line in lines[:100] if line.strip()]
    return bool(sample) and sum(len(_KEY_VALUE.findall(line)) >= 2 for line in sample) >= 0.8 * len(sample)


def _json_records(text: str, name: str) -> _Raw:
    stripped = text.lstrip()
    if stripped.startswith("[") or (stripped.startswith("{") and "\n{" not in stripped[:5000]):
        try:
            value = json.loads(text)
        except (ValueError, RecursionError):
            value = None
        if value is not None:
            if _depth(value) > MAX_JSON_DEPTH:
                raise LogProblem(
                    _t(
                        f"{name!r} is nested too deeply to read.",
                        f"{name!r} bersarang terlalu dalam untuk dibaca.",
                    )
                )
            records = _records(value)
            if records is None:
                raise LogProblem(
                    _t(
                        f"{name!r} holds JSON but no list of readings. Each reading should be one object.",
                        f"{name!r} berisi JSON tetapi tanpa daftar pembacaan. Setiap pembacaan sebaiknya satu objek.",
                    )
                )
            return _Raw(pd.json_normalize(records, max_level=3).astype("object"), "json")
    good: list[dict[str, Any]] = []
    bad: list[tuple[int, str]] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except (ValueError, RecursionError):
            bad.append((number, line[:200]))
            continue
        if isinstance(item, dict) and _depth(item) <= MAX_JSON_DEPTH:
            good.append(item)
        else:
            bad.append((number, line[:200]))
    if not good:
        raise LogProblem(
            _t(
                f"{name!r} could not be read as JSON lines.",
                f"{name!r} tidak bisa dibaca sebagai baris JSON.",
            )
        )
    return _Raw(pd.json_normalize(good, max_level=3).astype("object"), "jsonl", bad)


def _records(value: Any) -> list[dict[str, Any]] | None:
    if isinstance(value, list) and value and all(isinstance(v, dict) for v in value):
        return value
    if isinstance(value, dict):
        lists = [
            v for v in value.values() if isinstance(v, list) and v and all(isinstance(i, dict) for i in v)
        ]
        if lists:
            return max(lists, key=len)
        for v in value.values():
            found = _records(v)
            if found is not None:
                return found
    return None


def _excel(raw: bytes, name: str, recipe: Recipe) -> _Raw:
    if name.lower().endswith((".xlsx", ".xlsm")):
        _check_zip(_open_zip(raw, name), name)
    try:
        book = pd.ExcelFile(io.BytesIO(raw))
        frame = pd.read_excel(book, sheet_name=recipe.sheet, header=None, dtype=object)
    except ImportError as err:
        raise LogProblem(
            _t(
                "Reading Excel needs openpyxl: run  %pip install openpyxl",
                "Membaca Excel memerlukan openpyxl: jalankan  %pip install openpyxl",
            )
        ) from err
    except (ValueError, KeyError, IndexError) as err:
        raise LogProblem(
            _t(
                f"{name!r}: the sheet {recipe.sheet!r} could not be read. Check the sheet name or number.",
                f"{name!r}: sheet {recipe.sheet!r} tidak bisa dibaca. Periksa nama atau nomor sheet.",
            )
        ) from err
    except Exception as err:
        raise LogProblem(
            _t(
                f"{name!r} could not be read as Excel. Save it again as .xlsx.",
                f"{name!r} tidak bisa dibaca sebagai Excel. Simpan ulang sebagai .xlsx.",
            )
        ) from err
    frame = frame.dropna(how="all").dropna(axis=1, how="all")
    lines = [
        ",".join("" if pd.isna(v) else str(v).replace(",", " ") for v in row)
        for row in frame.itertuples(index=False)
    ]
    raw_table = _table_from_lines(lines, Recipe(**{**recipe.settings(), "delimiter": ","}), "delimited")
    raw_table.format = "excel"
    raw_table.delimiter = None
    return raw_table


def _pdf(raw: bytes, name: str) -> _Raw:
    try:
        import pdfplumber
    except ImportError as err:
        raise LogProblem(
            _t(
                'Tables in PDF files need pdfplumber: run  %pip install "plainmetrics[logs]"',
                'Tabel di file PDF memerlukan pdfplumber: jalankan  %pip install "plainmetrics[logs]"',
            )
        ) from err
    rows: list[list[str]] = []
    try:
        with pdfplumber.open(io.BytesIO(raw)) as pdf:
            for page in pdf.pages[:MAX_PDF_PAGES]:
                for table in page.extract_tables() or []:
                    rows.extend(["" if c is None else str(c) for c in row] for row in table)
                if not rows:
                    found = page.extract_table({"vertical_strategy": "text", "horizontal_strategy": "text"})
                    rows.extend(["" if c is None else str(c) for c in row] for row in (found or []))
    except LogProblem:  # pragma: no cover - re-raised as it is
        raise
    except Exception as err:
        raise LogProblem(
            _t(f"{name!r} could not be read as a PDF.", f"{name!r} tidak bisa dibaca sebagai PDF.")
        ) from err
    rows = [r for r in rows if any(c.strip() for c in r)]
    if not rows:
        raise LogProblem(
            _t(
                f"No table was found in {name!r}. Scanned pages (pictures) cannot be read yet; that comes in 0.6.0.",
                f"Tidak ada tabel di {name!r}. Halaman hasil pindai (gambar) belum bisa dibaca; itu hadir di 0.6.0.",
            )
        )
    width = Counter(len(r) for r in rows).most_common(1)[0][0]
    rows = [r for r in rows if len(r) == width]
    header = rows[0]
    body = [r for r in rows[1:] if r != header]  # tables split over pages repeat their header
    return _Raw(pd.DataFrame(body, columns=_unique([h.strip() for h in header]), dtype="object"), "pdf")


# ---------------------------------------------------------------------------------------------------
# Turning text into numbers, times and units
# ---------------------------------------------------------------------------------------------------


def _numbers(column: pd.Series, decimal: str) -> tuple[pd.Series, int]:
    """The column as numbers and how many filled cells were not numbers."""
    text = column.astype("string").str.strip()
    text = text.mask(text.isin(["", "nan", "NaN", "NA", "N/A", "null", "None", "-", "--"]))
    filled = int(text.notna().sum())
    if filled == 0:
        return pd.Series(np.nan, index=column.index), 0
    if decimal == "auto":
        has_comma = bool(text.str.contains(",", regex=False).fillna(False).any())
        dot_decimal = bool(text.str.fullmatch(r"-?\d+\.\d+").fillna(False).any())
        use_comma = has_comma and not dot_decimal
    else:
        use_comma = decimal == ","
    if use_comma:
        text = text.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
    numbers = pd.to_numeric(text, errors="coerce")
    return numbers.astype(float), filled - int(numbers.notna().sum())


def _split_unit(name: str) -> tuple[str, str]:
    match = _UNIT.match(name)
    if match and match.group(1).strip():
        return match.group(1).strip(), match.group(2).strip()
    return name, ""


def _has_word(name: str, words: Iterable[str]) -> bool:
    parts = set(re.split(r"[^a-z0-9]+", name.lower()))
    return any(w in parts for w in words)


def _parse_times(values: pd.Series, recipe: Recipe, notes: list[str]) -> tuple[pd.Series, bool | None]:
    text = values.astype("string").str.strip()
    if recipe.time_format:
        times = pd.to_datetime(text, format=recipe.time_format, errors="coerce")
        return times, recipe.day_first
    # Indonesian clocks write 09.15.01 for 09:15:01
    text = text.str.replace(
        r"(?<=\s)(\d{1,2})\.(\d{2})(?:\.(\d{2}))?(?=\s|$)",
        lambda m: f"{m.group(1)}:{m.group(2)}" + (f":{m.group(3)}" if m.group(3) else ""),
        regex=True,
    )
    day_first = recipe.day_first
    if day_first is None:
        first_parts = text.str.extract(r"^(\d{1,2})[/.-](\d{1,2})[/.-]\d{2,4}")
        if first_parts.notna().all(axis=1).any():
            a = pd.to_numeric(first_parts[0], errors="coerce")
            b = pd.to_numeric(first_parts[1], errors="coerce")
            if bool((a > 12).any()):
                day_first = True
            elif bool((b > 12).any()):
                day_first = False
            else:
                day_first = True
                notes.append(
                    _t(
                        "Dates such as 03/04 could be 3 April or March 4; I read them as day/month. If that is "
                        "wrong, read again with day_first=False.",
                        "Tanggal seperti 03/04 bisa 3 April atau 4 Maret; saya baca sebagai hari/bulan. Jika "
                        "salah, baca ulang dengan day_first=False.",
                    )
                )
    try:
        times = pd.to_datetime(text, format="ISO8601", errors="coerce")
        if times.notna().mean() < 0.9:
            raise ValueError
    except (ValueError, TypeError):
        with np.errstate(all="ignore"):
            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    times = pd.to_datetime(text, dayfirst=bool(day_first), errors="coerce", format="mixed")
                except (ValueError, TypeError):  # pandas < 2 has no "mixed"
                    times = pd.to_datetime(text, dayfirst=bool(day_first), errors="coerce")
    return times, day_first


def _to_zone(times: pd.Series, timezone: str | None) -> pd.Series:
    if timezone is None:
        return times
    try:
        if getattr(times.dt, "tz", None) is None:
            return times.dt.tz_localize(timezone, ambiguous="NaT", nonexistent="NaT")
        return times.dt.tz_convert(timezone)
    except Exception as err:
        raise LogProblem(
            _t(
                f"Unknown time zone {timezone!r}. Use a name such as 'Asia/Jakarta' (WIB), 'Asia/Makassar' (WITA), "
                "'Asia/Jayapura' (WIT) or 'UTC'.",
                f"Zona waktu {timezone!r} tidak dikenal. Pakai nama seperti 'Asia/Jakarta' (WIB), "
                "'Asia/Makassar' (WITA), 'Asia/Jayapura' (WIT) atau 'UTC'.",
            )
        ) from err


def _mixed_offsets(text: pd.Series) -> bool:
    found = text.astype("string").str.extract(r"(Z|[+-]\d{2}:?\d{2})\s*$")[0].dropna()
    return bool(found.nunique() > 1)


# ---------------------------------------------------------------------------------------------------
# The result
# ---------------------------------------------------------------------------------------------------


@dataclass
class LogCheck:
    """ "Show what I read": what :func:`read_log` read and what looks wrong. Print it."""

    name: str
    format: str
    rows: int
    columns: list[str]
    time: str | None
    start: Any
    end: Any
    source: str | None
    status: str | None
    numbers: list[str]
    units: dict[str, str]
    findings: list[str]
    notes: list[str]
    bad_examples: list[tuple[int, str]]
    confirmed: bool

    @property
    def ok(self) -> bool:
        """True when nothing looks wrong."""
        return not self.findings

    def __str__(self) -> str:
        lang = _config.language
        head = _in(_t(f"What I read: {self.name}", f"Yang saya baca: {self.name}"), lang)
        lines = [head, "=" * len(head)]
        lines.append(
            _in(
                _t(
                    f"Format: {self.format}. Rows: {self.rows}. Columns: {', '.join(self.columns)}",
                    f"Format: {self.format}. Baris: {self.rows}. Kolom: {', '.join(self.columns)}",
                ),
                lang,
            )
        )
        if self.time:
            lines.append(
                _in(
                    _t(
                        f"Time column: {self.time}, from {self.start} to {self.end}",
                        f"Kolom waktu: {self.time}, dari {self.start} sampai {self.end}",
                    ),
                    lang,
                )
            )
        else:
            lines.append(_in(_t("No time column was found.", "Kolom waktu tidak ditemukan."), lang))
        if self.source:
            lines.append(
                _in(_t(f"Machine/sensor column: {self.source}", f"Kolom mesin/sensor: {self.source}"), lang)
            )
        if self.status:
            lines.append(
                _in(_t(f"Status/event column: {self.status}", f"Kolom status/kejadian: {self.status}"), lang)
            )
        if self.numbers:
            shown = [f"{n} [{self.units[n]}]" if n in self.units else n for n in self.numbers]
            lines.append(_in(_t("Readings (numbers): ", "Pembacaan (angka): "), lang) + ", ".join(shown))
        for note in self.notes:
            lines.append("- " + _in(note, lang))
        lines.append("")
        if self.findings:
            lines.append(_in(_t("Please look at these:", "Mohon periksa ini:"), lang))
            lines.extend("  [!] " + _in(f, lang) for f in self.findings)
            for number, raw in self.bad_examples[:5]:
                lines.append(f"      {_in(_t('line', 'baris'), lang)} {number}: {raw}")
        else:
            lines.append(_in(_t("[ok] Nothing looks wrong.", "[ok] Tidak ada yang tampak salah."), lang))
        lines.append("")
        if self.confirmed:
            lines.append(
                _in(
                    _t(
                        "Confirmed. Next: print(log.suggest())",
                        "Sudah dikonfirmasi. Berikutnya: print(log.suggest())",
                    ),
                    lang,
                )
            )
        else:
            lines.append(
                _in(
                    _t(
                        "If this is right, confirm it: log.confirm(). If not, read again with settings, for "
                        "example pm.read_log(file, delimiter=';', time=['date', 'time'], day_first=False).",
                        "Jika sudah benar, konfirmasi: log.confirm(). Jika belum, baca ulang dengan pengaturan, "
                        "misalnya pm.read_log(file, delimiter=';', time=['date', 'time'], day_first=False).",
                    ),
                    lang,
                )
            )
        return "\n".join(lines)

    __repr__ = __str__


@dataclass
class Downtime:
    """Running and stopped time from a status column. Print it.

    MTBF (mean time between failures) = running time / number of stops; MTTR (mean time to
    repair) = stopped time / number of stop periods; availability = running / (running + stopped)
    = MTBF / (MTBF + MTTR) (Ebeling, *An Introduction to Reliability and Maintainability
    Engineering*, ch. 12). Times are in hours. Each row lasts until the next row of the same machine.
    """

    table: pd.DataFrame
    periods: pd.DataFrame
    stop_states: list[str]

    def __str__(self) -> str:
        lang = _config.language
        head = _in(_t("Downtime from the log", "Waktu henti dari log"), lang)
        lines = [head, "=" * len(head)]
        for row in self.table.itertuples(index=False):
            availability = "-" if math.isnan(row.availability) else f"{row.availability:.1%}"
            mtbf = "-" if math.isnan(row.mtbf_hours) else f"{row.mtbf_hours:.2f}"
            mttr = "-" if math.isnan(row.mttr_hours) else f"{row.mttr_hours:.2f}"
            lines.append(
                _in(
                    _t(
                        f"{row.source}: running {row.running_hours:.2f} h, stopped {row.stopped_hours:.2f} h, "
                        f"{row.stops} stop(s). Availability {availability}, MTBF {mtbf} h, MTTR {mttr} h.",
                        f"{row.source}: jalan {row.running_hours:.2f} jam, berhenti {row.stopped_hours:.2f} jam, "
                        f"{row.stops} kali berhenti. Ketersediaan {availability}, MTBF {mtbf} jam, MTTR {mttr} jam.",
                    ),
                    lang,
                )
            )
        lines.append("")
        lines.append(
            _in(
                _t(
                    f"Stopped means status {self.stop_states}. Availability is the share of time the machine could "
                    "run. Low availability with short MTTR means many small stops: look at the event codes "
                    "(log.events()). Long MTTR means slow repairs: look at spare parts and staffing. For failure "
                    "patterns over time, fit a Weibull model to the running times (log.downtime().periods).",
                    f"Berhenti berarti status {self.stop_states}. Ketersediaan adalah porsi waktu mesin bisa "
                    "jalan. Ketersediaan rendah dengan MTTR pendek berarti banyak henti kecil: lihat kode kejadian "
                    "(log.events()). MTTR panjang berarti perbaikan lambat: periksa suku cadang dan tenaga. Untuk "
                    "pola kerusakan, pasang model Weibull pada waktu jalan (log.downtime().periods).",
                ),
                lang,
            )
        )
        return "\n".join(lines)

    __repr__ = __str__


@dataclass
class LogAdvice:
    """What to do with a log: suggestions with the code for each. Print it."""

    items: list[tuple[str, str]]

    def __str__(self) -> str:
        lang = _config.language
        head = _in(_t("What you can do with this log", "Yang bisa dilakukan dengan log ini"), lang)
        lines = [head, "=" * len(head)]
        for i, (what, code) in enumerate(self.items, start=1):
            lines.append(f"{i}. {_in(what, lang)}")
            if code:
                lines.append(f"     {code}")
        return "\n".join(lines)

    __repr__ = __str__


class LogData:
    """A log read by :func:`read_log`: the neat table, the tidy form, the check and the recipe.

    Attributes
    ----------
    table : pandas.DataFrame
        One row per log line: ``time`` first (when found), then the machine, status and readings.
    recipe : Recipe
        The settings used; save it with :meth:`save_recipe`.
    units : dict
        Column -> unit.
    confirmed : bool
        Set by :meth:`confirm`; the analyses wait for it.
    """

    def __init__(
        self,
        table: pd.DataFrame,
        recipe: Recipe,
        *,
        name: str,
        fmt: str,
        units: dict[str, str],
        numbers: list[str],
        bad_lines: list[tuple[int, str]],
        notes: list[str],
        text_in_numbers: dict[str, int],
        missing_times: int,
        meta: dict[str, str],
    ) -> None:
        self.table = table
        self.recipe = recipe
        self.name = name
        self.format = fmt
        self.units = units
        self.numbers = numbers
        self.bad_lines = bad_lines
        self.notes = notes
        self.text_in_numbers = text_in_numbers
        self.missing_times = missing_times
        self.meta = meta
        self.confirmed = False

    def __repr__(self) -> str:
        return str(self.check())

    @property
    def time(self) -> str | None:
        return "time" if "time" in self.table.columns else None

    @property
    def tidy(self) -> pd.DataFrame:
        """The long form: one row per reading, columns time, source, variable, value, unit, status."""
        frame = self.table
        keep = [c for c in ("time", "source", "status") if c in frame.columns]
        if not self.numbers:
            return pd.DataFrame(columns=["time", "source", "variable", "value", "unit", "status"])
        long = frame[keep + self.numbers].melt(id_vars=keep, value_vars=self.numbers, var_name="variable")
        long["unit"] = long["variable"].map(lambda v: self.units.get(v, ""))
        for column in ("time", "source", "status"):
            if column not in long.columns:
                long[column] = pd.NA if column != "source" else (self.recipe.name or self.name)
        return long[["time", "source", "variable", "value", "unit", "status"]].reset_index(drop=True)

    # ------------------------------------------------------------------------------ checking

    def check(self) -> LogCheck:
        """ "Show what I read": the columns found and anything that looks wrong."""
        frame = self.table
        findings: list[str] = []
        if self.bad_lines:
            findings.append(
                _t(
                    f"{len(self.bad_lines)} line(s) did not fit the columns and were left out (first ones below).",
                    f"{len(self.bad_lines)} baris tidak cocok dengan kolomnya dan tidak dipakai (contoh di bawah).",
                )
            )
        if self.missing_times:
            findings.append(
                _t(
                    f"{self.missing_times} row(s) have no readable time.",
                    f"{self.missing_times} baris tidak punya waktu yang terbaca.",
                )
            )
        for column, count in self.text_in_numbers.items():
            findings.append(
                _t(
                    f"{column}: {count} cell(s) hold text instead of a number; they were left empty.",
                    f"{column}: {count} sel berisi teks, bukan angka; sel itu dikosongkan.",
                )
            )
        duplicates = int(frame.duplicated().sum())
        if duplicates:
            findings.append(
                _t(
                    f"{duplicates} row(s) are exact copies of an earlier row (the log may have been saved twice).",
                    f"{duplicates} baris adalah salinan persis baris sebelumnya (log mungkin tersimpan dua kali).",
                )
            )
        if self.time:
            findings.extend(self._time_findings())
        findings.extend(self._impossible())
        start = end = None
        if self.time and frame["time"].notna().any():
            start, end = frame["time"].min(), frame["time"].max()
        return LogCheck(
            name=self.recipe.name or self.name,
            format=self.format,
            rows=len(frame),
            columns=[str(c) for c in frame.columns],
            time=self.time,
            start=start,
            end=end,
            source="source" if "source" in frame.columns else None,
            status="status" if "status" in frame.columns else None,
            numbers=list(self.numbers),
            units=dict(self.units),
            findings=findings,
            notes=list(self.notes),
            bad_examples=self.bad_lines[:5],
            confirmed=self.confirmed,
        )

    def _groups(self) -> Iterable[tuple[str, pd.DataFrame]]:
        if "source" in self.table.columns:
            for key, part in self.table.groupby("source", sort=True, dropna=False):
                yield str(key), part
        else:
            yield self.recipe.name or self.name, self.table

    def _time_findings(self) -> list[str]:
        out: list[str] = []
        repeats = 0
        backwards = 0
        gaps: list[tuple[str, pd.Timedelta, Any]] = []
        for key, part in self._groups():
            times = part["time"].dropna()
            backwards += int((times.diff().dt.total_seconds() < 0).sum())
            ordered = times.sort_values()
            repeats += int(ordered.duplicated().sum())
            steps = ordered.diff().dropna()
            steps = steps[steps > pd.Timedelta(0)]
            if len(steps) >= 5:
                usual = steps.median()
                big = steps[steps > 3 * usual]
                for when, size in big.items():
                    gaps.append((key, size, ordered.loc[when] - size))
        if backwards:
            out.append(
                _t(
                    f"The time goes backwards {backwards} time(s) (rows out of order, or the clock was reset). "
                    "The analyses sort by time.",
                    f"Waktunya mundur {backwards} kali (baris tidak urut, atau jam disetel ulang). "
                    "Analisis mengurutkan menurut waktu.",
                )
            )
        if repeats:
            out.append(
                _t(
                    f"{repeats} time stamp(s) appear more than once for the same machine.",
                    f"{repeats} cap waktu muncul lebih dari sekali untuk mesin yang sama.",
                )
            )
        if gaps:
            largest = max(gaps, key=lambda g: g[1])
            out.append(
                _t(
                    f"{len(gaps)} gap(s) in the log, longer than 3 times the usual step; the longest is "
                    f"{largest[1]} after {largest[2]} ({largest[0]}). The machine or the logger may have been off.",
                    f"{len(gaps)} celah di log, lebih dari 3 kali jarak biasanya; yang terpanjang {largest[1]} "
                    f"setelah {largest[2]} ({largest[0]}). Mesin atau pencatatnya mungkin mati.",
                )
            )
        return out

    def _limits(self) -> dict[str, tuple[float | None, float | None]]:
        limits: dict[str, tuple[float | None, float | None]] = {}
        for column in self.numbers:
            unit = self.units.get(column, "").lower().replace(" ", "")
            if unit == "%":
                limits[column] = (0.0, 100.0)
            elif unit in ("°c", "degc", "c", "celsius"):
                limits[column] = (-273.15, None)
            elif unit in ("k", "kelvin", "°f", "degf", "f") and unit.endswith("k"):
                limits[column] = (0.0, None)
            elif unit in ("°f", "degf", "f"):
                limits[column] = (-459.67, None)
            elif unit in (
                "rpm",
                "pcs",
                "pc",
                "unit",
                "units",
                "count",
                "kg",
                "g",
                "t",
                "ton",
                "l",
                "m3",
                "bar(a)",
            ):
                limits[column] = (0.0, None)
        for column, pair in self.recipe.limits.items():
            if column in self.numbers:
                low, high = pair
                limits[column] = (low, high)
        return limits

    def _impossible(self) -> list[str]:
        out: list[str] = []
        for column, (low, high) in self._limits().items():
            values = self.table[column]
            below = int((values < low).sum()) if low is not None else 0
            above = int((values > high).sum()) if high is not None else 0
            if below or above:
                rng = f"{'-inf' if low is None else f'{low:g}'} .. {'inf' if high is None else f'{high:g}'}"
                out.append(
                    _t(
                        f"{column}: {below + above} reading(s) outside the possible range {rng}. Check the sensor, "
                        "or set limits in the recipe.",
                        f"{column}: {below + above} pembacaan di luar rentang yang mungkin {rng}. Periksa "
                        "sensornya, atau atur batas di resep.",
                    )
                )
        return out

    def confirm(self) -> LogData:
        """Say that what was read is right. The analyses (:meth:`suggest`, ...) wait for this."""
        self.confirmed = True
        return self

    def _need_confirm(self) -> None:
        if not self.confirmed:
            raise LogProblem(
                _t(
                    "Look at what was read first (print(log.check())). If it is right, run log.confirm() and try again.",
                    "Periksa dulu apa yang terbaca (print(log.check())). Jika sudah benar, jalankan log.confirm() "
                    "lalu coba lagi.",
                )
            )

    # ------------------------------------------------------------------------------ log analyses

    def events(self) -> pd.DataFrame:
        """How often each status or event code appears, most frequent first, with the cumulative share.

        The order of a Pareto chart: the few codes at the top usually explain most of the events.
        """
        self._need_confirm()
        if "status" not in self.table.columns:
            raise LogProblem(
                _t(
                    "This log has no status or event column. Name it: pm.read_log(file, status='alarm_code').",
                    "Log ini tidak punya kolom status atau kejadian. Sebutkan: pm.read_log(file, status='kode_alarm').",
                )
            )
        counts = self.table["status"].dropna().astype(str).value_counts()
        frame = pd.DataFrame({"code": counts.index, "count": counts.to_numpy()})
        total = frame["count"].sum()
        frame["percent"] = 100 * frame["count"] / total
        frame["cumulative_percent"] = frame["percent"].cumsum()
        return frame

    def _states(self, stop: Sequence[str] | None) -> list[str]:
        values = [str(v) for v in self.table["status"].dropna().unique()]
        if stop:
            return [str(s) for s in stop]
        if self.recipe.stop_states:
            return list(self.recipe.stop_states)
        if self.recipe.run_states:
            return [v for v in values if v not in self.recipe.run_states]
        found = [v for v in values if _has_word(v, _STOP_WORDS)]
        runs = [v for v in values if _has_word(v, _RUN_WORDS)]
        if not found and runs:
            found = [v for v in values if v not in runs]
        if not found and not runs:
            raise LogProblem(
                _t(
                    f"I could not tell which status values mean 'stopped' ({values[:10]}). Name them: "
                    "log.downtime(stop=['E01', 'E02']).",
                    f"Saya tidak tahu nilai status mana yang berarti 'berhenti' ({values[:10]}). Sebutkan: "
                    "log.downtime(stop=['E01', 'E02']).",
                )
            )
        return found

    def downtime(self, stop: Sequence[str] | None = None) -> Downtime:
        """Running and stopped time, stops, MTBF, MTTR and availability per machine.

        Parameters
        ----------
        stop : list of str, optional
            The status values that mean "stopped". Found from words such as stop, fault, alarm,
            off, mati, rusak when left out (or from the recipe).
        """
        self._need_confirm()
        if self.time is None or "status" not in self.table.columns:
            raise LogProblem(
                _t(
                    "Downtime needs a time column and a status column.",
                    "Waktu henti memerlukan kolom waktu dan kolom status.",
                )
            )
        states = self._states(stop)
        rows = []
        periods = []
        for key, part in self._groups():
            part = part.dropna(subset=["time"]).sort_values("time", kind="stable")
            hours = (part["time"].shift(-1) - part["time"]).dt.total_seconds() / 3600
            down = part["status"].astype(str).isin(states)
            hours = hours.iloc[:-1]
            down_used = down.iloc[:-1]
            running = float(hours[~down_used].sum())
            stopped = float(hours[down_used].sum())
            change = down_used.ne(down_used.shift(fill_value=False))
            down_periods = int((change & down_used).sum())
            label = (~down_used).ne((~down_used).shift()).cumsum()
            for _, block in hours.groupby(label):
                state_down = bool(down_used.loc[block.index[0]])
                periods.append(
                    {
                        "source": key,
                        "start": part["time"].loc[block.index[0]],
                        "state": "stopped" if state_down else "running",
                        "hours": float(block.sum()),
                    }
                )
            total = running + stopped
            rows.append(
                {
                    "source": key,
                    "running_hours": running,
                    "stopped_hours": stopped,
                    "stops": down_periods,
                    "availability": running / total if total > 0 else math.nan,
                    "mtbf_hours": running / down_periods if down_periods else math.nan,
                    "mttr_hours": stopped / down_periods if down_periods else math.nan,
                }
            )
        return Downtime(pd.DataFrame(rows), pd.DataFrame(periods), states)

    def trends(self, alpha: float = 0.05) -> pd.DataFrame:
        """For each reading: does it drift up or down (Mann-Kendall test), and how many odd values?

        ``kendall_s`` is Mann-Kendall's S (positive = rising); ``p_value`` matches R
        ``Kendall::MannKendall`` / ``cor.test(..., method="kendall", exact=FALSE)``.

        Odd values have a modified z-score above 3.5 (Iglewicz and Hoaglin): ``0.6745 * |x - median| / MAD``.
        """
        self._need_confirm()
        from .nonparametric import mann_kendall

        frame = self.table.sort_values("time", kind="stable") if self.time else self.table
        rows = []
        for column in self.numbers:
            values = frame[column].dropna().to_numpy(dtype=float)
            row: dict[str, Any] = {"variable": column, "n": len(values)}
            if len(values) >= 8 and np.ptp(values) > 0:
                test = mann_kendall(values, alpha=alpha)
                s_value = float(test.statistic) if test.statistic is not None else math.nan
                row["trend"] = (
                    ("rising" if s_value > 0 else "falling")
                    if (test.p_value is not None and test.p_value < alpha)
                    else "none"
                )
                row["kendall_s"] = s_value
                row["p_value"] = test.p_value
            else:
                row.update({"trend": "too few values", "kendall_s": math.nan, "p_value": math.nan})
            if len(values):
                median = float(np.median(values))
                mad = float(np.median(np.abs(values - median)))
                score = 0.6745 * np.abs(values - median) / mad if mad > 0 else np.zeros(len(values))
                row["odd_values"] = int((score > 3.5).sum())
            else:
                row["odd_values"] = 0
            rows.append(row)
        return pd.DataFrame(rows, columns=["variable", "n", "trend", "kendall_s", "p_value", "odd_values"])

    def durations(self, start: str, end: str, *, by: str | None = None) -> pd.DataFrame:
        """Time from each ``start`` event to the next ``end`` event (queue, cycle or repair times), in minutes.

        Parameters
        ----------
        start, end : str
            Status values, such as "ARRIVE" and "SERVED", or "E01" and "RESET".
        by : str, optional
            A column that links the two events (an order number); by machine otherwise.
        """
        self._need_confirm()
        if self.time is None or "status" not in self.table.columns:
            raise LogProblem(
                _t(
                    "Durations need a time column and a status column.",
                    "Durasi memerlukan kolom waktu dan status.",
                )
            )
        frame = self.table.dropna(subset=["time"]).sort_values("time", kind="stable")
        key = by or ("source" if "source" in frame.columns else None)
        if key is not None and key not in frame.columns:
            raise LogProblem(_t(f"There is no column {key!r}.", f"Tidak ada kolom {key!r}."))
        groups = frame.groupby(key, sort=True) if key else [("all", frame)]
        rows = []
        for name, part in groups:
            opened: Any = None
            for when, status in zip(part["time"], part["status"].astype(str), strict=True):
                if status == start and opened is None:
                    opened = when
                elif status == end and opened is not None:
                    rows.append(
                        {
                            "group": name,
                            "start": opened,
                            "end": when,
                            "minutes": (when - opened).total_seconds() / 60,
                        }
                    )
                    opened = None
        if not rows:
            raise LogProblem(
                _t(
                    f"No {start!r} event was followed by an {end!r} event.",
                    f"Tidak ada kejadian {start!r} yang diikuti kejadian {end!r}.",
                )
            )
        return pd.DataFrame(rows)

    def suggest(self) -> LogAdvice:
        """What to do with this log, with the code for each step (needs :meth:`confirm` first)."""
        self._need_confirm()
        import plainmetrics

        items: list[tuple[str, str]] = []
        has_status = "status" in self.table.columns
        if has_status and self.time:
            items.append(
                (
                    _t(
                        "Downtime: running and stopped hours, number of stops, MTBF, MTTR and availability.",
                        "Waktu henti: jam jalan dan berhenti, jumlah henti, MTBF, MTTR dan ketersediaan.",
                    ),
                    "print(log.downtime())",
                )
            )
        if has_status:
            code = "log.events()"
            if hasattr(plainmetrics, "pareto"):
                code += "   # chart: pm.pareto(log.events().set_index('code')['count'])"
            items.append(
                (
                    _t(
                        "Event codes, most frequent first (Pareto): fix the top few to remove most stops.",
                        "Kode kejadian, dari yang paling sering (Pareto): perbaiki beberapa teratas untuk "
                        "menghilangkan sebagian besar henti.",
                    ),
                    code,
                )
            )
        if self.numbers:
            first = self.numbers[0]
            items.append(
                (
                    _t(
                        "Trends and odd values: does a reading drift over time (Mann-Kendall), and which readings "
                        "are far from the rest?",
                        "Tren dan nilai janggal: apakah pembacaan bergeser dari waktu ke waktu (Mann-Kendall), "
                        "dan pembacaan mana yang jauh dari lainnya?",
                    ),
                    "log.trends()",
                )
            )
            if hasattr(plainmetrics, "control_chart"):
                items.append(
                    (
                        _t(
                            "Control chart: is the process stable, or are there special causes?",
                            "Diagram kendali: apakah proses stabil, atau ada penyebab khusus?",
                        ),
                        f"pm.control_chart(log.table[{first!r}])",
                    )
                )
            else:
                items.append(
                    (
                        _t(
                            "Control chart (Engineering & quality module): is the process stable?",
                            "Diagram kendali (modul Teknik & mutu): apakah proses stabil?",
                        ),
                        "",
                    )
                )
            if hasattr(plainmetrics, "capability"):
                items.append(
                    (
                        _t(
                            "Capability: does the reading stay inside its specification limits (Cp, Cpk)?",
                            "Kapabilitas: apakah pembacaan tetap di dalam batas spesifikasi (Cp, Cpk)?",
                        ),
                        f"pm.capability(log.table[{first!r}], lsl=..., usl=...)",
                    )
                )
        if has_status and self.time:
            codes = [str(c) for c in self.table["status"].dropna().astype(str).value_counts().index]
            begin = next(
                (c for c in codes if _has_word(c, _STOP_WORDS) or not _has_word(c, _RUN_WORDS)), codes[-1]
            )
            finish = next((c for c in codes if c != begin), begin)
            items.append(
                (
                    _t(
                        "Queue, cycle or repair times: the time from one event to the next.",
                        "Waktu antre, siklus atau perbaikan: waktu dari satu kejadian ke kejadian berikutnya.",
                    ),
                    f"log.durations(start={begin!r}, end={finish!r})",
                )
            )
        items.append(
            (
                _t("A one-page Word report of all this.", "Laporan Word satu halaman untuk semua ini."),
                "log.save_word('log_report.docx')",
            )
        )
        items.append(
            (
                _t(
                    "Save the reading settings for this machine, to read its next log the same way.",
                    "Simpan pengaturan baca untuk mesin ini, agar log berikutnya terbaca dengan cara yang sama.",
                ),
                "log.save_recipe('machine_recipe.json')",
            )
        )
        return LogAdvice(items)

    def summary(self, stop: Sequence[str] | None = None) -> LogSummary:
        """Everything for this log in one printout: what was read, downtime, event codes, trends, next steps."""
        self._need_confirm()
        return LogSummary(self, list(stop) if stop else None)

    # ------------------------------------------------------------------------------ saving

    def save_recipe(self, path: str | PathLike[str]) -> Path:
        """Save the reading settings (the recipe) as ``.json`` or ``.yaml``."""
        return self.recipe.save(path)

    def save_word(
        self, path: str | PathLike[str] = "log_report.docx", *, language: str | None = None
    ) -> Path:
        """A one-page Word report: what was read, downtime, top event codes, trends and next steps."""
        self._need_confirm()
        from ._log_word import log_word_report

        return log_word_report(self, path, language=language)


@dataclass
class LogSummary:
    """What :meth:`LogData.summary` returns. Print it; ``.save_word(path)`` makes the one-page report."""

    log: LogData
    stop: list[str] | None = None

    def __str__(self) -> str:
        lang = _config.language
        parts = [str(self.log.check())]
        has_status = "status" in self.log.table.columns
        if has_status and self.log.time:
            try:
                parts.append(str(self.log.downtime(stop=self.stop)))
            except LogProblem as err:
                parts.append(str(err))
        if has_status:
            head = _in(_t("Event codes, most frequent first", "Kode kejadian, dari yang paling sering"), lang)
            parts.append(
                head
                + "\n"
                + "=" * len(head)
                + "\n"
                + self.log.events().head(10).round(1).to_string(index=False)
            )
        if self.log.numbers:
            head = _in(_t("Trends and odd values", "Tren dan nilai janggal"), lang)
            parts.append(
                head + "\n" + "=" * len(head) + "\n" + self.log.trends().round(4).to_string(index=False)
            )
        parts.append(str(self.log.suggest()))
        return "\n\n".join(parts)

    __repr__ = __str__

    def save_word(
        self, path: str | PathLike[str] = "log_report.docx", *, language: str | None = None
    ) -> Path:
        """The one-page Word report of the log."""
        return self.log.save_word(path, language=language)


# ---------------------------------------------------------------------------------------------------
# read_log
# ---------------------------------------------------------------------------------------------------


def _source_bytes(source: Any, name: str | None) -> tuple[bytes, str]:
    if isinstance(source, (bytes, bytearray)):
        if len(source) > MAX_LOG_MB * 1024 * 1024:
            raise LogProblem(
                _t(f"The file is larger than {MAX_LOG_MB} MB.", f"File lebih besar dari {MAX_LOG_MB} MB.")
            )
        return bytes(source), name or "upload.txt"
    if isinstance(source, (str, PathLike)):
        if _URL.match(str(source)):
            _refuse_url()
        path = Path(source)
        if path.suffix.lower() not in LOG_TYPES:
            raise LogProblem(
                _t(
                    f"{path.name!r} is not a log type plainmetrics reads ({', '.join(LOG_TYPES)}). Save or rename "
                    "it as .csv or .txt.",
                    f"{path.name!r} bukan jenis log yang dibaca plainmetrics ({', '.join(LOG_TYPES)}). Simpan "
                    "atau ganti namanya menjadi .csv atau .txt.",
                )
            )
        return _file_bytes(path), path.name
    raise LogProblem(
        _t(
            "Give the log's file name in quotes, like pm.read_log('machine3.csv').",
            "Tulis nama file log dalam tanda kutip, seperti pm.read_log('mesin3.csv').",
        )
    )


def _raw_table(raw: bytes, name: str, recipe: Recipe) -> _Raw:
    suffix = Path(name).suffix.lower()
    fmt = recipe.format
    if suffix == ".zip":
        archive = _open_zip(raw, name)
        members = [m for m in _check_zip(archive, name) if not m.is_dir()]
        texts = [
            m for m in members if Path(m.filename).suffix.lower() in (".txt", ".csv", ".log", ".tsv", ".json")
        ]
        if not texts:
            raise LogProblem(
                _t(
                    f"{name!r} holds no text or CSV file to read.",
                    f"{name!r} tidak berisi file teks atau CSV.",
                )
            )
        chosen = next(
            (m for m in texts if "chat" in m.filename.lower()), max(texts, key=lambda m: m.file_size)
        )
        with archive.open(chosen) as handle:
            inner = handle.read(MAX_UNZIPPED_MB * 1024 * 1024 + 1)
        return _raw_table(inner, Path(chosen.filename).name, recipe)
    if fmt == "excel" or (fmt == "auto" and suffix in (".xlsx", ".xlsm", ".xls")):
        return _excel(raw, name, recipe)
    if fmt == "pdf" or (fmt == "auto" and suffix == ".pdf"):
        return _pdf(raw, name)
    text = _decode(raw)
    lines = text.splitlines()
    if len(lines) > MAX_ROWS:
        raise LogProblem(
            _t(
                f"{name!r} has more than {MAX_ROWS:,} lines. Split it (for example one file per week).",
                f"{name!r} punya lebih dari {MAX_ROWS:,} baris. Pecah (misalnya satu file per minggu).",
            )
        )
    if fmt == "whatsapp" or (fmt == "auto" and _looks_whatsapp(lines)):
        return _Raw(whatsapp_table(lines), "whatsapp")
    if fmt in ("json", "jsonl") or (
        fmt == "auto" and (suffix in (".json", ".jsonl", ".ndjson") or text.lstrip()[:1] in ("[", "{"))
    ):
        return _json_records(text, name)
    if fmt == "keyvalue" or (fmt == "auto" and _looks_key_value(lines)):
        return _key_value(lines)
    if fmt == "auto" and suffix == ".tsv" and recipe.delimiter is None:
        recipe = Recipe(**{**recipe.settings(), "delimiter": "\t"})
    return _table_from_lines(lines, recipe, "auto" if fmt == "auto" else fmt)


def read_log(
    source: str | PathLike[str] | bytes | pd.DataFrame,
    recipe: Recipe | Mapping[str, Any] | str | PathLike[str] | None = None,
    *,
    name: str | None = None,
    show: bool = True,
    **settings: Any,
) -> LogData:
    """Read a machine, PLC or sensor log (or a messy export) into a neat table, and show what was read.

    Parameters
    ----------
    source : file name, bytes or DataFrame
        The log: ``.csv``, ``.tsv``, ``.txt``, ``.log``, ``.dat`` (any separator, fixed width or
        ``key=value``), ``.json``/``.jsonl``, ``.xlsx``/``.xls``, ``.pdf`` (a table in the PDF; needs
        pdfplumber), a WhatsApp chat export (``.txt`` or ``.zip``), or a zip holding one of these.
        A table you already loaded works too.
    recipe : Recipe, dict or file name, optional
        Saved reading settings for this machine (see :class:`Recipe`).
    name : str, optional
        A name for the log when ``source`` is bytes.
    show : bool, default True
        Print what was read (:meth:`LogData.check`).
    **settings
        Any :class:`Recipe` setting, for this one read, for example ``delimiter=";"``,
        ``time=["date", "time"]``, ``day_first=False``, ``timezone="Asia/Jakarta"``,
        ``status="alarm"``, ``limits={"temp_c": [0, 150]}``.

    Returns
    -------
    LogData
        ``.table`` (neat table), ``.tidy`` (one row per reading), ``.check()``, ``.confirm()``,
        then ``.suggest()``, ``.downtime()``, ``.events()``, ``.trends()``, ``.save_word()``,
        ``.save_recipe()``.

    Raises
    ------
    LogProblem
        With the fix: file missing or too large, a web address, a harmful zip, no columns found, an
        unknown time zone or recipe setting.

    Examples
    --------
    >>> import plainmetrics as pm
    >>> text = b"time,machine,status,temp [C]\\n2027-01-01 08:00,M1,RUN,70.1\\n2027-01-01 08:05,M1,STOP,71.0\\n"
    >>> log = pm.read_log(text, name="m1.csv", show=False)
    >>> list(log.table.columns)
    ['time', 'source', 'status', 'temp']
    >>> log.units
    {'temp': 'C'}
    """
    base = _as_recipe(recipe)
    if settings:
        base = Recipe.from_dict({**base.settings(), **settings})
    notes: list[str] = []
    if isinstance(source, pd.DataFrame):
        raw_table = _Raw(source.astype("object").copy(), "table")
        label = name or str(source.attrs.get("log_name", "table"))
        kept = source.attrs.get("units", {})
        if isinstance(kept, dict) and kept and not base.units:
            base = Recipe.from_dict({**base.settings(), "units": {str(k): str(v) for k, v in kept.items()}})
    else:
        data, label = _source_bytes(source, name)
        raw_table = _raw_table(data, label, base)
    frame = raw_table.frame.dropna(how="all")
    if frame.empty or frame.shape[1] == 0:
        raise LogProblem(_t(f"{label!r} has no readings in it.", f"{label!r} tidak berisi pembacaan."))
    if len(frame) > MAX_ROWS:
        raise LogProblem(_t(f"More than {MAX_ROWS:,} rows.", f"Lebih dari {MAX_ROWS:,} baris."))
    if raw_table.skipped:
        notes.append(
            _t(
                f"Skipped {raw_table.skipped} line(s) above the header"
                + (
                    f" ({', '.join(f'{k}: {v}' for k, v in list(raw_table.meta.items())[:3])})"
                    if raw_table.meta
                    else ""
                )
                + ".",
                f"{raw_table.skipped} baris di atas judul kolom dilewati"
                + (
                    f" ({', '.join(f'{k}: {v}' for k, v in list(raw_table.meta.items())[:3])})"
                    if raw_table.meta
                    else ""
                )
                + ".",
            )
        )
    if raw_table.format in ("delimited", "excel") and not raw_table.header:
        notes.append(
            _t(
                "The file has no header row; the columns are numbered.",
                "File tidak punya baris judul; kolom diberi nomor.",
            )
        )
    # Names and units
    originals = [str(c) for c in frame.columns]
    units: dict[str, str] = {}
    bare = []
    for original in originals:
        stem, unit = _split_unit(original)
        bare.append(stem)
        if unit:
            units[stem] = unit
    clean = _clean_names(bare)
    rename = dict(zip(originals, clean, strict=True))
    frame = frame.rename(columns=rename)
    frame.columns = clean
    units = {rename[o]: units[s] for o, s in zip(originals, bare, strict=True) if s in units}
    for column, unit in base.units.items():
        units[column] = unit
    recipe_used = Recipe(**base.settings())
    recipe_used.format = raw_table.format if base.format == "auto" else base.format
    if raw_table.delimiter is not None and raw_table.format == "delimited":
        recipe_used.delimiter = raw_table.delimiter
    if raw_table.format in ("delimited", "whitespace", "excel"):
        recipe_used.skip_rows = raw_table.skipped
        recipe_used.header = raw_table.header
    # Time
    missing_times = 0
    time_cols = [c for c in base.time if c in frame.columns]
    if base.time and not time_cols:
        raise LogProblem(
            _t(
                f"The time column(s) {base.time} are not in the log. The columns are: {clean}.",
                f"Kolom waktu {base.time} tidak ada di log. Kolom yang ada: {clean}.",
            )
        )
    if not time_cols:
        time_cols = _find_time_columns(frame, raw_table.format)
    if time_cols:
        joined = frame[time_cols].astype("string").fillna("").agg(" ".join, axis=1).str.strip()
        epoch = (
            base.epoch or _epoch_unit(frame[time_cols[0]], time_cols[0])
            if len(time_cols) == 1
            else base.epoch
        )
        if epoch:
            seconds = pd.to_numeric(joined, errors="coerce")
            times = pd.to_datetime(seconds, unit=epoch, errors="coerce", utc=True)
            recipe_used.epoch = epoch
            notes.append(
                _t(
                    f"Times are Unix {'seconds' if epoch == 's' else 'milliseconds'} (UTC).",
                    f"Waktu dalam Unix {'detik' if epoch == 's' else 'milidetik'} (UTC).",
                )
            )
            day_first = base.day_first
        else:
            if _mixed_offsets(joined):
                times = pd.to_datetime(joined, utc=True, errors="coerce")
                notes.append(
                    _t(
                        "The log mixes time zones; all times were turned into UTC.",
                        "Log mencampur zona waktu; semua waktu diubah ke UTC.",
                    )
                )
                day_first = base.day_first
            else:
                times, day_first = _parse_times(joined, base, notes)
        times = _to_zone(times, base.timezone)
        missing_times = int(times.isna().sum())
        if times.notna().mean() < 0.5:
            notes.append(
                _t(
                    f"The column(s) {time_cols} look like time but most could not be read; give the format, for example "
                    "time_format='%d/%m/%Y %H:%M'.",
                    f"Kolom {time_cols} tampak seperti waktu tetapi sebagian besar tidak terbaca; sebutkan formatnya, "
                    "misalnya time_format='%d/%m/%Y %H:%M'.",
                )
            )
        frame = frame.drop(columns=time_cols)
        frame.insert(0, "time", times)
        recipe_used.time = time_cols
        recipe_used.day_first = day_first
        if getattr(times.dt, "tz", None) is not None and base.timezone is None and not epoch:
            notes.append(_t(f"Time zone in the log: {times.dt.tz}.", f"Zona waktu di log: {times.dt.tz}."))
    # Numbers
    text_in_numbers: dict[str, int] = {}
    numbers: list[str] = []
    for column in list(frame.columns):
        if column == "time":
            continue
        values, bad = _numbers(frame[column], base.decimal)
        filled = int(frame[column].astype("string").str.strip().replace("", pd.NA).notna().sum())
        if filled and values.notna().sum() >= 0.8 * filled:
            frame[column] = values
            if bad:
                text_in_numbers[column] = bad
            numbers.append(column)
    # Source and status
    source_col = base.source or ("sender" if raw_table.format == "whatsapp" else None)
    source_col = source_col or _find_column(frame, _SOURCE_WORDS, numbers, max_groups=200)
    status_col = base.status or _find_column(frame, _STATUS_WORDS, [], max_groups=60, exclude=[source_col])
    for role, chosen in (("source", source_col), ("status", status_col)):
        if chosen is not None:
            if chosen not in frame.columns:
                raise LogProblem(
                    _t(
                        f"There is no column {chosen!r} for {role}. The columns are: {list(frame.columns)}.",
                        f"Tidak ada kolom {chosen!r} untuk {role}. Kolom yang ada: {list(frame.columns)}.",
                    )
                )
            if chosen in numbers and role == "status":
                numbers.remove(chosen)
                frame[chosen] = frame[chosen].map(
                    lambda v: v if pd.isna(v) else (str(int(v)) if float(v).is_integer() else str(v))
                )
            if chosen in numbers:
                numbers.remove(chosen)
            frame = frame.rename(columns={chosen: role})
            units.pop(chosen, None)
            text_in_numbers.pop(chosen, None)
    recipe_used.source = source_col
    recipe_used.status = status_col
    order = [c for c in ("time", "source", "status") if c in frame.columns]
    frame = frame[order + [c for c in frame.columns if c not in order]].reset_index(drop=True)
    numbers = [c for c in numbers if c in frame.columns]
    recipe_used.units = {k: v for k, v in units.items() if k in frame.columns}
    frame.attrs["units"] = dict(recipe_used.units)
    frame.attrs["log_name"] = base.name or label
    log = LogData(
        frame,
        recipe_used,
        name=label,
        fmt=raw_table.format,
        units=recipe_used.units,
        numbers=numbers,
        bad_lines=raw_table.bad_lines,
        notes=notes,
        text_in_numbers=text_in_numbers,
        missing_times=missing_times,
        meta=raw_table.meta,
    )
    if show:
        print(log.check())
    return log


def _as_recipe(recipe: Recipe | Mapping[str, Any] | str | PathLike[str] | None) -> Recipe:
    if recipe is None:
        return Recipe()
    if isinstance(recipe, Recipe):
        recipe.validate()
        return recipe
    if isinstance(recipe, Mapping):
        return Recipe.from_dict(recipe)
    return Recipe.load(recipe)


def _find_time_columns(frame: pd.DataFrame, fmt: str) -> list[str]:
    names = list(frame.columns)
    sample = frame.head(200)
    candidates: list[str] = []
    for column in names:
        values = sample[column].dropna().astype(str).str.strip()
        values = values[values != ""]
        if values.empty:
            continue
        looks = values.str.contains(r"\d{1,4}[/.:-]\d{1,2}", regex=True).mean()
        if (
            (_has_word(column, _TIME_WORDS) and looks >= 0.8)
            or looks >= 0.95
            and values.str.contains(r"[/:-]").mean() >= 0.95
            or _has_word(column, ("timestamp", "epoch", "unix", "ts", "time"))
            and _epoch_unit(frame[column], column)
        ):
            candidates.append(column)
    if not candidates:
        return []
    dates = [
        c
        for c in candidates
        if sample[c].astype(str).str.contains(r"\d{1,4}[/.-]\d{1,2}[/.-]\d{1,4}").mean() >= 0.8
    ]
    clocks = [
        c
        for c in candidates
        if sample[c].astype(str).str.fullmatch(r"\s*\d{1,2}[:.]\d{2}([:.]\d{2}(\.\d+)?)?\s*").mean() >= 0.8
    ]
    if dates and clocks and dates[0] != clocks[0]:
        whole = [c for c in dates if sample[c].astype(str).str.contains(r"\d[:]\d").mean() >= 0.8]
        if not whole:
            return [dates[0], clocks[0]]
    if dates:
        return [dates[0]]
    return (
        [candidates[0]]
        if not clocks or _has_word(candidates[0], ("timestamp", "epoch", "unix", "datetime"))
        else []
    )


def _epoch_unit(column: pd.Series, name: str) -> str | None:
    if not _has_word(name, ("timestamp", "epoch", "unix", "time", "ts")):
        return None
    values = pd.to_numeric(column, errors="coerce").dropna()
    if values.empty or len(values) < 0.9 * column.notna().sum():
        return None
    if values.between(1e9, 4.1e9).all():
        return "s"
    if values.between(1e12, 4.1e12).all():
        return "ms"
    return None


def _find_column(
    frame: pd.DataFrame,
    words: Sequence[str],
    numbers: Sequence[str],
    max_groups: int,
    exclude: Sequence[str | None] = (),
) -> str | None:
    for column in frame.columns:
        if column == "time" or column in exclude:
            continue
        if not _has_word(str(column), words):
            continue
        values = frame[column].dropna()
        if values.empty:
            continue
        if column in numbers and not _has_word(
            str(column), ("code", "kode", "id", "status", "state", "machine", "mesin", "line", "unit")
        ):
            continue
        if values.astype(str).nunique() <= max_groups:
            return str(column)
    return None


# ---------------------------------------------------------------------------------------------------
# WhatsApp chats and Google Forms
# ---------------------------------------------------------------------------------------------------


def _looks_whatsapp(lines: list[str]) -> bool:
    sample = [line for line in lines[:60] if line.strip()]
    return bool(sample) and sum(bool(_WHATSAPP.match(line)) for line in sample) >= 0.5 * len(sample)


def whatsapp_table(lines: Sequence[str]) -> pd.DataFrame:
    """The messages of a WhatsApp chat export as a table: time, sender, message (raw text times)."""
    rows: list[dict[str, str]] = []
    for line in lines:
        line = line.replace("\u200e", "").replace("\u202f", " ").rstrip("\n")
        match = _WHATSAPP.match(line)
        if match:
            date, clock, ampm, sender, message = match.groups()
            stamp = f"{date} {clock.replace('.', ':')}" + (
                f" {ampm.replace('.', '').replace(' ', '').upper()}" if ampm else ""
            )
            rows.append({"time": stamp, "sender": sender.strip(), "message": message.strip()})
        elif rows and line.strip():
            rows[-1]["message"] += "\n" + line.strip()
    return pd.DataFrame(rows, columns=["time", "sender", "message"], dtype="object")


def read_whatsapp(
    source: str | PathLike[str] | bytes, *, name: str | None = None, day_first: bool | None = None
) -> pd.DataFrame:
    """Read a WhatsApp chat export (``.txt`` or ``.zip``, from "Export chat") into a table.

    Returns the columns ``time``, ``sender`` and ``message``. Android and iPhone exports in English
    or Bahasa Indonesia work (``31/12/26 21.15 - Budi: ...``, ``[31/12/26, 21:15:03] Budi: ...``).
    Readings typed as ``name: number unit`` can be taken out with :func:`whatsapp_readings`.
    """
    recipe = Recipe(format="whatsapp", day_first=day_first, source="sender")
    log = read_log(source, recipe, name=name, show=False)
    return log.table.rename(columns={"source": "sender"})


def whatsapp_readings(chat: pd.DataFrame) -> pd.DataFrame:
    """Readings typed in chat messages (``Suhu: 75 C``, ``tekanan = 3,2 bar``) in tidy form.

    Only ``name: number`` or ``name = number`` patterns are taken, so ordinary sentences are left out.
    Returns ``time, source (the sender), variable, value, unit``.
    """
    rows = []
    for row in chat.itertuples(index=False):
        for found in _READING.finditer(str(row.message)):
            label, number, unit = found.groups()
            rows.append(
                {
                    "time": row.time,
                    "source": row.sender,
                    "variable": _clean_names([label.strip()])[0],
                    "value": float(number.replace(",", ".")),
                    "unit": unit or "",
                }
            )
    return pd.DataFrame(rows, columns=["time", "source", "variable", "value", "unit"])


_FORM_TIME = (
    "timestamp",
    "stempel waktu",
    "marca temporal",
    "horodateur",
    "zeitstempel",
    "carimbo de data/hora",
)


def read_google_form(source: str | PathLike[str] | pd.DataFrame, *, show: bool = True) -> pd.DataFrame:
    """Read a Google Forms (or Google Sheets) export: the answers, with the questions kept.

    Column names are tidied for analysis and the full question texts are kept in
    ``table.attrs["questions"]`` (tidy name -> question). The "Timestamp" column (any language)
    becomes ``timestamp`` with real date-times. Download the answers in Google Forms with
    Responses > "Download responses (.csv)", or in Google Sheets with File > Download.
    """
    from .easy import load

    raw = load(source, clean_names=False, show=False)
    originals = [str(c) for c in raw.columns]
    clean = _clean_names(originals)
    table = raw.copy()
    table.columns = clean
    questions = dict(zip(clean, originals, strict=True))
    first = originals[0].strip().lower() if originals else ""
    if first in _FORM_TIME:
        stamps = table[clean[0]].astype("string").str.replace(r"\s*GMT[+-]?\d*$", "", regex=True)
        table = table.rename(columns={clean[0]: "timestamp"})
        questions["timestamp"] = questions.pop(clean[0])
        with np.errstate(all="ignore"):
            notes: list[str] = []
            parsed, _ = _parse_times(stamps, Recipe(), notes)
        table["timestamp"] = parsed
    table.attrs["questions"] = questions
    if show:
        from .easy import check_data

        print(check_data(table))
    return table


def looks_like_log(path: str | PathLike[str]) -> bool:
    """True when a file's type is only used for logs (``.log``, ``.dat``, ``.json``, ``.pdf``, ``.zip``, ...)."""
    return Path(path).suffix.lower() in (".log", ".dat", ".json", ".jsonl", ".ndjson", ".pdf", ".zip")
