"""The easiest way in, added in 0.4.0: load a file, look at it, analyse it in one call.

Made for students who do not write code. Four calls cover a first analysis:

>>> import plainmetrics as pm
>>> pm.start()                                    # doctest: +SKIP
>>> data = pm.load("my_data.xlsx")                # doctest: +SKIP
>>> pm.analyze(data, y="loyalty", x=["price", "trust"])   # doctest: +SKIP

Every problem with the data (a misspelled column, text where a number is
needed, empty cells) is explained in plain words with the fix, in English or
Bahasa Indonesia (``pm.language("id")``).

Safety: files are read only from the formats listed in ``FILE_TYPES``, never
run as code, and capped at ``MAX_FILE_MB``. Column names only reach a model
formula after they pass a strict name check, so text in a data file can
never be run as Python by the formula engine.
"""

from __future__ import annotations

import io
import keyword
import re
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import _config
from ._hints import closest

#: File types that :func:`load` reads.
FILE_TYPES = (".csv", ".txt", ".tsv", ".xlsx", ".xlsm", ".xls")

#: Largest file :func:`load` reads, in megabytes.
MAX_FILE_MB = 100

_SAFE_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
_LANGUAGE_WORDS = {
    "en": "en",
    "english": "en",
    "inggris": "en",
    "id": "id",
    "indonesian": "id",
    "indonesia": "id",
    "bahasa": "id",
    "bahasa indonesia": "id",
    "both": "both",
    "dual": "both",
    "bilingual": "both",
    "en+id": "both",
    "id+en": "both",
    "keduanya": "both",
    "dua bahasa": "both",
}
_YES_WORDS = {"yes", "ya", "y", "true", "benar", "1", "pass", "lulus", "buy", "beli", "success", "sukses"}


class Text(str):
    """Text in the language in use that also keeps its English and Indonesian versions.

    It behaves like ordinary text. Printing in two-language mode (``pm.language("both")``) uses the
    two versions it keeps.
    """

    en: str
    idn: str

    def __new__(cls, en: str, idn: str) -> Text:
        obj = super().__new__(cls, idn if _config.language == "id" else en)
        obj.en = en
        obj.idn = idn
        return obj

    def __add__(self, other: str) -> Text:
        return Text(self.en + _in(other, "en"), self.idn + _in(other, "id"))

    def __radd__(self, other: str) -> Text:
        return Text(_in(other, "en") + self.en, _in(other, "id") + self.idn)

    def __reduce__(self) -> tuple[Any, ...]:
        return (Text, (self.en, self.idn))


def _in(text: object, language: str) -> str:
    """``text`` in ``language`` when it keeps both versions; otherwise ``text`` as it is."""
    if isinstance(text, Text):
        return text.idn if language == "id" else text.en
    return str(text)


def _t(en: str, id_: str) -> str:
    return Text(en, id_)


class DataProblem(ValueError):
    """A problem with the data or the column names, explained in plain words with the fix."""

    def __str__(self) -> str:
        if len(self.args) == 1:
            return _in(self.args[0], _config.language)
        return super().__str__()


# ---------------------------------------------------------------------------------------------------
# Language
# ---------------------------------------------------------------------------------------------------


def language(code: str | None = None) -> str:
    """Switch every explanation to English, Bahasa Indonesia or both, in one line.

    Parameters
    ----------
    code : str, optional
        ``"en"``, ``"id"`` or ``"both"``. Words work too: ``"english"``, ``"indonesia"``,
        ``"bahasa"``, ``"keduanya"``, ``"dual"``. ``"both"`` (added in 0.4.0) prints each
        explanation in English and then in Bahasa Indonesia. Leave it out to see the language in use.

    Returns
    -------
    str
        The language now in use: ``"en"``, ``"id"`` or ``"both"``.

    Examples
    --------
    >>> import plainmetrics as pm
    >>> pm.language("id")
    'id'
    >>> pm.language("en")
    'en'
    """
    if code is not None:
        key = str(code).strip().lower()
        if key not in _LANGUAGE_WORDS:
            raise DataProblem(
                f"Unknown language {code!r}. Use pm.language('en') for English, "
                "pm.language('id') for Bahasa Indonesia or pm.language('both') for both."
            )
        _config.set_language(_LANGUAGE_WORDS[key])
    return _config.mode


# ---------------------------------------------------------------------------------------------------
# Start guide
# ---------------------------------------------------------------------------------------------------

_GUIDE_EN = """plainmetrics in 4 steps
=======================

1. Load your data (CSV or Excel):
       data = pm.load("my_data.xlsx")
   In Google Colab, pm.load() with nothing inside opens an upload button.
   Just trying it out? data = pm.load("sample")

2. Analyse it in one call, using your own column names:
       pm.analyze(data, y="loyalty", x=["price", "trust"])      # regression
       pm.analyze(data, y="score", group="class")               # compare groups
       pm.analyze(data, y="loyalty", x="price", mediator="trust")  # mediation
       pm.analyze(data, y="loyalty", x="price", moderator="age")   # moderation

3. Read the result: what was run and why, each finding in plain words, the
   checks, and what to do next.

4. Not sure which method fits your research question?
       pm.which_method(ask=True)      # asks you one question at a time

Bahasa Indonesia: pm.language("id")
"""

_GUIDE_ID = """plainmetrics dalam 4 langkah
============================

1. Baca data Anda (CSV atau Excel):
       data = pm.load("data_saya.xlsx")
   Di Google Colab, pm.load() tanpa isi membuka tombol unggah.
   Hanya ingin mencoba? data = pm.load("sample")

2. Analisis dalam satu perintah, dengan nama kolom Anda sendiri:
       pm.analyze(data, y="loyalitas", x=["harga", "kepercayaan"])  # regresi
       pm.analyze(data, y="nilai", group="kelas")                   # bandingkan kelompok
       pm.analyze(data, y="loyalitas", x="harga", mediator="kepercayaan")  # mediasi
       pm.analyze(data, y="loyalitas", x="harga", moderator="usia")        # moderasi

3. Baca hasilnya: apa yang dijalankan dan mengapa, setiap temuan dalam bahasa
   sehari-hari, pemeriksaan asumsi, dan langkah berikutnya.

4. Belum yakin metode mana yang cocok untuk pertanyaan penelitian Anda?
       pm.which_method(ask=True)      # bertanya satu per satu

English: pm.language("en")
"""

_GUIDE_TIP_EN = """
Tip: ask in plain words, and save a Word report for your thesis:
       result = pm.ask(data, "does price affect loyalty?")
       result.save_word("report.docx")
English and Bahasa Indonesia together: pm.language("both")
"""

_GUIDE_TIP_ID = """
Tips: bertanya dengan kalimat biasa, lalu simpan laporan Word untuk skripsi:
       result = pm.ask(data, "apakah harga memengaruhi loyalitas?")
       result.save_word("laporan.docx")
Bahasa Inggris dan Indonesia sekaligus: pm.language("both")
"""


def start() -> None:
    """Print a four-step guide: load a file, analyse it, read it, pick a method.

    Shown in the language set with :func:`language`.
    """
    english = _GUIDE_EN.rstrip() + "\n" + _GUIDE_TIP_EN
    indonesian = _GUIDE_ID.rstrip() + "\n" + _GUIDE_TIP_ID
    if _config.mode == "both":
        print(english + "\n" + indonesian)
    else:
        print(indonesian if _config.language == "id" else english)


# ---------------------------------------------------------------------------------------------------
# Loading data
# ---------------------------------------------------------------------------------------------------


def _clean_name(name: object) -> str:
    """``'Customer Satisfaction'`` -> ``'customer_satisfaction'``; safe for a formula."""
    text = re.sub(r"[^0-9a-zA-Z]+", "_", str(name).strip()).strip("_").lower()
    if not text or not text[0].isalpha():
        text = "v_" + text
    if keyword.iskeyword(text):
        text += "_"
    return text


def _clean_names(columns: Sequence[object]) -> list[str]:
    out: list[str] = []
    for name in columns:
        clean = _clean_name(name)
        base, k = clean, 2
        while clean in out:
            clean = f"{base}_{k}"
            k += 1
        out.append(clean)
    return out


def _to_number(column: pd.Series) -> pd.Series:
    """Text such as ``'3,5'`` or ``'1.250,75'`` (decimal comma) becomes numbers; real text stays."""
    if pd.api.types.is_numeric_dtype(column) or pd.api.types.is_bool_dtype(column):
        return column
    if pd.api.types.is_datetime64_any_dtype(column):
        return column
    text = column.astype("string").str.strip()
    has_comma = text.str.contains(",", regex=False).fillna(False).astype(bool)
    text = text.where(~has_comma, text.str.replace(".", "", regex=False).str.replace(",", ".", regex=False))
    numbers = pd.to_numeric(text, errors="coerce")
    if int(column.notna().sum()) > 0 and int(numbers.notna().sum()) == int(column.notna().sum()):
        return numbers.astype(float)
    return column


def _sample() -> pd.DataFrame:
    import statsmodels.api as sm

    data = sm.datasets.ccard.load_pandas().data
    return data.rename(
        columns={"AVGEXP": "card_spending", "AGE": "age", "INCOME": "income", "OWNRENT": "owns_home"}
    ).drop(columns="INCOMESQ")


def _read_bytes(raw: bytes, suffix: str, name: str, sheet: int | str) -> tuple[pd.DataFrame, list[str]]:
    notes: list[str] = []
    if suffix in (".xlsx", ".xlsm", ".xls"):
        try:
            book = pd.ExcelFile(io.BytesIO(raw))
        except ImportError as err:
            package = "xlrd" if suffix == ".xls" else "openpyxl"
            raise DataProblem(
                _t(
                    f"Reading {suffix} files needs the {package} package. Run  %pip install {package}  "
                    "(or save the file as .xlsx or .csv) and try again.",
                    f"Membaca file {suffix} memerlukan paket {package}. Jalankan  %pip install {package}  "
                    "(atau simpan file sebagai .xlsx atau .csv) lalu coba lagi.",
                )
            ) from err
        except Exception as err:
            raise DataProblem(
                _t(
                    f"{name!r} could not be read as an Excel file. Open it in Excel and save it again as .xlsx.",
                    f"{name!r} tidak bisa dibaca sebagai file Excel. Buka di Excel lalu simpan ulang sebagai .xlsx.",
                )
            ) from err
        sheets = [str(s) for s in book.sheet_names]
        if isinstance(sheet, str) and sheet not in sheets:
            hint = closest(sheet, sheets)
            raise DataProblem(
                _t(
                    f"There is no sheet {sheet!r}. The sheets are: {sheets}.",
                    f"Tidak ada sheet {sheet!r}. Sheet yang ada: {sheets}.",
                )
                + (_t(f" Did you mean {hint!r}?", f" Maksud Anda {hint!r}?") if hint else "")
            )
        if isinstance(sheet, int) and not 0 <= sheet < len(sheets):
            raise DataProblem(
                _t(
                    f"sheet={sheet} does not exist; the file has {len(sheets)} sheet(s): {sheets}. "
                    "The first sheet is sheet=0.",
                    f"sheet={sheet} tidak ada; file ini punya {len(sheets)} sheet: {sheets}. "
                    "Sheet pertama adalah sheet=0.",
                )
            )
        chosen = sheets[sheet] if isinstance(sheet, int) else sheet
        if len(sheets) > 1:
            notes.append(
                _t(
                    f"The file has {len(sheets)} sheets; this is {chosen!r}. For another one: pm.load(file, sheet='name').",
                    f"File ini punya {len(sheets)} sheet; yang dibaca {chosen!r}. Untuk sheet lain: pm.load(file, sheet='nama').",
                )
            )
        return pd.read_excel(book, sheet_name=chosen), notes
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")
    first = text.lstrip().split("\n", 1)[0]
    sep = "\t" if suffix == ".tsv" else max([",", ";", "\t", "|"], key=first.count)
    try:
        frame = pd.read_csv(io.StringIO(text), sep=sep)
    except Exception as err:
        raise DataProblem(
            _t(
                f"{name!r} could not be read as a table. Check that the first row holds the column names "
                "and the values are separated by commas or semicolons.",
                f"{name!r} tidak bisa dibaca sebagai tabel. Pastikan baris pertama berisi nama kolom dan "
                "nilainya dipisahkan koma atau titik koma.",
            )
        ) from err
    return frame, notes


def _colab_upload() -> tuple[bytes, str]:
    try:
        from google.colab import files
    except ImportError as err:
        raise DataProblem(
            _t(
                "Put the file name inside, for example pm.load('my_data.xlsx'). The upload button of "
                "pm.load() only works in Google Colab.",
                "Tulis nama file di dalamnya, misalnya pm.load('data_saya.xlsx'). Tombol unggah pm.load() "
                "hanya ada di Google Colab.",
            )
        ) from err
    uploaded: dict[str, bytes] = files.upload()
    if not uploaded:
        raise DataProblem(
            _t(
                "No file was chosen. Run the cell again and pick your file.",
                "Belum ada file yang dipilih. Jalankan sel ini lagi lalu pilih file Anda.",
            )
        )
    name = next(iter(uploaded))
    return uploaded[name], name


def _file_bytes(path: Path) -> bytes:
    if not path.exists():
        here = path.parent if str(path.parent) else Path(".")
        others = [p.name for p in here.iterdir() if p.is_file()] if here.is_dir() else []
        hint = closest(path.name, others)
        raise DataProblem(
            _t(
                f"File {str(path)!r} was not found. Check the spelling (upper and lower case matter); in Colab, "
                "upload it first in the folder panel on the left, or use pm.load() to get an upload button.",
                f"File {str(path)!r} tidak ditemukan. Periksa ejaannya (huruf besar dan kecil berbeda); di Colab, "
                "unggah dulu di panel folder sebelah kiri, atau pakai pm.load() untuk tombol unggah.",
            )
            + (_t(f" Did you mean {hint!r}?", f" Maksud Anda {hint!r}?") if hint else "")
        )
    if not path.is_file():
        raise DataProblem(
            _t(f"{str(path)!r} is a folder, not a file.", f"{str(path)!r} adalah folder, bukan file.")
        )
    if path.stat().st_size > MAX_FILE_MB * 1024 * 1024:
        raise DataProblem(
            _t(
                f"{path.name!r} is larger than {MAX_FILE_MB} MB. Keep only the columns you need and save it again.",
                f"{path.name!r} lebih besar dari {MAX_FILE_MB} MB. Simpan ulang hanya dengan kolom yang diperlukan.",
            )
        )
    return path.read_bytes()


def _check_suffix(name: str) -> str:
    suffix = Path(name).suffix.lower()
    if suffix not in FILE_TYPES:
        raise DataProblem(
            _t(
                f"{name!r} is not a CSV or Excel file. In Excel choose File > Save As > CSV or Excel workbook (.xlsx).",
                f"{name!r} bukan file CSV atau Excel. Di Excel pilih File > Save As > CSV atau Excel workbook (.xlsx).",
            )
        )
    return suffix


def load(
    source: str | PathLike[str] | pd.DataFrame | None = None,
    *,
    sheet: int | str = 0,
    clean_names: bool = True,
    show: bool = True,
) -> pd.DataFrame:
    """Read a CSV or Excel file into a table that is ready to analyse, and describe its columns.

    Parameters
    ----------
    source : file name, DataFrame or None
        A ``.csv``, ``.txt``, ``.tsv``, ``.xlsx``, ``.xlsm`` or ``.xls`` file; a pandas DataFrame you
        already have; ``"sample"`` for a small practice data set (credit card spending of 72 people);
        or the name of a built-in data set (see ``pm.datasets.available()``). Leave it out in Google
        Colab to get an upload button.
    sheet : int or str, default 0
        For Excel files: which sheet, by position (0 is the first) or by name.
    clean_names : bool, default True
        Tidy column names: lower case, spaces and symbols become ``_`` (``"Customer Satisfaction"``
        becomes ``customer_satisfaction``), so they can be typed easily and used in any model.
    show : bool, default True
        Print what was read: each column, the kind of values it holds and its empty cells.

    Also done for you: fully empty rows and columns (left over from Excel) are dropped, and numbers
    written with a decimal comma (``"3,5"``) become numbers.

    Returns
    -------
    pandas.DataFrame

    Raises
    ------
    DataProblem
        With the reason and the fix: the file is missing (with the closest file name), not a CSV or
        Excel file, too large, or empty.
    """
    notes: list[str] = []
    name = "data"
    if source is None:
        raw, name = _colab_upload()
        frame, notes = _read_bytes(raw, _check_suffix(name), name, sheet)
    elif isinstance(source, pd.DataFrame):
        frame = source.copy()
    else:
        name = str(source)
        if name.strip().lower() == "sample":
            frame = _sample()
            notes.append(
                _t(
                    "Practice data: average monthly credit card spending (card_spending, US dollars) of 72 people, "
                    "with age, income (in 10,000 dollars) and owns_home (1 = owns, 0 = rents). From Greene's "
                    "Econometric Analysis.",
                    "Data latihan: rata-rata belanja kartu kredit per bulan (card_spending, dolar AS) dari 72 orang, "
                    "dengan age (usia), income (pendapatan, per 10.000 dolar) dan owns_home (1 = rumah sendiri, "
                    "0 = sewa). Dari buku Econometric Analysis karya Greene.",
                )
            )
        elif not Path(name).suffix and _is_dataset(name):
            from . import datasets

            frame = datasets.load(name)
        else:
            suffix = _check_suffix(name)
            frame, notes = _read_bytes(_file_bytes(Path(name)), suffix, Path(name).name, sheet)
    before = frame.shape
    frame = frame.dropna(how="all").dropna(axis=1, how="all")
    if frame.empty:
        raise DataProblem(
            _t(
                f"{name!r} has no data in it. Check that the first row holds column names and the rows below hold values.",
                f"{name!r} tidak berisi data. Pastikan baris pertama berisi nama kolom dan baris di bawahnya berisi nilai.",
            )
        )
    dropped_rows, dropped_cols = before[0] - frame.shape[0], before[1] - frame.shape[1]
    if dropped_rows or dropped_cols:
        notes.append(
            _t(
                f"Dropped {dropped_rows} empty row(s) and {dropped_cols} empty column(s).",
                f"{dropped_rows} baris kosong dan {dropped_cols} kolom kosong dibuang.",
            )
        )
    if clean_names:
        new = _clean_names(list(frame.columns))
        renamed = [f"{old!s} -> {nw}" for old, nw in zip(frame.columns, new, strict=True) if str(old) != nw]
        frame.columns = new
        if renamed:
            shown = ", ".join(renamed[:8]) + (" ..." if len(renamed) > 8 else "")
            notes.append(_t(f"Tidied column names: {shown}", f"Nama kolom dirapikan: {shown}"))
    converted = []
    for col in frame.columns:
        before_col = frame[col]
        if pd.api.types.is_numeric_dtype(before_col) or pd.api.types.is_bool_dtype(before_col):
            continue
        new_col = _to_number(before_col)
        if pd.api.types.is_numeric_dtype(new_col):
            frame[col] = new_col
            converted.append(str(col))
    if converted:
        notes.append(
            _t(
                f"Read as numbers (they were written as text, for example with a decimal comma): {converted}",
                f"Dibaca sebagai angka (tadinya tertulis sebagai teks, misalnya dengan koma desimal): {converted}",
            )
        )
    frame = frame.reset_index(drop=True)
    if show:
        print(check_data(frame, notes=notes))
    return frame


def _is_dataset(name: str) -> bool:
    from . import datasets

    return name in datasets.available()


# ---------------------------------------------------------------------------------------------------
# Looking at the columns
# ---------------------------------------------------------------------------------------------------


def _kind(col: pd.Series) -> tuple[str, str]:
    values = col.dropna()
    if values.empty:
        return "empty", _t("empty", "kosong")
    k = int(values.nunique())
    if pd.api.types.is_bool_dtype(col):
        return "yes_no", _t("yes/no", "ya/tidak")
    if pd.api.types.is_datetime64_any_dtype(col):
        return "date", _t("date", "tanggal")
    if pd.api.types.is_numeric_dtype(col):
        if k == 1:
            return "constant", _t("same value in every row", "nilainya sama di semua baris")
        if k == 2:
            return "yes_no", _t("yes/no (2 values)", "ya/tidak (2 nilai)")
        return "number", _t("number", "angka")
    if k == 1:
        return "constant", _t("same value in every row", "nilainya sama di semua baris")
    if (k > 30 and k > 0.5 * len(values)) or (k >= 8 and k == len(values)):
        return "id", _t("text (names or IDs)", "teks (nama atau ID)")
    return "text", _t(f"text, {k} groups", f"teks, {k} kelompok")


def _example(col: pd.Series) -> str:
    values = col.dropna()
    if values.empty:
        return ""
    if pd.api.types.is_numeric_dtype(col) and not pd.api.types.is_bool_dtype(col) and values.nunique() > 2:
        return f"{float(values.min()):.4g} .. {float(values.max()):.4g}"
    shown = [str(v) for v in pd.unique(values)[:3]]
    text = ", ".join(shown) + (", ..." if values.nunique() > 3 else "")
    return text if len(text) <= 32 else text[:29] + "..."


@dataclass
class DataCheck:
    """What :func:`check_data` found: one row per column. Print it to read it."""

    rows: int
    columns: pd.DataFrame
    notes: list[str] = field(default_factory=list)

    def kinds(self) -> dict[str, str]:
        """Column name -> kind (``"number"``, ``"yes_no"``, ``"text"``, ``"date"``, ``"id"``, ...)."""
        return dict(zip(self.columns["column"], self.columns["kind_code"], strict=True))

    def _example_call(self) -> str:
        kinds = self.kinds()
        numbers = [c for c, k in kinds.items() if k == "number"]
        others = [c for c, k in kinds.items() if k in ("number", "yes_no", "text") and c not in numbers[:1]]
        if numbers and others:
            xs = others[:3]
            x_text = f'"{xs[0]}"' if len(xs) == 1 else "[" + ", ".join(f'"{x}"' for x in xs) + "]"
            return f'pm.analyze(data, y="{numbers[0]}", x={x_text})'
        return 'pm.analyze(data, y="...", x=["...", "..."])'

    def __str__(self) -> str:
        head = _t(
            f"Your data: {self.rows} rows, {len(self.columns)} columns",
            f"Data Anda: {self.rows} baris, {len(self.columns)} kolom",
        )
        header = [
            _t("column", "kolom"),
            _t("kind", "jenis"),
            _t("empty cells", "sel kosong"),
            _t("values", "nilai"),
        ]
        lang = _config.language
        cells = [
            [str(r.column), _in(r.kind, lang), str(r.empty), _in(r.example, lang)]
            for r in self.columns.itertuples()
        ]
        widths = [max(len(row[i]) for row in [header, *cells]) for i in range(4)]
        table = "\n".join(
            "  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip()
            for row in [header, *cells]
        )
        lines = [head, "=" * len(head), "", table, ""]
        for note in self.notes:
            lines.append("- " + _in(note, lang))
        if self.notes:
            lines.append("")
        empty = int(self.columns["empty"].sum())
        if empty:
            lines.append(
                _t(
                    f"There are {empty} empty cell(s). Rows with an empty cell in the columns you analyse are left "
                    "out, and the result says how many.",
                    f"Ada {empty} sel kosong. Baris dengan sel kosong di kolom yang dianalisis tidak dipakai, dan "
                    "hasilnya menyebutkan berapa baris.",
                )
            )
        lines.append(
            _t("Next, with your own column names:", "Berikutnya, dengan nama kolom Anda sendiri:")
            + "\n    "
            + self._example_call()
        )
        return "\n".join(lines)

    __repr__ = __str__


def check_data(data: pd.DataFrame, *, notes: Sequence[str] = ()) -> DataCheck:
    """Describe each column: the kind of values (number, yes/no, text groups, date) and its empty cells.

    Print the result. ``pm.load`` prints it for you.
    """
    if not isinstance(data, pd.DataFrame):
        raise DataProblem(
            _t(
                "data must be a table (a pandas DataFrame). Read your file with data = pm.load('file.xlsx').",
                "data harus berupa tabel (pandas DataFrame). Baca file Anda dengan data = pm.load('file.xlsx').",
            )
        )
    rows = []
    for col in data.columns:
        code, word = _kind(data[col])
        rows.append(
            {
                "column": str(col),
                "kind": word,
                "kind_code": code,
                "empty": int(data[col].isna().sum()),
                "example": _example(data[col]),
            }
        )
    frame = pd.DataFrame(rows, columns=["column", "kind", "kind_code", "empty", "example"])
    return DataCheck(rows=len(data), columns=frame, notes=list(notes))


# ---------------------------------------------------------------------------------------------------
# Checking the names a student typed
# ---------------------------------------------------------------------------------------------------


def _as_names(value: object, role: str) -> list[str]:
    if value is None or value is False:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, Sequence) and all(isinstance(v, str) for v in value):
        return list(value)
    raise DataProblem(
        _t(
            f'{role} must be a column name in quotes, like {role}="price", or a list, like {role}=["price", "trust"].',
            f'{role} harus nama kolom dalam tanda kutip, seperti {role}="harga", atau daftar, seperti '
            f'{role}=["harga", "kepercayaan"].',
        )
    )


def _require_columns(data: pd.DataFrame, names: Sequence[str]) -> None:
    columns = [str(c) for c in data.columns]
    for name in names:
        if name in columns:
            continue
        hint = closest(name, columns)
        shown = ", ".join(columns[:30]) + (" ..." if len(columns) > 30 else "")
        message = _t(f"There is no column called {name!r}.", f"Tidak ada kolom bernama {name!r}.")
        if hint:
            message += _t(f" Did you mean {hint!r}?", f" Maksud Anda {hint!r}?")
        message += _t(f" The columns are: {shown}.", f" Kolom yang ada: {shown}.")
        raise DataProblem(message)
    seen: set[str] = set()
    for name in names:
        if name in seen:
            raise DataProblem(
                _t(
                    f"{name!r} is used twice (for example as Y and as an X). Each column can play one role.",
                    f"{name!r} dipakai dua kali (misalnya sebagai Y dan X). Setiap kolom hanya satu peran.",
                )
            )
        seen.add(name)


def _require_number(data: pd.DataFrame, name: str, role: str) -> None:
    col = data[name]
    if pd.api.types.is_bool_dtype(col) or pd.api.types.is_numeric_dtype(col):
        return
    values = [str(v) for v in pd.unique(col.dropna())[:3]]
    raise DataProblem(
        _t(
            f"{name!r} ({role}) holds text such as {values}, but a number is needed here. If it is a yes/no "
            f"or group column, turn it into 0/1 columns first: data = pm.make_dummies(data, {name!r}). If "
            "it should be numbers, check the file for letters or stray symbols in that column.",
            f"{name!r} ({role}) berisi teks seperti {values}, padahal di sini perlu angka. Jika ini kolom "
            f"ya/tidak atau kelompok, ubah dulu menjadi kolom 0/1: data = pm.make_dummies(data, {name!r}). "
            "Jika seharusnya angka, periksa huruf atau simbol yang terselip di kolom itu.",
        )
    )


def _drop_missing(data: pd.DataFrame, names: Sequence[str], notes: list[str]) -> pd.DataFrame:
    used = data[list(names)]
    complete = used.dropna()
    left_out = len(used) - len(complete)
    if left_out:
        notes.append(
            _t(
                f"{left_out} of {len(used)} rows have an empty cell in these columns and were left out "
                f"({len(complete)} used). To keep them, fill the empty cells in your file.",
                f"{left_out} dari {len(used)} baris punya sel kosong di kolom ini dan tidak dipakai "
                f"({len(complete)} dipakai). Agar tetap dipakai, isi sel kosong itu di file Anda.",
            )
        )
    if len(complete) < len(names) + 3:
        raise DataProblem(
            _t(
                f"Only {len(complete)} complete rows are left for {len(names)} columns, too few to analyse. "
                "Fill the empty cells or use fewer columns.",
                f"Hanya tersisa {len(complete)} baris lengkap untuk {len(names)} kolom, terlalu sedikit. "
                "Isi sel kosong atau pakai lebih sedikit kolom.",
            )
        )
    return complete


# ---------------------------------------------------------------------------------------------------
# The analysis
# ---------------------------------------------------------------------------------------------------


@dataclass
class Analysis:
    """What :func:`analyze` ran and found. ``print()`` it, or show it as the last line of a cell.

    Attributes
    ----------
    method : str
        The method that was run, in plain words.
    why : str
        Why that method fits your data.
    notes : list of str
        What was done to the data on the way (rows left out, text used as groups, ...).
    report : object
        The full explanation (a ModelReport, ProcessReport or DecisionReport, or a Decision when
        nothing was fitted). Its own methods, such as ``.write_up()``, still work.
    model : fitted model or None
        The fitted regression, for ``pm.plot(result.model)`` or your own code.
    choice : Decision or None
        The method choice from :func:`plainmetrics.which_method`, with other options and their code.
    code : str
        The plainmetrics code that gives the same result, to copy into your own work.
    title : str
        The heading.
    understood : str
        For :func:`plainmetrics.ask`: what your question was read as (outcome, predictors, method).
    question : str
        For :func:`plainmetrics.ask`: your question, as you typed it.
    options : list of str
        For :func:`plainmetrics.ask` when it was not sure: the calls to choose from. Empty otherwise.
    """

    method: str
    why: str
    notes: list[str]
    report: Any
    model: Any = None
    choice: Any = None
    code: str = ""
    title: str = ""
    understood: str = ""
    question: str = ""
    options: list[str] = field(default_factory=list)

    def next_steps(self) -> list[str]:
        """Short lines on what you can do next."""
        steps = []
        if self.model is not None:
            steps.append(
                _t(
                    "pm.plot(result.model)       the check plots",
                    "pm.plot(result.model)       grafik pemeriksaan",
                )
            )
            steps.append(
                _t(
                    'result.save("results.xlsx")  the tables, for Excel or Word',
                    'result.save("hasil.xlsx")    tabel hasil, untuk Excel atau Word',
                )
            )
            steps.append(
                _t(
                    'result.save_word("report.docx")  a Word report for your thesis',
                    'result.save_word("laporan.docx") laporan Word untuk skripsi',
                )
            )
        if self.choice is not None:
            steps.append(
                _t(
                    "print(result.choice)        other methods you could use, with their code",
                    "print(result.choice)        metode lain yang bisa dipakai, beserta kodenya",
                )
            )
        steps.append(
            _t(
                "pm.which_method(ask=True)   help choosing a method for another question",
                "pm.which_method(ask=True)   bantuan memilih metode untuk pertanyaan lain",
            )
        )
        return steps

    def __str__(self) -> str:
        lang = _config.language
        head = _in(self.title, lang)
        lines = [head, "=" * len(head), ""]
        if self.understood:
            lines += [_t("I understood: ", "Yang saya tangkap: ") + _in(self.understood, lang), ""]
        lines += [
            _t("Method: ", "Metode: ") + _in(self.method, lang),
            _t("Why: ", "Alasan: ") + _in(self.why, lang),
        ]
        if self.notes:
            lines.append(_t("About your data:", "Tentang data Anda:"))
            lines.extend("  - " + _in(n, lang) for n in self.notes)
        if self.code:
            lines.append(_t("Same result in code: ", "Kode untuk hasil yang sama: ") + self.code)
        lines += [
            "",
            _in(self.report, lang),
            "",
            _t("What next (result = pm.analyze(...)):", "Berikutnya (result = pm.analyze(...)):"),
        ]
        lines.extend("  " + s for s in self.next_steps())
        return "\n".join(lines)

    __repr__ = __str__

    def save(self, path: str | PathLike[str] = "results.xlsx") -> Path:
        """Save the coefficient table and the checks to an Excel file (``.xlsx``) and return its path."""
        target = Path(path)
        if target.suffix.lower() != ".xlsx":
            raise DataProblem(
                _t("Give a file name that ends in .xlsx.", "Beri nama file yang berakhiran .xlsx.")
            )
        sheets: dict[str, pd.DataFrame] = {}
        coefs = getattr(self.report, "coefficients_frame", None)
        if callable(coefs):
            sheets["coefficients"] = coefs()
        frame = getattr(self.report, "to_frame", None)
        if callable(frame):
            sheets["checks"] = frame()
        if not sheets:
            raise DataProblem(
                _t(
                    "This result has no tables to save. Copy the printed text instead.",
                    "Hasil ini tidak punya tabel untuk disimpan. Salin teks yang dicetak.",
                )
            )
        try:
            with pd.ExcelWriter(target) as book:
                for name, table in sheets.items():
                    table.to_excel(book, sheet_name=name, index=name == "coefficients")
        except ImportError as err:
            raise DataProblem(
                _t(
                    "Saving to Excel needs openpyxl: run  %pip install openpyxl",
                    "Menyimpan ke Excel memerlukan openpyxl: jalankan  %pip install openpyxl",
                )
            ) from err
        return target

    def save_word(
        self, path: str | PathLike[str] = "report.docx", *, language: str | None = None, plots: bool = True
    ) -> Path:
        """Save a thesis-ready Word report: method, APA table and write-up, checks, plots, explanation.

        ``language`` is ``"en"``, ``"id"`` or ``"both"`` (default: :func:`language`). Needs
        python-docx (``pip install "plainmetrics[report]"``). See :func:`plainmetrics.word_report`.
        """
        from .word import word_report

        return word_report(self, path, language=language, plots=plots)


def _join(names: Sequence[str]) -> str:
    return ", ".join(names)


def _yes_no(series: pd.Series, name: str, notes: list[str]) -> tuple[pd.Series, object]:
    values = sorted(pd.unique(series), key=str)
    lowered = [str(v).strip().lower() for v in values]
    numeric = pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
    words = [v for v, low in zip(values, lowered, strict=True) if low in _YES_WORDS]
    positive = max(values) if numeric else (words[0] if words else values[1])
    negative = values[0] if positive == values[1] else values[1]
    positive = positive.item() if isinstance(positive, np.generic) else positive
    negative = negative.item() if isinstance(negative, np.generic) else negative
    if not (set(lowered) <= {"0", "1", "0.0", "1.0", "false", "true"}):
        notes.append(
            _t(
                f"{name} has two values, so it is a yes/no outcome: 1 = {positive!r}, 0 = {negative!r}.",
                f"{name} punya dua nilai, jadi hasilnya ya/tidak: 1 = {positive!r}, 0 = {negative!r}.",
            )
        )
    return (series == positive).astype(float), positive


def _safe_frame(
    data: pd.DataFrame, names: Sequence[str], notes: list[str]
) -> tuple[pd.DataFrame, dict[str, str]]:
    """A copy whose columns can go into a formula, and the map from your names to the formula names."""
    mapping: dict[str, str] = {}
    taken: set[str] = set()
    for name in names:
        safe = (
            name
            if (_SAFE_NAME.match(name) and not keyword.iskeyword(name) and name not in {"C", "Q", "I", "np"})
            else _clean_name(name)
        )
        if safe in {"C", "Q", "I", "np"}:
            safe = "v_" + safe
        base, k = safe, 2
        while safe in taken:
            safe = f"{base}_{k}"
            k += 1
        taken.add(safe)
        mapping[name] = safe
    renamed = [f"{a!r} -> {b}" for a, b in mapping.items() if a != b]
    if renamed:
        notes.append(
            _t(
                f"Names with spaces or symbols were tidied for the model: {', '.join(renamed)}. "
                "Tip: pm.load() tidies names for you.",
                f"Nama dengan spasi atau simbol dirapikan untuk model: {', '.join(renamed)}. "
                "Tips: pm.load() merapikan nama untuk Anda.",
            )
        )
    frame = data[list(names)].rename(columns=mapping)
    return frame, mapping


def _regression(data: pd.DataFrame, y: str, xs: list[str], alpha: float) -> Analysis:
    import statsmodels.formula.api as smf

    from .method_picker import which_method
    from .models import explain

    notes: list[str] = []
    title = _t(f"Analysis: what explains {y}", f"Analisis: apa yang menjelaskan {y}")
    work = _drop_missing(data, [y, *xs], notes)
    frame, names = _safe_frame(work, [y, *xs], notes)
    y_col = frame[names[y]]
    k_y = int(y_col.nunique())
    if k_y < 2:
        raise DataProblem(
            _t(
                f"{y} has the same value in every row, so there is nothing to explain.",
                f"{y} bernilai sama di semua baris, jadi tidak ada yang bisa dijelaskan.",
            )
        )
    numeric_y = pd.api.types.is_numeric_dtype(y_col) and not pd.api.types.is_bool_dtype(y_col)
    prep = ""
    if any(a != b for a, b in names.items()):
        prep = f"data = data.rename(columns={ {a: b for a, b in names.items() if a != b}!r}); "
    if k_y == 2:
        kind = "yes_no"
        frame[names[y]], positive = _yes_no(y_col, y, notes)
        if not (numeric_y and set(pd.unique(y_col)) <= {0, 1}):
            prep += f"data[{names[y]!r}] = (data[{names[y]!r}] == {positive!r}).astype(float); "
    elif numeric_y:
        kind = "number"
    else:
        from .method_picker import which_method as pick

        choice = pick("category", y=y, x=xs)
        return Analysis(
            method=_t("Not run yet: a choice to make", "Belum dijalankan: ada pilihan"),
            why=_t(
                f"{y} holds {k_y} text groups. If they are in order (like low, medium, high) an ordered "
                "model fits; if not, a multinomial model. The options and their code are below.",
                f"{y} berisi {k_y} kelompok teks. Jika berurutan (misalnya rendah, sedang, tinggi) cocok "
                "model ordered; jika tidak, model multinomial. Pilihan dan kodenya ada di bawah.",
            ),
            notes=notes,
            report=choice,
            choice=choice,
            title=title,
        )
    terms = []
    for x in xs:
        col = frame[names[x]]
        if int(col.nunique()) < 2:
            raise DataProblem(
                _t(
                    f"{x} has the same value in every row used, so its effect cannot be estimated. Leave it out.",
                    f"{x} bernilai sama di semua baris yang dipakai, jadi pengaruhnya tidak bisa diestimasi. Keluarkan dari X.",
                )
            )
        if pd.api.types.is_numeric_dtype(col) and not pd.api.types.is_bool_dtype(col):
            terms.append(names[x])
            continue
        groups = sorted(pd.unique(col), key=str)
        if len(groups) > 30 and len(groups) > 0.5 * len(col):
            raise DataProblem(
                _t(
                    f"{x} looks like names or IDs ({len(groups)} different values), not groups. Leave it out of X.",
                    f"{x} tampaknya berisi nama atau ID ({len(groups)} nilai berbeda), bukan kelompok. Keluarkan dari X.",
                )
            )
        frame[names[x]] = col.astype(str)
        terms.append(f"C({names[x]})")
        notes.append(
            _t(
                f"{x} is text, so its {len(groups)} groups are each compared with {str(groups[0])!r}.",
                f"{x} berupa teks, jadi {len(groups)} kelompoknya masing-masing dibandingkan dengan {str(groups[0])!r}.",
            )
        )
    formula = f"{names[y]} ~ " + " + ".join(terms)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if kind == "number":
                model = smf.ols(formula, data=frame).fit()
            else:
                model = smf.logit(formula, data=frame).fit(disp=0)
    except (np.linalg.LinAlgError, ValueError, ArithmeticError) as err:
        raise DataProblem(
            _t(
                "The model could not be fitted. This usually means two X columns carry the same information, "
                "or (for a yes/no Y) one X predicts Y perfectly. Try leaving one X out.",
                "Model tidak bisa diestimasi. Biasanya karena dua kolom X membawa informasi yang sama, atau "
                "(untuk Y ya/tidak) satu X memprediksi Y dengan sempurna. Coba keluarkan satu X.",
            )
            + f" ({type(err).__name__})"
        ) from err
    if kind == "yes_no":
        from .binary import separation

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            perfect = separation(model).problem is True
        if perfect:
            raise DataProblem(
                _t(
                    f"One of the X columns predicts {y} perfectly (or almost), so the model cannot give sensible "
                    "numbers. Check that no X is just another way of writing Y, or leave that X out.",
                    f"Salah satu kolom X memprediksi {y} dengan sempurna (atau hampir), sehingga model tidak bisa "
                    "memberi angka yang masuk akal. Pastikan tidak ada X yang sebenarnya sama dengan Y, atau keluarkan X itu.",
                )
            )
    choice = which_method(kind, y=names[y], x=[names[x] for x in xs])
    option = choice.option()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = explain(model, alpha=alpha)
    method = _t(option.text("label", "en"), option.text("label", "id"))
    why = _t(
        f"{y} is a number, so linear regression (OLS) explains it from {_join(xs)}; then the usual "
        "checks run.",
        f"{y} berupa angka, jadi regresi linear (OLS) menjelaskannya dari {_join(xs)}; lalu pemeriksaan "
        "asumsi yang biasa dijalankan.",
    )
    if kind == "yes_no":
        why = _t(
            f"{y} is yes/no, so logistic regression gives the chance of 'yes' from {_join(xs)}; then the "
            "usual checks run.",
            f"{y} berupa ya/tidak, jadi regresi logistik memberi peluang 'ya' dari {_join(xs)}; lalu "
            "pemeriksaan yang biasa dijalankan.",
        )
    fit = "smf.ols" if kind == "number" else "smf.logit"
    code = prep + f'model = {fit}("{formula}", data=data).fit(); print(pm.explain(model))'
    return Analysis(
        method=method, why=why, notes=notes, report=report, model=model, choice=choice, code=code, title=title
    )


def _compare(data: pd.DataFrame, y: str, group: str, alpha: float) -> Analysis:
    from .choose import compare

    notes: list[str] = []
    _require_number(data, y, "y")
    work = _drop_missing(data, [y, group], notes)
    k = int(work[group].nunique())
    if k < 2:
        raise DataProblem(
            _t(
                f"{group} has only one group in the rows used, so there is nothing to compare.",
                f"{group} hanya punya satu kelompok di baris yang dipakai, jadi tidak ada yang dibandingkan.",
            )
        )
    if k > 30 and k > 0.5 * len(work):
        raise DataProblem(
            _t(
                f"{group} has {k} different values, which looks like a number or an ID, not groups. For a "
                f"number, use pm.analyze(data, y={y!r}, x={group!r}).",
                f"{group} punya {k} nilai berbeda, tampaknya angka atau ID, bukan kelompok. Untuk angka, "
                f"pakai pm.analyze(data, y={y!r}, x={group!r}).",
            )
        )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = compare(work, y, group, alpha=alpha)
    return Analysis(
        method=_t("Comparing groups", "Membandingkan kelompok"),
        why=_t(
            f"{y} is a number and {group} splits the rows into {k} groups. The checks below (bell shape, "
            "equal spread) decide which test fits, and it runs with its follow-up test.",
            f"{y} berupa angka dan {group} membagi baris menjadi {k} kelompok. Pemeriksaan di bawah "
            "(bentuk lonceng, sebaran sama) menentukan uji yang cocok, lalu uji itu dijalankan beserta uji lanjutannya.",
        ),
        notes=notes,
        report=report,
        code=f"print(pm.compare(data, {y!r}, {group!r}))",
        title=_t(
            f"Analysis: does {y} differ between {group} groups",
            f"Analisis: apakah {y} berbeda antar kelompok {group}",
        ),
    )


def _process(data: pd.DataFrame, y: str, x: str, meds: list[str], mods: list[str]) -> Analysis:

    notes: list[str] = []
    for name, role in [
        (y, "y"),
        (x, "x"),
        *((m, "mediator") for m in meds),
        *((w, "moderator") for w in mods),
    ]:
        _require_number(data, name, role)
    if len(mods) > 2:
        raise DataProblem(
            _t("Use at most two moderators at once.", "Pakai paling banyak dua moderator sekaligus.")
        )
    work = _drop_missing(data, [y, x, *meds, *mods], notes)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _run_process(work, y, x, meds, mods, notes)


def _run_process(
    work: pd.DataFrame, y: str, x: str, meds: list[str], mods: list[str], notes: list[str]
) -> Analysis:
    from .process import mediation, moderated_mediation, moderation

    m_arg: str | list[str] = meds[0] if len(meds) == 1 else meds
    z = mods[1] if len(mods) == 2 else None
    if meds and mods:
        report = moderated_mediation(work, x=x, m=m_arg, y=y, w=mods[0], z=z)
        method = _t("Moderated mediation (PROCESS model 7)", "Mediasi termoderasi (PROCESS model 7)")
        why = _t(
            f"{x} may work through {_join(meds)}, and {_join(mods)} may change how strongly.",
            f"{x} mungkin bekerja lewat {_join(meds)}, dan {_join(mods)} mungkin mengubah kekuatannya.",
        )
        code = f"print(pm.moderated_mediation(data, x={x!r}, m={m_arg!r}, y={y!r}, w={mods[0]!r}))"
    elif meds:
        report = mediation(work, x=x, m=m_arg, y=y)
        method = _t("Mediation (PROCESS model 4)", "Mediasi (PROCESS model 4)")
        why = _t(
            f"You asked whether {x} affects {y} through {_join(meds)}. The indirect effect is tested "
            "with a bootstrap confidence interval, the modern standard.",
            f"Anda bertanya apakah {x} memengaruhi {y} lewat {_join(meds)}. Efek tidak langsung diuji "
            "dengan selang kepercayaan bootstrap, standar yang dipakai sekarang.",
        )
        code = f"print(pm.mediation(data, x={x!r}, m={m_arg!r}, y={y!r}))"
    else:
        report = moderation(work, x=x, w=mods[0], y=y, z=z)
        method = _t("Moderation (PROCESS model 1)", "Moderasi (PROCESS model 1)")
        why = _t(
            f"You asked whether the effect of {x} on {y} depends on {_join(mods)}. The interaction is "
            "tested and the effect is shown at low, middle and high values of the moderator.",
            f"Anda bertanya apakah pengaruh {x} terhadap {y} bergantung pada {_join(mods)}. Interaksinya "
            "diuji dan pengaruhnya ditunjukkan pada nilai moderator rendah, tengah dan tinggi.",
        )
        code = f"print(pm.moderation(data, x={x!r}, w={mods[0]!r}, y={y!r}))"
    return Analysis(
        method=method,
        why=why,
        notes=notes,
        report=report,
        code=code,
        title=_t(f"Analysis: how {x} relates to {y}", f"Analisis: bagaimana {x} berhubungan dengan {y}"),
    )


def analyze(
    data: pd.DataFrame,
    y: str,
    x: str | Sequence[str] | None = None,
    *,
    group: str | None = None,
    mediator: str | Sequence[str] | None = None,
    moderator: str | Sequence[str] | None = None,
    alpha: float = 0.05,
) -> Analysis:
    """Analyse your data in one call: picks the method, runs it, explains it and runs the checks.

    Use your own column names; no formulas needed.

    - ``y`` and ``x``: regression. A number Y gets linear regression (OLS); a Y with two values
      (yes/no, 0/1, pass/fail) gets logistic regression. Text X columns (such as gender) are used as
      groups. Then the checks that fit the model run.
    - ``y`` and ``group``: compare groups. The assumptions are checked, the fitting test (t-test,
      ANOVA, Welch, Kruskal-Wallis, ...) runs, with its follow-up test.
    - ``x``, ``y`` and ``mediator``: mediation (does X work through M?).
    - ``x``, ``y`` and ``moderator``: moderation (does the effect of X depend on W?). With both, a
      moderated mediation.

    Parameters
    ----------
    data : pandas.DataFrame
        Your table, for example from :func:`load`.
    y : str
        The outcome (dependent variable): what you want to explain.
    x : str or list of str, optional
        The predictor(s) (independent variables). One column for mediation and moderation.
    group : str, optional
        A column that splits the rows into groups to compare.
    mediator, moderator : str or list of str, optional
        Column names of the mediator(s) or moderator(s).
    alpha : float, default 0.05
        The significance level.

    Returns
    -------
    Analysis
        Print it, or put it as the last line of a notebook cell. ``.model`` holds the fitted model,
        ``.report`` the full explanation and ``.save("results.xlsx")`` writes the tables.

    Raises
    ------
    DataProblem
        With the fix: a misspelled column (and the closest name), text where a number is needed, too
        few complete rows, a column with one value, or a missing X.

    Examples
    --------
    >>> import plainmetrics as pm
    >>> data = pm.load("sample", show=False)
    >>> result = pm.analyze(data, y="card_spending", x=["age", "income", "owns_home"])
    >>> result.method
    'Linear regression (OLS)'
    """
    if not isinstance(data, pd.DataFrame):
        raise DataProblem(
            _t(
                "The first thing inside pm.analyze() must be your table. Read it first: data = pm.load('file.xlsx').",
                "Isian pertama pm.analyze() harus tabel Anda. Baca dulu: data = pm.load('file.xlsx').",
            )
        )
    if not isinstance(y, str):
        raise DataProblem(
            _t(
                'y must be one column name in quotes, like y="loyalty".',
                'y harus satu nama kolom dalam tanda kutip, seperti y="loyalitas".',
            )
        )
    if not 0 < float(alpha) < 1:
        raise DataProblem(
            _t(
                "alpha must be between 0 and 1, usually 0.05.",
                "alpha harus di antara 0 dan 1, biasanya 0,05.",
            )
        )
    xs = _as_names(x, "x")
    meds = _as_names(mediator, "mediator")
    mods = _as_names(moderator, "moderator")
    groups = _as_names(group, "group")
    if len(groups) > 1:
        raise DataProblem(
            _t(
                'group must be one column name, like group="class".',
                'group harus satu nama kolom, seperti group="kelas".',
            )
        )
    _require_columns(data, [y, *xs, *meds, *mods, *groups])
    if groups:
        if xs or meds or mods:
            raise DataProblem(
                _t(
                    "Use group= on its own to compare groups. To add predictors, put the group column in x instead.",
                    "Pakai group= sendiri untuk membandingkan kelompok. Untuk menambah prediktor, masukkan kolom kelompok ke x.",
                )
            )
        return _compare(data, y, groups[0], float(alpha))
    if not xs:
        raise DataProblem(
            _t(
                f'Name what you think explains {y}, for example pm.analyze(data, y="{y}", x=["price", "trust"]). '
                "To compare groups, use group= instead. Not sure? pm.which_method(ask=True).",
                f'Sebutkan apa yang menurut Anda menjelaskan {y}, misalnya pm.analyze(data, y="{y}", '
                'x=["harga", "kepercayaan"]). Untuk membandingkan kelompok, pakai group=. Belum yakin? '
                "pm.which_method(ask=True).",
            )
        )
    if meds or mods:
        if len(xs) != 1:
            raise DataProblem(
                _t(
                    "Mediation and moderation take one X. Put other variables you want to control for in your own "
                    "pm.mediation(..., covariates=[...]) call.",
                    "Mediasi dan moderasi memakai satu X. Variabel kontrol lain bisa dimasukkan lewat "
                    "pm.mediation(..., covariates=[...]).",
                )
            )
        return _process(data, y, xs[0], meds, mods)
    return _regression(data, y, xs, float(alpha))
