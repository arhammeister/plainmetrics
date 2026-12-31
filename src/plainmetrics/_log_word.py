"""The one-page Word report of a machine log (added in 0.5.0). Use ``log.save_word(...)``."""

from __future__ import annotations

import math
import os
import tempfile
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import _config
from .easy import DataProblem, _in, _t

if TYPE_CHECKING:  # pragma: no cover
    from .logs import LogData

_WORDS = {
    "title": ("Log report", "Laporan log"),
    "read": ("What was read", "Yang terbaca"),
    "look": ("Please look at", "Mohon periksa"),
    "down": ("Downtime", "Waktu henti"),
    "events": ("Most frequent event codes", "Kode kejadian paling sering"),
    "trends": ("Trends and odd values", "Tren dan nilai janggal"),
    "next": ("What to do next", "Langkah berikutnya"),
    "machine": ("Machine", "Mesin"),
    "running": ("Running (h)", "Jalan (jam)"),
    "stopped": ("Stopped (h)", "Berhenti (jam)"),
    "stops": ("Stops", "Henti"),
    "avail": ("Availability", "Ketersediaan"),
    "code": ("Code", "Kode"),
    "count": ("Count", "Jumlah"),
    "cum": ("Cumulative %", "Kumulatif %"),
    "reading": ("Reading", "Pembacaan"),
    "trend": ("Trend", "Tren"),
    "odd": ("Odd values", "Nilai janggal"),
    "synthetic": (
        "Check the numbers against the machine's own records before you decide anything from them.",
        "Cocokkan angka-angka ini dengan catatan mesin sendiri sebelum mengambil keputusan.",
    ),
    "made": (
        "Made with plainmetrics {v} (https://github.com/arhammeister/plainmetrics).",
        "Dibuat dengan plainmetrics {v} (https://github.com/arhammeister/plainmetrics).",
    ),
}
_TREND_WORDS = {
    "rising": ("rising", "naik"),
    "falling": ("falling", "turun"),
    "none": ("no clear trend", "tidak ada tren jelas"),
    "too few values": ("too few values", "nilai terlalu sedikit"),
}


def _w(key: str, lang: str) -> str:
    en, idn = _WORDS[key]
    return idn if lang == "id" else en


def _table(doc: Any, header: list[str], rows: list[list[str]]) -> None:
    from .word import clean

    table = doc.add_table(rows=1, cols=len(header))
    table.style = "Table Grid"
    for cell, value in zip(table.rows[0].cells, header, strict=True):
        cell.text = clean(value)
    for row in rows:
        cells = table.add_row().cells
        for cell, value in zip(cells, row, strict=True):
            cell.text = clean(value)


def _number(x: float, digits: int = 2) -> str:
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{digits}f}"


def _section(doc: Any, log: LogData, lang: str) -> None:
    from .logs import LogProblem
    from .word import clean

    check = log.check()
    doc.add_heading(clean(f"{_w('title', lang)}: {check.name}"), level=1)
    doc.add_heading(_w("read", lang), level=2)
    period = f"{check.start} - {check.end}" if check.time else "-"
    doc.add_paragraph(
        clean(
            _in(
                _t(
                    f"{check.rows} rows ({check.format}); period {period}; readings: {', '.join(check.numbers) or '-'}.",
                    f"{check.rows} baris ({check.format}); periode {period}; pembacaan: {', '.join(check.numbers) or '-'}.",
                ),
                lang,
            )
        )
    )
    if check.findings:
        doc.add_paragraph(_w("look", lang) + ":")
        for finding in check.findings:
            doc.add_paragraph(clean(_in(finding, lang)), style="List Bullet")
    if check.time and check.status:
        try:
            down = log.downtime()
        except LogProblem:
            down = None
        if down is not None:
            doc.add_heading(_w("down", lang), level=2)
            rows = [
                [
                    str(r.source),
                    _number(r.running_hours),
                    _number(r.stopped_hours),
                    str(r.stops),
                    "-" if math.isnan(r.availability) else f"{r.availability:.1%}",
                    _number(r.mtbf_hours),
                    _number(r.mttr_hours),
                ]
                for r in down.table.itertuples(index=False)
            ]
            _table(
                doc,
                [_w(k, lang) for k in ("machine", "running", "stopped", "stops", "avail")]
                + ["MTBF (h)", "MTTR (h)"],
                rows,
            )
    if check.status:
        events = log.events().head(5)
        doc.add_heading(_w("events", lang), level=2)
        _table(
            doc,
            [_w("code", lang), _w("count", lang), _w("cum", lang)],
            [
                [str(r.code), str(r.count), f"{r.cumulative_percent:.1f}"]
                for r in events.itertuples(index=False)
            ],
        )
    if check.numbers:
        trends = log.trends()
        doc.add_heading(_w("trends", lang), level=2)
        _table(
            doc,
            [_w("reading", lang), _w("trend", lang), "p", _w("odd", lang)],
            [
                [
                    str(r.variable),
                    _TREND_WORDS[str(r.trend)][1 if lang == "id" else 0],
                    _number(r.p_value, 3),
                    str(r.odd_values),
                ]
                for r in trends.itertuples(index=False)
            ],
        )
    doc.add_heading(_w("next", lang), level=2)
    for what, _code in log.suggest().items[:4]:
        doc.add_paragraph(clean(_in(what, lang)), style="List Bullet")
    doc.add_paragraph(_w("synthetic", lang)).runs[0].italic = True


def log_word_report(log: LogData, path: str | PathLike[str], *, language: str | None = None) -> Path:
    """Save the one-page report of a confirmed log and return the file's path."""
    from . import __version__
    from .word import _target

    target = _target(path)
    mode = language or _config.mode
    if mode not in _config.MODES:
        raise DataProblem(
            _t(
                f"language must be 'en', 'id' or 'both', not {language!r}.",
                "language harus 'en', 'id' atau 'both'.",
            )
        )
    try:
        import docx
        from docx.enum.text import WD_BREAK
    except ImportError as err:
        raise DataProblem(
            _t(
                'A Word report needs python-docx: run  %pip install "plainmetrics[report]"',
                'Laporan Word memerlukan python-docx: jalankan  %pip install "plainmetrics[report]"',
            )
        ) from err
    doc = docx.Document()
    for i, lang in enumerate(["en", "id"] if mode == "both" else [mode]):
        if i:
            doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
        _section(doc, log, lang)
        doc.add_paragraph().add_run(_w("made", lang).format(v=__version__)).italic = True
    handle, temp = tempfile.mkstemp(suffix=".docx", dir=target.parent)
    os.close(handle)
    try:
        doc.save(temp)
        os.replace(temp, target)
    finally:
        if os.path.exists(temp):
            os.remove(temp)
    return target
