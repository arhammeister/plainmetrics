"""A thesis-ready Word report in one call (added in 0.4.0).

>>> result = pm.analyze(data, y="loyalty", x=["price", "trust"])   # doctest: +SKIP
>>> result.save_word("report.docx")                                 # doctest: +SKIP

The file holds, in English, Bahasa Indonesia or both: what was run and why,
an APA-style results table, a write-up paragraph to adapt, the checks, the
check plots, and the plain-language explanation.

Needs the optional ``python-docx`` package: ``pip install "plainmetrics[report]"``.

Safety: the file name must end in ``.docx``; the file is written to a
temporary file in the same folder and then moved into place, so a failed
save never leaves half a file; text that Word cannot hold (control
characters from a data file) is removed first.
"""

from __future__ import annotations

import io
import math
import os
import re
import tempfile
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np

from . import _config
from .easy import Analysis, DataProblem, _in, _t

_BAD_XML = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ud800-\udfff\ufffe\uffff]")

_WORDS = {
    "report": ("plainmetrics report", "Laporan plainmetrics"),
    "question": ("Research question", "Pertanyaan penelitian"),
    "read_as": ("Read as", "Dibaca sebagai"),
    "method": ("Method", "Metode"),
    "why": ("Why this method", "Alasan memilih metode ini"),
    "data": ("About the data", "Tentang data"),
    "table": ("Results table", "Tabel hasil"),
    "apa": ("Write-up (APA style)", "Penulisan hasil (gaya APA)"),
    "apa_tip": (
        "Adapt these sentences to your own words before you use them.",
        "Sesuaikan kalimat-kalimat ini dengan kata-kata Anda sendiri sebelum dipakai.",
    ),
    "checks": ("Checks", "Pemeriksaan"),
    "check": ("Check", "Pemeriksaan"),
    "result": ("Result", "Hasil"),
    "plots": ("Check plots", "Grafik pemeriksaan"),
    "explain": ("Plain-language explanation", "Penjelasan dalam bahasa sehari-hari"),
    "predictor": ("Predictor", "Prediktor"),
    "made": (
        "Made with plainmetrics {v} (https://github.com/arhammeister/plainmetrics).",
        "Dibuat dengan plainmetrics {v} (https://github.com/arhammeister/plainmetrics).",
    ),
}


def _w(key: str, language: str) -> str:
    en, idn = _WORDS[key]
    return idn if language == "id" else en


def clean(text: object) -> str:
    """``text`` without the characters that a Word file cannot hold."""
    return _BAD_XML.sub("", str(text))


def apa_number(x: float | None, digits: int = 2) -> str:
    """A number for an APA write-up: two decimals, a minus sign, "-" when missing."""
    if x is None or not math.isfinite(float(x)):
        return "-"
    return f"{float(x):.{digits}f}"


def apa_b(x: float) -> str:
    """A coefficient for the write-up: two decimals, or enough digits that a small value is not shown as 0.00."""
    x = float(x)
    if not math.isfinite(x):
        return "-"
    if x == 0 or abs(x) >= 0.1:
        return f"{x:.2f}"
    if abs(x) >= 0.01:
        return f"{x:.3f}"
    return str(np.format_float_positional(x, precision=2, unique=True, fractional=False, trim="-"))


def apa_p(p: float | None) -> str:
    """``"p = .032"`` or ``"p < .001"``, with no leading zero, as APA style asks."""
    if p is None or not math.isfinite(float(p)):
        return "p = -"
    if p < 0.001:
        return "p < .001"
    return "p = " + f"{float(p):.3f}".lstrip("0")


def _no_zero(x: float) -> str:
    text = f"{x:.2f}"
    return text.replace("0.", ".", 1) if text.startswith(("0.", "-0.")) else text


def _kind(model: Any) -> str | None:
    if model is None:
        return None
    from .models import model_kind

    kind = model_kind(model)
    return kind if kind in ("ols", "logit") else None


def _terms(model: Any) -> list[str]:
    from .models import _CONST_NAMES

    return [str(n) for n in model.params.index if str(n) not in _CONST_NAMES]


def regression_table(model: Any, language: str = "en") -> tuple[list[str], list[list[str]]]:
    """The APA-style table for a linear (OLS) or logistic regression: header and rows."""
    kind = _kind(model)
    if kind is None:
        raise ValueError("regression_table() needs a linear (OLS) or logistic regression.")
    ci = model.conf_int()
    head = [_w("predictor", language), "b", "SE"]
    if kind == "ols":
        head += ["t", "95% CI" if language == "en" else "SK 95%", "p"]
    else:
        head += ["z", "OR", ("95% CI (OR)" if language == "en" else "SK 95% (OR)"), "p"]
    rows = []
    for name in _terms(model):
        b, se, stat, p = (float(v[name]) for v in (model.params, model.bse, model.tvalues, model.pvalues))
        low, high = float(ci.loc[name, 0]), float(ci.loc[name, 1])
        row = [name, apa_number(b, 3), apa_number(se, 3), apa_number(stat)]
        if kind == "ols":
            row.append(f"[{apa_number(low, 3)}, {apa_number(high, 3)}]")
        else:
            row += [
                apa_number(math.exp(b), 3),
                f"[{apa_number(math.exp(low), 3)}, {apa_number(math.exp(high), 3)}]",
            ]
        row.append(apa_p(p)[4:] if p >= 0.001 else "< .001")
        rows.append(row)
    return head, rows


def apa_paragraph(model: Any, alpha: float = 0.05, language: str = "en") -> str:
    """An APA-style results paragraph for a linear (OLS) or logistic regression.

    The numbers come straight from the fitted model: the same as R's ``lm()`` and ``glm()``.
    """
    kind = _kind(model)
    if kind is None:
        raise ValueError("apa_paragraph() needs a linear (OLS) or logistic regression.")
    y = str(model.model.endog_names)
    terms = _terms(model)
    xs = ", ".join(terms)
    n = int(model.nobs)
    level = int(round((1 - alpha) * 100))
    ci = model.conf_int(alpha=alpha)
    out: list[str] = []
    if kind == "ols":
        df1, df2 = int(model.df_model), int(model.df_resid)
        fit_p = float(model.f_pvalue)
        many = len(terms) > 1
        if language == "id":
            out.append(
                f"Regresi linear {'berganda' if many else 'sederhana'} dijalankan untuk memprediksi {y} dari {xs} (n = {n}). Model ini "
                f"{'signifikan' if fit_p < alpha else 'tidak signifikan'}, F({df1}, {df2}) = "
                f"{apa_number(model.fvalue)}, {apa_p(fit_p)}, dan menjelaskan {apa_number(model.rsquared * 100, 1)}% "
                f"variasi {y} (R² = {_no_zero(model.rsquared)}, R² disesuaikan = {_no_zero(model.rsquared_adj)})."
            )
        else:
            out.append(
                f"A {'multiple' if many else 'simple'} linear regression was run to predict {y} from {xs} (n = {n}). The model was "
                f"{'statistically significant' if fit_p < alpha else 'not statistically significant'}, "
                f"F({df1}, {df2}) = {apa_number(model.fvalue)}, {apa_p(fit_p)}, and explained "
                f"{apa_number(model.rsquared * 100, 1)}% of the variance in {y} (R² = {_no_zero(model.rsquared)}, "
                f"adjusted R² = {_no_zero(model.rsquared_adj)})."
            )
    else:
        chi, df1, fit_p = float(model.llr), int(model.df_model), float(model.llr_pvalue)
        if language == "id":
            out.append(
                f"Regresi logistik biner dijalankan untuk memprediksi {y} dari {xs} (n = {n}). Model ini "
                f"{'signifikan' if fit_p < alpha else 'tidak signifikan'}, χ²({df1}) = {apa_number(chi)}, "
                f"{apa_p(fit_p)}, dengan pseudo R² McFadden = {_no_zero(model.prsquared)}."
            )
        else:
            out.append(
                f"A binary logistic regression was run to predict {y} from {xs} (n = {n}). The model was "
                f"{'statistically significant' if fit_p < alpha else 'not statistically significant'}, "
                f"χ²({df1}) = {apa_number(chi)}, {apa_p(fit_p)}, McFadden's pseudo R² = {_no_zero(model.prsquared)}."
            )
    for name in terms:
        b, p = float(model.params[name]), float(model.pvalues[name])
        low, high = float(ci.loc[name, 0]), float(ci.loc[name, 1])
        sig = p < alpha
        ci_word = f"SK {level}%" if language == "id" else f"{level}% CI"
        if kind == "ols":
            stat = f"b = {apa_b(b)}, t({int(model.df_resid)}) = {apa_number(model.tvalues[name])}, {apa_p(p)}"
            stat_ci = f"{ci_word} [{apa_b(low)}, {apa_b(high)}]"
        else:
            stat = f"b = {apa_b(b)}, z = {apa_number(model.tvalues[name])}, {apa_p(p)}, OR = {apa_b(math.exp(b))}"
            stat_ci = f"{ci_word} [{apa_b(math.exp(low))}, {apa_b(math.exp(high))}]"
        if language == "id":
            word = "secara signifikan memprediksi" if sig else "tidak secara signifikan memprediksi"
            out.append(f"{name} {word} {y}, {stat}, {stat_ci}.")
        else:
            word = "significantly predicted" if sig else "did not significantly predict"
            out.append(f"{name} {word} {y}, {stat}, {stat_ci}.")
    return " ".join(out)


def _checks_line(report: Any, language: str) -> str:
    results = list(getattr(report, "results", []) or [])
    if not results:
        return ""
    bad = [r.name(language) for r in results if getattr(r, "problem", None) is True]
    n = len(results)
    if language == "id":
        if not bad:
            return f"Tidak satu pun dari {n} pemeriksaan asumsi menunjukkan masalah."
        return f"{len(bad)} dari {n} pemeriksaan asumsi menunjukkan masalah: {'; '.join(bad)}."
    if not bad:
        return f"None of the {n} assumption checks pointed to a problem."
    return f"{len(bad)} of the {n} assumption checks pointed to a problem: {'; '.join(bad)}."


def _write_up(report: Any, model: Any, alpha: float, language: str) -> list[str]:
    parts: list[str] = []
    if _kind(model) is not None:
        parts.append(apa_paragraph(model, alpha, language))
    own = getattr(report, "write_up", None)
    if callable(own):
        import inspect

        try:
            takes = "language" in inspect.signature(own).parameters
        except (TypeError, ValueError):
            takes = False
        if takes:
            parts.append(str(own(language=language)))
        elif language == "en":
            parts.append(str(own()))
    if language == "id" or not parts:
        line = _checks_line(report, language)
        if line:
            parts.append(line)
    return [p for p in parts if p.strip()]


_MD_INLINE = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*)")


def _unescape(text: str) -> str:
    return re.sub(r"\\(.)", r"\1", text)


def _add_rich(paragraph: Any, text: str) -> None:
    """Add Markdown text with **bold** and *italic* parts as runs."""
    for piece in _MD_INLINE.split(text):
        if not piece:
            continue
        if piece.startswith("**") and piece.endswith("**") and len(piece) > 4:
            paragraph.add_run(clean(_unescape(piece[2:-2]))).bold = True
        elif piece.startswith("*") and piece.endswith("*") and len(piece) > 2:
            paragraph.add_run(clean(_unescape(piece[1:-1]))).italic = True
        else:
            paragraph.add_run(clean(_unescape(piece)))


def _add_markdown(doc: Any, markdown: str) -> None:
    for raw in markdown.splitlines():
        line = raw.rstrip()
        if not line.strip() or line.strip() == "---":
            continue
        if line.startswith("#"):
            level = min(len(line) - len(line.lstrip("#")), 4)
            doc.add_heading(clean(_unescape(line.lstrip("#").strip())), level=max(2, level - 1))
        elif line.lstrip().startswith("- "):
            _add_rich(doc.add_paragraph(style="List Bullet"), line.lstrip()[2:])
        else:
            _add_rich(doc.add_paragraph(), line)


def _add_table(doc: Any, head: list[str], rows: list[list[str]]) -> None:
    table = doc.add_table(rows=1, cols=len(head))
    table.style = "Table Grid"
    for cell, text in zip(table.rows[0].cells, head, strict=True):
        cell.text = ""
        cell.paragraphs[0].add_run(clean(text)).bold = True
    for row in rows:
        cells = table.add_row().cells
        for cell, text in zip(cells, row, strict=True):
            cell.text = clean(text)


def _plot_png(model: Any, alpha: float) -> bytes | None:
    """The four check plots of a linear regression as PNG bytes, or None without matplotlib."""
    if model is None or _kind(model) != "ols":
        return None
    try:
        import matplotlib

        matplotlib.use("Agg", force=False)
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    from .plots import plot

    fig = plot(model, alpha=alpha)
    try:
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=150, bbox_inches="tight")
        return buffer.getvalue()
    finally:
        plt.close(fig)


def _section(doc: Any, result: Any, language: str, alpha: float, png: bytes | None) -> None:
    from docx.shared import Inches

    from . import _dual
    from ._result import format_p

    is_analysis = isinstance(result, Analysis)
    report = result.report if is_analysis else result
    model = result.model if is_analysis else None
    title = _in(result.title, language) if is_analysis and result.title else _w("report", language)
    doc.add_heading(clean(title), level=1)
    if is_analysis:
        if result.question:
            p = doc.add_paragraph()
            p.add_run(_w("question", language) + ": ").bold = True
            p.add_run(clean(result.question))
        if result.understood:
            p = doc.add_paragraph()
            p.add_run(_w("read_as", language) + ": ").bold = True
            p.add_run(clean(_in(result.understood, language)))
        p = doc.add_paragraph()
        p.add_run(_w("method", language) + ": ").bold = True
        p.add_run(clean(_in(result.method, language)))
        p = doc.add_paragraph()
        p.add_run(_w("why", language) + ": ").bold = True
        p.add_run(clean(_in(result.why, language)))
        if result.notes:
            doc.add_heading(_w("data", language), level=2)
            for note in result.notes:
                doc.add_paragraph(clean(_in(note, language)), style="List Bullet")
    if _kind(model) is not None:
        doc.add_heading(_w("table", language), level=2)
        head, rows = regression_table(model, language)
        _add_table(doc, head, rows)
    write_up = _dual.in_language(language, lambda lang: _write_up(report, model, alpha, lang))
    if write_up:
        doc.add_heading(_w("apa", language), level=2)
        tip = doc.add_paragraph()
        tip.add_run(_w("apa_tip", language)).italic = True
        for text in write_up:
            doc.add_paragraph(clean(text))
    results = list(getattr(report, "results", []) or [])
    if results:
        doc.add_heading(_w("checks", language), level=2)
        rows = [
            [f"{r.mark} {r.name(language)}", r.text("verdict", language), format_p(r.p_value)]
            for r in results
        ]
        _add_table(doc, [_w("check", language), _w("result", language), "p"], rows)
    if png is not None:
        doc.add_heading(_w("plots", language), level=2)
        doc.add_picture(io.BytesIO(png), width=Inches(6.2))
    markdown = getattr(report, "to_markdown", None)
    if callable(markdown):
        doc.add_heading(_w("explain", language), level=2)
        text = _dual.in_language(language, lambda lang: markdown(language=lang))
        _add_markdown(doc, str(text))
    elif report is not None:
        doc.add_heading(_w("explain", language), level=2)
        text = _dual.in_language(language, lambda lang: _in(report, lang))
        for para in str(text).split("\n\n"):
            doc.add_paragraph(clean(para))


def _target(path: str | PathLike[str]) -> Path:
    if not isinstance(path, (str, PathLike)):
        raise DataProblem(
            _t(
                'Give a file name in quotes, like "report.docx".',
                'Beri nama file dalam tanda kutip, seperti "laporan.docx".',
            )
        )
    target = Path(path).expanduser()
    if target.suffix.lower() != ".docx":
        raise DataProblem(_t("Give a file name that ends in .docx.", "Beri nama file yang berakhiran .docx."))
    if target.is_dir():
        raise DataProblem(
            _t(f"{target} is a folder, not a file name.", f"{target} adalah folder, bukan nama file.")
        )
    if not target.parent.exists():
        raise DataProblem(
            _t(
                f"The folder {target.parent} does not exist. Create it first or save in the current folder.",
                f"Folder {target.parent} tidak ada. Buat dulu, atau simpan di folder saat ini.",
            )
        )
    return target


def word_report(
    result: Any,
    path: str | PathLike[str] = "report.docx",
    *,
    language: str | None = None,
    alpha: float = 0.05,
    plots: bool = True,
) -> Path:
    """Save a thesis-ready Word report (``.docx``) of a result and return the file's path.

    Parameters
    ----------
    result : Analysis or report
        What :func:`plainmetrics.analyze` or :func:`plainmetrics.ask` returned, or any plainmetrics
        report (for example from :func:`plainmetrics.explain`).
    path : str or path, default "report.docx"
        The file name. It must end in ``.docx``. An old file with the same name is replaced.
    language : {"en", "id", "both"}, optional
        The language of the report. Defaults to :func:`plainmetrics.language`. ``"both"`` puts the
        English report first and the Bahasa Indonesia report after it, on a new page.
    alpha : float, default 0.05
        The significance level for the write-up.
    plots : bool, default True
        Add the four check plots of a linear regression (needs matplotlib).

    Returns
    -------
    pathlib.Path
        Where the file was saved.

    Raises
    ------
    DataProblem
        If python-docx is not installed, or the file name or folder is not usable.
    """
    target = _target(path)
    mode = language or _config.mode
    if mode not in _config.MODES:
        raise DataProblem(
            _t(
                f"language must be 'en', 'id' or 'both', not {language!r}.",
                f"language harus 'en', 'id' atau 'both', bukan {language!r}.",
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
    from . import __version__

    model = result.model if isinstance(result, Analysis) else None
    png = _plot_png(model, alpha) if plots else None
    doc = docx.Document()
    languages = ["en", "id"] if mode == "both" else [mode]
    for i, lang in enumerate(languages):
        if i:
            doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
        _section(doc, result, lang, alpha, png)
        footer = doc.add_paragraph()
        footer.add_run(_w("made", lang).format(v=__version__)).italic = True
    handle, temp = tempfile.mkstemp(suffix=".docx", dir=target.parent)
    os.close(handle)
    try:
        doc.save(temp)
        os.replace(temp, target)
    finally:
        if os.path.exists(temp):
            os.remove(temp)
    return target
