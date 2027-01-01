"""The no-code app for Google Colab (added in 0.5.0): menus only, no typing code.

>>> import plainmetrics as pm
>>> pm.gui()                                        # doctest: +SKIP
>>> pm.gui(modules=["management"])                  # doctest: +SKIP
>>> pm.gui(modules=["engineering", "logistics"])    # doctest: +SKIP

Five steps on one screen: (1) choose the language and the modules you need, (2) upload a file
(a table such as an Excel survey, or a machine log), (3) look at what was read, (4) pick a method
from the menu (or type a question in plain words), fill in its boxes from dropdowns and press
Run, (5) read the explained result and its plot, copy the matching code, and download a Word
report.

The Core module is always on. Other modules (see :func:`plainmetrics.gui_modules`) add their own
methods to the menu, so a management student only sees management methods.

Needs ``ipywidgets`` (already in Colab): ``pip install "plainmetrics[gui]"``.

Safety: uploaded files are size-checked, saved under a cleaned name in a private temporary
folder, and read only by :func:`plainmetrics.load` or :func:`plainmetrics.read_log`; nothing in
a file or a box is ever run as code; every text shown is HTML-escaped; the feedback buttons are
plain links to a Google Form (no tokens or passwords in the code).
"""

from __future__ import annotations

import base64
import html
import io
import re
import tempfile
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from . import _config
from . import _gui_registry as registry
from ._gui_registry import Form, Outcome, Text, text

# TODO(feedback form): put the link of the Google Form the maintainer owns here when it is ready.
# One constant only; the buttons "Kirim masukan / Send feedback" and "Apa yang Anda sukai?" open it.
# It must be an https://docs.google.com/forms/... or https://forms.gle/... link. No tokens or keys.
FEEDBACK_FORM_URL = ""

#: The repository, for the small "Give a star on GitHub" link.
GITHUB_URL = "https://github.com/arhammeister/plainmetrics"

#: Largest file the upload box takes, in megabytes (the same limit as :func:`plainmetrics.load`).
MAX_UPLOAD_MB = 100

_FORM_LINK = re.compile(r"^https://(docs\.google\.com/forms/|forms\.gle/)[A-Za-z0-9_\-/?=&.%]+$")
_SAFE_FILE = re.compile(r"[^A-Za-z0-9._-]+")
_TABLE_TYPES = (".csv", ".txt", ".tsv", ".xlsx", ".xlsm", ".xls")


class GuiProblem(ValueError):
    """The app cannot start, for a reason explained in plain words."""


def _widgets() -> Any:
    try:
        import ipywidgets
    except ImportError as err:
        raise GuiProblem(
            str(
                text(
                    'The app needs ipywidgets (Google Colab has it). Run  %pip install "plainmetrics[gui]"  '
                    "and run this cell again.",
                    "Aplikasi ini memerlukan ipywidgets (Google Colab sudah punya). Jalankan  %pip install "
                    '"plainmetrics[gui]"  lalu jalankan sel ini lagi.',
                )
            )
        ) from err
    return ipywidgets


def _esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def _pre(value: object) -> str:
    return f'<pre style="white-space:pre-wrap;font-size:13px;line-height:1.35">{_esc(value)}</pre>'


def feedback_links(url: str | None = None) -> str:
    """The HTML of the feedback row: send feedback, what did you like, and a small GitHub star link.

    Uses :data:`FEEDBACK_FORM_URL` unless ``url`` is given. A link that is not a Google Form link is
    not shown, so a wrong value can never send students somewhere else.
    """
    link = FEEDBACK_FORM_URL if url is None else url
    star = (
        f'<a href="{_esc(GITHUB_URL)}" target="_blank" rel="noopener noreferrer" '
        f'style="font-size:12px">&#9733; {_esc(text("Give a star on GitHub", "Beri bintang di GitHub"))}</a>'
    )
    if not link or not _FORM_LINK.match(link):
        note = text(
            "The feedback form is coming soon.",
            "Formulir masukan segera tersedia.",
        )
        return f'<div style="margin-top:8px">{_esc(note)} &nbsp; {star}</div>'
    button = (
        '<a href="{u}" target="_blank" rel="noopener noreferrer" style="display:inline-block;padding:4px 10px;'
        'margin-right:8px;border:1px solid #888;border-radius:4px;text-decoration:none">{t}</a>'
    )
    send = button.format(u=_esc(link), t="Kirim masukan / Send feedback")
    like = button.format(u=_esc(link), t=_esc(text("What did you like?", "Apa yang Anda sukai?")))
    return f'<div style="margin-top:8px">{send}{like}{star}</div>'


def _figure_html(figure: Any) -> str:
    if figure is None or not hasattr(figure, "savefig"):
        return ""
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=110, bbox_inches="tight")
    try:
        import matplotlib.pyplot as plt

        plt.close(figure)
    except ImportError:  # pragma: no cover - a figure without matplotlib cannot exist
        pass
    data = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f'<img src="data:image/png;base64,{data}" style="max-width:100%"/>'


def _default_plot(result: Any) -> Any:
    model = getattr(result, "model", None)
    if model is None:
        return None
    from .plots import plot

    try:
        return plot(model)
    except Exception:  # a model the check plots do not cover: no plot, the text still shows
        return None


def _safe_plot(plot: Any, result: Any) -> str:
    """The plot as HTML; a plot that fails never hides the result (the reason is shown instead)."""
    try:
        return _figure_html(plot(result))
    except Exception as err:
        return f"<small>{_esc(text('No plot for this result', 'Tidak ada grafik untuk hasil ini'))}: {_esc(err)}</small>"


def _upload_items(value: Any) -> list[tuple[str, bytes]]:
    """The (name, bytes) pairs of an ipywidgets FileUpload value (versions 7 and 8)."""
    items: list[tuple[str, bytes]] = []
    if isinstance(value, Mapping):  # ipywidgets 7 (Google Colab): {name: {"content": bytes, ...}}
        for name, item in value.items():
            items.append((str(name), bytes(item["content"])))
    else:  # ipywidgets 8: a tuple of {"name": ..., "content": memoryview}
        for item in value or ():
            items.append((str(item["name"]), bytes(item["content"])))
    return items


def _safe_name(name: str) -> str:
    base = Path(name.replace("\\", "/")).name
    cleaned = _SAFE_FILE.sub("_", base).strip("._") or "upload"
    return cleaned[:120]


class App:
    """The app on screen. ``pm.gui()`` makes one; show it as the last line of a cell.

    The methods below are what the buttons do, so the app can also be driven from code
    (for teaching or testing): ``app.load("data.xlsx")``, ``app.choose("core.ttest")``,
    ``app.fill(y="score", group="class")``, ``app.run()``.
    """

    def __init__(self, modules: Sequence[str] | None = None, *, data: pd.DataFrame | None = None) -> None:
        self.w = _widgets()
        self.modules: list[str] = ["core"]
        for key in modules or ():
            name = registry.module(key).key
            if name not in self.modules:
                self.modules.append(name)
        self.data: pd.DataFrame | None = None
        self.data_note = ""
        self.log: Any = None
        self.file_kind = "auto"
        self.form: Form | None = None
        self.outcome: Outcome | None = None
        self.result_html = ""
        self.report_html = ""
        self.boxes: dict[str, Any] = {}
        self._folder = tempfile.TemporaryDirectory(prefix="plainmetrics_")
        self.widget = self.w.VBox()
        if data is not None:
            self.load(data)
        self.render()

    # ------------------------------------------------------------------------------- showing it

    def _repr_mimebundle_(self, **kwargs: Any) -> Any:
        return self.widget._repr_mimebundle_(**kwargs)

    def _ipython_display_(self) -> None:  # pragma: no cover - needs a notebook front end
        import importlib

        importlib.import_module("IPython.display").display(self.widget)

    def render(self) -> None:
        """Rebuild the screen in the language in use, keeping the data, method and boxes."""
        w = self.w
        values = self.values() if self.form is not None else {}
        title = w.HTML(
            "<h3 style='margin:4px 0'>plainmetrics</h3><div>"
            + _esc(
                text(
                    "Statistics explained in plain words. Choose, upload, pick a method, press Run.",
                    "Statistik dengan penjelasan sederhana. Pilih, unggah, pilih metode, tekan Jalankan.",
                )
            )
            + "</div>"
        )
        language = w.ToggleButtons(
            options=[("English", "en"), ("Bahasa Indonesia", "id"), ("Both / Keduanya", "both")],
            value=_config.mode,
            description="",
        )
        language.observe(lambda change: self.set_language(change["new"]), names="value")
        modules = []
        for m in registry.modules():
            box = w.Checkbox(
                value=m.key in self.modules,
                description=m.title.pick(),
                disabled=m.key == "core",
                indent=False,
                tooltip=m.summary.pick(),
                layout=w.Layout(width="auto"),
            )
            box.observe(lambda change, key=m.key: self.toggle_module(key, change["new"]), names="value")
            modules.append(box)
        steps = [
            title,
            self._step(1, text("Language and modules", "Bahasa dan modul")),
            language,
            w.HBox(modules, layout=w.Layout(flex_flow="row wrap")),
            self._step(2, text("Your data", "Data Anda")),
            self._data_panel(),
            self._step(3, text("Method", "Metode")),
            self._method_panel(values),
            self._step(4, text("Result", "Hasil")),
            w.HTML(self.result_html),
            *self._report_parts(),
            w.HTML(feedback_links()),
        ]
        self.widget.children = tuple(steps)

    def _step(self, number: int, label: Text) -> Any:
        return self.w.HTML(f"<h4 style='margin:14px 0 4px'>{number}. {_esc(label)}</h4>")

    # ------------------------------------------------------------------------------- language, modules

    def set_language(self, mode: str) -> None:
        """Show everything in "en", "id" or "both"."""
        from .easy import language

        language(mode)
        self.render()

    def toggle_module(self, key: str, on: bool) -> None:
        """Switch a module's methods on or off in the menu (Core always stays on)."""
        key = registry.module(key).key
        if key == "core":
            return
        if on and key not in self.modules:
            self.modules.append(key)
        if not on and key in self.modules:
            self.modules.remove(key)
            if self.form is not None and self.form.module == key:
                self.form = None
        self.render()

    # ------------------------------------------------------------------------------- data

    def _data_panel(self) -> Any:
        w = self.w
        upload = w.FileUpload(accept=",".join(_upload_types()), multiple=False, description="Upload / Unggah")
        upload.observe(lambda change: self._uploaded(change["new"]), names="value")
        sample = w.Button(description=str(text("Use practice data", "Pakai data latihan")))
        sample.on_click(lambda _: self.load_sample())
        kind = w.ToggleButtons(
            options=[
                (str(text("Find out for me", "Tentukan otomatis")), "auto"),
                (str(text("A table (survey, Excel)", "Tabel (survei, Excel)")), "table"),
                (str(text("A machine log or export", "Log mesin atau ekspor")), "log"),
            ],
            value=self.file_kind,
        )
        kind.observe(lambda change: setattr(self, "file_kind", change["new"]), names="value")
        parts: list[Any] = [
            w.HTML(
                _esc(
                    text(
                        "A table (CSV or Excel, one row per respondent, names in the first row), or a machine "
                        "log or export (CSV, TXT, LOG, JSON, Excel, PDF table, WhatsApp chat).",
                        "Tabel (CSV atau Excel, satu baris per responden, nama kolom di baris pertama), atau "
                        "log mesin atau ekspor (CSV, TXT, LOG, JSON, Excel, tabel PDF, chat WhatsApp).",
                    )
                )
            ),
            kind,
            w.HBox([upload, sample]),
        ]
        if self.data_note:
            parts.append(w.HTML(self.data_note))
        if self.log is not None and not self.log.confirmed:
            ok = w.Button(
                description=str(text("Looks right, use it", "Sudah benar, pakai")), button_style="success"
            )
            ok.on_click(lambda _: self.confirm_log())
            parts.append(ok)
        return w.VBox(parts)

    def _uploaded(self, value: Any) -> None:
        items = _upload_items(value)
        if not items:
            return
        name, raw = items[0]
        self.load_bytes(raw, name)

    def load_bytes(self, raw: bytes, name: str) -> None:
        """Take an uploaded file: a table goes to :func:`plainmetrics.load`, a log to :func:`read_log`."""
        if len(raw) > MAX_UPLOAD_MB * 1024 * 1024:
            self._data_error(
                text(
                    f"The file is larger than {MAX_UPLOAD_MB} MB. Keep only the columns you need and try again.",
                    f"File lebih besar dari {MAX_UPLOAD_MB} MB. Simpan hanya kolom yang diperlukan lalu coba lagi.",
                )
            )
            return
        path = Path(self._folder.name) / _safe_name(name)
        path.write_bytes(raw)
        self.load(path)

    def load(self, source: str | Path | pd.DataFrame) -> None:
        """Load a table (file or DataFrame) or a machine log, and show what was read."""
        if isinstance(source, pd.DataFrame):
            self._take_table(source)
            return
        path = Path(source)
        kind = self.file_kind
        if kind == "auto":
            kind = "table" if path.suffix.lower() in _TABLE_TYPES and not _looks_like_log(path) else "log"
        try:
            if kind == "table":
                from .easy import DataProblem, load

                try:
                    self._take_table(load(str(path), show=False))
                    return
                except DataProblem:
                    if self.file_kind == "table":
                        raise
                    # "Find out for me": a table that pm.load cannot read may be a log with lines above it
            from .logs import read_log

            self.log = read_log(path, show=False)
            self.data = None
            self.data_note = _pre(self.log.check())
            self.result_html = ""
            self.render()
        except ValueError as err:  # DataProblem and LogProblem are ValueErrors with the fix in them
            self._data_error(str(err))

    def load_sample(self) -> None:
        """Load the practice data (credit card spending of 72 people)."""
        from .easy import load

        self._take_table(load("sample", show=False))

    def confirm_log(self) -> None:
        """Use the log that was read: its table becomes the data, with log suggestions shown."""
        if self.log is None:
            return
        self.log.confirm()
        table = self.log.table.copy()
        self.data = table
        self.data_note = _pre(self.log.check()) + _pre(self.log.suggest())
        self.form = registry.form("core.log_report")
        self.render()

    def _take_table(self, table: pd.DataFrame) -> None:
        from .easy import check_data

        self.data = table
        self.log = None
        self.data_note = _pre(check_data(table))
        if self.form is None:
            self.form = registry.form("core.analyze")
        self.render()

    def _data_error(self, message: object) -> None:
        self.data_note = f"<div style='color:#b00020'>{_esc(message)}</div>"
        self.render()

    # ------------------------------------------------------------------------------- method

    def _method_panel(self, values: Mapping[str, Any]) -> Any:
        w = self.w
        available = registry.forms(self.modules)
        options = [(f"{registry.module(f.module).title.pick()}: {f.title.pick()}", f.key) for f in available]
        chooser = w.Dropdown(
            options=[(str(text("- choose a method -", "- pilih metode -")), "")] + options,
            value=self.form.key if self.form is not None and self.form in available else "",
            layout=w.Layout(width="90%"),
        )
        chooser.observe(lambda change: self.choose(change["new"]) if change["new"] else None, names="value")
        search = w.Text(placeholder=str(text("Search methods ...", "Cari metode ...")))
        hits = w.HTML()

        def find(change: Any) -> None:
            found = registry.search(change["new"], self.modules) if change["new"].strip() else []
            hits.value = "<br>".join(f"{_esc(f.title.pick())} <code>{_esc(f.key)}</code>" for f in found[:8])

        search.observe(find, names="value")
        parts: list[Any] = [chooser, search, hits]
        if self.form is not None:
            parts.append(
                w.HTML(f"<b>{_esc(self.form.title.pick())}</b><br><i>{_esc(self.form.summary.pick())}</i>")
            )
            self.boxes = {f.name: self._box(f, values.get(f.name, f.default)) for f in self.form.fields}
            for f in self.form.fields:
                parts.append(self.boxes[f.name])
                if f.help.en:
                    parts.append(w.HTML(f"<small>{_esc(f.help.pick())}</small>"))
            run = w.Button(description=str(text("Run", "Jalankan")), button_style="primary", icon="play")
            run.on_click(lambda _: self.run())
            parts.append(run)
        parts.append(
            w.HTML(
                "<small>"
                + _esc(
                    text(
                        "A method without a form here still works in code: see the reference at the link above.",
                        "Metode yang belum punya formulir di sini tetap bisa dipakai lewat kode: lihat referensinya.",
                    )
                )
                + "</small>"
            )
        )
        return w.VBox(parts)

    def _box(self, f: registry.Field, value: Any) -> Any:
        w = self.w
        label = f.label.pick() + ("" if f.required else str(text(" (optional)", " (opsional)")))
        style = {"description_width": "initial"}
        layout = w.Layout(width="90%")
        if f.kind == "column":
            columns = registry.column_choices(f, self.data)
            blank = str(text("- choose a column -", "- pilih kolom -"))
            return w.Dropdown(
                options=[(blank, None)] + [(c, c) for c in columns],
                value=value if value in columns else None,
                description=label,
                style=style,
                layout=layout,
            )
        if f.kind == "columns":
            chosen = set(value or ())
            ticks = [
                w.Checkbox(value=c in chosen, description=c, indent=False, layout=w.Layout(width="auto"))
                for c in registry.column_choices(f, self.data)
            ]
            return w.VBox(
                [
                    w.HTML(_esc(label)),
                    w.GridBox(ticks, layout=w.Layout(grid_template_columns="repeat(3, 32%)")),
                ]
            )
        if f.kind == "choice":
            options = [(c[1].pick(), c[0]) for c in f.choices]
            allowed = [c[0] for c in f.choices]
            return w.Dropdown(
                options=options,
                value=value if value in allowed else allowed[0],
                description=label,
                style=style,
                layout=layout,
            )
        if f.kind == "flag":
            return w.Checkbox(value=bool(value), description=label, indent=False)
        if f.kind == "textarea":
            return w.Textarea(
                value="" if value is None else str(value),
                description=label,
                style=style,
                layout=w.Layout(width="90%", height="120px"),
            )
        return w.Text(
            value="" if value is None else str(value), description=label, style=style, layout=layout
        )

    def choose(self, key: str) -> None:
        """Pick a method by its form key, such as ``"core.ttest"``."""
        chosen = registry.form(key)
        if chosen.module not in self.modules:
            self.modules.append(chosen.module)
        self.form = chosen
        self.outcome = None
        self.render()

    def values(self) -> dict[str, Any]:
        """What the boxes of the chosen method hold now."""
        if self.form is None:
            return {}
        out: dict[str, Any] = {}
        for f in self.form.fields:
            box = self.boxes.get(f.name)
            if box is None:
                out[f.name] = f.default
            elif f.kind == "columns":
                grid = box.children[1]
                out[f.name] = [tick.description for tick in grid.children if tick.value]
            else:
                out[f.name] = box.value
        return out

    def fill(self, **values: Any) -> None:
        """Fill boxes of the chosen method by name, as if picked from the menus."""
        if self.form is None:
            raise GuiProblem(str(text("Choose a method first.", "Pilih metode dulu.")))
        for name, value in values.items():
            f = self.form.field(name)
            box = self.boxes[name]
            if f.kind == "columns":
                wanted = set(value)
                for tick in box.children[1].children:
                    tick.value = tick.description in wanted
            elif f.kind in ("number", "integer", "text"):
                box.value = "" if value is None else str(value)
            else:
                box.value = value

    # ------------------------------------------------------------------------------- running

    def run(self) -> Outcome:
        """Run the chosen method with the boxes as filled, and show the result."""
        if self.form is None:
            raise GuiProblem(str(text("Choose a method first.", "Pilih metode dulu.")))
        values = self.values()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                outcome = registry.run_form(self.form, self.data, values)
            except Exception as err:  # never crash the screen; say what happened
                outcome = Outcome(self.form, error=f"{type(err).__name__}: {err}")
            self.outcome = outcome
            self.result_html = self._result_html(outcome)
        self.report_html = ""
        self.render()
        return outcome

    def _result_html(self, outcome: Outcome) -> str:
        if outcome.problems:
            items = "".join(f"<li>{_esc(p.pick())}</li>" for p in outcome.problems)
            return f"<div style='color:#b00020'><ul>{items}</ul></div>"
        if outcome.error:
            return f"<div style='color:#b00020'>{_pre(outcome.error)}</div>" + (
                f"<div><code>{_esc(outcome.code)}</code></div>" if outcome.code else ""
            )
        parts = [_pre(outcome.result)]
        plot = outcome.form.plot or _default_plot
        parts.append(_safe_plot(plot, outcome.result))
        parts.append(
            "<div>"
            + _esc(
                text("Same result in code (copy it into your own notebook):", "Kode untuk hasil yang sama:")
            )
            + f"<br><code>import plainmetrics as pm<br>{_esc(outcome.code)}</code></div>"
        )
        return "".join(parts)

    def _report_parts(self) -> list[Any]:
        if self.outcome is None or not self.outcome.ok:
            return []
        button = self.w.Button(
            description=str(text("Make a Word report", "Buat laporan Word")), icon="download"
        )
        button.on_click(lambda _: self.word_report())
        return [button, self.w.HTML(self.report_html)]

    def word_report(self, path: str | Path = "plainmetrics_report.docx") -> Path | None:
        """Save the last result as a Word report and show a download link. Returns the file's path."""
        if self.outcome is None or not self.outcome.ok:
            return None
        result = self.outcome.result
        try:
            if hasattr(result, "save_word") and not isinstance(result, pd.DataFrame):
                saved = Path(result.save_word(str(path)))
            else:
                from .word import word_report

                saved = word_report(result, path)
        except (ValueError, ImportError) as err:
            self.report_html = f"<div style='color:#b00020'>{_esc(err)}</div>"
            self.render()
            return None
        data = base64.b64encode(saved.read_bytes()).decode("ascii")
        mime = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        label = text(
            f"Download the Word report ({saved.name}; also saved in the Files panel)",
            f"Unduh laporan Word ({saved.name}; juga tersimpan di panel Files)",
        )
        self.report_html = (
            f'<a download="{_esc(saved.name)}" href="data:{mime};base64,{data}">&#11015; {_esc(label)}</a>'
        )
        self.render()
        return saved


def _upload_types() -> list[str]:
    from .logs import LOG_TYPES

    return sorted(set(_TABLE_TYPES) | set(LOG_TYPES))


def _looks_like_log(path: Path) -> bool:
    """A .csv/.txt/.xlsx file whose first column holds date-times is read as a log, the rest as a table."""
    from .logs import looks_like_log

    return looks_like_log(path)


def gui(
    modules: Sequence[str] | None = None, *, language: str | None = None, data: pd.DataFrame | None = None
) -> App:
    """Open the no-code app: upload a file, pick a method from the menu, read the explained result.

    Parameters
    ----------
    modules : list of str, optional
        Extra modules to switch on besides Core, by key or title, for example
        ``["management"]``, ``["engineering", "logistics"]`` or ``["geologi"]``. They can also be
        switched on and off on screen. See :func:`gui_modules` for the list.
    language : {"en", "id", "both"}, optional
        The language of the screens and results (the same as :func:`plainmetrics.language`).
    data : pandas.DataFrame, optional
        A table you already have, instead of uploading a file.

    Returns
    -------
    App
        Put ``pm.gui()`` as the last line of a cell to show it.

    Raises
    ------
    GuiProblem
        If ipywidgets is missing (with the install line).
    """
    if language is not None:
        from .easy import language as set_language

        set_language(language)
    return App(modules, data=data)


def gui_modules() -> pd.DataFrame:
    """The modules of the app: key, name, what it covers, its methods and its install line."""
    rows = []
    for m in registry.modules():
        count = len(registry.forms([m.key]))
        rows.append(
            {
                "key": m.key,
                "module": m.title.pick(),
                "covers": m.summary.pick(),
                "methods": count,
                "install": 'pip install "plainmetrics[gui]"'
                if m.key == "core"
                else f'pip install "plainmetrics[{m.key}]"',
            }
        )
    return pd.DataFrame(rows)
