"""The list of forms the no-code Colab app shows (added in 0.5.0).

Every method that the app (:func:`plainmetrics.gui`) can run is described once here, as a
:class:`Form`: which module it belongs to, its title, a one-line "use it when", the boxes the
student fills in (:class:`Field`), and the function that runs it. The app builds the screens
from these descriptions, so a form never holds its own statistics: it only calls a tested
plainmetrics function.

How a part of plainmetrics adds its forms
-----------------------------------------
Make a file ``src/plainmetrics/_gui_forms_<part>.py`` and call :func:`register` in it. The app
imports every ``_gui_forms_*.py`` file by itself, so no shared list needs editing::

    from ._gui_registry import Field, call_form, register, text

    register(
        call_form(
            key="engineering.capability",
            module="engineering",
            function="capability",              # the name of the pm.* function
            title=text("Process capability (Cp, Cpk)", "Kapabilitas proses (Cp, Cpk)"),
            summary=text("Can the process stay inside its limits?", "Apakah proses tetap di dalam batas?"),
            fields=[
                Field("x", "column", text("Measurements", "Hasil ukur"), accepts=("number",), send_as="series"),
                Field("lsl", "number", text("Lower limit (LSL)", "Batas bawah (LSL)")),
                Field("usl", "number", text("Upper limit (USL)", "Batas atas (USL)")),
            ],
            data_arg=None,                      # capability(x, lsl, usl) takes no data= argument
            order=20,
        )
    )

The full guide for other parts is ``docs/how-to/add-a-gui-form.md``.

Safety: a form only calls a function it names; nothing a student types is ever run as code.
Column boxes only offer the columns of the loaded table, numbers are checked as numbers, and
the code shown to copy writes every value with :func:`repr`.
"""

from __future__ import annotations

import importlib
import math
import pkgutil
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from . import _config

#: The kinds of box a form can have.
FIELD_KINDS = ("column", "columns", "number", "integer", "text", "textarea", "choice", "flag")

#: Column kinds (from :func:`plainmetrics.check_data`) a column box can be limited to.
COLUMN_KINDS = ("number", "yes_no", "text", "date", "id", "constant", "empty")

#: How a column box is passed to the function: its name, the column itself, or the columns as a table.
SEND_AS = ("name", "series", "frame")


@dataclass(frozen=True)
class Text:
    """A short text in English and Bahasa Indonesia."""

    en: str
    id: str

    def __str__(self) -> str:
        return self.pick()

    def pick(self, mode: str | None = None) -> str:
        """The text in ``mode`` ("en", "id" or "both"); default: the language in use."""
        mode = mode or _config.mode
        if mode == "id":
            return self.id
        if mode == "both" and self.id != self.en:
            return f"{self.en} / {self.id}"
        return self.en


def text(en: str, id_: str) -> Text:
    """A short text in English (``en``) and Bahasa Indonesia (``id_``)."""
    return Text(en, id_)


class FormProblem(ValueError):
    """A form was described wrongly (for the people who write forms) or filled in wrongly."""


@dataclass(frozen=True)
class Module:
    """A group of forms that a student can switch on, such as "Engineering & quality"."""

    key: str
    title: Text
    summary: Text
    extra: str = "gui"
    order: int = 100


@dataclass(frozen=True)
class Field:
    """One box on a form.

    Parameters
    ----------
    name : str
        The argument name the box fills in the function call.
    kind : str
        ``"column"`` (pick one column), ``"columns"`` (pick several), ``"number"``,
        ``"integer"``, ``"text"`` (one line), ``"textarea"`` (several lines, for a model or a
        small table), ``"choice"`` (a dropdown of ``choices``) or ``"flag"`` (a tick box).
    label : Text
        What the box asks, in plain words.
    help : Text, optional
        One more sentence shown under the box.
    required : bool
        The form cannot run while a required box is empty.
    default : any
        The starting value. A box left at its default is left out of the code shown.
    choices : sequence of (value, Text)
        The options of a ``"choice"`` box.
    accepts : tuple of str
        For column boxes: the column kinds offered, from :data:`COLUMN_KINDS`. Empty means any.
    send_as : str
        For column boxes: ``"name"`` passes the column name (``y="sales"``), ``"series"`` the
        column itself (``x=data["sales"]``), ``"frame"`` the columns as a table
        (``data=data[["a", "b"]]``).
    minimum, maximum : float, optional
        Allowed range for number boxes.
    """

    name: str
    kind: str
    label: Text
    help: Text = Text("", "")
    required: bool = True
    default: Any = None
    choices: tuple[tuple[Any, Text], ...] = ()
    accepts: tuple[str, ...] = ()
    send_as: str = "name"
    minimum: float | None = None
    maximum: float | None = None

    def __post_init__(self) -> None:
        if not self.name.isidentifier():
            raise FormProblem(f"Field name {self.name!r} must be a Python identifier.")
        if self.kind not in FIELD_KINDS:
            raise FormProblem(f"Field {self.name!r}: kind must be one of {FIELD_KINDS}, not {self.kind!r}.")
        if self.kind == "choice" and not self.choices:
            raise FormProblem(f"Field {self.name!r}: a choice box needs choices.")
        if self.send_as not in SEND_AS:
            raise FormProblem(f"Field {self.name!r}: send_as must be one of {SEND_AS}.")
        bad = set(self.accepts) - set(COLUMN_KINDS)
        if bad:
            raise FormProblem(f"Field {self.name!r}: unknown column kinds {sorted(bad)}.")
        object.__setattr__(self, "choices", tuple(self.choices))
        object.__setattr__(self, "accepts", tuple(self.accepts))

    @property
    def is_column(self) -> bool:
        return self.kind in ("column", "columns")


Runner = Callable[[pd.DataFrame | None, dict[str, Any]], Any]
Coder = Callable[[dict[str, Any]], str]


@dataclass(frozen=True)
class Form:
    """A method the app can run: its boxes, what it calls and the code it shows.

    Use :func:`call_form` when the method is one ``pm.*`` call; give ``run`` and ``code``
    yourself when it needs more than one step.

    Parameters
    ----------
    key : str
        Unique name, ``"<module>.<method>"``.
    module : str
        The module key (see :func:`modules`).
    title, summary : Text
        The method's name and one line on when to use it.
    fields : sequence of Field
    run : callable
        ``run(data, values) -> result``. ``data`` is the loaded table (``None`` when
        ``needs_data`` is False); ``values`` holds the filled boxes, already checked. The result
        is shown with ``print()``.
    code : callable
        ``code(values) -> str``: the plainmetrics code that gives the same result.
    order : int
        Smaller numbers are shown first (most used first).
    needs_data : bool
        False for forms that only take numbers typed in (power analysis, a typed table).
    plot : callable, optional
        ``plot(result) -> matplotlib Figure or None``.
    keywords : tuple of str
        Extra words for the search box (English and Indonesian).
    """

    key: str
    module: str
    title: Text
    summary: Text
    fields: tuple[Field, ...]
    run: Runner
    code: Coder
    order: int = 100
    needs_data: bool = True
    plot: Callable[[Any], Any] | None = None
    keywords: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "fields", tuple(self.fields))
        object.__setattr__(self, "keywords", tuple(self.keywords))
        if "." not in self.key:
            raise FormProblem(f"Form key {self.key!r} must look like '<module>.<method>'.")
        names = [f.name for f in self.fields]
        if len(names) != len(set(names)):
            raise FormProblem(f"Form {self.key!r} has two boxes with the same name.")

    def field(self, name: str) -> Field:
        """The box called ``name``."""
        for f in self.fields:
            if f.name == name:
                return f
        raise FormProblem(f"Form {self.key!r} has no box called {name!r}.")

    def defaults(self) -> dict[str, Any]:
        """The starting value of every box."""
        return {f.name: f.default for f in self.fields}


# ---------------------------------------------------------------------------------------------------
# The modules
# ---------------------------------------------------------------------------------------------------

_MODULES: dict[str, Module] = {}
_FORMS: dict[str, Form] = {}
_DISCOVERED = False


def register_module(module: Module) -> Module:
    """Add a module (or replace its description). Returns it."""
    if not module.key.isidentifier():
        raise FormProblem(f"Module key {module.key!r} must be a Python identifier.")
    _MODULES[module.key] = module
    return module


for _i, (_key, _en, _id, _sum_en, _sum_id) in enumerate(
    [
        (
            "core",
            "Core",
            "Inti",
            "Load and check data, describe, compare groups, correlation, regression, method picker, logs",
            "Muat dan periksa data, deskripsi, bandingkan kelompok, korelasi, regresi, pemilih metode, log",
        ),
        (
            "management",
            "Management & marketing research",
            "Riset manajemen & pemasaran",
            "Reliability, factor analysis, SEM, PLS-SEM, mediation, moderation, conjoint, clusters",
            "Reliabilitas, analisis faktor, SEM, PLS-SEM, mediasi, moderasi, conjoint, klaster",
        ),
        (
            "econometrics",
            "Econometrics",
            "Ekonometrika",
            "Model checks, time series, panel data, causal designs, limited outcomes, survival",
            "Pemeriksaan model, runtun waktu, data panel, desain kausal, hasil terbatas, survival",
        ),
        (
            "engineering",
            "Engineering & quality",
            "Teknik & mutu",
            "Design of experiments, control charts, capability, measurement systems, reliability",
            "Desain eksperimen, diagram kendali, kapabilitas, sistem pengukuran, keandalan",
        ),
        (
            "civil",
            "Civil & environmental engineering",
            "Teknik sipil & lingkungan",
            "Extreme values, floods and rainfall, trends, detection limits, geostatistics",
            "Nilai ekstrem, banjir dan hujan, tren, batas deteksi, geostatistika",
        ),
        (
            "electrical",
            "Electrical & signals",
            "Teknik elektro & sinyal",
            "Spectra, filters, signal-to-noise, load forecasting, Kalman filter",
            "Spektrum, filter, rasio sinyal-derau, peramalan beban, filter Kalman",
        ),
        (
            "mechanical",
            "Mechanical & materials",
            "Teknik mesin & material",
            "Fatigue, strength, stress-strength, uncertainty, reliability",
            "Kelelahan, kekuatan, tegangan-kekuatan, ketidakpastian, keandalan",
        ),
        (
            "petroleum_mining",
            "Petroleum & mining",
            "Perminyakan & pertambangan",
            "Decline curves, porosity and permeability, grades, kriging",
            "Kurva penurunan, porositas dan permeabilitas, kadar, kriging",
        ),
        (
            "aerospace",
            "Aerospace & space",
            "Dirgantara & antariksa",
            "Trajectories, Kalman filter, redundancy, fault trees, uncertainty",
            "Lintasan, filter Kalman, redundansi, pohon kegagalan, ketidakpastian",
        ),
        (
            "geology",
            "Geology",
            "Geologi",
            "Directions, stereonets, compositions, grain size, geochemistry, geochronology",
            "Arah, stereonet, komposisi, ukuran butir, geokimia, geokronologi",
        ),
        (
            "geophysics",
            "Geophysics",
            "Geofisika",
            "Inversion, gravity and magnetics, resistivity, seismic, well logs",
            "Inversi, gravitasi dan magnetik, resistivitas, seismik, log sumur",
        ),
        (
            "chemistry",
            "Chemistry & lab",
            "Kimia & laboratorium",
            "Calibration curves, detection limits, method comparison, uncertainty, outliers",
            "Kurva kalibrasi, batas deteksi, perbandingan metode, ketidakpastian, pencilan",
        ),
        (
            "logistics",
            "Logistics & supply chain",
            "Logistik & rantai pasok",
            "Forecasting, inventory, ABC/XYZ, queues, transportation",
            "Peramalan, persediaan, ABC/XYZ, antrean, transportasi",
        ),
        (
            "operations",
            "Operations management",
            "Manajemen operasi",
            "Capacity, planning, scheduling, lean, decisions, MCDM (AHP, TOPSIS)",
            "Kapasitas, perencanaan, penjadwalan, lean, keputusan, MCDM (AHP, TOPSIS)",
        ),
        (
            "project_management",
            "Project management",
            "Manajemen proyek",
            "CPM, PERT, earned value, schedule risk, project selection",
            "CPM, PERT, nilai hasil, risiko jadwal, pemilihan proyek",
        ),
        (
            "actuarial",
            "Actuarial & insurance",
            "Aktuaria & asuransi",
            "Life tables, reserving, loss distributions, credibility, ruin",
            "Tabel mortalitas, cadangan klaim, distribusi kerugian, kredibilitas, kebangkrutan",
        ),
    ]
):
    register_module(Module(_key, Text(_en, _id), Text(_sum_en, _sum_id), order=_i * 10))


def modules() -> list[Module]:
    """Every module, in the order the app shows them."""
    discover()
    return sorted(_MODULES.values(), key=lambda m: (m.order, m.key))


def module(key: str) -> Module:
    """The module called ``key`` (English or Indonesian title words work too)."""
    discover()
    wanted = key.strip().lower().replace(" ", "_").replace("-", "_").replace("&", "and")
    for m in _MODULES.values():
        names = {
            m.key,
            m.title.en.lower().replace(" ", "_").replace("&", "and"),
            m.title.id.lower().replace(" ", "_").replace("&", "dan"),
        }
        if wanted in names:
            return m
    keys = ", ".join(sorted(_MODULES))
    raise FormProblem(f"There is no module {key!r}. The modules are: {keys}.")


# ---------------------------------------------------------------------------------------------------
# The forms
# ---------------------------------------------------------------------------------------------------


def register(form: Form) -> Form:
    """Add a form to the app. Returns it, so it can be used as a value too.

    Raises
    ------
    FormProblem
        If its module is unknown or another form already uses its key.
    """
    if form.module not in _MODULES:
        raise FormProblem(
            f"Form {form.key!r}: unknown module {form.module!r}. Known modules: {sorted(_MODULES)}."
        )
    if form.key in _FORMS and _FORMS[form.key] is not form:
        raise FormProblem(f"Two forms use the key {form.key!r}; keys must be unique.")
    _FORMS[form.key] = form
    return form


def discover() -> None:
    """Import every ``plainmetrics._gui_forms_*`` file once, so their forms are registered."""
    global _DISCOVERED
    if _DISCOVERED:
        return
    _DISCOVERED = True
    from . import __path__ as package_path

    for info in sorted(pkgutil.iter_modules(package_path), key=lambda i: i.name):
        if info.name.startswith("_gui_forms_"):
            importlib.import_module(f"{__package__}.{info.name}")


def forms(modules: Sequence[str] | None = None) -> list[Form]:
    """The forms of the given modules (all when ``None``), most used first."""
    discover()
    keys = None if modules is None else {module(m).key for m in modules}
    chosen = [f for f in _FORMS.values() if keys is None or f.module in keys]
    order = {m.key: m.order for m in _MODULES.values()}
    return sorted(chosen, key=lambda f: (order.get(f.module, 999), f.order, f.key))


def form(key: str) -> Form:
    """The form called ``key``."""
    discover()
    if key in _FORMS:
        return _FORMS[key]
    from ._hints import closest

    hint = closest(key, list(_FORMS))
    raise FormProblem(f"There is no form {key!r}." + (f" Did you mean {hint!r}?" if hint else ""))


def search(words: str, modules: Sequence[str] | None = None) -> list[Form]:
    """Forms whose title, summary or keywords contain every word typed (English or Indonesian)."""
    parts = [w for w in words.lower().split() if w]
    found = []
    for f in forms(modules):
        hay = " ".join([f.key, f.title.en, f.title.id, f.summary.en, f.summary.id, *f.keywords]).lower()
        if all(p in hay for p in parts):
            found.append(f)
    return found


# ---------------------------------------------------------------------------------------------------
# Checking what the student filled in
# ---------------------------------------------------------------------------------------------------


def _empty(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, (list, tuple)):
        return len(value) == 0
    return isinstance(value, float) and math.isnan(value)


def _column_kinds(data: pd.DataFrame) -> dict[str, str]:
    from .easy import check_data

    return check_data(data).kinds()


def check(
    form: Form, data: pd.DataFrame | None, values: Mapping[str, Any]
) -> tuple[dict[str, Any], list[Text]]:
    """Check the filled boxes. Returns the cleaned values and the problems, in plain words.

    Empty optional boxes are dropped from the values. Problems name the box and say how to fix it.
    """
    problems: list[Text] = []
    clean: dict[str, Any] = {}
    kinds = _column_kinds(data) if data is not None and any(f.is_column for f in form.fields) else {}
    used: dict[str, str] = {}
    for f in form.fields:
        value = values.get(f.name, f.default)
        label_en, label_id = f.label.en, f.label.id
        if _empty(value) or (f.kind == "flag" and value is None):
            if f.required:
                problems.append(Text(f"Fill in '{label_en}'.", f"Isi '{label_id}'."))
            continue
        if f.kind in ("number", "integer"):
            try:
                number = float(value)
            except (TypeError, ValueError):
                problems.append(Text(f"'{label_en}' must be a number.", f"'{label_id}' harus berupa angka."))
                continue
            if not math.isfinite(number):
                problems.append(
                    Text(f"'{label_en}' must be a finite number.", f"'{label_id}' harus angka biasa.")
                )
                continue
            if f.kind == "integer":
                if number != int(number):
                    problems.append(
                        Text(f"'{label_en}' must be a whole number.", f"'{label_id}' harus bilangan bulat.")
                    )
                    continue
                value = int(number)
            else:
                value = number
            if f.minimum is not None and value < f.minimum:
                problems.append(
                    Text(
                        f"'{label_en}' must be at least {f.minimum:g}.",
                        f"'{label_id}' minimal {f.minimum:g}.",
                    )
                )
                continue
            if f.maximum is not None and value > f.maximum:
                problems.append(
                    Text(
                        f"'{label_en}' must be at most {f.maximum:g}.",
                        f"'{label_id}' maksimal {f.maximum:g}.",
                    )
                )
                continue
        elif f.kind == "flag":
            value = bool(value)
        elif f.kind == "choice":
            allowed = [c[0] for c in f.choices]
            if value not in allowed:
                problems.append(
                    Text(
                        f"Pick one of the options for '{label_en}'.",
                        f"Pilih salah satu opsi untuk '{label_id}'.",
                    )
                )
                continue
        elif f.kind in ("text", "textarea"):
            value = str(value)
        elif f.is_column:
            names = [value] if f.kind == "column" else list(value)
            if data is None:
                problems.append(Text("Load your data first.", "Muat data Anda dulu."))
                continue
            bad = [str(n) for n in names if n not in kinds]
            if bad:
                problems.append(
                    Text(
                        f"'{label_en}': there is no column {bad[0]!r}.",
                        f"'{label_id}': tidak ada kolom {bad[0]!r}.",
                    )
                )
                continue
            wrong = [str(n) for n in names if f.accepts and kinds[n] not in f.accepts]
            if wrong:
                problems.append(_wrong_kind(f, wrong[0], kinds[wrong[0]]))
                continue
            twice = [str(n) for n in names if n in used]
            if twice:
                problems.append(
                    Text(
                        f"Column {twice[0]!r} is used in '{used[twice[0]]}' and in '{label_en}'. "
                        "Each column can play one role.",
                        f"Kolom {twice[0]!r} dipakai di dua isian. Setiap kolom hanya satu peran.",
                    )
                )
                continue
            for n in names:
                used[str(n)] = label_en
            value = names[0] if f.kind == "column" else names
        clean[f.name] = value
    return clean, problems


_KIND_WORDS = {
    "number": Text("numbers", "angka"),
    "yes_no": Text("yes/no (two values)", "ya/tidak (dua nilai)"),
    "text": Text("text groups", "kelompok teks"),
    "date": Text("dates", "tanggal"),
    "id": Text("names or IDs", "nama atau ID"),
    "constant": Text("one value only", "satu nilai saja"),
    "empty": Text("nothing", "kosong"),
}


def _wrong_kind(f: Field, name: str, kind: str) -> Text:
    wanted_en = " or ".join(_KIND_WORDS[k].en for k in f.accepts)
    wanted_id = " atau ".join(_KIND_WORDS[k].id for k in f.accepts)
    return Text(
        f"'{f.label.en}' needs a column of {wanted_en}; {name!r} holds {_KIND_WORDS[kind].en}. Pick another "
        "column, or fix the values in your file.",
        f"'{f.label.id}' perlu kolom berisi {wanted_id}; {name!r} berisi {_KIND_WORDS[kind].id}. Pilih kolom "
        "lain, atau perbaiki nilainya di file Anda.",
    )


def column_choices(f: Field, data: pd.DataFrame | None) -> list[str]:
    """The columns a column box offers: those of a kind the box accepts."""
    if data is None:
        return []
    kinds = _column_kinds(data)
    return [c for c, k in kinds.items() if not f.accepts or k in f.accepts]


# ---------------------------------------------------------------------------------------------------
# Forms that are one pm.* call
# ---------------------------------------------------------------------------------------------------


def _argument(f: Field, value: Any, data: pd.DataFrame | None) -> Any:
    if f.is_column and f.send_as != "name":
        if data is None:  # pragma: no cover - check() refuses this first
            raise FormProblem("Load your data first.")
        return data[value] if (f.kind == "column" or f.send_as == "series") else data[list(value)]
    return value


def _code_argument(f: Field, value: Any) -> str:
    if f.is_column and f.send_as == "series" and f.kind == "column":
        return f"data[{value!r}]"
    if f.is_column and f.send_as != "name":
        return f"data[{list(value)!r}]"
    return repr(value)


def call_form(
    *,
    key: str,
    module: str,
    function: str,
    title: Text,
    summary: Text,
    fields: Sequence[Field],
    data_arg: str | None = "data",
    fixed: Mapping[str, Any] | None = None,
    order: int = 100,
    plot: Callable[[Any], Any] | None = None,
    keywords: Sequence[str] = (),
) -> Form:
    """A form that runs one ``pm.<function>(...)`` call with the boxes as keyword arguments.

    Parameters
    ----------
    function : str
        The name of a function in the ``plainmetrics`` namespace.
    data_arg : str or None
        The keyword the loaded table is passed as (usually ``"data"``); ``None`` to not pass it.
    fixed : mapping, optional
        Keyword arguments always passed (and shown in the code), whatever the boxes say.
    """
    fixed_args = dict(fixed or {})
    field_list = tuple(fields)

    def target() -> Callable[..., Any]:
        import plainmetrics

        func = getattr(plainmetrics, function, None)
        if not callable(func):
            raise FormProblem(f"plainmetrics has no function {function!r}.")
        return func  # type: ignore[no-any-return]

    def run(data: pd.DataFrame | None, values: dict[str, Any]) -> Any:
        kwargs: dict[str, Any] = dict(fixed_args)
        for f in field_list:
            if f.name in values:
                kwargs[f.name] = _argument(f, values[f.name], data)
        if data_arg is not None:
            kwargs[data_arg] = data
        return target()(**kwargs)

    def code(values: dict[str, Any]) -> str:
        parts = [f"{data_arg}=data"] if data_arg is not None else []
        for name, value in fixed_args.items():
            parts.append(f"{name}={value!r}")
        for f in field_list:
            if f.name not in values:
                continue
            value = values[f.name]
            if not f.required and value == f.default:
                continue
            parts.append(f"{f.name}={_code_argument(f, value)}")
        return f"pm.{function}({', '.join(parts)})"

    return Form(
        key=key,
        module=module,
        title=title,
        summary=summary,
        fields=field_list,
        run=run,
        code=code,
        order=order,
        needs_data=data_arg is not None or any(f.is_column for f in field_list),
        plot=plot,
        keywords=tuple(keywords),
    )


@dataclass
class Outcome:
    """What running a form gave: the result, the code that gives it, or the problems that stopped it."""

    form: Form
    values: dict[str, Any] = field(default_factory=dict)
    result: Any = None
    code: str = ""
    problems: list[Text] = field(default_factory=list)
    error: str = ""

    @property
    def ok(self) -> bool:
        return not self.problems and not self.error


def run_form(form: Form, data: pd.DataFrame | None, values: Mapping[str, Any]) -> Outcome:
    """Check the boxes and run the form. Problems and errors come back in plain words, never raised."""
    if form.needs_data and data is None:
        return Outcome(form, problems=[Text("Load your data first.", "Muat data Anda dulu.")])
    clean, problems = check(form, data, values)
    if problems:
        return Outcome(form, values=clean, problems=problems)
    code = form.code(clean)
    try:
        result = form.run(data, clean)
    except (ValueError, TypeError, KeyError, ArithmeticError, LookupError, RuntimeError) as err:
        # The plainmetrics functions explain their own problems (DataProblem, ValueError); show that text.
        return Outcome(form, values=clean, code=code, error=str(err) or type(err).__name__)
    except ImportError as err:
        missing = getattr(err, "name", None) or str(err)
        return Outcome(
            form,
            values=clean,
            code=code,
            error=str(
                Text(
                    f'This method needs an extra package ({missing}). Run  %pip install "plainmetrics[all]"  '
                    "and try again.",
                    f"Metode ini memerlukan paket tambahan ({missing}). Jalankan  %pip install "
                    '"plainmetrics[all]"  lalu coba lagi.',
                )
            ),
        )
    return Outcome(form, values=clean, result=result, code=code)
