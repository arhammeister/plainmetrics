"""Forms for the no-code app (part h): Engineering & quality, Chemistry & lab, Logistics, Operations.

Every form calls one tested plainmetrics function. Boxes that hold a small typed table (a pairwise
comparison matrix, a payoff table, a list of tasks) are read by the plain parsers below, which only
accept numbers, names and the signs <=, >= and =: nothing a student types is ever run as code.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from fractions import Fraction
from typing import Any

import pandas as pd

from ._gui_parts import choice, column, columns, flag, integer, number
from ._gui_registry import Field, Form, call_form, register, text

ENG = "engineering"
LAB = "chemistry"
LOG = "logistics"
OPS = "operations"

#: Number columns. Two-valued columns (coded -1/+1 factors, 0/1 flags) and columns with one value
#: (the same sample size every time) count as numbers here; each function checks its own input.
NUMBER = ("number", "yes_no", "constant")
FAILED = ("number", "yes_no")
NAMES = ("text", "id", "number", "date")

# ---------------------------------------------------------------------------------------------------
# Plain parsers for typed tables (no eval, numbers and names only)
# ---------------------------------------------------------------------------------------------------

_MAX_CELLS = 10_000


def _problem(en: str, id_: str) -> ValueError:
    return ValueError(str(text(en, id_)))


def _cells(line: str) -> list[str]:
    """The cells of one typed row.

    Cells are split by semicolons, tabs or spaces; commas split cells too unless the row uses
    semicolons, in which case a comma is a decimal comma (0,5).
    """
    if ";" in line:
        return [c.strip().replace(",", ".") for c in re.split(r"[;\t]", line) if c.strip()]
    return [c for c in re.split(r"[,\s]+", line.strip()) if c]


def _number(cell: str) -> float:
    """One number: 12, 0.5, 1/3 or 2e3. Anything else is refused in plain words."""
    try:
        value = float(Fraction(cell))
    except (ValueError, ZeroDivisionError):
        raise _problem(
            f"'{cell}' is not a number. Use numbers like 3, 0.5 or 1/3.",
            f"'{cell}' bukan angka. Pakai angka seperti 3, 0.5 atau 1/3.",
        ) from None
    return value


def parse_numbers(value: str) -> list[float]:
    """Numbers typed on one line or several: ``"0.3, 0.5, 0.2"`` or ``"1/3 1 5"``."""
    out = [_number(c) for line in str(value).splitlines() for c in _cells(line)]
    if not out:
        raise _problem("Type at least one number.", "Ketik minimal satu angka.")
    if len(out) > _MAX_CELLS:
        raise _problem("That is too many numbers for a typed box.", "Angka terlalu banyak untuk kotak ketik.")
    return out


def parse_matrix(value: str) -> list[list[float]]:
    """A table of numbers, one row per line, every row the same length."""
    rows = [[_number(c) for c in _cells(line)] for line in str(value).splitlines() if line.strip()]
    if not rows:
        raise _problem("Type the table: one row per line.", "Ketik tabelnya: satu baris per garis.")
    if sum(len(r) for r in rows) > _MAX_CELLS:
        raise _problem("That table is too big for a typed box.", "Tabel terlalu besar untuk kotak ketik.")
    widths = {len(r) for r in rows}
    if len(widths) != 1:
        raise _problem(
            f"Every row needs the same number of values; the rows have {sorted(widths)} values.",
            f"Setiap baris harus berisi jumlah nilai yang sama; baris Anda berisi {sorted(widths)} nilai.",
        )
    return rows


def parse_names(value: str | None) -> list[str] | None:
    """Names separated by commas, semicolons or new lines (``None`` when the box is empty)."""
    if value is None or not str(value).strip():
        return None
    names = [n.strip() for n in re.split(r"[,;\n]", str(value)) if n.strip()]
    if len(names) > _MAX_CELLS:
        raise _problem("That is too many names.", "Nama terlalu banyak.")
    return names


def parse_pairs(value: str) -> list[tuple[float, float]]:
    """Pairs of numbers, one pair per line (``"500, 4.8"``)."""
    rows = parse_matrix(value)
    if len(rows[0]) != 2:
        raise _problem("Type two numbers per line.", "Ketik dua angka per baris.")
    return [(r[0], r[1]) for r in rows]


_SIGNS = {"<=": "<=", "=<": "<=", "≤": "<=", ">=": ">=", "=>": ">=", "≥": ">=", "=": "=", "==": "="}


def parse_constraints(value: str) -> list[tuple[list[float], str, float]]:
    """Constraint rows like ``"2, 1, <=, 100"``: the coefficients, a sign, then the right-hand side."""
    out: list[tuple[list[float], str, float]] = []
    for line in str(value).splitlines():
        if not line.strip():
            continue
        m = re.search(r"(<=|=<|>=|=>|==|=|≤|≥)", line)
        if m is None:
            raise _problem(
                f"'{line.strip()}' needs a sign: <=, >= or =.",
                f"'{line.strip()}' perlu tanda: <=, >= atau =.",
            )
        left, right = line[: m.start()], line[m.end() :]
        coefs = [_number(c) for c in _cells(left)]
        rhs = [_number(c) for c in _cells(right)]
        if not coefs or len(rhs) != 1:
            raise _problem(
                f"'{line.strip()}': write the numbers, the sign, then one number (2, 1, <=, 100).",
                f"'{line.strip()}': tulis angka, tanda, lalu satu angka (2, 1, <=, 100).",
            )
        out.append((coefs, _SIGNS[m.group(1)], rhs[0]))
    if not out:
        raise _problem("Type at least one constraint.", "Ketik minimal satu kendala.")
    if len({len(c[0]) for c in out}) != 1:
        raise _problem(
            "Every constraint needs one number per variable.", "Setiap kendala perlu satu angka per variabel."
        )
    return out


def parse_tasks(value: str) -> dict[str, tuple[float, list[str]]]:
    """Task rows like ``"C, 5, A B"``: name, time, then the tasks that must come first."""
    tasks: dict[str, tuple[float, list[str]]] = {}
    for line in str(value).splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.replace(";", ",").split(",")]
        if len(parts) < 2 or not parts[0]:
            raise _problem(
                f"'{line.strip()}': write the task, its time, then what comes before (C, 5, A B).",
                f"'{line.strip()}': tulis tugas, waktunya, lalu tugas sebelumnya (C, 5, A B).",
            )
        before = " ".join(parts[2:]).split()
        tasks[parts[0]] = (_number(parts[1]), before)
    if not tasks:
        raise _problem("Type at least one task.", "Ketik minimal satu tugas.")
    return tasks


# ---------------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------------


def _chart(result: Any) -> Any:
    """The result's chart as a matplotlib figure (None when the method has no chart)."""
    if getattr(result, "_plotter", None) is None:
        return None
    return result.plot().figure


Args = list[tuple[str, Any, str]]


def typed_form(
    *,
    key: str,
    module: str,
    function: str,
    title: Any,
    summary: Any,
    fields: Sequence[Field],
    build: Callable[[pd.DataFrame | None, dict[str, Any]], Args],
    order: int = 100,
    needs_data: bool = False,
    keywords: Sequence[str] = (),
) -> Form:
    """A form whose boxes are turned into arguments by ``build``: (name, value, code) triples.

    The function runs with the values, and the code shown uses the same triples, so the code always
    gives the same result as the app.
    """

    def run(data: pd.DataFrame | None, values: dict[str, Any]) -> Any:
        import plainmetrics

        kwargs = {name: value for name, value, _ in build(data, values)}
        return getattr(plainmetrics, function)(**kwargs)

    def code(values: dict[str, Any]) -> str:
        try:
            parts = [f"{name}={shown}" for name, _, shown in build(None, values)]
        except ValueError:
            return f"pm.{function}(...)"
        return f"pm.{function}({', '.join(parts)})"

    return Form(
        key=key,
        module=module,
        title=title,
        summary=summary,
        fields=tuple(fields),
        run=run,
        code=code,
        order=order,
        needs_data=needs_data,
        plot=_chart,
        keywords=tuple(keywords),
    )


def _lit(name: str, value: Any) -> tuple[str, Any, str]:
    return (name, value, repr(value))


def _col(data: pd.DataFrame | None, name: str, col: str) -> tuple[str, Any, str]:
    return (name, None if data is None else data[col], f"data[{col!r}]")


def _reg(**kw: Any) -> None:
    register(call_form(plot=_chart, **kw))


CONFIDENCE = number("confidence", "Confidence level", "Tingkat kepercayaan", 0.95, minimum=0.5, maximum=0.999)
SERVICE = number(
    "service_level",
    "Service level (chance of no stock-out)",
    "Tingkat layanan (peluang tidak kehabisan)",
    0.95,
    minimum=0.5,
    maximum=0.9999,
)


def _req(name: str, en: str, id_: str, **kw: Any) -> Field:
    return number(name, en, id_, required=True, **kw)


# ---------------------------------------------------------------------------------------------------
# Engineering & quality
# ---------------------------------------------------------------------------------------------------

_reg(
    key="engineering.control_chart",
    module=ENG,
    function="control_chart",
    title=text("Control chart (X-bar, R, S, I-MR)", "Diagram kendali (X-bar, R, S, I-MR)"),
    summary=text(
        "Is the process stable? Picks the right chart from your subgroup size and flags unusual points.",
        "Apakah proses stabil? Memilih diagram yang tepat dari ukuran subgrup dan menandai titik janggal.",
    ),
    fields=[
        column("value", "Measurements", "Hasil ukur", NUMBER),
        column(
            "subgroup",
            "Subgroup (sample number), if any",
            "Subgrup (nomor sampel), jika ada",
            required=False,
            help=text(
                "Leave empty when each row is its own sample.",
                "Kosongkan jika setiap baris adalah satu sampel.",
            ),
        ),
        integer("size", "Or: rows per subgroup", "Atau: baris per subgrup", minimum=1),
        choice(
            "chart",
            "Chart",
            "Diagram",
            [
                ("auto", "Pick for me", "Pilihkan"),
                ("xbar_r", "X-bar and R", "X-bar dan R"),
                ("xbar_s", "X-bar and S", "X-bar dan S"),
                ("imr", "Individuals and moving range", "Individu dan rentang bergerak"),
            ],
        ),
    ],
    order=10,
    keywords=("spc", "shewhart", "stability", "stabil", "kendali mutu", "quality"),
)

_reg(
    key="engineering.capability",
    module=ENG,
    function="capability",
    title=text("Process capability (Cp, Cpk, Pp, Ppk)", "Kapabilitas proses (Cp, Cpk, Pp, Ppk)"),
    summary=text(
        "Can the process stay inside the specification limits? Gives Cpk, defects per million and sigma level.",
        "Apakah proses tetap di dalam batas spesifikasi? Memberi Cpk, cacat per sejuta dan level sigma.",
    ),
    fields=[
        column("value", "Measurements", "Hasil ukur", NUMBER),
        number("lsl", "Lower specification limit (LSL)", "Batas spesifikasi bawah (LSL)"),
        number("usl", "Upper specification limit (USL)", "Batas spesifikasi atas (USL)"),
        number("target", "Target, if any", "Target, jika ada"),
        column("subgroup", "Subgroup, if any", "Subgrup, jika ada", required=False),
        choice(
            "method",
            "Data shape",
            "Bentuk data",
            [
                ("normal", "Bell-shaped (normal)", "Lonceng (normal)"),
                ("boxcox", "Skewed: transform first (Box-Cox)", "Miring: transformasi dulu (Box-Cox)"),
                ("percentile", "Any shape: use percentiles", "Bentuk apa saja: pakai persentil"),
            ],
        ),
    ],
    order=20,
    keywords=("cpk", "ppk", "six sigma", "kapabilitas", "spesifikasi"),
)


def _pareto(data: pd.DataFrame | None, v: dict[str, Any]) -> Args:
    cause, count = v["cause"], v.get("count")
    if count:
        if data is None:
            return [("counts", None, f"data.groupby({cause!r})[{count!r}].sum()")]
        return [("counts", data.groupby(cause)[count].sum(), f"data.groupby({cause!r})[{count!r}].sum()")]
    if data is None:
        return [("counts", None, f"data[{cause!r}].value_counts()")]
    return [("counts", data[cause].value_counts(), f"data[{cause!r}].value_counts()")]


register(
    typed_form(
        key="engineering.pareto",
        module=ENG,
        function="pareto",
        title=text("Pareto chart (the vital few causes)", "Diagram Pareto (penyebab utama)"),
        summary=text(
            "Which few causes make up most of the defects, complaints or downtime?",
            "Sedikit penyebab mana yang membuat sebagian besar cacat, keluhan atau downtime?",
        ),
        fields=[
            column("cause", "Cause or defect type", "Penyebab atau jenis cacat", NAMES),
            column(
                "count",
                "How many times (if counted already)",
                "Berapa kali (jika sudah dihitung)",
                NUMBER,
                required=False,
            ),
        ],
        build=_pareto,
        needs_data=True,
        order=25,
        keywords=("80/20", "pareto", "penyebab", "cacat", "defect"),
    )
)

_reg(
    key="engineering.p_chart",
    module=ENG,
    function="p_chart",
    title=text("p chart (share defective)", "Diagram p (proporsi cacat)"),
    summary=text(
        "Tracks the share of defective units per sample; samples may differ in size.",
        "Memantau proporsi unit cacat per sampel; ukuran sampel boleh berbeda.",
    ),
    fields=[
        column("defectives", "Defective units per sample", "Unit cacat per sampel", NUMBER, send_as="series"),
        column("sizes", "Units checked per sample", "Unit diperiksa per sampel", NUMBER, send_as="series"),
    ],
    data_arg=None,
    order=30,
    keywords=("attribute", "atribut", "defective", "proporsi"),
)

_reg(
    key="engineering.c_chart",
    module=ENG,
    function="c_chart",
    title=text("c chart (defects per unit)", "Diagram c (jumlah cacat)"),
    summary=text(
        "Tracks the number of defects found in each equal-sized unit or area.",
        "Memantau jumlah cacat pada setiap unit atau area yang ukurannya sama.",
    ),
    fields=[column("defects", "Defects per unit", "Cacat per unit", NUMBER, send_as="series")],
    data_arg=None,
    order=31,
    keywords=("attribute", "atribut", "defects", "cacat"),
)

_reg(
    key="engineering.u_chart",
    module=ENG,
    function="u_chart",
    title=text("u chart (defects per unit, unequal sizes)", "Diagram u (cacat per unit, ukuran berbeda)"),
    summary=text(
        "Tracks defects per unit when each sample covers a different number of units.",
        "Memantau cacat per unit ketika setiap sampel mencakup jumlah unit yang berbeda.",
    ),
    fields=[
        column("defects", "Defects per sample", "Cacat per sampel", NUMBER, send_as="series"),
        column("sizes", "Units per sample", "Unit per sampel", NUMBER, send_as="series"),
    ],
    data_arg=None,
    order=32,
    keywords=("attribute", "atribut"),
)

for _key, _func, _en, _id, _sum_en, _sum_id, _extra in [
    (
        "engineering.cusum_chart",
        "cusum_chart",
        "CUSUM chart (small drifts)",
        "Diagram CUSUM (pergeseran kecil)",
        "Finds small, lasting shifts from the target sooner than an ordinary chart.",
        "Menemukan pergeseran kecil yang menetap dari target lebih cepat daripada diagram biasa.",
        [
            number("k", "Allowance k (in sigmas)", "Kelonggaran k (dalam sigma)", 0.5, minimum=0.01),
            number("h", "Decision limit h (in sigmas)", "Batas keputusan h (dalam sigma)", 5.0, minimum=0.1),
        ],
    ),
    (
        "engineering.ewma_chart",
        "ewma_chart",
        "EWMA chart (small drifts)",
        "Diagram EWMA (pergeseran kecil)",
        "A smoothed chart that reacts to small shifts; good for individual readings.",
        "Diagram yang dihaluskan dan peka terhadap pergeseran kecil; cocok untuk data individu.",
        [
            number(
                "lam", "Smoothing weight (lambda)", "Bobot penghalusan (lambda)", 0.2, minimum=0.01, maximum=1
            ),
            number("L", "Limit width L (in sigmas)", "Lebar batas L (dalam sigma)", 3.0, minimum=0.5),
        ],
    ),
]:
    _reg(
        key=_key,
        module=ENG,
        function=_func,
        title=text(_en, _id),
        summary=text(_sum_en, _sum_id),
        fields=[
            column("value", "Measurements", "Hasil ukur", NUMBER),
            number("target", "Target (empty: the average)", "Target (kosong: rata-rata)"),
            number(
                "sigma", "Process sigma (empty: estimated)", "Sigma proses (kosong: diestimasi)", minimum=0
            ),
            *_extra,
        ],
        order=33,
        keywords=("spc", "drift", "pergeseran"),
    )

_reg(
    key="engineering.dpmo",
    module=ENG,
    function="dpmo",
    title=text("Defects per million (DPMO) and sigma level", "Cacat per sejuta (DPMO) dan level sigma"),
    summary=text(
        "Turns a defect count into defects per million opportunities and a six sigma level.",
        "Mengubah jumlah cacat menjadi cacat per sejuta peluang dan level six sigma.",
    ),
    fields=[
        _req("defects", "Defects found", "Cacat ditemukan", minimum=0),
        _req("units", "Units checked", "Unit diperiksa", minimum=1),
        number("opportunities", "Chances for a defect per unit", "Peluang cacat per unit", 1.0, minimum=1),
    ],
    data_arg=None,
    order=35,
    keywords=("six sigma", "dpmo", "sigma"),
)

_reg(
    key="engineering.gage_rr",
    module=ENG,
    function="gage_rr",
    title=text("Gage R&R (measurement system)", "Gage R&R (sistem pengukuran)"),
    summary=text(
        "How much of the spread comes from the gauge and the operators, not from the parts?",
        "Berapa bagian sebaran yang berasal dari alat ukur dan operator, bukan dari komponen?",
    ),
    fields=[
        column("part", "Part", "Komponen", NAMES),
        column("operator", "Operator", "Operator", NAMES),
        column("measurement", "Measurement", "Hasil ukur", NUMBER),
        number(
            "tolerance", "Tolerance (USL - LSL), if known", "Toleransi (USL - LSL), jika diketahui", minimum=0
        ),
    ],
    order=40,
    keywords=("msa", "gauge", "repeatability", "reproducibility", "alat ukur"),
)

_reg(
    key="engineering.gage_linearity",
    module=ENG,
    function="gage_linearity",
    title=text("Gage linearity and bias", "Linearitas dan bias alat ukur"),
    summary=text(
        "Does the gauge read too high or too low, and does that change across the range?",
        "Apakah alat ukur terlalu tinggi atau rendah, dan apakah berubah di sepanjang rentang?",
    ),
    fields=[
        column("reference", "Reference (true) value", "Nilai acuan (benar)", NUMBER),
        column("measurement", "Measurement", "Hasil ukur", NUMBER),
        number(
            "process_variation",
            "Process variation (6 sigma), if known",
            "Variasi proses (6 sigma), jika ada",
            minimum=0,
        ),
    ],
    order=41,
    keywords=("msa", "bias", "linearity", "linearitas"),
)


def _design(function: str) -> Callable[[pd.DataFrame | None, dict[str, Any]], Args]:
    def build(data: pd.DataFrame | None, v: dict[str, Any]) -> Args:
        names = parse_names(v.get("names"))
        out: Args = [_lit("factors", names if names else int(v["count"]))]
        if v.get("center_points") is not None:
            out.append(_lit("center_points", int(v["center_points"])))
        if function == "factorial_design" and v.get("replicates") not in (None, 1):
            out.append(_lit("replicates", int(v["replicates"])))
        return out

    return build


_DESIGN_FIELDS = [
    integer("count", "Number of factors", "Jumlah faktor", 3, minimum=2, maximum=12),
    Field(
        "names",
        "text",
        text("Or: factor names (comma-separated)", "Atau: nama faktor (pisahkan dengan koma)"),
        required=False,
        help=text("For example: temperature, time, speed", "Misalnya: suhu, waktu, kecepatan"),
    ),
    integer("center_points", "Centre points", "Titik pusat", minimum=0, maximum=50),
]

for _key, _func, _en, _id, _sum_en, _sum_id, _more in [
    (
        "engineering.factorial_design",
        "factorial_design",
        "Plan a factorial experiment (2^k)",
        "Rencana eksperimen faktorial (2^k)",
        "Makes the run sheet: every low/high combination of your factors, in random order.",
        "Membuat lembar percobaan: setiap kombinasi rendah/tinggi faktor, dalam urutan acak.",
        [integer("replicates", "Replicates", "Ulangan", 1, minimum=1, maximum=10)],
    ),
    (
        "engineering.central_composite",
        "central_composite",
        "Plan a response surface experiment (central composite)",
        "Rencana eksperimen permukaan respons (central composite)",
        "Run sheet for finding the best settings when the effect curves.",
        "Lembar percobaan untuk mencari pengaturan terbaik ketika pengaruhnya melengkung.",
        [],
    ),
]:
    register(
        typed_form(
            key=_key,
            module=ENG,
            function=_func,
            title=text(_en, _id),
            summary=text(_sum_en, _sum_id),
            fields=[*_DESIGN_FIELDS, *_more],
            build=_design(_func),
            order=45,
            keywords=("doe", "design of experiments", "desain eksperimen", "run sheet"),
        )
    )

_reg(
    key="engineering.analyze_factorial",
    module=ENG,
    function="analyze_factorial",
    title=text("Analyse a factorial experiment", "Analisis eksperimen faktorial"),
    summary=text(
        "Which factors and interactions change the result, and by how much?",
        "Faktor dan interaksi mana yang mengubah hasil, dan seberapa besar?",
    ),
    fields=[
        column("response", "Result measured", "Hasil yang diukur", NUMBER),
        columns(
            "factors", "Factors (coded -1/+1 or two levels)", "Faktor (kode -1/+1 atau dua level)", NUMBER
        ),
        integer("max_order", "Highest interaction", "Interaksi tertinggi", 2, minimum=1, maximum=5),
    ],
    order=50,
    keywords=("doe", "effects", "efek", "interaction", "interaksi", "anova"),
)

_reg(
    key="engineering.response_surface",
    module=ENG,
    function="response_surface",
    title=text("Response surface (best settings)", "Permukaan respons (pengaturan terbaik)"),
    summary=text(
        "Fits a curved model and finds the settings that give the highest or lowest result.",
        "Memasang model lengkung dan mencari pengaturan yang memberi hasil tertinggi atau terendah.",
    ),
    fields=[
        column("response", "Result measured", "Hasil yang diukur", NUMBER),
        columns("factors", "Factors", "Faktor", NUMBER),
        choice(
            "goal",
            "Goal",
            "Tujuan",
            [("max", "Highest result", "Hasil tertinggi"), ("min", "Lowest result", "Hasil terendah")],
        ),
    ],
    order=52,
    keywords=("rsm", "optimum", "optimal", "doe"),
)

_LIFE_FIELDS = [
    column(
        "times",
        "Time to failure (or running time)",
        "Waktu sampai gagal (atau waktu jalan)",
        NUMBER,
        send_as="series",
    ),
    column(
        "failed",
        "Failed? (1 = failed, 0 = still running)",
        "Gagal? (1 = gagal, 0 = masih jalan)",
        FAILED,
        required=False,
        send_as="series",
        help=text("Leave empty when every unit failed.", "Kosongkan jika semua unit gagal."),
    ),
]

_reg(
    key="engineering.weibull",
    module=ENG,
    function="weibull",
    title=text("Weibull reliability analysis", "Analisis keandalan Weibull"),
    summary=text(
        "From failure times: wear-out or early failures, B10 life, and the chance of surviving a given time.",
        "Dari waktu gagal: aus atau gagal dini, umur B10, dan peluang bertahan sampai waktu tertentu.",
    ),
    fields=[
        *_LIFE_FIELDS,
        number("at", "Reliability at this time", "Keandalan pada waktu ini", minimum=0),
        choice(
            "method",
            "Fitting method",
            "Metode pendugaan",
            [
                ("mle", "Maximum likelihood (recommended)", "Kemungkinan maksimum (disarankan)"),
                ("rank_regression", "Rank regression (Weibull paper)", "Regresi peringkat (kertas Weibull)"),
            ],
        ),
        flag(
            "three_parameter",
            "Add a failure-free time (3 parameters)",
            "Tambah waktu bebas gagal (3 parameter)",
        ),
    ],
    data_arg=None,
    order=60,
    keywords=("reliability", "keandalan", "life", "umur", "b10", "mtbf", "failure", "kegagalan"),
)

for _key, _func, _en, _id in [
    (
        "engineering.exponential_life",
        "exponential_life",
        "Exponential life (constant failure rate)",
        "Umur eksponensial (laju gagal tetap)",
    ),
    ("engineering.lognormal_life", "lognormal_life", "Lognormal life", "Umur lognormal"),
]:
    _reg(
        key=_key,
        module=ENG,
        function=_func,
        title=text(_en, _id),
        summary=text(
            "Fits failure times (with units still running) and gives mean life and reliability.",
            "Memasang waktu gagal (termasuk unit yang masih jalan) dan memberi umur rata-rata serta keandalan.",
        ),
        fields=[
            *_LIFE_FIELDS,
            number("at", "Reliability at this time", "Keandalan pada waktu ini", minimum=0),
        ],
        data_arg=None,
        order=62,
        keywords=("reliability", "keandalan", "mttf"),
    )

_reg(
    key="engineering.crow_amsaa",
    module=ENG,
    function="crow_amsaa",
    title=text("Reliability growth (Crow-AMSAA)", "Pertumbuhan keandalan (Crow-AMSAA)"),
    summary=text(
        "Are failures of a repairable system coming less often as fixes are made?",
        "Apakah kegagalan sistem yang diperbaiki makin jarang setelah perbaikan?",
    ),
    fields=[
        column(
            "failure_times",
            "Running time at each failure",
            "Waktu jalan saat tiap kegagalan",
            NUMBER,
            send_as="series",
        ),
        number(
            "end_time",
            "Test ended at (empty: last failure)",
            "Uji berakhir pada (kosong: gagal terakhir)",
            minimum=0,
        ),
    ],
    data_arg=None,
    order=64,
    keywords=("reliability growth", "repairable", "keandalan"),
)

_reg(
    key="engineering.availability",
    module=ENG,
    function="availability",
    title=text("Availability (MTBF, MTTR)", "Ketersediaan (MTBF, MTTR)"),
    summary=text(
        "What share of the time is the machine ready to work?",
        "Berapa bagian waktu mesin siap bekerja?",
    ),
    fields=[
        _req("mtbf", "Mean time between failures", "Rata-rata waktu antar kegagalan", minimum=0),
        _req("mttr", "Mean time to repair", "Rata-rata waktu perbaikan", minimum=0),
        number(
            "mldt",
            "Mean waiting time for parts or staff",
            "Rata-rata waktu tunggu suku cadang/teknisi",
            0.0,
            minimum=0,
        ),
    ],
    data_arg=None,
    order=66,
    keywords=("mtbf", "mttr", "uptime", "ketersediaan", "maintenance", "perawatan"),
)

_reg(
    key="engineering.sampling_plan",
    module=ENG,
    function="sampling_plan",
    title=text("Acceptance sampling plan (OC curve)", "Rencana sampling penerimaan (kurva OC)"),
    summary=text(
        "Check n items and accept the lot if at most c are defective: how often are good and bad lots accepted?",
        "Periksa n barang dan terima lot jika cacat paling banyak c: seberapa sering lot baik dan buruk diterima?",
    ),
    fields=[
        integer("n", "Items checked (n)", "Barang diperiksa (n)", required=True, minimum=1),
        integer(
            "c", "Most defectives allowed (c)", "Cacat terbanyak yang diizinkan (c)", required=True, minimum=0
        ),
        integer("lot_size", "Lot size", "Ukuran lot", minimum=1),
        number(
            "aql",
            "Good quality level (AQL, share)",
            "Tingkat mutu baik (AQL, proporsi)",
            minimum=0,
            maximum=1,
        ),
        number(
            "ltpd",
            "Bad quality level (LTPD, share)",
            "Tingkat mutu buruk (LTPD, proporsi)",
            minimum=0,
            maximum=1,
        ),
    ],
    data_arg=None,
    order=70,
    keywords=("aql", "ltpd", "inspection", "inspeksi", "lot"),
)

_reg(
    key="engineering.find_sampling_plan",
    module=ENG,
    function="find_sampling_plan",
    title=text("Find a sampling plan from AQL and LTPD", "Cari rencana sampling dari AQL dan LTPD"),
    summary=text(
        "The smallest n and c that protect both you and your supplier.",
        "n dan c terkecil yang melindungi Anda dan pemasok.",
    ),
    fields=[
        _req(
            "aql",
            "Good quality level (AQL, share)",
            "Tingkat mutu baik (AQL, proporsi)",
            minimum=0,
            maximum=1,
        ),
        _req(
            "ltpd",
            "Bad quality level (LTPD, share)",
            "Tingkat mutu buruk (LTPD, proporsi)",
            minimum=0,
            maximum=1,
        ),
        number(
            "producer_risk",
            "Supplier's risk (alpha)",
            "Risiko pemasok (alpha)",
            0.05,
            minimum=0.001,
            maximum=0.5,
        ),
        number(
            "consumer_risk", "Buyer's risk (beta)", "Risiko pembeli (beta)", 0.1, minimum=0.001, maximum=0.5
        ),
    ],
    data_arg=None,
    order=71,
    keywords=("aql", "ltpd", "inspection"),
)

_reg(
    key="engineering.tolerance_interval",
    module=ENG,
    function="tolerance_interval",
    title=text("Tolerance interval", "Interval toleransi"),
    summary=text(
        "The range that holds, say, 95% of all future items, with 95% confidence.",
        "Rentang yang memuat, misalnya, 95% semua barang mendatang, dengan kepercayaan 95%.",
    ),
    fields=[
        column("values", "Measurements", "Hasil ukur", NUMBER, send_as="series"),
        number(
            "coverage",
            "Share of items to cover",
            "Proporsi barang yang dicakup",
            0.95,
            minimum=0.5,
            maximum=0.9999,
        ),
        CONFIDENCE,
        choice("sides", "Limits", "Batas", [(2, "Both sides", "Dua sisi"), (1, "One side", "Satu sisi")]),
        choice(
            "method",
            "Data shape",
            "Bentuk data",
            [
                ("normal", "Bell-shaped (normal)", "Lonceng (normal)"),
                ("nonparametric", "Any shape", "Bentuk apa saja"),
            ],
        ),
    ],
    data_arg=None,
    order=72,
    keywords=("tolerance", "toleransi", "specification"),
)

for _module, _order in [(ENG, 80), (OPS, 60)]:
    _reg(
        key=f"{_module}.fmea",
        module=_module,
        function="fmea",
        title=text("FMEA (risk priority number)", "FMEA (angka prioritas risiko)"),
        summary=text(
            "Ranks failure modes by severity x occurrence x detection, and says which need action.",
            "Mengurutkan mode kegagalan berdasarkan keparahan x kejadian x deteksi, dan mana yang perlu tindakan.",
        ),
        fields=[
            column("mode", "Failure mode", "Mode kegagalan", NAMES),
            column("severity", "Severity (1-10)", "Keparahan (1-10)", NUMBER),
            column("occurrence", "Occurrence (1-10)", "Kejadian (1-10)", NUMBER),
            column("detection", "Detection (1-10)", "Deteksi (1-10)", NUMBER),
            number("action_at", "Act when RPN reaches", "Bertindak jika RPN mencapai", 100.0, minimum=1),
        ],
        order=_order,
        keywords=("rpn", "risk", "risiko", "failure mode"),
    )

# ---------------------------------------------------------------------------------------------------
# Chemistry & lab
# ---------------------------------------------------------------------------------------------------

_reg(
    key="chemistry.calibration_curve",
    module=LAB,
    function="calibration_curve",
    title=text("Calibration curve", "Kurva kalibrasi"),
    summary=text(
        "Fits the standards, checks the line is straight and reads an unknown sample's concentration.",
        "Memasang larutan standar, memeriksa garisnya lurus dan membaca konsentrasi sampel.",
    ),
    fields=[
        column("concentration", "Standard concentration", "Konsentrasi standar", NUMBER, send_as="series"),
        column("response", "Instrument signal", "Sinyal instrumen", NUMBER, send_as="series"),
        number("unknown", "Signal of the unknown sample", "Sinyal sampel yang dicari"),
        integer("replicates", "Readings of the unknown", "Jumlah pembacaan sampel", 1, minimum=1),
    ],
    data_arg=None,
    order=10,
    keywords=("calibration", "kalibrasi", "standard", "absorbance", "absorbansi"),
)

_reg(
    key="chemistry.lod_loq",
    module=LAB,
    function="lod_loq",
    title=text("Detection and quantitation limits (LOD, LOQ)", "Batas deteksi dan kuantitasi (LOD, LOQ)"),
    summary=text(
        "The smallest amount the method can detect and measure, from blanks or a calibration line.",
        "Jumlah terkecil yang dapat dideteksi dan diukur metode, dari blanko atau garis kalibrasi.",
    ),
    fields=[
        column("blanks", "Blank readings", "Pembacaan blanko", NUMBER, required=False, send_as="series"),
        column(
            "concentration",
            "Or: standard concentration",
            "Atau: konsentrasi standar",
            NUMBER,
            required=False,
            send_as="series",
        ),
        column(
            "response",
            "and instrument signal",
            "dan sinyal instrumen",
            NUMBER,
            required=False,
            send_as="series",
        ),
    ],
    data_arg=None,
    order=12,
    keywords=("lod", "loq", "detection limit", "batas deteksi"),
)

_TWO_METHODS = [
    column("method1", "Method 1 (reference)", "Metode 1 (acuan)", NUMBER, send_as="series"),
    column("method2", "Method 2 (new)", "Metode 2 (baru)", NUMBER, send_as="series"),
]

for _key, _func, _en, _id, _sum_en, _sum_id, _order in [
    (
        "chemistry.bland_altman",
        "bland_altman",
        "Bland-Altman agreement",
        "Kesesuaian Bland-Altman",
        "Do two methods agree? Gives the average difference and the limits of agreement.",
        "Apakah dua metode sesuai? Memberi selisih rata-rata dan batas kesesuaian.",
        20,
    ),
    (
        "chemistry.deming_regression",
        "deming_regression",
        "Deming regression (method comparison)",
        "Regresi Deming (perbandingan metode)",
        "Compares two methods when both have measurement error: is the slope 1 and the intercept 0?",
        "Membandingkan dua metode yang sama-sama punya galat: apakah kemiringan 1 dan intersep 0?",
        22,
    ),
    (
        "chemistry.passing_bablok",
        "passing_bablok",
        "Passing-Bablok regression",
        "Regresi Passing-Bablok",
        "A method comparison that is not thrown by outliers.",
        "Perbandingan metode yang tahan terhadap pencilan.",
        24,
    ),
]:
    _reg(
        key=_key,
        module=LAB,
        function=_func,
        title=text(_en, _id),
        summary=text(_sum_en, _sum_id),
        fields=list(_TWO_METHODS),
        data_arg=None,
        order=_order,
        keywords=("method comparison", "perbandingan metode", "agreement", "kesesuaian"),
    )

_reg(
    key="chemistry.grubbs",
    module=LAB,
    function="grubbs",
    title=text("Grubbs' outlier test", "Uji pencilan Grubbs"),
    summary=text(
        "Is the most extreme reading an outlier? Repeats until no more are found.",
        "Apakah pembacaan paling ekstrem adalah pencilan? Diulang sampai tidak ada lagi.",
    ),
    fields=[column("values", "Readings", "Pembacaan", NUMBER, send_as="series")],
    data_arg=None,
    order=30,
    keywords=("outlier", "pencilan"),
)

_reg(
    key="chemistry.recovery",
    module=LAB,
    function="recovery",
    title=text("Spike recovery", "Perolehan kembali (recovery)"),
    summary=text(
        "What percent of the added amount does the method find back?",
        "Berapa persen jumlah yang ditambahkan ditemukan kembali oleh metode?",
    ),
    fields=[
        column("measured", "Measured after spiking", "Terukur setelah ditambah", NUMBER, send_as="series"),
        column("spiked", "Amount added", "Jumlah ditambahkan", NUMBER, send_as="series"),
        number("base", "Amount before spiking", "Jumlah sebelum ditambah", 0.0),
    ],
    data_arg=None,
    order=32,
    keywords=("recovery", "accuracy", "akurasi", "spike"),
)

_reg(
    key="chemistry.tolerance_interval",
    module=LAB,
    function="tolerance_interval",
    title=text("Tolerance interval", "Interval toleransi"),
    summary=text(
        "The range that holds most future results, with a stated confidence.",
        "Rentang yang memuat sebagian besar hasil mendatang, dengan kepercayaan tertentu.",
    ),
    fields=[
        column("values", "Results", "Hasil", NUMBER, send_as="series"),
        number("coverage", "Share to cover", "Proporsi dicakup", 0.95, minimum=0.5, maximum=0.9999),
        CONFIDENCE,
    ],
    data_arg=None,
    order=40,
    keywords=("tolerance", "toleransi"),
)

# ---------------------------------------------------------------------------------------------------
# Logistics & supply chain
# ---------------------------------------------------------------------------------------------------

_FORECAST_FIELDS = [
    column(
        "series",
        "Demand or sales over time",
        "Permintaan atau penjualan dari waktu ke waktu",
        NUMBER,
        send_as="series",
    ),
    choice(
        "method",
        "Method",
        "Metode",
        [
            ("auto", "Compare and pick the best", "Bandingkan dan pilih terbaik"),
            ("naive", "Naive (last value)", "Naif (nilai terakhir)"),
            ("moving_average", "Moving average", "Rata-rata bergerak"),
            ("ses", "Exponential smoothing", "Pemulusan eksponensial"),
            ("holt", "Holt (trend)", "Holt (tren)"),
            ("holt_winters", "Holt-Winters (trend and season)", "Holt-Winters (tren dan musim)"),
            ("croston", "Croston (many zero periods)", "Croston (banyak periode nol)"),
            ("trend", "Straight-line trend", "Tren garis lurus"),
        ],
    ),
    integer("horizon", "Periods to forecast", "Periode yang diramal", 3, minimum=1, maximum=1000),
    integer("season", "Season length (12 for months)", "Panjang musim (12 untuk bulanan)", minimum=2),
    integer("window", "Moving-average window", "Jendela rata-rata bergerak", 3, minimum=1),
]

for _module, _order in [(LOG, 10), (OPS, 20)]:
    _reg(
        key=f"{_module}.forecast",
        module=_module,
        function="forecast",
        title=text("Demand forecast", "Peramalan permintaan"),
        summary=text(
            "Forecasts the next periods and compares methods on how far off they were in the past.",
            "Meramal periode berikutnya dan membandingkan metode dari seberapa meleset di masa lalu.",
        ),
        fields=list(_FORECAST_FIELDS),
        data_arg=None,
        order=_order,
        keywords=("forecast", "ramalan", "peramalan", "demand", "permintaan", "smoothing"),
    )

_reg(
    key="logistics.forecast_accuracy",
    module=LOG,
    function="forecast_accuracy",
    title=text(
        "Forecast accuracy (MAD, MAPE, tracking signal)", "Akurasi ramalan (MAD, MAPE, tracking signal)"
    ),
    summary=text(
        "How far off were the forecasts, and do they keep erring in one direction?",
        "Seberapa jauh ramalan meleset, dan apakah selalu meleset ke satu arah?",
    ),
    fields=[
        column("actual", "Actual demand", "Permintaan aktual", NUMBER, send_as="series"),
        column("predicted", "Forecast", "Ramalan", NUMBER, send_as="series"),
    ],
    data_arg=None,
    order=12,
    keywords=("mad", "mape", "rmse", "tracking signal", "bias"),
)

_reg(
    key="logistics.eoq",
    module=LOG,
    function="eoq",
    title=text("Economic order quantity (EOQ)", "Jumlah pesanan ekonomis (EOQ)"),
    summary=text(
        "How much to order each time so that ordering and holding costs are lowest.",
        "Berapa banyak dipesan setiap kali agar biaya pesan dan simpan paling rendah.",
    ),
    fields=[
        _req("demand", "Yearly demand (units)", "Permintaan per tahun (unit)", minimum=0),
        _req("order_cost", "Cost per order", "Biaya per pesanan", minimum=0),
        _req("holding_cost", "Holding cost per unit per year", "Biaya simpan per unit per tahun", minimum=0),
        number("unit_cost", "Price per unit", "Harga per unit", minimum=0),
        number("lead_time_days", "Lead time (days)", "Waktu tunggu (hari)", minimum=0),
        number("working_days", "Working days per year", "Hari kerja per tahun", 250.0, minimum=1),
    ],
    data_arg=None,
    order=20,
    keywords=("eoq", "inventory", "persediaan", "reorder point", "titik pesan ulang"),
)


def _discounts(data: pd.DataFrame | None, v: dict[str, Any]) -> Args:
    return [
        _lit("demand", v["demand"]),
        _lit("order_cost", v["order_cost"]),
        _lit("holding_rate", v["holding_rate"]),
        _lit("price_breaks", parse_pairs(v["price_breaks"])),
    ]


register(
    typed_form(
        key="logistics.eoq_discounts",
        module=LOG,
        function="eoq_discounts",
        title=text("EOQ with quantity discounts", "EOQ dengan diskon kuantitas"),
        summary=text(
            "Is it worth ordering more to get a lower price?",
            "Apakah layak memesan lebih banyak untuk harga lebih murah?",
        ),
        fields=[
            _req("demand", "Yearly demand (units)", "Permintaan per tahun (unit)", minimum=0),
            _req("order_cost", "Cost per order", "Biaya per pesanan", minimum=0),
            _req(
                "holding_rate",
                "Holding cost as a share of price (0.2 = 20%)",
                "Biaya simpan sebagai proporsi harga (0.2 = 20%)",
                minimum=0,
            ),
            Field(
                "price_breaks",
                "textarea",
                text(
                    "Price breaks: smallest quantity, price (one per line)",
                    "Tingkat harga: jumlah minimum, harga",
                ),
                help=text("For example: 0, 5  then  1000, 4.8", "Misalnya: 0, 5  lalu  1000, 4.8"),
            ),
        ],
        build=_discounts,
        order=22,
        keywords=("eoq", "discount", "diskon"),
    )
)

_reg(
    key="logistics.production_order_quantity",
    module=LOG,
    function="production_order_quantity",
    title=text("Production order quantity (POQ)", "Jumlah produksi ekonomis (POQ)"),
    summary=text(
        "How many to make per run when items arrive gradually while you use them.",
        "Berapa banyak dibuat per produksi ketika barang datang bertahap sambil dipakai.",
    ),
    fields=[
        _req("demand", "Yearly demand", "Permintaan per tahun", minimum=0),
        _req("setup_cost", "Cost per setup", "Biaya per setup", minimum=0),
        _req("holding_cost", "Holding cost per unit per year", "Biaya simpan per unit per tahun", minimum=0),
        _req("production_rate", "Made per day", "Diproduksi per hari", minimum=0),
        _req("demand_rate", "Used per day", "Dipakai per hari", minimum=0),
    ],
    data_arg=None,
    order=24,
    keywords=("poq", "epq", "production lot"),
)

_reg(
    key="logistics.safety_stock",
    module=LOG,
    function="safety_stock",
    title=text("Safety stock and reorder point", "Stok pengaman dan titik pesan ulang"),
    summary=text(
        "How much extra stock keeps you from running out when demand or delivery time varies.",
        "Berapa stok tambahan agar tidak kehabisan ketika permintaan atau waktu kirim berubah-ubah.",
    ),
    fields=[
        _req("daily_demand", "Average daily demand", "Rata-rata permintaan harian", minimum=0),
        _req("lead_time", "Lead time (days)", "Waktu tunggu (hari)", minimum=0),
        SERVICE,
        number(
            "demand_sd", "Daily demand standard deviation", "Simpangan baku permintaan harian", 0.0, minimum=0
        ),
        number(
            "lead_time_sd",
            "Lead time standard deviation (days)",
            "Simpangan baku waktu tunggu (hari)",
            0.0,
            minimum=0,
        ),
    ],
    data_arg=None,
    order=26,
    keywords=("safety stock", "stok pengaman", "reorder", "rop"),
)

_reg(
    key="logistics.order_up_to",
    module=LOG,
    function="order_up_to",
    title=text("Periodic review (order-up-to level)", "Tinjauan berkala (tingkat pesan sampai)"),
    summary=text(
        "You check stock every few days: up to what level should you order?",
        "Anda memeriksa stok setiap beberapa hari: sampai tingkat berapa harus memesan?",
    ),
    fields=[
        _req("demand_per_period", "Average demand per day", "Rata-rata permintaan per hari", minimum=0),
        _req(
            "demand_sd", "Demand standard deviation per day", "Simpangan baku permintaan per hari", minimum=0
        ),
        _req("review_period", "Days between reviews", "Hari antar pemeriksaan", minimum=0),
        _req("lead_time", "Lead time (days)", "Waktu tunggu (hari)", minimum=0),
        SERVICE,
        number("on_hand", "Stock on hand now", "Stok saat ini", minimum=0),
    ],
    data_arg=None,
    order=27,
    keywords=("periodic review", "order up to", "tinjauan berkala"),
)

_reg(
    key="logistics.newsvendor",
    module=LOG,
    function="newsvendor",
    title=text("Newsvendor (one-time order)", "Newsvendor (pesanan sekali)"),
    summary=text(
        "How many seasonal or perishable items to buy when leftovers lose value.",
        "Berapa banyak barang musiman atau mudah rusak dibeli ketika sisa kehilangan nilai.",
    ),
    fields=[
        _req("price", "Selling price", "Harga jual", minimum=0),
        _req("cost", "Cost per unit", "Biaya per unit", minimum=0),
        number("salvage", "Value of a leftover unit", "Nilai barang sisa", 0.0, minimum=0),
        _req("mean", "Average demand", "Rata-rata permintaan", minimum=0),
        _req("sd", "Demand standard deviation", "Simpangan baku permintaan", minimum=0),
    ],
    data_arg=None,
    order=28,
    keywords=("newsvendor", "single period", "perishable", "musiman"),
)

_reg(
    key="logistics.abc_analysis",
    module=LOG,
    function="abc_analysis",
    title=text("ABC analysis", "Analisis ABC"),
    summary=text(
        "Sorts items into A (few, most value), B and C, so you know which to watch closely.",
        "Mengelompokkan barang ke A (sedikit, nilai terbesar), B dan C, agar tahu mana yang diawasi ketat.",
    ),
    fields=[
        column(
            "annual_value",
            "Yearly value (or usage) per item",
            "Nilai (atau pemakaian) per tahun per barang",
            NUMBER,
            send_as="series",
        ),
        column("names", "Item name", "Nama barang", NAMES, required=False, send_as="series"),
    ],
    data_arg=None,
    order=30,
    keywords=("abc", "pareto", "inventory", "persediaan", "klasifikasi"),
)

_reg(
    key="logistics.bullwhip",
    module=LOG,
    function="bullwhip",
    title=text("Bullwhip effect", "Efek bullwhip"),
    summary=text(
        "Do your orders swing more than your customers' demand?",
        "Apakah pesanan Anda berayun lebih besar daripada permintaan pelanggan?",
    ),
    fields=[
        column("demand", "Customer demand", "Permintaan pelanggan", NUMBER, send_as="series"),
        column("orders", "Orders you placed", "Pesanan yang Anda buat", NUMBER, send_as="series"),
    ],
    data_arg=None,
    order=40,
    keywords=("bullwhip", "supply chain", "rantai pasok"),
)

_reg(
    key="logistics.risk_pooling",
    module=LOG,
    function="risk_pooling",
    title=text("Risk pooling (one warehouse or many)", "Penggabungan risiko (satu gudang atau banyak)"),
    summary=text(
        "How much safety stock you save by serving several areas from one warehouse.",
        "Berapa stok pengaman yang dihemat dengan melayani beberapa wilayah dari satu gudang.",
    ),
    fields=[
        column(
            "demand_sds",
            "Demand standard deviation of each area",
            "Simpangan baku permintaan tiap wilayah",
            NUMBER,
            send_as="series",
        ),
        number("lead_time", "Lead time (periods)", "Waktu tunggu (periode)", 1.0, minimum=0),
        SERVICE,
    ],
    data_arg=None,
    order=42,
    keywords=("risk pooling", "centralization", "sentralisasi", "gudang", "warehouse"),
)

_reg(
    key="logistics.center_of_gravity",
    module=LOG,
    function="center_of_gravity",
    title=text("Centre of gravity (where to put a warehouse)", "Pusat gravitasi (lokasi gudang)"),
    summary=text(
        "The location that keeps shipping distance times volume lowest.",
        "Lokasi yang membuat jarak kirim kali volume paling kecil.",
    ),
    fields=[
        column("x", "X coordinate (or longitude)", "Koordinat X (atau bujur)", NUMBER, send_as="series"),
        column("y", "Y coordinate (or latitude)", "Koordinat Y (atau lintang)", NUMBER, send_as="series"),
        column("volume", "Volume shipped", "Volume dikirim", NUMBER, send_as="series"),
        column("names", "Place name", "Nama tempat", NAMES, required=False, send_as="series"),
    ],
    data_arg=None,
    order=44,
    keywords=("location", "lokasi", "warehouse", "gudang", "facility"),
)


def _transportation(data: pd.DataFrame | None, v: dict[str, Any]) -> Args:
    out: Args = [
        _lit("costs", parse_matrix(v["costs"])),
        _lit("supply", parse_numbers(v["supply"])),
        _lit("demand", parse_numbers(v["demand"])),
    ]
    for name in ("sources", "destinations"):
        names = parse_names(v.get(name))
        if names:
            out.append(_lit(name, names))
    return out


_COST_HELP = text(
    "One row per line, numbers separated by commas or spaces (with ; you may use 0,5).",
    "Satu baris per garis, angka dipisah koma atau spasi (dengan ; boleh memakai 0,5).",
)

for _module, _order in [(LOG, 50), (OPS, 70)]:
    register(
        typed_form(
            key=f"{_module}.transportation",
            module=_module,
            function="transportation",
            title=text(
                "Transportation problem (cheapest shipping plan)",
                "Masalah transportasi (rencana kirim termurah)",
            ),
            summary=text(
                "How much to send from each source to each destination at the lowest total cost.",
                "Berapa yang dikirim dari tiap sumber ke tiap tujuan dengan biaya total terendah.",
            ),
            fields=[
                Field(
                    "costs",
                    "textarea",
                    text("Cost per unit: one row per source", "Biaya per unit: satu baris per sumber"),
                    help=_COST_HELP,
                ),
                Field("supply", "text", text("Supply of each source", "Pasokan tiap sumber")),
                Field("demand", "text", text("Demand of each destination", "Permintaan tiap tujuan")),
                Field(
                    "sources",
                    "text",
                    text("Source names (optional)", "Nama sumber (opsional)"),
                    required=False,
                ),
                Field(
                    "destinations",
                    "text",
                    text("Destination names (optional)", "Nama tujuan (opsional)"),
                    required=False,
                ),
            ],
            build=_transportation,
            order=_order,
            keywords=("transportation", "transportasi", "distribution", "distribusi", "vogel", "lp"),
        )
    )

for _module, _order in [(LOG, 60), (OPS, 30)]:
    _reg(
        key=f"{_module}.queue",
        module=_module,
        function="queue",
        title=text("Waiting lines (queueing)", "Antrean (teori antrian)"),
        summary=text(
            "How long customers wait and how busy the servers are; compare 1, 2 or more counters.",
            "Berapa lama pelanggan menunggu dan seberapa sibuk petugas; bandingkan 1, 2 atau lebih loket.",
        ),
        fields=[
            _req("arrival_rate", "Arrivals per hour", "Kedatangan per jam", minimum=0),
            _req(
                "service_rate",
                "Served per hour by one server",
                "Dilayani per jam oleh satu petugas",
                minimum=0,
            ),
            integer("servers", "Servers (counters)", "Petugas (loket)", 1, minimum=1, maximum=500),
            choice(
                "model",
                "Service times",
                "Waktu layanan",
                [
                    ("auto", "Random (usual)", "Acak (biasa)"),
                    ("m/d/1", "Always the same (machine)", "Selalu sama (mesin)"),
                ],
            ),
            integer(
                "capacity", "Most customers allowed in the system", "Pelanggan terbanyak di sistem", minimum=1
            ),
            number(
                "wait_cost",
                "Cost of one customer waiting per hour",
                "Biaya satu pelanggan menunggu per jam",
                minimum=0,
            ),
            number("server_cost", "Cost of one server per hour", "Biaya satu petugas per jam", minimum=0),
        ],
        data_arg=None,
        order=_order,
        keywords=("queue", "antrean", "antrian", "waiting", "erlang", "mm1", "mmc"),
    )

# ---------------------------------------------------------------------------------------------------
# Operations management
# ---------------------------------------------------------------------------------------------------

_reg(
    key="operations.break_even",
    module=OPS,
    function="break_even",
    title=text("Break-even analysis", "Analisis titik impas"),
    summary=text(
        "How many units you must sell to cover all costs.",
        "Berapa unit yang harus dijual untuk menutup semua biaya.",
    ),
    fields=[
        _req("fixed_cost", "Fixed cost", "Biaya tetap", minimum=0),
        _req("price", "Price per unit", "Harga per unit", minimum=0),
        _req("variable_cost", "Variable cost per unit", "Biaya variabel per unit", minimum=0),
        number("volume", "Planned volume", "Volume rencana", minimum=0),
    ],
    data_arg=None,
    order=10,
    keywords=("break even", "bep", "titik impas", "cost volume profit"),
)


def _decision(data: pd.DataFrame | None, v: dict[str, Any]) -> Args:
    out: Args = [_lit("payoffs", parse_matrix(v["payoffs"]))]
    if v.get("probabilities"):
        out.append(_lit("probabilities", parse_numbers(v["probabilities"])))
    for name in ("alternatives", "states"):
        names = parse_names(v.get(name))
        if names:
            out.append(_lit(name, names))
    if v.get("costs"):
        out.append(_lit("costs", True))
    return out


register(
    typed_form(
        key="operations.decision_table",
        module=OPS,
        function="decision_table",
        title=text("Decision table (EMV, maximax, regret)", "Tabel keputusan (EMV, maximax, regret)"),
        summary=text(
            "Which option is best when the future is uncertain? With chances, also the value of perfect information.",
            "Opsi mana terbaik ketika masa depan tidak pasti? Dengan peluang, juga nilai informasi sempurna.",
        ),
        fields=[
            Field(
                "payoffs",
                "textarea",
                text(
                    "Payoffs: one row per option, one column per future",
                    "Hasil: satu baris per opsi, satu kolom per keadaan",
                ),
                help=_COST_HELP,
            ),
            Field(
                "probabilities",
                "text",
                text("Chance of each future (optional)", "Peluang tiap keadaan (opsional)"),
                required=False,
            ),
            Field(
                "alternatives",
                "text",
                text("Option names (optional)", "Nama opsi (opsional)"),
                required=False,
            ),
            Field(
                "states", "text", text("Future names (optional)", "Nama keadaan (opsional)"), required=False
            ),
            flag("costs", "These are costs (lower is better)", "Ini biaya (makin kecil makin baik)"),
        ],
        build=_decision,
        order=12,
        keywords=("decision", "keputusan", "emv", "evpi", "maximin", "hurwicz"),
    )
)


def _ahp(data: pd.DataFrame | None, v: dict[str, Any]) -> Args:
    out: Args = [_lit("criteria", parse_matrix(v["criteria"]))]
    names = parse_names(v.get("names"))
    if names:
        out.append(_lit("names", names))
    if v.get("method") not in (None, "eigen"):
        out.append(_lit("method", v["method"]))
    return out


register(
    typed_form(
        key="operations.ahp",
        module=OPS,
        function="ahp",
        title=text("AHP (weights from pairwise comparisons)", "AHP (bobot dari perbandingan berpasangan)"),
        summary=text(
            "Turns 'A is 3 times as important as B' judgements into weights and checks they are consistent.",
            "Mengubah penilaian 'A 3 kali lebih penting dari B' menjadi bobot dan memeriksa konsistensinya.",
        ),
        fields=[
            Field(
                "criteria",
                "textarea",
                text(
                    "Comparison matrix (1 on the diagonal; 1/3 allowed)",
                    "Matriks perbandingan (diagonal 1; boleh 1/3)",
                ),
                help=text(
                    "For example:  1 3 5  /  1/3 1 2  /  1/5 1/2 1  (one row per line)",
                    "Misalnya:  1 3 5  /  1/3 1 2  /  1/5 1/2 1  (satu baris per garis)",
                ),
            ),
            Field(
                "names", "text", text("Criteria names (optional)", "Nama kriteria (opsional)"), required=False
            ),
            choice(
                "method",
                "Weight method",
                "Metode bobot",
                [
                    ("eigen", "Eigenvector (Saaty)", "Eigenvektor (Saaty)"),
                    ("geometric", "Geometric mean", "Rata-rata geometrik"),
                ],
            ),
        ],
        build=_ahp,
        order=40,
        keywords=("ahp", "mcdm", "saaty", "pairwise", "berpasangan", "bobot", "weights", "consistency"),
    )
)


def _topsis(data: pd.DataFrame | None, v: dict[str, Any]) -> Args:
    crit = list(v["criteria"])
    weights = parse_numbers(v["weights"])
    costs = parse_names(v.get("cost_criteria")) or []
    unknown = [c for c in costs if c not in crit]
    if unknown:
        raise _problem(
            f"'{unknown[0]}' is not one of the criteria columns you picked.",
            f"'{unknown[0]}' bukan salah satu kolom kriteria yang Anda pilih.",
        )
    out: Args = [
        ("scores", None if data is None else data[crit], f"data[{crit!r}]"),
        _lit("weights", weights),
    ]
    if costs:
        out.append(_lit("benefit", [c not in costs for c in crit]))
    if v.get("options"):
        out.append(_col(data, "options", v["options"]))
    return out


for _func, _en, _id, _order in [
    ("topsis", "TOPSIS ranking", "Peringkat TOPSIS", 42),
    ("saw", "Simple additive weighting (SAW)", "Pembobotan aditif sederhana (SAW)", 43),
]:
    register(
        typed_form(
            key=f"operations.{_func}",
            module=OPS,
            function=_func,
            title=text(_en, _id),
            summary=text(
                "Ranks options (suppliers, sites, machines) on several criteria with your weights.",
                "Memeringkat opsi (pemasok, lokasi, mesin) pada beberapa kriteria dengan bobot Anda.",
            ),
            fields=[
                column("options", "Option name", "Nama opsi", NAMES, required=False),
                columns("criteria", "Criteria columns", "Kolom kriteria", NUMBER),
                Field(
                    "weights", "text", text("Weights, in the same order", "Bobot, dengan urutan yang sama")
                ),
                Field(
                    "cost_criteria",
                    "text",
                    text(
                        "Criteria where lower is better (names)",
                        "Kriteria yang makin kecil makin baik (nama)",
                    ),
                    required=False,
                    help=text("For example: price, delivery_days", "Misalnya: harga, hari_kirim"),
                ),
            ],
            build=_topsis,
            needs_data=True,
            order=_order,
            keywords=(
                "topsis",
                "saw",
                "mcdm",
                "ranking",
                "peringkat",
                "supplier selection",
                "pemilihan pemasok",
            ),
        )
    )


def _linear_program(data: pd.DataFrame | None, v: dict[str, Any]) -> Args:
    objective = parse_numbers(v["objective"])
    constraints = parse_constraints(v["constraints"])
    if len(constraints[0][0]) != len(objective):
        raise _problem(
            f"The goal has {len(objective)} numbers but each constraint has {len(constraints[0][0])}.",
            f"Tujuan berisi {len(objective)} angka tetapi setiap kendala berisi {len(constraints[0][0])}.",
        )
    out: Args = [
        _lit("objective", objective),
        _lit("constraints", constraints),
        _lit("goal", v.get("goal", "max")),
    ]
    names = parse_names(v.get("variables"))
    if names:
        out.append(_lit("variables", names))
    if v.get("integer"):
        out.append(_lit("integer", True))
    return out


register(
    typed_form(
        key="operations.linear_program",
        module=OPS,
        function="linear_program",
        title=text("Linear programming (best product mix)", "Program linear (bauran produk terbaik)"),
        summary=text(
            "The best plan under limits on time, material or money, with the value of one more unit of each.",
            "Rencana terbaik di bawah batas waktu, bahan atau uang, beserta nilai tambahan satu unit tiap sumber.",
        ),
        fields=[
            Field(
                "objective",
                "text",
                text(
                    "Profit (or cost) per unit of each variable",
                    "Keuntungan (atau biaya) per unit tiap variabel",
                ),
                help=text("For example: 3, 5", "Misalnya: 3, 5"),
            ),
            choice(
                "goal",
                "Goal",
                "Tujuan",
                [("max", "Maximise", "Maksimalkan"), ("min", "Minimise", "Minimalkan")],
            ),
            Field(
                "constraints",
                "textarea",
                text("Limits: one per line", "Batasan: satu per garis"),
                help=text(
                    "For example:  1, 0, <=, 4   then   3, 2, <=, 18",
                    "Misalnya:  1, 0, <=, 4   lalu   3, 2, <=, 18",
                ),
            ),
            Field(
                "variables",
                "text",
                text("Variable names (optional)", "Nama variabel (opsional)"),
                required=False,
            ),
            flag("integer", "Whole numbers only", "Hanya bilangan bulat"),
        ],
        build=_linear_program,
        order=50,
        keywords=(
            "lp",
            "linear programming",
            "program linear",
            "simplex",
            "optimization",
            "optimasi",
            "shadow price",
        ),
    )
)


def _assignment(data: pd.DataFrame | None, v: dict[str, Any]) -> Args:
    out: Args = [_lit("costs", parse_matrix(v["costs"]))]
    if v.get("goal") == "max":
        out.append(_lit("goal", "max"))
    for name in ("workers", "jobs"):
        names = parse_names(v.get(name))
        if names:
            out.append(_lit(name, names))
    return out


register(
    typed_form(
        key="operations.assignment",
        module=OPS,
        function="assignment",
        title=text("Assignment problem (who does which job)", "Masalah penugasan (siapa mengerjakan apa)"),
        summary=text(
            "Matches workers to jobs one to one at the lowest total cost or time.",
            "Memasangkan pekerja dengan pekerjaan satu-satu dengan biaya atau waktu total terendah.",
        ),
        fields=[
            Field(
                "costs",
                "textarea",
                text("Cost or time: one row per worker", "Biaya atau waktu: satu baris per pekerja"),
                help=_COST_HELP,
            ),
            choice(
                "goal",
                "Goal",
                "Tujuan",
                [("min", "Lowest total", "Total terendah"), ("max", "Highest total", "Total tertinggi")],
            ),
            Field(
                "workers", "text", text("Worker names (optional)", "Nama pekerja (opsional)"), required=False
            ),
            Field("jobs", "text", text("Job names (optional)", "Nama pekerjaan (opsional)"), required=False),
        ],
        build=_assignment,
        order=52,
        keywords=("assignment", "penugasan", "hungarian", "hungaria"),
    )
)

_reg(
    key="operations.schedule_jobs",
    module=OPS,
    function="schedule_jobs",
    title=text("Job sequencing (FCFS, SPT, EDD)", "Urutan pekerjaan (FCFS, SPT, EDD)"),
    summary=text(
        "Compares priority rules on average flow time, lateness and jobs in the system.",
        "Membandingkan aturan prioritas pada waktu alir rata-rata, keterlambatan dan jumlah pekerjaan.",
    ),
    fields=[
        column("jobs", "Job name", "Nama pekerjaan", NAMES, required=False, send_as="series"),
        column("times", "Processing time", "Waktu proses", NUMBER, send_as="series"),
        column("due", "Due date", "Batas waktu", NUMBER, required=False, send_as="series"),
    ],
    data_arg=None,
    order=32,
    keywords=("scheduling", "penjadwalan", "spt", "edd", "fcfs", "sequencing"),
)

_reg(
    key="operations.johnson_rule",
    module=OPS,
    function="johnson_rule",
    title=text("Johnson's rule (two machines)", "Aturan Johnson (dua mesin)"),
    summary=text(
        "The job order that finishes soonest when every job goes through machine 1 then machine 2.",
        "Urutan pekerjaan tercepat selesai ketika semua pekerjaan melewati mesin 1 lalu mesin 2.",
    ),
    fields=[
        column("jobs", "Job name", "Nama pekerjaan", NAMES, required=False, send_as="series"),
        column("machine1", "Time on machine 1", "Waktu di mesin 1", NUMBER, send_as="series"),
        column("machine2", "Time on machine 2", "Waktu di mesin 2", NUMBER, send_as="series"),
    ],
    data_arg=None,
    order=34,
    keywords=("johnson", "flow shop", "two machines", "dua mesin", "makespan"),
)


def _line_balancing(data: pd.DataFrame | None, v: dict[str, Any]) -> Args:
    out: Args = [_lit("tasks", parse_tasks(v["tasks"]))]
    for name in ("cycle_time", "available_time", "demand"):
        if v.get(name) is not None:
            out.append(_lit(name, v[name]))
    if v.get("rule") not in (None, "most_followers"):
        out.append(_lit("rule", v["rule"]))
    return out


register(
    typed_form(
        key="operations.line_balancing",
        module=OPS,
        function="line_balancing",
        title=text("Assembly line balancing", "Penyeimbangan lini perakitan"),
        summary=text(
            "Groups tasks into as few workstations as possible for the cycle time you need.",
            "Mengelompokkan tugas ke stasiun kerja sesedikit mungkin untuk waktu siklus yang diperlukan.",
        ),
        fields=[
            Field(
                "tasks",
                "textarea",
                text("Tasks: name, time, tasks before it", "Tugas: nama, waktu, tugas sebelumnya"),
                help=text(
                    "One per line, for example:  A, 10   then   B, 11, A   then   C, 5, A B",
                    "Satu per garis, misalnya:  A, 10   lalu   B, 11, A   lalu   C, 5, A B",
                ),
            ),
            number("cycle_time", "Cycle time", "Waktu siklus", minimum=0),
            number(
                "available_time", "Or: time available per day", "Atau: waktu tersedia per hari", minimum=0
            ),
            number("demand", "and units needed per day", "dan unit per hari", minimum=0),
            choice(
                "rule",
                "Which task first",
                "Tugas mana dulu",
                [
                    ("most_followers", "Most tasks after it", "Paling banyak tugas sesudahnya"),
                    ("longest_time", "Longest time", "Waktu terlama"),
                ],
            ),
        ],
        build=_line_balancing,
        order=36,
        keywords=(
            "line balancing",
            "penyeimbangan lini",
            "assembly",
            "perakitan",
            "workstation",
            "cycle time",
        ),
    )
)

_reg(
    key="operations.learning_curve",
    module=OPS,
    function="learning_curve",
    title=text("Learning curve", "Kurva pembelajaran"),
    summary=text(
        "How much faster each unit gets as workers repeat the job.",
        "Seberapa cepat tiap unit bertambah ketika pekerja mengulang pekerjaannya.",
    ),
    fields=[
        _req("first_unit_time", "Time for the first unit", "Waktu unit pertama", minimum=0),
        _req("rate", "Learning rate (0.8 = 80%)", "Laju pembelajaran (0.8 = 80%)", minimum=0.01, maximum=1),
        integer("units", "Units to show", "Jumlah unit", 8, minimum=1, maximum=100000),
    ],
    data_arg=None,
    order=38,
    keywords=("learning curve", "kurva pembelajaran", "experience"),
)

_reg(
    key="operations.oee",
    module=OPS,
    function="oee",
    title=text("Overall equipment effectiveness (OEE)", "Efektivitas peralatan menyeluruh (OEE)"),
    summary=text(
        "Availability x performance x quality: where does the machine lose its time?",
        "Ketersediaan x kinerja x mutu: di mana mesin kehilangan waktunya?",
    ),
    fields=[
        _req(
            "planned_time", "Planned production time (minutes)", "Waktu produksi terencana (menit)", minimum=0
        ),
        _req("downtime", "Downtime (minutes)", "Waktu henti (menit)", minimum=0),
        _req("ideal_cycle_time", "Ideal time per unit (minutes)", "Waktu ideal per unit (menit)", minimum=0),
        _req("total_count", "Units made", "Unit dibuat", minimum=0),
        _req("good_count", "Good units", "Unit baik", minimum=0),
    ],
    data_arg=None,
    order=14,
    keywords=("oee", "tpm", "lean", "efektivitas", "availability"),
)

_reg(
    key="operations.capacity",
    module=OPS,
    function="capacity",
    title=text("Capacity utilisation and efficiency", "Utilisasi dan efisiensi kapasitas"),
    summary=text(
        "Compares what you produced with design and effective capacity.",
        "Membandingkan hasil produksi dengan kapasitas desain dan efektif.",
    ),
    fields=[
        _req("design", "Design capacity", "Kapasitas desain", minimum=0),
        _req("effective", "Effective capacity", "Kapasitas efektif", minimum=0),
        _req("actual", "Actual output", "Hasil aktual", minimum=0),
    ],
    data_arg=None,
    order=16,
    keywords=("capacity", "kapasitas", "utilization", "utilisasi", "efficiency", "efisiensi"),
)

_reg(
    key="operations.time_study",
    module=OPS,
    function="time_study",
    title=text("Time study (standard time)", "Studi waktu (waktu baku)"),
    summary=text(
        "Turns stopwatch readings into a standard time with a performance rating and allowances.",
        "Mengubah catatan stopwatch menjadi waktu baku dengan penilaian kinerja dan kelonggaran.",
    ),
    fields=[
        column("observed_times", "Observed times", "Waktu pengamatan", NUMBER, send_as="series"),
        number(
            "rating", "Performance rating (1.1 = 110%)", "Penilaian kinerja (1.1 = 110%)", 1.0, minimum=0.1
        ),
        number(
            "allowance", "Allowance (0.15 = 15%)", "Kelonggaran (0.15 = 15%)", 0.15, minimum=0, maximum=0.9
        ),
    ],
    data_arg=None,
    order=44,
    keywords=("time study", "studi waktu", "standard time", "waktu baku", "work measurement"),
)

_reg(
    key="operations.work_sampling_size",
    module=OPS,
    function="work_sampling_size",
    title=text("Work sampling: how many observations", "Sampling kerja: berapa pengamatan"),
    summary=text(
        "How many random checks you need to estimate the share of idle (or busy) time.",
        "Berapa pemeriksaan acak yang diperlukan untuk menduga proporsi waktu menganggur (atau sibuk).",
    ),
    fields=[
        _req(
            "proportion",
            "Expected share (0.1 = 10% idle)",
            "Perkiraan proporsi (0.1 = 10% menganggur)",
            minimum=0.001,
            maximum=0.999,
        ),
        _req(
            "accuracy",
            "Accuracy wanted (0.05 = plus or minus 5 points)",
            "Akurasi (0.05 = plus minus 5 poin)",
            minimum=0.0001,
            maximum=0.5,
        ),
        CONFIDENCE,
    ],
    data_arg=None,
    order=46,
    keywords=("work sampling", "sampling kerja", "idle"),
)

_reg(
    key="operations.overbooking",
    module=OPS,
    function="overbooking",
    title=text("Overbooking (seats, rooms, slots)", "Overbooking (kursi, kamar, slot)"),
    summary=text(
        "How many extra bookings to accept when some customers do not show up.",
        "Berapa pemesanan tambahan diterima ketika sebagian pelanggan tidak datang.",
    ),
    fields=[
        _req("no_show_mean", "Average no-shows", "Rata-rata tidak datang", minimum=0),
        _req("no_show_sd", "Standard deviation of no-shows", "Simpangan baku tidak datang", minimum=0),
        _req("revenue", "Income from one extra booking", "Pendapatan satu pemesanan tambahan", minimum=0),
        _req("bump_cost", "Cost of turning a customer away", "Biaya menolak pelanggan", minimum=0),
    ],
    data_arg=None,
    order=48,
    keywords=("overbooking", "revenue management", "yield", "no-show"),
)
