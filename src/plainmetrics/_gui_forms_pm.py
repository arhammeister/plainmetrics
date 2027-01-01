"""Forms for the no-code app: Project management (part i of 0.5.0). Most used first."""

from __future__ import annotations

from typing import Any

import pandas as pd

from ._gui_calc import module_form
from ._gui_parts import NUMBER, choice, column, integer, number
from ._gui_registry import Field, register, text

PM = "project_management"

_UNIT = choice(
    "unit",
    "Time unit",
    "Satuan waktu",
    [
        ("days", "days", "hari"),
        ("weeks", "weeks", "minggu"),
        ("months", "months", "bulan"),
        ("hours", "hours", "jam"),
    ],
)

_TABLE_HELP = text(
    "Upload a table with columns activity, predecessors and duration (or optimistic, most_likely, pessimistic).",
    "Unggah tabel dengan kolom aktivitas, pendahulu dan durasi (atau optimis, paling_mungkin, pesimis).",
)
_TYPED_HELP = text(
    "One line per activity: name; numbers; comes after. Example: C; 2; A   or for PERT: C; 1 2 3; A",
    "Satu baris per aktivitas: nama; angka; setelah. Contoh: C; 2; A   atau untuk PERT: C; 1 2 3; A",
)


def _typed(data: pd.DataFrame | None, values: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    from .projects import parse_activities

    table = parse_activities(values.pop("table"))
    return table, {k: v for k, v in values.items() if v is not None and v != ""}


_FORMS = [
    (
        "cpm",
        "projects.cpm",
        "Critical path (CPM)",
        "Jalur kritis (CPM)",
        "Which activities decide the finish date?",
        "Aktivitas mana yang menentukan tanggal selesai?",
        [],
        ("critical path", "jalur kritis", "gantt", "cpm"),
        10,
    ),
    (
        "pert",
        "projects.pert",
        "PERT and the chance of meeting a deadline",
        "PERT dan peluang memenuhi tenggat",
        "Three time guesses per activity; how likely is the deadline?",
        "Tiga perkiraan waktu per aktivitas; seberapa mungkin tenggat tercapai?",
        [number("deadline", "Deadline (optional)", "Tenggat (opsional)")],
        ("pert", "tenggat", "deadline", "probability"),
        20,
    ),
    (
        "schedule_risk",
        "project_control.schedule_risk",
        "Monte Carlo schedule risk (P50, P80)",
        "Risiko jadwal Monte Carlo (P50, P80)",
        "Simulate the project many times to see how late it may be.",
        "Simulasikan proyek berkali-kali untuk melihat seberapa terlambat.",
        [
            number("deadline", "Deadline (optional)", "Tenggat (opsional)"),
            integer("n", "Number of runs", "Jumlah simulasi", 10000, minimum=100, maximum=1_000_000),
            choice(
                "distribution",
                "Time distribution",
                "Distribusi waktu",
                [("pert", "beta-PERT", "beta-PERT"), ("triangular", "triangular", "segitiga")],
            ),
        ],
        ("monte carlo", "risiko", "p80", "criticality"),
        30,
    ),
    (
        "crash",
        "projects.crash",
        "Crashing: finish sooner for the least money",
        "Crashing: selesai lebih cepat dengan biaya terkecil",
        "Which activities to speed up, and what it costs.",
        "Aktivitas mana yang dipercepat, dan berapa biayanya.",
        [
            number("target", "Target length (optional)", "Target lama proyek (opsional)"),
            number(
                "indirect_cost",
                "Overhead per period (optional)",
                "Biaya tidak langsung per periode (opsional)",
                minimum=0,
            ),
        ],
        ("crashing", "percepatan", "time cost"),
        40,
    ),
    (
        "resource_plan",
        "project_control.resource_plan",
        "Resource loading and levelling",
        "Pembebanan dan perataan sumber daya",
        "Fit the work to the people or machines you have.",
        "Sesuaikan pekerjaan dengan orang atau mesin yang ada.",
        [
            column(
                "resource", "Resource column (needed per period)", "Kolom sumber daya (per periode)", NUMBER
            ),
            number(
                "limit",
                "Most available per period (optional)",
                "Maksimum tersedia per periode (opsional)",
                minimum=0,
            ),
        ],
        ("resource", "levelling", "perataan", "sumber daya"),
        60,
    ),
    (
        "critical_chain",
        "project_control.critical_chain",
        "Critical chain buffers",
        "Penyangga rantai kritis",
        "Take safety out of each task and pool it in buffers.",
        "Keluarkan pengaman dari tiap tugas dan kumpulkan jadi penyangga.",
        [
            number(
                "cut",
                "Share of each estimate that is safety",
                "Bagian perkiraan yang berupa pengaman",
                0.5,
                minimum=0.05,
                maximum=0.95,
            ),
            choice(
                "buffer",
                "Buffer size",
                "Ukuran penyangga",
                [
                    ("half", "half of the safety", "separuh pengaman"),
                    ("ssq", "root sum of squares", "akar jumlah kuadrat"),
                ],
            ),
        ],
        ("ccpm", "goldratt", "buffer", "penyangga"),
        70,
    ),
]

for name, target, t_en, t_id, s_en, s_id, extra, words, order in _FORMS:
    fields: list[Field] = [*extra, _UNIT]
    register(
        module_form(
            key=f"{PM}.{name}",
            module=PM,
            target=target,
            title=text(t_en, t_id),
            summary=text(s_en + " " + _TABLE_HELP.en, s_id + " " + _TABLE_HELP.id),
            fields=fields,
            order=order,
            keywords=words,
        )
    )

register(
    module_form(
        key=f"{PM}.typed_network",
        module=PM,
        target="projects.cpm",
        title=text("Critical path from a typed list", "Jalur kritis dari daftar yang diketik"),
        summary=text(
            "No spreadsheet? Type the activities, one per line.",
            "Tidak punya spreadsheet? Ketik aktivitasnya, satu per baris.",
        ),
        fields=[Field("table", "textarea", text("Activities", "Aktivitas"), help=_TYPED_HELP), _UNIT],
        order=11,
        prepare=_typed,
        code_first=lambda v: f"pm.parse_activities({v['table']!r})",
        keywords=("cpm", "typed", "ketik", "jalur kritis"),
    )
)

register(
    module_form(
        key=f"{PM}.typed_pert",
        module=PM,
        target="projects.pert",
        title=text("PERT from a typed list", "PERT dari daftar yang diketik"),
        summary=text(
            "Type each activity with three time guesses: name; optimistic most-likely pessimistic; comes after.",
            "Ketik tiap aktivitas dengan tiga perkiraan waktu: nama; optimis paling-mungkin pesimis; setelah.",
        ),
        fields=[
            Field("table", "textarea", text("Activities", "Aktivitas"), help=_TYPED_HELP),
            number("deadline", "Deadline (optional)", "Tenggat (opsional)"),
            _UNIT,
        ],
        order=21,
        prepare=_typed,
        code_first=lambda v: f"pm.parse_activities({v['table']!r})",
        keywords=("pert", "typed", "ketik"),
    )
)


register(
    module_form(
        key=f"{PM}.earned_value",
        module=PM,
        target="project_control.earned_value",
        title=text(
            "Earned value (EVM): on time and on budget?",
            "Nilai hasil (EVM): tepat waktu dan sesuai anggaran?",
        ),
        summary=text(
            "Upload cumulative PV, EV and AC for each period (leave future EV and AC empty).",
            "Unggah PV, EV dan AC kumulatif per periode (kosongkan EV dan AC yang belum terjadi).",
        ),
        fields=[
            number(
                "bac",
                "Budget at completion (optional: last PV)",
                "Anggaran total (opsional: PV terakhir)",
                minimum=0,
            ),
            choice(
                "unit",
                "Period",
                "Periode",
                [("months", "months", "bulan"), ("weeks", "weeks", "minggu"), ("days", "days", "hari")],
            ),
        ],
        order=50,
        keywords=("evm", "earned value", "spi", "cpi", "nilai hasil", "kurva s"),
    )
)

register(
    module_form(
        key=f"{PM}.risk_register",
        module=PM,
        target="project_control.risk_register",
        title=text("Risk register and probability-impact matrix", "Daftar risiko dan matriks peluang-dampak"),
        summary=text(
            "Score each risk by probability x impact and add up the money at risk (EMV).",
            "Beri skor tiap risiko dengan peluang x dampak dan jumlahkan uang yang berisiko (EMV).",
        ),
        fields=[
            column("probability", "Probability (0-1 or level 1-5)", "Peluang (0-1 atau tingkat 1-5)", NUMBER),
            column("impact", "Impact level (1-5)", "Tingkat dampak (1-5)", NUMBER),
            column("cost", "Money impact (optional)", "Dampak uang (opsional)", NUMBER, required=False),
        ],
        order=55,
        keywords=("risk", "risiko", "emv", "heat map", "matriks"),
    )
)


register(
    module_form(
        key=f"{PM}.compare_projects",
        module=PM,
        target="project_control.compare_projects",
        title=text("Project selection: NPV, IRR and payback", "Pemilihan proyek: NPV, IRR dan pengembalian"),
        summary=text(
            "One column of yearly cash flows per project, starting with year 0 (the investment, negative).",
            "Satu kolom arus kas tahunan per proyek, mulai tahun 0 (investasi, negatif).",
        ),
        fields=[
            number(
                "rate",
                "Discount rate (0.1 = 10%)",
                "Tingkat diskonto (0,1 = 10%)",
                0.1,
                minimum=-0.5,
                maximum=5,
            )
        ],
        order=80,
        keywords=("npv", "irr", "payback", "investasi", "kelayakan"),
    )
)

register(
    module_form(
        key=f"{PM}.cost_estimate",
        module=PM,
        target="project_control.cost_estimate",
        title=text("Parametric cost estimate", "Perkiraan biaya parametrik"),
        summary=text(
            "Learn cost = a x size^b from past projects and estimate a new one.",
            "Pelajari biaya = a x ukuran^b dari proyek lama dan perkirakan proyek baru.",
        ),
        fields=[
            column("cost", "Final cost of each past project", "Biaya akhir tiap proyek lama", NUMBER),
            column("size", "Size driver (area, length, ...)", "Ukuran (luas, panjang, ...)", NUMBER),
            number("new_size", "Size of the new project", "Ukuran proyek baru", required=True, minimum=0),
            number("level", "Range level", "Tingkat rentang", 0.8, minimum=0.5, maximum=0.99),
        ],
        order=90,
        keywords=("cost", "biaya", "estimate", "perkiraan"),
    )
)
