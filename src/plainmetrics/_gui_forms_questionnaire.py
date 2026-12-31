"""Forms for the no-code app: plan a questionnaire and read its answers (part a, added in 0.5.0).

Both forms only call the tested functions :func:`plainmetrics.questionnaire` and
:func:`plainmetrics.read_questionnaire`; nothing a student types is run as code.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from ._gui_parts import choice, flag, integer
from ._gui_registry import Field, Form, register, text
from .questionnaire import TECHNIQUES

M = "management"

_TECHNIQUE_OPTIONS = [(key, en, idn) for key, (en, idn) in TECHNIQUES.items()]


def _plan(data: pd.DataFrame | None, values: dict[str, Any]) -> Any:
    from .questionnaire import questionnaire

    target = values.get("target") or None
    return questionnaire(
        values["technique"],
        values["constructs"],
        target=target,
        items=int(values.get("items") or 4),
        scale_points=int(values.get("scale_points") or 5),
        reverse=bool(values.get("reverse")),
    )


def _plan_code(values: dict[str, Any]) -> str:
    extra = ""
    if values.get("target"):
        extra += f", target={values['target']!r}"
    if values.get("items") not in (None, 4):
        extra += f", items={int(values['items'])}"
    if values.get("scale_points") not in (None, 5):
        extra += f", scale_points={int(values['scale_points'])}"
    if values.get("reverse"):
        extra += ", reverse=True"
    return (
        f"plan = pm.questionnaire({values['technique']!r}, {values['constructs']!r}{extra})\n"
        "print(plan)\n"
        'plan.save_word("questionnaire.docx")\n'
        'plan.save_sheet("questionnaire.xlsx")'
    )


register(
    Form(
        key="management.questionnaire",
        module=M,
        title=text("Plan a questionnaire", "Rancang kuesioner"),
        summary=text(
            "Scale, sample statements, sample size and coding for your method (no file needed).",
            "Skala, contoh pernyataan, ukuran sampel dan pengodean untuk metode Anda (tanpa file).",
        ),
        fields=(
            choice("technique", "Method", "Metode", _TECHNIQUE_OPTIONS),
            Field(
                "constructs",
                "text",
                text(
                    "Constructs, separated by commas (outcome last)",
                    "Konstruk, pisahkan dengan koma (hasil di akhir)",
                ),
                help=text(
                    "For example: service quality, price, satisfaction, loyalty",
                    "Misalnya: kualitas layanan, harga, kepuasan, loyalitas",
                ),
            ),
            Field(
                "target",
                "text",
                text("What respondents rate (optional)", "Yang dinilai responden (opsional)"),
                help=text("For example: this coffee shop", "Misalnya: kedai kopi ini"),
                required=False,
            ),
            integer(
                "items",
                "Statements per construct (3 to 5)",
                "Pernyataan per konstruk (3 sampai 5)",
                4,
                minimum=3,
                maximum=5,
            ),
            choice(
                "scale_points",
                "Answer scale",
                "Skala jawaban",
                [
                    (5, "5 points", "5 poin"),
                    (7, "7 points", "7 poin"),
                    (4, "4 points", "4 poin"),
                    (6, "6 points", "6 poin"),
                ],
            ),
            flag(
                "reverse",
                "Add one reverse-worded statement per construct",
                "Tambah satu pernyataan terbalik per konstruk",
            ),
        ),
        run=_plan,
        code=_plan_code,
        needs_data=False,
        order=5,
        keywords=("kuesioner", "questionnaire", "angket", "skala", "likert", "ukuran sampel", "sample size"),
    )
)


def _read(data: pd.DataFrame | None, values: dict[str, Any]) -> Any:
    from .questionnaire_read import read_questionnaire

    if data is None:  # pragma: no cover - the app checks needs_data first
        raise ValueError(str(text("Load your data first.", "Muat data Anda dulu.")))
    return read_questionnaire(data)


register(
    Form(
        key="management.read_questionnaire",
        module=M,
        title=text("Read my questionnaire answers", "Baca jawaban kuesioner"),
        summary=text(
            "What each question is, the constructs, and the methods that fit, with the code.",
            "Jenis setiap pertanyaan, konstruknya, dan metode yang cocok, beserta kodenya.",
        ),
        fields=(),
        run=_read,
        code=lambda values: "reading = pm.read_questionnaire(data)\nprint(reading)\ndata = reading.scores()",
        order=6,
        keywords=("kuesioner", "google forms", "jawaban", "answers", "survey", "survei"),
    )
)
