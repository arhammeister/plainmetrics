"""Write one Open-in-Colab notebook per app module: notebooks/app_<module>.ipynb (English and Indonesian).

Run from the repository root:  python tools/make_app_notebooks.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = "https://colab.research.google.com/github/arhammeister/plainmetrics/blob/main/notebooks"

MODULES = [
    ("core", "Core", "Inti"),
    ("management", "Management & marketing research", "Riset manajemen & pemasaran"),
    ("econometrics", "Econometrics", "Ekonometrika"),
    ("engineering", "Engineering & quality", "Teknik & mutu"),
    ("civil", "Civil & environmental engineering", "Teknik sipil & lingkungan"),
    ("electrical", "Electrical & signals", "Teknik elektro & sinyal"),
    ("mechanical", "Mechanical & materials", "Teknik mesin & material"),
    ("petroleum_mining", "Petroleum & mining", "Perminyakan & pertambangan"),
    ("aerospace", "Aerospace & space", "Dirgantara & antariksa"),
    ("geology", "Geology", "Geologi"),
    ("geophysics", "Geophysics", "Geofisika"),
    ("chemistry", "Chemistry & lab", "Kimia & laboratorium"),
    ("logistics", "Logistics & supply chain", "Logistik & rantai pasok"),
    ("operations", "Operations management", "Manajemen operasi"),
    ("project_management", "Project management", "Manajemen proyek"),
    ("actuarial", "Actuarial & insurance", "Aktuaria & asuransi"),
]


def lines(text: str) -> list[str]:
    parts = text.split("\n")
    return [p + "\n" for p in parts[:-1]] + [parts[-1]]


def notebook(key: str, en: str, idn: str) -> dict[str, object]:
    extra = "gui" if key == "core" else key
    call = "pm.gui()" if key == "core" else f'pm.gui(modules=["{key}"])'
    intro = (
        f"# plainmetrics app: {en} / Aplikasi plainmetrics: {idn}\n\n"
        f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({BASE}/app_{key}.ipynb)\n\n"
        "**English.** No coding needed. Press ▶ on the cell below (or Shift + Enter). The app appears: choose the "
        "language, upload your file (or use the practice data), pick a method from the menu, fill in the boxes and "
        "press **Run**. Download a Word report of the result. Other modules can be switched on at the top.\n\n"
        "**Bahasa Indonesia.** Tidak perlu menulis kode. Tekan ▶ pada sel di bawah (atau Shift + Enter). Aplikasi "
        "muncul: pilih bahasa, unggah file Anda (atau pakai data latihan), pilih metode dari menu, isi kotaknya lalu "
        "tekan **Jalankan**. Unduh laporan Word hasilnya. Modul lain bisa diaktifkan di bagian atas."
    )
    code = (
        f'%pip install -q "plainmetrics[{extra}]==0.5.0"\n'
        "import warnings\n\n"
        "import plainmetrics as pm\n\n"
        'warnings.filterwarnings("ignore")  # hide technical warnings / sembunyikan peringatan teknis\n'
        f"{call}"
    )
    after = (
        "**Machine logs / Log mesin:** upload the log and choose *A machine log or export* / unggah log dan pilih "
        "*Log mesin atau ekspor*.\n\n"
        "**Feedback / Masukan:** use the *Kirim masukan / Send feedback* button under the app.\n\n"
        "Guide / Panduan: https://github.com/arhammeister/plainmetrics/blob/main/docs/tutorials/no-code-app.md"
    )
    return {
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": lines(intro)},
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": lines(code),
            },
            {"cell_type": "markdown", "metadata": {}, "source": lines(after)},
        ],
        "metadata": {
            "colab": {"provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }


if __name__ == "__main__":
    for key, en, idn in MODULES:
        path = ROOT / "notebooks" / f"app_{key}.ipynb"
        path.write_text(
            json.dumps(notebook(key, en, idn), indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
        )
