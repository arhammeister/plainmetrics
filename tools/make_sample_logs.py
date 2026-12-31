"""Write the SYNTHETIC sample logs shipped in src/plainmetrics/data/logs/ (made up, not real machines).

Run from the repository root:  python tools/make_sample_logs.py
The output is deterministic (fixed random seed), so the files only change when this script does.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent.parent / "src" / "plainmetrics" / "data" / "logs"
NOTE = "SYNTHETIC sample log made by plainmetrics for practice; not a real machine."
rng = np.random.default_rng(20270101)


def packing_line() -> None:
    """PLC export: preamble lines, semicolons, decimal commas, day-first dates, status codes."""
    lines = [f"# {NOTE}", "Machine: Packing line 2", "Exported by: PLC-7 v3.1", ""]
    lines.append("Datum;Machine;Status;Speed [pcs/min];Temperature [°C];Pressure [bar]")
    t = datetime(2027, 1, 4, 6, 0)
    status = "RUN"
    for i in range(480):
        if status == "RUN" and rng.random() < 0.03:
            status = str(rng.choice(["E01", "E01", "E01", "E02", "E07"]))
        elif status != "RUN" and rng.random() < 0.35:
            status = "RUN"
        speed = 0.0 if status != "RUN" else 118 + rng.normal(0, 3)
        temp = 72 + rng.normal(0, 1.2) + 0.004 * i  # a slow upward drift
        pressure = 3.1 + rng.normal(0, 0.05)
        numbers = ";".join(f"{v:.{d}f}".replace(".", ",") for v, d in ((speed, 1), (temp, 2), (pressure, 3)))
        lines.append(f"{t:%d/%m/%Y %H:%M};PL2;{status};{numbers}")
        t += timedelta(minutes=2)
    (OUT / "packing_line_plc.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


def boiler_jsonl() -> None:
    """Sensor gateway: JSON lines with Unix seconds and two sensors."""
    start = int(datetime(2027, 1, 4, 0, 0).timestamp())
    rows: list[str] = []  # JSON lines cannot hold a comment; README.txt says these files are synthetic
    for i in range(288):
        for sensor in ("B1", "B2"):
            rows.append(
                json.dumps(
                    {
                        "ts": start + 300 * i,
                        "device": sensor,
                        "steam_bar": round(10 + rng.normal(0, 0.3) + (0.5 if sensor == "B2" else 0), 3),
                        "water_level_pct": round(float(np.clip(62 + rng.normal(0, 4), 0, 100)), 1),
                    }
                )
            )
    (OUT / "boiler_sensors.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")


def compressor_kv() -> None:
    """Controller text log: a time stamp then key=value pairs."""
    lines = [f"# {NOTE}"]
    t = datetime(2027, 1, 5, 8, 0, 0)
    state = "ON"
    for _ in range(300):
        if rng.random() < 0.04:
            state = "OFF" if state == "ON" else "ON"
        current = 0.0 if state == "OFF" else 41 + rng.normal(0, 1.5)
        lines.append(
            f"{t:%Y-%m-%dT%H:%M:%S}+07:00 unit=CMP-1 state={state} current_a={current:.1f} outlet_c={88 + rng.normal(0, 2):.1f}"
        )
        t += timedelta(minutes=1)
    (OUT / "compressor_controller.log").write_text("\n".join(lines) + "\n", encoding="utf-8")


def cnc_whitespace() -> None:
    """CNC export: space-separated, a date column and a time column."""
    lines = [f"# {NOTE}", "date       time      spindle_rpm  load_pct  alarm"]
    t = datetime(2027, 1, 6, 7, 0, 0)
    for i in range(240):
        alarm = "A12" if i in (50, 51, 130) else ("A30" if i == 200 else "NONE")
        lines.append(
            f"{t:%Y-%m-%d} {t:%H:%M:%S} {9000 + rng.normal(0, 60):11.0f} {55 + rng.normal(0, 6):9.1f}  {alarm}"
        )
        t += timedelta(seconds=30)
    (OUT / "cnc_mill.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def messy_kiln() -> None:
    """A messy log on purpose: a broken line, a duplicate, a gap, impossible values, text in a number column."""
    lines = [f"# {NOTE}", "timestamp,kiln,status,temp_c [°C],humidity [%]"]
    t = datetime(2027, 1, 7, 0, 0)
    for i in range(120):
        temp = f"{850 + rng.normal(0, 10):.1f}"
        hum = f"{8 + rng.normal(0, 1):.1f}"
        status = "RUN" if not 40 <= i < 46 else "FAULT"
        if i == 15:
            temp = "ERR"
        if i == 30:
            hum = "140"  # impossible: more than 100 %
        if i == 31:
            temp = "-300"  # impossible: below absolute zero
        lines.append(f"{t:%Y-%m-%d %H:%M:%S},K1,{status},{temp},{hum}")
        if i == 20:
            lines.append(lines[-1])  # saved twice
        if i == 60:
            lines.append("power failure,,")  # a broken line
        t += timedelta(minutes=5) if i != 80 else timedelta(hours=3)  # a 3-hour gap
    (OUT / "messy_kiln.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


def whatsapp() -> None:
    """A WhatsApp group of operators typing readings (Android, Bahasa Indonesia style times)."""
    lines = [
        "04/01/27 06.58 - Pesan dan panggilan terenkripsi secara end-to-end.",
        f"04/01/27 07.00 - Budi (shift pagi): {NOTE}",
    ]
    t = datetime(2027, 1, 4, 7, 5)
    for i in range(40):
        who = "Budi (shift pagi)" if t.hour < 14 else "Sari (shift siang)"
        lines.append(
            f"{t:%d/%m/%y %H.%M} - {who}: Mesin 3 suhu: {74 + rng.normal(0, 1.5):.1f} C, tekanan = {3 + rng.normal(0, 0.1):.2f} bar".replace(
                ".", ",", 0
            )
        )
        if i == 12:
            lines.append(f"{t:%d/%m/%y %H.%M} - {who}: mesin sempat berhenti 10 menit,")
            lines.append("sudah normal lagi")
        t += timedelta(minutes=30)
    (OUT / "whatsapp_operators.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    packing_line()
    boiler_jsonl()
    compressor_kv()
    cnc_whitespace()
    messy_kiln()
    whatsapp()
    (OUT / "README.txt").write_text(
        "All files in this folder are SYNTHETIC sample logs made up by tools/make_sample_logs.py for practice.\n"
        "They are not from real machines. Try pm.read_log on your own logs too.\n",
        encoding="utf-8",
    )
