"""Log and export converters (pm.read_log and friends), added in 0.5.0.

Every sample log here and in src/plainmetrics/data/logs/ is SYNTHETIC (made up for testing).
"""

from __future__ import annotations

import io
import json
import zipfile
from importlib import resources

import numpy as np
import pandas as pd
import pytest

import plainmetrics as pm
from plainmetrics import logs as L
from plainmetrics.logs import LogProblem, Recipe


@pytest.fixture(autouse=True)
def _english():
    pm.language("en")
    yield
    pm.language("en")


def sample(name: str) -> str:
    return str(resources.files("plainmetrics").joinpath("data/logs").joinpath(name))


def read(text: str, name: str = "log.csv", **kw):
    return pm.read_log(text.encode("utf-8"), name=name, show=False, **kw)


# ---------------------------------------------------------------------------------------------------
# The shipped synthetic sample logs
# ---------------------------------------------------------------------------------------------------


def test_packing_line_plc_export():
    log = pm.read_log(sample("packing_line_plc.csv"), show=False)
    assert log.format == "delimited" and log.recipe.delimiter == ";"
    assert list(log.table.columns) == ["time", "source", "status", "speed", "temperature", "pressure"]
    assert log.units == {"speed": "pcs/min", "temperature": "°C", "pressure": "bar"}
    assert log.table["time"].iloc[0] == pd.Timestamp("2027-01-04 06:00")
    assert log.table["temperature"].iloc[0] == pytest.approx(73.57)  # decimal comma
    assert log.meta["Machine"] == "Packing line 2"
    check = log.check()
    assert check.ok and len(log.table) == 480
    text = str(check)
    assert "Packing line" in text and "log.confirm()" in text


def test_jsonl_with_unix_seconds_and_two_sensors():
    log = pm.read_log(sample("boiler_sensors.jsonl"), show=False)
    assert log.format == "jsonl" and log.recipe.epoch == "s"
    assert set(log.table["source"]) == {"B1", "B2"}
    assert str(log.table["time"].dt.tz) == "UTC"
    assert log.check().ok


def test_key_value_log_with_time_zone():
    log = pm.read_log(sample("compressor_controller.log"), show=False)
    assert log.format == "keyvalue"
    assert log.numbers == ["current_a", "outlet_c"]
    assert log.table["time"].iloc[0] == pd.Timestamp("2027-01-05 08:00:00+07:00")
    assert log.check().ok
    log.confirm()
    down = log.downtime()
    assert down.stop_states == ["OFF"]


def test_whitespace_log_with_separate_date_and_time():
    log = pm.read_log(sample("cnc_mill.txt"), show=False)
    assert log.format == "whitespace"
    assert log.recipe.time == ["date", "time"]
    assert log.table["time"].iloc[1] == pd.Timestamp("2027-01-06 07:00:30")
    assert "status" in log.table.columns


def test_messy_log_flags_every_problem():
    log = pm.read_log(sample("messy_kiln.csv"), show=False)
    findings = " ".join(f.en for f in log.check().findings)
    assert "did not fit the columns" in findings
    assert "hold text instead of a number" in findings
    assert "exact copies" in findings
    assert "gap(s)" in findings and "03:00:00" in findings
    assert "outside the possible range -273.15" in findings
    assert "outside the possible range 0 .. 100" in findings
    assert log.check().bad_examples[0][1] == "power failure,,"
    assert not log.check().ok


def test_whatsapp_chat_and_readings():
    chat = pm.read_whatsapp(sample("whatsapp_operators.txt"))
    assert list(chat.columns) == ["time", "sender", "message"]
    assert chat["time"].iloc[1] == pd.Timestamp("2027-01-04 07:05")
    assert "sudah normal lagi" in chat["message"].iloc[14]  # a message over two lines
    readings = pm.whatsapp_readings(chat)
    assert set(readings["variable"]) == {"suhu", "tekanan"}
    assert set(readings["unit"]) == {"C", "bar"}
    assert len(readings) == 80


# ---------------------------------------------------------------------------------------------------
# Formats and detection
# ---------------------------------------------------------------------------------------------------


def test_docstring_example_and_units():
    log = read(
        "time,machine,status,temp [C]\n2027-01-01 08:00,M1,RUN,70.1\n2027-01-01 08:05,M1,STOP,71.0\n",
        "m1.csv",
    )
    assert list(log.table.columns) == ["time", "source", "status", "temp"]
    assert log.units == {"temp": "C"}


def test_no_header_and_us_dates():
    log = read("01/13/2027 08:00,5.1\n01/14/2027 08:00,5.3\n01/15/2027 08:00,5.2\n")
    assert log.recipe.header is False and log.recipe.day_first is False
    assert log.table["time"].iloc[0] == pd.Timestamp("2027-01-13 08:00")
    assert "no header row" in " ".join(n.en for n in log.notes)


def test_ambiguous_dates_get_a_note_and_can_be_overridden():
    text = "date,value\n03/04/2027,1\n04/04/2027,2\n05/04/2027,3\n"
    log = read(text)
    assert log.table["time"].iloc[0] == pd.Timestamp("2027-04-03")
    assert "day/month" in " ".join(n.en for n in log.notes)
    log = read(text, day_first=False)
    assert log.table["time"].iloc[0] == pd.Timestamp("2027-03-04")


def test_explicit_time_format_and_timezone():
    log = read(
        "waktu;nilai\n2027.01.01-08.00;1\n2027.01.01-09.00;2\n",
        time=["waktu"],
        time_format="%Y.%m.%d-%H.%M",
        timezone="Asia/Jakarta",
    )
    assert str(log.table["time"].iloc[0]) == "2027-01-01 08:00:00+07:00"
    with pytest.raises(LogProblem, match="Asia/Jakarta"):
        read("time,v\n2027-01-01 08:00,1\n2027-01-01 09:00,2\n", timezone="Mars/Olympus")
    with pytest.raises(LogProblem, match="not in the log"):
        read("time,v\n2027-01-01 08:00,1\n", time=["clock"])


def test_mixed_offsets_become_utc():
    log = read("time,v\n2027-01-01T08:00:00+07:00,1\n2027-01-01T02:00:00+01:00,2\n")
    assert str(log.table["time"].dt.tz) == "UTC"
    assert log.table["time"].iloc[0] == log.table["time"].iloc[1]


def test_millisecond_epoch():
    log = read("timestamp,v\n1798761600000,1\n1798761660000,2\n")
    assert log.recipe.epoch == "ms"
    assert log.table["time"].iloc[1] - log.table["time"].iloc[0] == pd.Timedelta(minutes=1)


def test_tab_and_pipe_separators():
    assert read("a\tb\n1\t2\n3\t4\n", "x.tsv").recipe.delimiter == "\t"
    assert read("a|b\n1|2\n3|4\n", "x.txt").recipe.delimiter == "|"


def test_fixed_width_with_widths_and_inferred():
    text = "ID  TEMP  \nA1  20.5  \nA2  21.0  \n"
    log = read(text, "f.txt", format="fixed", widths=[4, 6])
    assert list(log.table.columns) == ["id", "temp"] and log.table["temp"].iloc[1] == 21.0
    log = read(text, "f.txt", format="fixed")
    assert log.format == "fixed"


def test_json_array_and_nested_records():
    payload = {
        "device": "X",
        "records": [{"time": "2027-01-01 08:00", "r": {"v": 1}}, {"time": "2027-01-01 08:01", "r": {"v": 2}}],
    }
    log = read(json.dumps(payload), "x.json")
    assert log.format == "json" and "r_v" in log.numbers
    with pytest.raises(LogProblem, match="no list of readings"):
        read(json.dumps({"a": 1}), "x.json")


def test_json_lines_with_a_broken_line_and_too_deep():
    log = read(
        '{"time": "2027-01-01 08:00", "v": 1}\nnot json\n{"time": "2027-01-01 08:01", "v": 2}\n', "x.jsonl"
    )
    assert len(log.bad_lines) == 1
    with pytest.raises(LogProblem, match="JSON lines"):
        read("not json\nalso not\n", "x.jsonl", format="jsonl")
    deep = "[" * 60 + "]" * 60
    with pytest.raises(LogProblem, match="nested too deeply"):
        read(deep, "x.json")


def test_excel_log_with_lines_above_the_header(tmp_path):
    pytest.importorskip("openpyxl")
    path = tmp_path / "plc.xlsx"
    with pd.ExcelWriter(path) as book:
        pd.DataFrame([["Exported by PLC"], [None]]).to_excel(book, index=False, header=False, startrow=0)
        pd.DataFrame({"Time": ["2027-01-01 08:00", "2027-01-01 08:01"], "Speed [rpm]": [100, 101]}).to_excel(
            book, index=False, startrow=3
        )
    log = pm.read_log(path, show=False)
    assert log.format == "excel" and log.units == {"speed": "rpm"}
    assert log.table["speed"].tolist() == [100.0, 101.0]
    with pytest.raises(LogProblem, match="sheet"):
        pm.read_log(path, show=False, sheet="nope")


def test_broken_excel_and_zip(tmp_path):
    bad = tmp_path / "bad.xlsx"
    bad.write_bytes(b"not a zip")
    with pytest.raises(LogProblem, match="zip or Excel"):
        pm.read_log(bad, show=False)


def test_zip_with_a_whatsapp_chat_and_zip_bomb(tmp_path):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("_chat.txt", "[31/12/26, 21:15:03] Budi: suhu: 70 C\n[31/12/26, 21:16:03] Ani: ok\n")
        archive.writestr("photo.jpg", b"\xff\xd8")
    log = pm.read_log(buffer.getvalue(), name="chat.zip", show=False)
    assert log.format == "whatsapp" and len(log.table) == 2
    bomb = io.BytesIO()
    with zipfile.ZipFile(bomb, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("big.csv", "0" * 5_000_000)
    with pytest.raises(LogProblem, match="harmful"):
        pm.read_log(bomb.getvalue(), name="big.zip", show=False)
    empty = io.BytesIO()
    with zipfile.ZipFile(empty, "w") as archive:
        archive.writestr("photo.jpg", b"\xff\xd8")
    with pytest.raises(LogProblem, match="no text or CSV"):
        pm.read_log(empty.getvalue(), name="p.zip", show=False)


def test_zip_with_too_many_members(monkeypatch):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for i in range(4):
            archive.writestr(f"f{i}.txt", "a")
    monkeypatch.setattr(L, "MAX_ZIP_MEMBERS", 2)
    with pytest.raises(LogProblem, match="more than 2 files"):
        pm.read_log(buffer.getvalue(), name="many.zip", show=False)


def _pdf_with_table() -> bytes:
    """A tiny hand-written PDF holding a ruled 3x2 table (no PDF library needed)."""
    lines = "".join(f"50 {700 - 20 * i} m 250 {700 - 20 * i} l S " for i in range(4))
    lines += "".join(f"{x} 700 m {x} 640 l S " for x in (50, 150, 250))
    cells = [("time", "temp"), ("2027-01-01 08:00", "70.5"), ("2027-01-01 08:05", "71.0")]
    text = "".join(
        f"BT /F1 9 Tf {55 + 100 * c} {686 - 20 * r} Td ({value}) Tj ET "
        for r, row in enumerate(cells)
        for c, value in enumerate(row)
    )
    stream = (lines + text).encode("latin-1")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


def test_pdf_table():
    pytest.importorskip("pdfplumber")
    log = pm.read_log(_pdf_with_table(), name="report.pdf", show=False)
    assert log.format == "pdf"
    assert log.table["temp"].tolist() == [70.5, 71.0]
    with pytest.raises(LogProblem, match="could not be read as a PDF"):
        pm.read_log(b"%PDF-1.4 garbage", name="bad.pdf", show=False)


def test_pdf_needs_pdfplumber(monkeypatch):
    import builtins

    real = builtins.__import__

    def fake(name, *args, **kwargs):
        if name == "pdfplumber":
            raise ImportError("missing")
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake)
    with pytest.raises(LogProblem, match="pdfplumber"):
        pm.read_log(b"%PDF", name="x.pdf", show=False)


def test_utf16_and_cp1252_text():
    text = "time,v\n2027-01-01 08:00,1\n2027-01-01 08:01,2\n"
    log = pm.read_log(text.encode("utf-16"), name="u.csv", show=False)
    assert len(log.table) == 2
    log = pm.read_log(
        "time,suhu °\n2027-01-01 08:00,1\n2027-01-01 08:01,2\n".encode("cp1252"), name="c.csv", show=False
    )
    assert len(log.table) == 2


def test_status_codes_written_as_numbers():
    log = read(
        "time,machine,alarm_code,v\n2027-01-01 08:00,M1,0,1\n2027-01-01 08:01,M1,12,2\n2027-01-01 08:02,M1,0,3\n"
    )
    assert log.table["status"].tolist() == ["0", "12", "0"]
    assert log.numbers == ["v"]


def test_dataframe_source_keeps_units():
    first = pm.read_log(sample("packing_line_plc.csv"), show=False)
    again = pm.read_log(first.table, show=False)
    assert again.units == first.units and again.name == first.name


def test_comment_setting_and_skip_rows():
    log = read("# made by PLC\n# version 2\ntime,v\n2027-01-01 08:00,1\n2027-01-01 08:01,2\n", comment="#")
    assert log.recipe.skip_rows == 0
    log = read("junk line one\ntime,v\n2027-01-01 08:00,1\n2027-01-01 08:01,2\n", skip_rows=1)
    assert len(log.table) == 2


# ---------------------------------------------------------------------------------------------------
# Safety and helpful errors
# ---------------------------------------------------------------------------------------------------


def test_no_web_addresses_and_missing_files(tmp_path):
    with pytest.raises(LogProblem, match="never web addresses"):
        pm.read_log("https://example.com/log.csv", show=False)
    with pytest.raises(LogProblem, match="not found"):
        pm.read_log(tmp_path / "missing.csv", show=False)
    with pytest.raises(LogProblem, match="not a log type"):
        pm.read_log(tmp_path / "virus.exe", show=False)
    with pytest.raises(LogProblem, match="file name in quotes"):
        pm.read_log(12345, show=False)  # type: ignore[arg-type]


def test_size_and_row_limits(tmp_path, monkeypatch):
    path = tmp_path / "big.csv"
    path.write_text("a,b\n1,2\n3,4\n")
    monkeypatch.setattr(L, "MAX_LOG_MB", 0)
    with pytest.raises(LogProblem, match="larger than"):
        pm.read_log(path, show=False)
    with pytest.raises(LogProblem, match="larger than"):
        pm.read_log(b"a,b\n1,2\n", name="x.csv", show=False)
    monkeypatch.setattr(L, "MAX_LOG_MB", 100)
    monkeypatch.setattr(L, "MAX_ROWS", 1)
    with pytest.raises(LogProblem, match="more than 1 lines"):
        pm.read_log(path, show=False)


def test_unreadable_files():
    with pytest.raises(LogProblem, match="no lines with data"):
        read("\n\n\n")
    with pytest.raises(LogProblem, match="separated"):
        read("justoneword\nanother\nthird\n", "x.txt")


def test_show_prints_the_check(capsys):
    pm.read_log(b"time,v\n2027-01-01 08:00,1\n2027-01-01 08:01,2\n", name="x.csv")
    assert "What I read" in capsys.readouterr().out


def test_check_in_indonesian():
    log = pm.read_log(sample("messy_kiln.csv"), show=False)
    pm.language("id")
    text = str(log.check())
    assert "Yang saya baca" in text and "Mohon periksa" in text


# ---------------------------------------------------------------------------------------------------
# Recipes
# ---------------------------------------------------------------------------------------------------


def test_recipe_round_trip_json_and_yaml(tmp_path):
    log = pm.read_log(sample("packing_line_plc.csv"), show=False)
    path = log.save_recipe(tmp_path / "pl2.json")
    again = pm.read_log(sample("packing_line_plc.csv"), recipe=path, show=False)
    pd.testing.assert_frame_equal(again.table, log.table)
    pytest.importorskip("yaml")
    path = log.save_recipe(tmp_path / "pl2.yaml")
    assert Recipe.load(path).delimiter == ";"
    again = pm.read_log(sample("packing_line_plc.csv"), recipe=Recipe.load(path), show=False)
    assert again.table.shape == log.table.shape


@pytest.mark.parametrize(
    "settings, words",
    [
        ({"format": "magic"}, "format"),
        ({"delimiter": ";;"}, "one character"),
        ({"epoch": "days"}, "epoch"),
        ({"decimal": "x"}, "decimal"),
        ({"skip_rows": -1}, "skip_rows"),
        ({"header": "yes"}, "header"),
        ({"sheet": 1.5}, "sheet"),
        ({"widths": [0]}, "widths"),
        ({"time": "date"}, "time"),
        ({"units": {"a": 1}}, "units"),
        ({"limits": {"a": [1]}}, "limits"),
        ({"limits": []}, "limits"),
        ({"name": 3}, "name"),
        ({"timezone": 7}, "timezone"),
        ({"colour": "red"}, "Unknown recipe setting"),
    ],
)
def test_recipe_settings_are_checked(settings, words):
    with pytest.raises(LogProblem, match=words):
        Recipe.from_dict(settings)


def test_recipe_files_are_checked(tmp_path):
    with pytest.raises(LogProblem, match=".json"):
        Recipe().save(tmp_path / "r.txt")
    with pytest.raises(LogProblem, match="does not exist"):
        Recipe().save(tmp_path / "missing" / "r.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(LogProblem, match="not a readable recipe"):
        Recipe.load(bad)
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("a: [unclosed")
    pytest.importorskip("yaml")
    with pytest.raises(LogProblem, match="not a readable recipe"):
        Recipe.load(bad_yaml)
    nasty = tmp_path / "nasty.yaml"
    nasty.write_text("!!python/object/apply:os.system ['echo hi']")
    with pytest.raises(LogProblem):
        Recipe.load(nasty)  # the safe loader refuses Python objects
    with pytest.raises(LogProblem, match="set of settings"):
        Recipe.from_dict(["a"])  # type: ignore[arg-type]


def test_yaml_needs_pyyaml(monkeypatch, tmp_path):
    import builtins

    real = builtins.__import__

    def fake(name, *args, **kwargs):
        if name == "yaml":
            raise ImportError("missing")
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake)
    with pytest.raises(LogProblem, match="PyYAML"):
        Recipe().save(tmp_path / "r.yaml")


# ---------------------------------------------------------------------------------------------------
# Log analyses
# ---------------------------------------------------------------------------------------------------

DOWN = """time,machine,status
2027-01-01 08:00,M1,RUN
2027-01-01 10:00,M1,STOP
2027-01-01 10:30,M1,RUN
2027-01-01 14:00,M1,FAULT
2027-01-01 15:00,M1,RUN
2027-01-01 16:00,M1,RUN
"""


def test_analyses_wait_for_confirmation():
    log = read(DOWN)
    with pytest.raises(LogProblem, match="log.confirm"):
        log.suggest()
    assert log.confirm() is log and log.confirmed
    assert "Confirmed" in str(log.check())


def test_downtime_by_hand():
    log = read(DOWN).confirm()
    down = log.downtime()
    row = down.table.iloc[0]
    # running: 08-10 (2 h), 10:30-14 (3.5 h), 15-16 (1 h) = 6.5 h; stopped: 0.5 h + 1 h = 1.5 h; 2 stops
    assert row.running_hours == pytest.approx(6.5)
    assert row.stopped_hours == pytest.approx(1.5)
    assert row.stops == 2
    assert row.availability == pytest.approx(6.5 / 8)
    assert row.mtbf_hours == pytest.approx(3.25) and row.mttr_hours == pytest.approx(0.75)
    # availability = MTBF / (MTBF + MTTR) (Ebeling) when stops and repairs are counted the same way
    assert row.availability == pytest.approx(row.mtbf_hours / (row.mtbf_hours + row.mttr_hours))
    assert list(down.periods["state"]) == ["running", "stopped", "running", "stopped", "running"]
    assert "Availability 81.2%" in str(down)
    pm.language("id")
    assert "Ketersediaan" in str(down)


def test_downtime_states_from_run_words_recipe_or_argument():
    text = DOWN.replace("STOP", "E01").replace("FAULT", "E02")
    log = read(text).confirm()
    assert log.downtime().stop_states == ["E01", "E02"]
    assert log.downtime(stop=["E01"]).table.iloc[0].stops == 1
    log = read(text, stop_states=["E02"]).confirm()
    assert log.downtime().stop_states == ["E02"]
    log = read(text, run_states=["RUN"]).confirm()
    assert sorted(log.downtime().stop_states) == ["E01", "E02"]
    unknown = read(text.replace("RUN", "R7")).confirm()
    with pytest.raises(LogProblem, match="stopped"):
        unknown.downtime()


def test_downtime_without_stops_and_without_columns():
    log = read("time,status\n2027-01-01 08:00,RUN\n2027-01-01 09:00,RUN\n").confirm()
    row = log.downtime().table.iloc[0]
    assert np.isnan(row.mtbf_hours) and row.availability == 1.0
    assert "MTBF -" in str(log.downtime(stop=["STOP"]))
    plain = read("time,v\n2027-01-01 08:00,1\n2027-01-01 09:00,2\n").confirm()
    for call in (plain.downtime, plain.events, lambda: plain.durations("a", "b")):
        with pytest.raises(LogProblem):
            call()


def test_events_pareto_order():
    log = read(DOWN.replace("FAULT", "STOP")).confirm()
    events = log.events()
    assert events["code"].tolist() == ["RUN", "STOP"]
    assert events["cumulative_percent"].iloc[-1] == pytest.approx(100)


def test_trends_match_mann_kendall_and_odd_values():
    rng = np.random.default_rng(1)
    values = np.arange(30) * 0.5 + rng.normal(size=30)
    values[10] = 100.0
    rows = "\n".join(f"2027-01-01 {8 + i // 60:02d}:{i % 60:02d},{v:.3f}" for i, v in enumerate(values))
    log = read("time,v\n" + rows + "\n").confirm()
    trend = log.trends().iloc[0]
    expected = pm.mann_kendall(log.table["v"].to_numpy())
    assert trend.trend == "rising" and trend.p_value == pytest.approx(expected.p_value)
    assert trend.odd_values == 1
    short = read("time,v\n2027-01-01 08:00,1\n2027-01-01 08:01,2\n").confirm()
    assert short.trends().iloc[0].trend == "too few values"


def test_durations_between_events():
    log = read(DOWN).confirm()
    times = log.durations("STOP", "RUN")
    assert times["minutes"].tolist() == [30.0]
    with pytest.raises(LogProblem, match="followed by"):
        log.durations("NOPE", "RUN")
    with pytest.raises(LogProblem, match="no column"):
        log.durations("STOP", "RUN", by="order")


def test_tidy_long_form():
    log = pm.read_log(sample("packing_line_plc.csv"), show=False)
    tidy = log.tidy
    assert list(tidy.columns) == ["time", "source", "variable", "value", "unit", "status"]
    assert len(tidy) == 3 * len(log.table)
    no_numbers = read("time,status\n2027-01-01 08:00,RUN\n2027-01-01 08:01,STOP\n")
    assert no_numbers.tidy.empty
    no_source = read("time,v\n2027-01-01 08:00,1\n2027-01-01 08:01,2\n")
    assert no_source.tidy["source"].iloc[0] == "log.csv"


def test_suggest_summary_and_word_report(tmp_path):
    pytest.importorskip("docx")
    log = pm.read_log(sample("packing_line_plc.csv"), show=False).confirm()
    advice = str(log.suggest())
    assert "log.downtime()" in advice and "log.save_recipe" in advice
    summary = log.summary()
    text = str(summary)
    assert "Downtime" in text and "Event codes" in text and "Trends" in text
    for language in ("en", "id", "both"):
        path = summary.save_word(tmp_path / f"log_{language}.docx", language=language)
        assert path.exists()
    import docx

    words = " ".join(p.text for p in docx.Document(str(tmp_path / "log_id.docx")).paragraphs)
    assert "Laporan log" in words and "Waktu henti" in words
    with pytest.raises(pm.DataProblem):
        log.save_word(tmp_path / "x.docx", language="fr")


def test_summary_with_unknown_stop_words_still_prints():
    log = read(DOWN.replace("STOP", "S9").replace("FAULT", "S8").replace("RUN", "R1")).confirm()
    assert "stopped" in str(log.summary())


def test_suggest_mentions_engineering_tools_when_present(monkeypatch):
    log = read(
        DOWN.replace("status", "status,temp")
        .replace("RUN", "RUN,1")
        .replace("STOP", "STOP,2")
        .replace("FAULT", "FAULT,3")
    ).confirm()
    monkeypatch.setattr(pm, "control_chart", lambda *a, **k: None, raising=False)
    monkeypatch.setattr(pm, "capability", lambda *a, **k: None, raising=False)
    monkeypatch.setattr(pm, "pareto", lambda *a, **k: None, raising=False)
    advice = str(log.suggest())
    assert "pm.control_chart" in advice and "pm.capability" in advice and "pm.pareto" in advice


def test_impossible_values_from_units_and_recipe():
    text = "time,pct [%],temp [K],tf [°F],speed [rpm],v\n2027-01-01 08:00,50,-1,-500,-3,5\n2027-01-01 08:01,101,300,70,10,500\n"
    log = read(text, limits={"v": [0, 100]})
    findings = " ".join(f.en for f in log.check().findings)
    for name in ("pct:", "temp:", "tf:", "speed:", "v:"):
        assert name in findings


def test_time_going_backwards_and_repeated_stamps():
    log = read("time,v\n2027-01-01 08:02,1\n2027-01-01 08:01,2\n2027-01-01 08:01,3\n")
    findings = " ".join(f.en for f in log.check().findings)
    assert "backwards" in findings and "more than once" in findings


def test_unreadable_times_get_a_note():
    log = read("time,v\n2027-99-99 08:00,1\nsoon,2\nlater,3\n", time=["time"])
    assert log.missing_times >= 2
    assert "time_format" in " ".join(n.en for n in log.notes)


# ---------------------------------------------------------------------------------------------------
# Google Forms exports
# ---------------------------------------------------------------------------------------------------


def test_google_form_export_keeps_questions(tmp_path, capsys):
    path = tmp_path / "responses.csv"
    path.write_text(
        "Timestamp,How satisfied are you? (1-5),Would you recommend us?\n"
        "2027/01/02 9:15:01 AM GMT+7,4,Yes\n2027/01/02 9:20:44 AM GMT+7,5,No\n2027/01/03 1:05:10 PM GMT+7,3,Yes\n"
    )
    table = pm.read_google_form(path)
    assert "Your data" in capsys.readouterr().out
    assert list(table.columns) == ["timestamp", "how_satisfied_are_you_1_5", "would_you_recommend_us"]
    assert table["timestamp"].iloc[2] == pd.Timestamp("2027-01-03 13:05:10")
    assert table.attrs["questions"]["how_satisfied_are_you_1_5"] == "How satisfied are you? (1-5)"
    assert table.attrs["questions"]["timestamp"] == "Timestamp"


def test_google_form_in_indonesian_and_plain_sheet():
    frame = pd.DataFrame({"Stempel waktu": ["02/01/2027 09.15.01", "13/01/2027 10.00.00"], "Nilai": [4, 5]})
    table = pm.read_google_form(frame, show=False)
    assert table["timestamp"].iloc[1] == pd.Timestamp("2027-01-13 10:00:00")
    plain = pm.read_google_form(pd.DataFrame({"Name": ["a", "b"], "Score": [1, 2]}), show=False)
    assert "timestamp" not in plain.columns


def test_looks_like_log():
    assert L.looks_like_log("x.log") and L.looks_like_log("x.PDF")
    assert not L.looks_like_log("x.csv")
