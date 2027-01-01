# How to turn machine logs and messy exports into neat tables

*Added in 0.5.0.* Recipes for `pm.read_log` and friends. Every sample log named here is **synthetic**
(made up for practice) and ships with plainmetrics in `plainmetrics/data/logs/`. Try your own logs
too, and tell us what did not read well.

## Read a log and check what was read

```python
import plainmetrics as pm

log = pm.read_log("machine3.csv")  # prints "What I read": columns, time range, problems
log.confirm()  # say it is right; analyses wait for this
print(log.summary())  # downtime, event codes, trends, what to do next
log.save_word("machine3_report.docx")  # one-page Word report (English, Indonesian or both)
```

The sample logs: `packing_line_plc.csv` (PLC export with lines above the header, semicolons,
decimal commas), `boiler_sensors.jsonl` (JSON lines, Unix seconds, two sensors),
`compressor_controller.log` (`key=value` lines with a time zone), `cnc_mill.txt` (spaces, separate
date and time columns), `messy_kiln.csv` (broken line, duplicate, gap, impossible values on purpose)
and `whatsapp_operators.txt` (operators typing readings in a WhatsApp group).

```python
from importlib import resources

path = resources.files("plainmetrics") / "data/logs/messy_kiln.csv"
print(pm.read_log(path).check())
```

## Fix what was read wrong

Give any setting for one read:

```python
pm.read_log("m.csv", delimiter=";", skip_rows=3)  # separator, lines above the header
pm.read_log("m.csv", time=["date", "time"], day_first=False)  # time columns, 03/04 = March 4
pm.read_log("m.csv", time_format="%d.%m.%Y %H:%M:%S")  # an exact time format
pm.read_log("m.csv", timezone="Asia/Jakarta")  # the clock's time zone (WIB)
pm.read_log("m.csv", status="alarm_code", source="line")  # status and machine columns
pm.read_log("m.csv", limits={"temp_c": [0, 150]})  # flag impossible readings
pm.read_log("m.txt", format="fixed", widths=[10, 8, 8])  # fixed-width text
```

## Save the settings once per machine (a recipe)

```python
log.save_recipe("machine3_recipe.json")  # or .yaml with PyYAML
next_week = pm.read_log("machine3_week2.csv", recipe="machine3_recipe.json")
```

## Downtime, MTBF, MTTR and availability

```python
print(log.downtime())  # stopped = STOP, FAULT, ALARM, OFF, MATI, RUSAK ... by default
log.downtime(stop=["E01", "E02"])  # or name the stop codes
log.downtime().periods  # each running and stopped period, for a Weibull fit
```

## Event codes, trends, queue and repair times

```python
log.events()  # codes by count with cumulative % (Pareto order)
log.trends()  # Mann-Kendall trend and odd values per reading
log.durations(start="E01", end="RUN")  # minutes from each E01 to the next RUN
log.tidy  # long form: time, source, variable, value, unit, status
```

## WhatsApp chats and Google Forms

```python
chat = pm.read_whatsapp("WhatsApp Chat with Line 3.zip")  # time, sender, message
readings = pm.whatsapp_readings(chat)  # "suhu: 75 C" -> tidy readings
answers = pm.read_google_form("responses.csv")  # questions kept in answers.attrs["questions"]
```

## Tables inside a PDF

```bash
pip install "plainmetrics[logs]"        # pdfplumber and PyYAML
```

```python
log = pm.read_log("monthly_report.pdf")
```

Scanned pages and handwriting (pictures) cannot be read yet; that is planned for 0.6.0.
