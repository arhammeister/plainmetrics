# How to add a form to the no-code app

*Added in 0.5.0.* For contributors: how a method gets a screen in `pm.gui()`.

## The idea

`pm.gui(modules=[...])` builds every screen from small descriptions called **forms**. A form never does
statistics itself: it names one tested `pm.*` function (or a short `run` function that calls tested
functions). One technique = one function; a field module reuses it with its own form (own title, words,
defaults), so overlap costs nothing (user's 02:34 rule).

## What you do (3 steps)

1. Make ONE new file `src/plainmetrics/_gui_forms_<your_part>.py` (e.g. `_gui_forms_engineering.py`,
   `_gui_forms_pm.py`, `_gui_forms_geo.py`, `_gui_forms_actuarial.py`, `_gui_forms_questionnaire.py`).
   The app imports every `_gui_forms_*.py` by itself (`pkgutil`), so you edit NO shared file.
2. In it, call `register(...)` once per method. Most methods are one call -> use `call_form`.
3. Add a test `tests/test_gui_forms_<your_part>.py` that runs each form with `run_form` on small data
   (pattern below). The widget code is tested separately; you only test that your forms run.


## Module keys (use exactly these)

core, management, econometrics, engineering (Engineering & quality), civil (Civil & environmental),
electrical (Electrical & signals), mechanical (Mechanical & materials), petroleum_mining, aerospace
(Aerospace & space), geology, geophysics, chemistry (Chemistry & lab), logistics, operations
(Operations management incl. MCDM), project_management, actuarial.

A method can appear in several modules: register one form per module with keys like
`"engineering.weibull"` and `"mechanical.weibull"`, both calling `weibull`. Do not register the same key twice.

## Example

```python
"""Forms for the no-code app: Engineering & quality (part h)."""

from ._gui_registry import Field, call_form, register, text

register(
    call_form(
        key="engineering.capability",  # "<module>.<method>", unique
        module="engineering",
        function="capability",  # name in the plainmetrics namespace (pm.capability)
        title=text("Process capability (Cp, Cpk)", "Kapabilitas proses (Cp, Cpk)"),
        summary=text(
            "Can the process stay inside its limits?", "Apakah proses tetap di dalam batas spesifikasi?"
        ),
        fields=[
            Field(
                "data", "column", text("Measurements", "Hasil ukur"), accepts=("number",), send_as="series"
            ),
            Field("lsl", "number", text("Lower limit (LSL)", "Batas bawah (LSL)"), required=False),
            Field("usl", "number", text("Upper limit (USL)", "Batas atas (USL)"), required=False),
        ],
        data_arg=None,  # pm.capability(...) gets no data= argument; the column goes in as 'data'
        order=20,  # smaller = shown earlier (most used first)
        keywords=("cpk", "kapabilitas", "six sigma"),
    )
)
```

The code shown to students is generated: `pm.capability(data=data['diameter'], lsl=9.9, usl=10.1)`.

## Field kinds

`Field(name, kind, label, help=text("",""), required=True, default=None, choices=(), accepts=(), send_as="name", minimum=None, maximum=None)`

| kind | box | value passed |
|---|---|---|
| column | dropdown of columns | name (default), or `data[col]` with `send_as="series"` |
| columns | multi-select | list of names, or `data[[...]]` with `send_as="frame"` |
| number / integer | number box | float / int (checked, `minimum`/`maximum`) |
| text | one line | str |
| textarea | several lines (SEM model, small matrix, triangle) | str: parse it in your function or a `run` |
| choice | dropdown | one of `choices=((value, text(en,id)), ...)` |
| flag | tick box | bool |

`accepts` limits column boxes to kinds from `pm.check_data`: "number", "yes_no", "text", "date", "id".
`name` must be the function's keyword argument name. Optional boxes left empty (or at their default) are
not passed and not shown in the code. A column can only play one role per form (checked for you).
`data_arg="data"` (default) passes the loaded table as `data=data`; `data_arg=None` for functions without it.
`fixed={"chart": "xbar_r"}` always passes fixed keyword arguments.
No data at all (typed numbers only, e.g. EOQ, AHP matrix, PERT table)? Use `data_arg=None` and no
column boxes: the form then runs without an uploaded file.

## Forms that need more than one call

Build a `Form` yourself:

```python
from ._gui_registry import Field, Form, register, text


def _run(data, values):  # values are already checked and typed
    import plainmetrics as pm

    activities = pm.parse_activities(values["table"])  # your tested parser
    return pm.cpm(activities)


register(
    Form(
        key="project_management.cpm",
        module="project_management",
        title=text("Critical path (CPM)", "Jalur kritis (CPM)"),
        summary=text("Which tasks decide the finish date?", "Tugas mana yang menentukan tanggal selesai?"),
        fields=(
            Field("table", "textarea", text("Tasks: name, days, comes after", "Tugas: nama, hari, setelah")),
        ),
        run=_run,
        code=lambda v: f"pm.cpm(pm.parse_activities({v['table']!r}))",
        needs_data=False,
        order=10,
        plot=lambda result: result.plot(),  # optional: result -> matplotlib Figure (shown under the text)
    )
)
```

`run(data, values)` must only call tested plainmetrics functions; never `eval`/`exec` text a student typed.
Raise `ValueError` (or plainmetrics' `DataProblem`) with a plain EN/ID message for bad input: the app shows
the message text instead of crashing. The result is shown with `print(result)` and can be saved as a Word
report through `pm.word_report(result, ...)`, so a `MethodReport`/`Result`/`Report` works out of the box.

## Test pattern

```python
import pandas as pd
from plainmetrics._gui_registry import form, run_form


def test_capability_form_runs():
    data = pd.DataFrame({"diameter": [10.01, 9.98, 10.02, 9.99, 10.00, 10.03, 9.97, 10.01]})
    out = run_form(form("engineering.capability"), data, {"data": "diameter", "lsl": 9.9, "usl": 10.1})
    assert out.ok, (out.problems, out.error)
    assert "pm.capability(" in out.code
    assert out.result is not None
```

`run_form` never raises for bad input: `out.problems` lists empty/wrong boxes, `out.error` holds the
function's own message. Also check one bad input gives a problem, not a crash.

## Pip extras and notebooks

plainmetrics has a `gui` extra (ipywidgets, matplotlib, python-docx, openpyxl) and one extra per module key named like the
module (`plainmetrics[engineering]`, `[geology]`, ...) that equals `gui` plus that module's own needs.
If your module needs another package, add it to that module's extra in `pyproject.toml`.
Each module has an Open-in-Colab notebook (`notebooks/app_<module>.ipynb`, made by `tools/make_app_notebooks.py`).

## Log converter (part k), for reuse

`pm.read_log(...)` -> `LogData` with `.table` (wide), `.tidy` (time, source, variable, value, status),
`.check()` ("what I read"), `.confirm()`, `.downtime()`, `.events()`, `.suggest()`, `.save_recipe()`,
`.save_word()`. Engineering: log suggestions call your `pm.control_chart`, `pm.capability`, `pm.pareto`,
`pm.availability` when they exist on main (looked up by name at runtime, so no import cycle).
`pm.read_google_form(...)` and `pm.read_whatsapp(...)` read those exports; questionnaire part (a) can reuse
`read_google_form` for "questionnaire -> technique".
