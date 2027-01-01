# How to use the no-code app

*Added in 0.5.0.* Short recipes for `pm.gui()`. New to it? Start with the
[tutorial](../tutorials/no-code-app.md).

## Open the app with only the modules you need

```python
import plainmetrics as pm

pm.gui()  # Core only
pm.gui(modules=["management"])  # Core + Management & marketing research
pm.gui(modules=["engineering", "logistics"], language="id")
pm.gui_modules()  # the table of modules, their methods and install lines
```

Module names work in English or Indonesian (`"geologi"`, `"project management"`).

## One notebook per module

Each notebook opens the app with one module switched on (English and Bahasa Indonesia text in the
same notebook).

| Module | Notebook |
|---|---|
| Core | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arhammeister/plainmetrics/blob/main/notebooks/app_core.ipynb) |
| Management & marketing research | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arhammeister/plainmetrics/blob/main/notebooks/app_management.ipynb) |
| Econometrics | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arhammeister/plainmetrics/blob/main/notebooks/app_econometrics.ipynb) |
| Engineering & quality | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arhammeister/plainmetrics/blob/main/notebooks/app_engineering.ipynb) |
| Civil & environmental | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arhammeister/plainmetrics/blob/main/notebooks/app_civil.ipynb) |
| Electrical & signals | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arhammeister/plainmetrics/blob/main/notebooks/app_electrical.ipynb) |
| Mechanical & materials | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arhammeister/plainmetrics/blob/main/notebooks/app_mechanical.ipynb) |
| Petroleum & mining | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arhammeister/plainmetrics/blob/main/notebooks/app_petroleum_mining.ipynb) |
| Aerospace & space | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arhammeister/plainmetrics/blob/main/notebooks/app_aerospace.ipynb) |
| Geology | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arhammeister/plainmetrics/blob/main/notebooks/app_geology.ipynb) |
| Geophysics | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arhammeister/plainmetrics/blob/main/notebooks/app_geophysics.ipynb) |
| Chemistry & lab | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arhammeister/plainmetrics/blob/main/notebooks/app_chemistry.ipynb) |
| Logistics & supply chain | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arhammeister/plainmetrics/blob/main/notebooks/app_logistics.ipynb) |
| Operations management | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arhammeister/plainmetrics/blob/main/notebooks/app_operations.ipynb) |
| Project management | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arhammeister/plainmetrics/blob/main/notebooks/app_project_management.ipynb) |
| Actuarial & insurance | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arhammeister/plainmetrics/blob/main/notebooks/app_actuarial.ipynb) |

## Install only what a module needs

```bash
pip install "plainmetrics[gui]"           # the app (Colab already has most of it)
pip install "plainmetrics[engineering]"   # the app plus what the Engineering module needs
```

## Give your own table instead of uploading

```python
data = pm.load("survey.xlsx")
pm.gui(modules=["management"], data=data)
```

## Ask a question instead of choosing a method

Pick **Core: Ask a question in plain words** and type, for example, *does price and trust affect
loyalty?* with your column names. See [`pm.ask`](ask-and-report.md).

## Read a machine log in the app

Press **Upload**, pick the log (CSV, TXT, LOG, JSON, Excel, PDF table or a WhatsApp chat export), and
choose **A machine log or export** if the app does not find it by itself. Check **What I read**,
press **Looks right, use it**, then **Run**. See [machine logs](machine-logs.md).

## Copy the code behind a result

Every result shows the plainmetrics code that gives the same result, for example
`pm.independent_ttest(data=data, y='score', group='gender')`. Paste it into a code cell after
`import plainmetrics as pm` and `data = pm.load("your_file.xlsx")`.

## Drive the app from code (teaching, testing)

```python
app = pm.gui(data=data)
app.choose("core.independent_ttest")
app.fill(y="score", group="gender")
outcome = app.run()  # outcome.result, outcome.code, outcome.problems
app.word_report("report.docx")
```

## Send feedback

The **Kirim masukan / Send feedback** and **Apa yang Anda sukai? / What did you like?** buttons open
a Google Form; no GitHub account is needed.

## A method is not in the menu

Methods without a form yet still work in code: see the [reference](../reference/easy.md). To add a
form, see [add a form to the app](add-a-gui-form.md).
