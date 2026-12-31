# One-call entry points

Added in 0.4.0. All are available as `pm.<name>`.

## `start()`

Prints a four-step guide (load, analyse, read, choose a method) in the
current language.

## `language(code=None)`

Switches every explanation to English (`"en"`), Bahasa Indonesia (`"id"`) or
both (`"both"`: the English text, then the Indonesian one). Words work too:
`"english"`, `"indonesia"`, `"bahasa"`, `"keduanya"`, `"dual"`. Returns the
language in use. Same as `set_options(language=...)`.

In `"both"` mode every `print()`, `explain()`, `summary()`, `to_markdown()`,
`write_up()` and notebook display shows both languages under the headings
"English" and "Bahasa Indonesia"; text with no translation yet is shown once.
Any of these methods also takes `language="both"` for one call.

## `load(source=None, *, sheet=0, clean_names=True, show=True)`

Reads a table and returns a pandas DataFrame.

| Parameter | Meaning |
|---|---|
| `source` | A `.csv`, `.txt`, `.tsv`, `.xlsx`, `.xlsm` or `.xls` file; a DataFrame; `"sample"` (72 people's credit card spending, from Greene's *Econometric Analysis*); a built-in data set name (`pm.datasets.available()`); or nothing, for Colab's upload button. |
| `sheet` | Excel sheet by position (0 is the first) or name. |
| `clean_names` | Lower case, `_` for spaces and symbols, unique names. |
| `show` | Print the column description (`check_data`). |

Also drops fully empty rows and columns and reads decimal-comma text
(`"3,5"`, `"1.250,75"`) as numbers. Files larger than `easy.MAX_FILE_MB`
(100 MB) are refused.

## `check_data(data)`

Returns a `DataCheck`; print it to see each column's kind (`number`,
`yes_no`, `text`, `date`, `id`, `constant`, `empty`), empty cells and values,
plus a ready-to-copy `pm.analyze` line. `DataCheck.kinds()` gives the kinds
as a dict.

## `analyze(data, y, x=None, *, group=None, mediator=None, moderator=None, alpha=0.05)`

| Given | Runs |
|---|---|
| `y`, `x`; number `y` | `smf.ols` then `pm.explain` (coefficients, fit, all regression checks) |
| `y`, `x`; `y` with two values | `smf.logit` then `pm.explain` |
| `y`, `x`; `y` with 3+ text groups | nothing yet: the `which_method` options (ordered or multinomial) with code |
| `y`, `group` | `pm.compare` |
| `y`, one `x`, `mediator` | `pm.mediation` |
| `y`, one `x`, `moderator` (one or two) | `pm.moderation` |
| `y`, one `x`, `mediator`, `moderator` | `pm.moderated_mediation` (model 7) |

Returns an `Analysis` with:

| Attribute | Holds |
|---|---|
| `method`, `why` | The method run and why it fits |
| `notes` | What was done to the data (rows left out, text used as groups, renamed columns) |
| `report` | The full explanation (`ModelReport`, `ProcessReport`, `DecisionReport` or `Decision`) |
| `model` | The fitted statsmodels model, or `None` |
| `choice` | The `which_method` decision, with the other options and their code |
| `code` | Code that gives the same result |
| `save(path)` | Writes the coefficient table and the checks to `.xlsx` |
| `save_word(path="report.docx", *, language=None, plots=True)` | Writes a thesis-ready Word report (see `word_report`) |
| `title` | The heading |
| `understood`, `question` | For `ask`: how the question was read, and the question |
| `options` | For `ask` when it was not sure: the calls to choose from |

## `ask(data, question, *, alpha=0.05)`

Answers a research question written in plain words, in English or Bahasa
Indonesia, for example `"does price affect loyalty through trust?"`. It finds
the column names in the question (spaces match `_`; one word of a longer name
counts when it fits one column), gives each a role (outcome, predictor,
mediator, moderator, groups) from linking words such as *affects*, *on*,
*affected by*, *through*, *depends on*, *differ by*, *terhadap*,
*memengaruhi*, *melalui*, *dimoderasi oleh*, *berdasarkan*, and runs
`analyze`. Returns an `Analysis` with `understood` filled in and `code` set to
the matching `pm.analyze(...)` call.

When it is not sure (a word fits two columns, no outcome, no predictor, or a
relationship with no direction) it runs nothing: the `Analysis` has
`model=None`, says why in `why`, and lists the calls in `options`.
Questions longer than `ask.MAX_QUESTION` (500) characters are refused. The
question is never run as code and nothing is sent over the network.

## `word_report(result, path="report.docx", *, language=None, alpha=0.05, plots=True)`

Saves a Word file and returns its path. `result` is an `Analysis` or any
plainmetrics report. The file holds the research question and how it was
read (from `ask`), the method and why, an APA-style table and write-up
paragraph for a linear or logistic regression (`b`, SE, *t*/*z*, *p*, CI;
odds ratios for logistic), the write-up of the checks, a table of the checks,
the four check plots of a linear regression (needs matplotlib), and the
plain-language explanation. `language="both"` writes the English report and
then the Indonesian one on a new page.

Needs `python-docx` (`pip install "plainmetrics[report]"`). The name must end
in `.docx` and its folder must exist. The file is written to a temporary file
in the same folder and then moved into place; characters a Word file cannot
hold are removed. Helpers in `plainmetrics.word`: `apa_paragraph(model,
alpha, language)`, `regression_table(model, language)`, `apa_p`, `apa_b`,
`apa_number`.

## `DataProblem`

A `ValueError` raised by `load`, `analyze`, `ask` and `word_report` with the
reason and the fix in plain words (in the current language, or both). Misspelled names come with the
closest match.

From 0.4.0, the column checks in `compare`, the group tests, the crosstab
tests, `make_dummies`, `plot_interaction`, the PROCESS functions and the
one-call model fitters also suggest the closest column name.
