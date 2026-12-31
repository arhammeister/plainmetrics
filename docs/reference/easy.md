# One-call entry points

Added in 0.4.0. All are available as `pm.<name>`.

## `start()`

Prints a four-step guide (load, analyse, read, choose a method) in the
current language.

## `language(code=None)`

Switches every explanation to English (`"en"`) or Bahasa Indonesia (`"id"`).
Words work too: `"english"`, `"indonesia"`, `"bahasa"`. Returns the language
in use. Same as `set_options(language=...)`.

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

## `DataProblem`

A `ValueError` raised by `load` and `analyze` with the reason and the fix in
plain words (in the current language). Misspelled names come with the
closest match.

From 0.4.0, the column checks in `compare`, the group tests, the crosstab
tests, `make_dummies`, `plot_interaction`, the PROCESS functions and the
one-call model fitters also suggest the closest column name.
