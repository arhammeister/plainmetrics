# Reference: the no-code app (`pm.gui`)

*Added in 0.5.0.*

## `pm.gui(modules=None, *, language=None, data=None) -> App`

Open the app. `modules` adds modules besides Core, by key or title (English or Indonesian).
`language` is `"en"`, `"id"` or `"both"`. `data` is a table to start with instead of an upload.
Raises `GuiProblem` (with the install line) when ipywidgets is missing.

## `pm.gui_modules() -> DataFrame`

One row per module: `key`, `module`, `covers`, `methods` (number of forms) and `install`.

Module keys: `core`, `management`, `econometrics`, `engineering`, `civil`, `electrical`,
`mechanical`, `petroleum_mining`, `aerospace`, `geology`, `geophysics`, `chemistry`, `logistics`,
`operations`, `project_management`, `actuarial`.

## `App`

| Member | What it does |
|---|---|
| `widget` | The ipywidgets box shown on screen |
| `load(source)` | A file path or DataFrame; tables go to `pm.load`, logs to `pm.read_log` |
| `load_bytes(raw, name)` | An uploaded file (size-checked, saved under a cleaned name in a private temporary folder) |
| `load_sample()` | The practice data |
| `file_kind` | `"auto"`, `"table"` or `"log"` |
| `confirm_log()` | Use the log that was read; opens the log form |
| `choose(key)` | Pick a method by its form key, e.g. `"core.ttest"` |
| `fill(**values)` | Fill boxes as if picked from the menus |
| `values()` | What the boxes hold |
| `run() -> Outcome` | Run; problems and errors are shown, never raised |
| `word_report(path)` | Save a Word report of the last result and show a download link |
| `set_language(mode)`, `toggle_module(key, on)` | The switches at the top |

## Forms in Core, Management and Econometrics

Core: analyse my data (`analyze`), ask a question (`ask`), help me choose (`which_method`), describe,
correlation, compare groups, t-tests (independent, paired, one sample), one-way ANOVA, post-hoc,
Mann-Whitney, Kruskal-Wallis, group assumptions, Levene, Wilcoxon, Friedman, chi-square, Fisher,
McNemar, normality, sample size (t-test, ANOVA, regression, correlation), machine log report.

Management & marketing research: reliability (alpha, CR, AVE, HTMT), Cronbach's alpha, EFA, KMO,
parallel analysis, CFA, SEM, PLS-SEM, measurement invariance, mediation, moderation, moderated
mediation, k-means, hierarchical clusters, PCA, conjoint, multilevel model, ICC.

Econometrics: regression with every classical check (`diagnose`), multicollinearity, stationarity,
Granger, Engle-Granger, Johansen, ARCH, HP filter, STL, Mann-Kendall, difference-in-differences,
matching, Kaplan-Meier, log-rank, ordered logit, multinomial logit, Tobit, DEA.

Other modules get their forms from their own parts of plainmetrics; see
[add a form](../how-to/add-a-gui-form.md).

## Feedback

`plainmetrics.gui.FEEDBACK_FORM_URL` holds the Google Form link of the feedback buttons. Only
`https://docs.google.com/forms/...` and `https://forms.gle/...` links are shown.

## Form registry (`plainmetrics._gui_registry`)

`Field`, `Form`, `call_form`, `register`, `register_module`, `forms(modules)`, `form(key)`,
`search(words)`, `check(form, data, values)`, `run_form(form, data, values) -> Outcome`,
`modules()`, `module(key)`, `text(en, id)`. See [add a form](../how-to/add-a-gui-form.md).
