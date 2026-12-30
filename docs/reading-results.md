# Reading a result

Printing a result shows six parts:

| Part | What it tells you |
|---|---|
| Mark | `[ok]` no problem found, `[!!]` a problem found, `[??]` unclear (for example Johansen finding as many links as series) |
| Checks | What the test looks for, in one sentence |
| Numbers | The test statistic, the p-value (if the test has one) and the significance level |
| Verdict | The answer, with the p-value that led to it |
| What it means | Why the verdict matters for your analysis |
| Next step | What to do, often with code |

## Fields

| Field | Type | Meaning |
|---|---|---|
| `test` | str | Name of the test |
| `checks` | str | What the test looks for |
| `statistic` | float or None | The test statistic |
| `statistic_name` | str | What the statistic is called (for example "highest VIF") |
| `p_value` | float or None | The p-value; None for rules of thumb such as Durbin-Watson and VIF |
| `alpha` | float or None | Significance level used; None for rules of thumb |
| `problem` | bool or None | True if a problem was found, False if not, None if unclear |
| `verdict`, `meaning`, `next_step` | str | The explanation |
| `guide` | dict or None | Title and link of a longer guide |
| `details` | dict | Extra numbers: critical values, lags used, per-variable values |

`result.to_dict()` returns all of this as a dictionary.

## A note on "no problem found"

A test that does not reject its null hypothesis has not proved anything. It
only means the data do not show clear evidence of a problem. With small
samples, real problems are easy to miss. That is why the verdicts say "no
clear sign of" rather than "there is no".

## What "problem" means for each test

| Test | `problem` is True when |
|---|---|
| Breusch-Pagan, White | the spread of the errors is not constant |
| Durbin-Watson | the statistic is below 1.5 or above 2.5 (rule of thumb) |
| Breusch-Godfrey | errors are linked to earlier errors |
| Jarque-Bera | the errors are not bell-shaped |
| VIF | any predictor has a VIF above 10 |
| RESET | the model may be the wrong shape |
| ADF, KPSS | the series looks like it wanders |
| Engle-Granger, Johansen | no long-run link was found, so a regression in levels is risky |
| Hausman | random effects looks biased; use fixed effects |
| Goldfeld-Quandt | the spread grows with the sorting variable |
| Shapiro-Wilk | the errors are not bell-shaped |
| Ljung-Box | values are linked to earlier values |
| First-stage F | instruments are weak (F below 10) |
| Sargan | at least one instrument looks invalid |
| Granger, Wu-Hausman | never: either answer is a finding, so these are always `[ok]` and the verdict carries the answer |

## Reports

`diagnose()` and `stationarity()` return a `Report`:

- `report.summary()`: one line per test, plus notes on skipped tests
- `report.results`: the list of results (a report can also be looped over and indexed)
- `report.problems`: only the results with `problem` True
- `report.unclear`: only the results with `problem` None
- `report.notes`: notes, such as tests that were skipped and why
- `report.to_frame()`: a pandas DataFrame, one row per test
