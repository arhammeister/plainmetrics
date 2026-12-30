# Changelog

## 0.1.0 (2026-12-30)

First release.

**Regression checks**

- `diagnose()`: runs the standard regression checks in one call and returns
  a `Report` with a one-line summary per test.
- Heteroskedasticity: `breusch_pagan()`, `white()`, `goldfeld_quandt()`.
- Autocorrelation: `durbin_watson()`, `breusch_godfrey()`, `ljung_box()`.
- Normality: `jarque_bera()`, `shapiro_wilk()`.
- Multicollinearity: `vif()`.
- Functional form: `reset()`, computed with standardised fitted values so it
  stays accurate when y is large.

**Time series, panel data and IV**

- Stationarity: `adf()`, `kpss()`, and `stationarity()` for both together.
- Cointegration: `engle_granger()`, `johansen()`.
- Granger causality: `granger()`.
- Panel data: `hausman()` for linearmodels or statsmodels results.
- Instrumental variables: `weak_instruments()`, `overidentification()`,
  `endogeneity()` and `diagnose_iv()` for linearmodels results.

**Output**

- `Result` and `Report` objects with `to_dict()`, `to_frame()` and
  `to_markdown()`, and a tidy table display in Jupyter.
- Reading levels: `set_options(level="student" | "standard" | "researcher")`.
- Bahasa Indonesia: `set_options(language="id")`, covering 14 tests and the
  report summaries.
- `Report.write_up()`: a methods paragraph for a thesis or paper.
- `plot()`: four diagnostic panels titled with each test's verdict.
- `suggest()`: lists the checks that fit a model, series or DataFrame.
- `set_options(show_guide_links=False)` hides links to longer guides.

**Project**

- Tested on Python 3.10 to 3.13 on Linux, Windows and macOS, and on the
  oldest supported statsmodels (0.14).
- Security policy, test policy, ruff linting, CodeQL and OpenSSF Scorecard,
  GitHub Actions pinned to exact versions, and Dependabot updates.
