# Changelog

## Unreleased

- Security policy, pull request template and issue template settings.
- Test policy written into CONTRIBUTING.md.
- Code is checked with ruff in CI; CodeQL and OpenSSF Scorecard workflows
  run once the repository is public.
- GitHub Actions are pinned to exact versions, and Dependabot keeps them and
  the Python dependencies up to date.

## 0.1.0 (unreleased)

First release.

- `diagnose()`: runs the standard regression checks in one call and returns
  a `Report` with a one-line summary per test.
- Heteroskedasticity: `breusch_pagan()`, `white()`.
- Autocorrelation: `durbin_watson()`, `breusch_godfrey()`.
- Normality: `jarque_bera()`.
- Multicollinearity: `vif()`.
- Functional form: `reset()`, computed with standardised fitted values so it
  stays accurate when y is large.
- Stationarity: `adf()`, `kpss()`, and `stationarity()` for both together.
- Cointegration: `engle_granger()`, `johansen()`.
- Panel data: `hausman()` for linearmodels or statsmodels results.
- `Result` and `Report` objects with `to_dict()` and `to_frame()`.
- `set_options(show_guide_links=False)` to hide links to longer guides.
