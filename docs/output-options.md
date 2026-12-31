# Output, languages and write-ups

## Reading level

```python
pm.set_options(level="student")  # adds "How to read it": the starting assumption and how the p-value is read
pm.set_options(level="standard")  # the default
pm.set_options(level="researcher")  # numbers, verdict and next step only
```

You can also pass it to one call: `result.explain(level="student")`.

## Bahasa Indonesia

```python
pm.set_options(language="id")
print(pm.diagnose(model))
```

```text
[!!] Uji Breusch-Pagan (heteroskedastisitas)
Yang diperiksa: Apakah sebaran galat (residual) merata, atau melebar ketika
                nilainya makin besar. ...
Kesimpulan: Sebaran galat tidak konstan (p < 0.001, di bawah 0.05). Inilah
            heteroskedastisitas.
```

Translated so far: Breusch-Pagan, White, Goldfeld-Quandt, Jarque-Bera,
Shapiro-Wilk, RESET, Durbin-Watson, Breusch-Godfrey, Ljung-Box, ADF, KPSS,
Engle-Granger, Hausman and VIF, plus the report summaries. The other tests
show English text under Indonesian labels until they are translated. New
languages and translations are welcome; see the contributing guide.

From 0.4.0 the whole reading of a regression from `pm.explain` (what the
model is, each coefficient, the fit) is in Bahasa Indonesia too, for OLS,
WLS, GLS, logit, probit, Poisson, negative binomial, GLM, quantile, robust,
penalised, panel and IV models, together with the separation, AUC and
excess-zeros checks.

## English and Bahasa Indonesia together

```python
pm.set_options(language="both")  # or pm.language("both")
print(pm.diagnose(model))  # the English text, then the Indonesian text
print(result.explain(language="both"))  # one result only, setting unchanged
```

## A Word report

```python
result = pm.analyze(data, y="loyalty", x=["price", "trust"])
result.save_word("report.docx", language="both")
```

See [Ask in plain words and save a Word report](how-to/ask-and-report.md).

## Jupyter notebooks

Results and reports show as a tidy coloured table in Jupyter, with no extra
code. `result.to_markdown()` and `report.to_markdown()` give the same content
as Markdown.

## A methods paragraph for your thesis

```python
report = pm.diagnose(model)
print(report.write_up())
```

```text
Diagnostic tests were run with plainmetrics 0.1.0, which uses statsmodels, at a
significance level of 0.05. The Breusch-Pagan test showed that the error
variance was not constant (LM = 109.26, p < .001). ...
Heteroskedasticity-robust (HC3) standard errors are appropriate in this case.
```

The paragraph describes what the tests found. It never claims you applied a
fix, because only you know that, so edit it to match what you did.

## Plots

```bash
pip install "plainmetrics[plots]"
```

```python
fig = pm.plot(model)
```

Four panels: residuals against fitted values (RESET), spread against fitted
values (Breusch-Pagan), a Q-Q plot (Jarque-Bera), and VIF bars (or a residual
histogram for a one-predictor model). Each panel title carries the test's
verdict, so you do not have to judge the picture alone.

## Which checks should I run?

```python
print(pm.suggest(model))  # a fitted regression
print(pm.suggest(df))  # a DataFrame: cross-section, time series or panel
print(pm.suggest(df["price"]))  # one series
```

`suggest` reads the shape of what you pass (a DatetimeIndex means time
series; a two-level MultiIndex means panel data) and lists the checks to run,
with code.
