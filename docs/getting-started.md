# Getting started

## Install

```bash
pip install plainmetrics
```

For the panel data example you also need linearmodels:

```bash
pip install "plainmetrics[panel]"
```

No Python on your computer? Open the
[Colab notebook in Bahasa Indonesia](https://colab.research.google.com/github/arhammeister/plainmetrics/blob/main/notebooks/panduan_skripsi_id.ipynb)
or [in English](https://colab.research.google.com/github/arhammeister/plainmetrics/blob/main/notebooks/thesis_guide_en.ipynb)
and run it in your browser.

## Not sure which method to use?

Describe your research question and plainmetrics suggests the method, the
checks and the code:

```python
import plainmetrics as pm

# Does price affect loyalty through trust?
print(pm.which_method("number", x="price", y="loyalty", mediator="trust"))
```

Or answer the questions one at a time with `pm.which_method(ask=True)`. See
[how to find the method for your research question](how-to/which-method.md).

## Check a regression

Fit a model with statsmodels as usual, then pass it to `diagnose`:

```python
import statsmodels.api as sm
import statsmodels.formula.api as smf
import plainmetrics as pm

data = sm.datasets.engel.load_pandas().data
model = smf.ols("foodexp ~ income", data=data).fit()

report = pm.diagnose(model)
print(report.summary())  # one line per test
print(report)  # summary plus every full explanation
```

If your rows are in time order (months, quarters, years), say so, and the
autocorrelation tests are added:

```python
report = pm.diagnose(model, time_series=True)
```

## When the checks disagree

Some checks pass and others fail, or two tests of the same thing disagree.
`advise` weighs them together and, for each problem, explains your options
(A, B, C), when each fits, what it costs, and which one suits your data:

```python
advice = pm.advise(model)
print(advice.summary())  # one line per decision, with the suggested option
print(advice)  # every decision in full, with sources
```

See [How to decide what to do when checks disagree](how-to/advise.md).

## Check questionnaire scales

For survey data, check that each scale's items hang together before you average them:

```python
rep = pm.reliability(df, {"satisfaction": ["s1", "s2", "s3"], "loyalty": ["l1", "l2", "l3"]})
print(rep.table())  # alpha, omega, rho_A, rho_C and AVE per scale
```

See [How to check that your questionnaire scales are reliable](how-to/reliability.md).

## Run one test

Each test is also its own function:

```python
print(pm.breusch_pagan(model))
print(pm.vif(model))
print(pm.adf(data["income"]))
```

## Use the numbers

Every function returns a `Result` (or a `Report` holding several):

```python
r = pm.breusch_pagan(model)
if r.problem:
    model = smf.ols("foodexp ~ income", data=data).fit(cov_type="HC3")
```

See [Reading a result](reading-results.md) for every field.

## Change the significance level

Most functions take `alpha` (default 0.05):

```python
pm.diagnose(model, alpha=0.01)
```

## Hide the guide links

Each explanation ends with a link to a longer paid guide on the topic. To
turn these off:

```python
pm.set_options(show_guide_links=False)
```
