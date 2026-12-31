# Getting started

New to coding? The [5-minute quick start](tutorials/quick-start.md) loads your file and runs a
full analysis with two lines: `data = pm.load("file.xlsx")` and `pm.analyze(data, y=..., x=...)`.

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

## Run a whole analysis

PLS-SEM, CFA and SEM, multilevel models, factor analysis, PCA, cluster and conjoint analysis each take
one call and explain themselves. Every one comes with a real dataset to practise on:

```python
import plainmetrics as pm

df = pm.datasets.load("corp_rep")
fit = pm.pls_sem(
    df,
    """
    COMP =~ comp_1 + comp_2 + comp_3
    LIKE =~ like_1 + like_2 + like_3
    CUSA =~ cusa
    CUSL =~ cusl_1 + cusl_2 + cusl_3
    CUSA ~ COMP + LIKE
    CUSL ~ COMP + LIKE + CUSA
    """,
    bootstrap=500,
    seed=1,
)
print(fit)  # what each number means and what to do next
print(pm.advise(fit))  # options when checks disagree

print(
    pm.cfa(
        "visual =~ x1 + x2 + x3; textual =~ x4 + x5 + x6; speed =~ x7 + x8 + x9",
        pm.datasets.load("holzinger_swineford_1939"),
    )
)
print(pm.multilevel("Reaction ~ Days", pm.datasets.load("sleepstudy"), groups="Subject", re_formula="~ Days"))
print(pm.efa(pm.datasets.load("bfi").iloc[:, :25], n_factors=5))
print(pm.kmeans(pm.datasets.load("usarrests").set_index("State"), k=4, seed=1))
```

`pm.datasets.available()` lists all datasets. See the how-to pages for
[PLS-SEM](how-to/pls_sem.md), [CFA and SEM](how-to/sem.md), [multilevel models](how-to/multilevel.md),
[factor analysis](how-to/efa.md), [PCA, PCR and PLS regression](how-to/components.md),
[cluster analysis](how-to/cluster.md) and [conjoint analysis](how-to/conjoint.md).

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
