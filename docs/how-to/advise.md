# How to decide what to do when checks disagree

Recipes for `pm.advise()`. Each one is a few lines you can copy. For what
every field means, see the [reference](../reference/advise.md); for how the
advice is reached, see the [explanation](../explanation/advisor.md).

## Get advice on a fitted model

```python
import statsmodels.api as sm
import statsmodels.formula.api as smf
import plainmetrics as pm

longley = sm.datasets.longley.load_pandas().data
model = smf.ols("TOTEMP ~ GNPDEFL + GNP + UNEMP + ARMED + POP + YEAR", data=longley).fit()

advice = pm.advise(model, time_series=True)
print(advice.summary())  # one line per decision, with the suggested option
print(advice)  # every decision in full
```

`advise()` runs the checks that suit the model first (the same ones as
`pm.explain()`, plus all six normality tests for OLS), then weighs them.

## Read one decision

```python
d = advice.decision("multicollinearity")
print(d)  # the full decision
d.recommended  # 'B'
d.option().label  # 'Combine them into one measure'
d.option("C").code  # code to try option C
d.details["joint_f"]  # the numbers the advice used
d.references  # full references for the sources it cites
```

## Weigh results you already have

Pass a `Report`, a `Result`, or a list of them. Give the model too, so the
advice can use its p-values, sample size and outcome:

```python
advice = pm.advise([pm.diagnose(model), pm.normality_tests(model)], model=model)
```

## Only the mixed results

```python
for d in advice.mixed:
    print(d.short())
```

## Choose between fixed and random effects

Pass both models in a list; the Hausman test is run for you:

```python
advice = pm.advise([fixed, random])
print(advice.decision("panel"))
```

## Decide whether a series wanders

```python
macro = sm.datasets.macrodata.load_pandas().data
print(pm.advise(macro["realgdp"], time_series=True))
print(pm.advise(macro[["realgdp", "realcons"]], time_series=True))  # adds cointegration
```

## Tell it your goal

Overlapping predictors harm single coefficients but not predictions:

```python
pm.advise(model, goal="predict")
```

## Get the advice in Bahasa Indonesia

```python
print(advice.explain(language="id"))
pm.set_options(language="id")  # or for everything
```

## Shorter or longer output

```python
print(advice.explain(level="researcher"))  # options by name only, no sources
print(advice.to_markdown())  # for a notebook or report
advice.to_dict()  # for JSON or a table
```

## Wording for your thesis

```python
print(advice.write_up())
```

The first paragraph says what the checks found. The second gives a sentence
for each suggested choice, written as if you had applied it. plainmetrics
cannot know what you did, so edit it to match.
