# How to give plainmetrics your study's context

Tell plainmetrics your field, theme and the role of each variable once, and pass it to `explain()`,
`advise()` and the mediation and moderation functions. For every option see the
[reference](../reference/context.md); for why context matters, see the
[explanation](../explanation/context.md).

## Describe your study

```python
import plainmetrics as pm

ctx = pm.context(
    "management",  # or "manajemen"; also marketing, economics, finance, psychology, education, health
    theme="training and job performance",
    outcome="performance",
    predictors=["training"],
    mediators=["skill"],
    moderators=["experience"],
    controls=["age", "tenure"],
)
print(ctx)  # what plainmetrics will adapt
```

## Read a model in your field's terms

```python
model = smf.ols("performance ~ training + skill + experience + age + tenure", data=df).fit()
print(pm.explain(model, context=ctx))
```

You get each predictor's partial correlation and f2, judged against your field's benchmarks, and
warnings such as "skill is a mediator but sits in the regression as an ordinary predictor", with the code
to test it properly.

## Get advice that fits your design

```python
advice = pm.advise(model, context=ctx)
print(advice.decision("context"))  # the analyses your design calls for, with code
```

Overlap (high VIF) among control variables is treated as harmless, because you do not interpret
controls (Allison, 2012).

## Use it with mediation and moderation

```python
pm.moderation(df, x="training", w="experience", y="performance", context=ctx)
```
