# How to test mediation, moderation and moderated mediation

Recipes for the PROCESS-style models. Every path is an ordinary regression, as in Hayes' PROCESS, so
the numbers match PROCESS and R. For every option see the [reference](../reference/process.md); for
what the numbers mean, see the [explanation](../explanation/mediation-moderation.md).

The real data in these recipes: industrialization in 1960, democracy in 1960 and democracy in 1965 for
75 countries (Bollen, 1989), each the average of its standardized indicators.

```python
import pandas as pd
import plainmetrics as pm

pdem = pm.datasets.political_democracy()
z = (pdem - pdem.mean()) / pdem.std()
df = pd.DataFrame(
    {
        "industrialization": z[["x1", "x2", "x3"]].mean(axis=1),
        "democracy60": z[["y1", "y2", "y3", "y4"]].mean(axis=1),
        "democracy65": z[["y5", "y6", "y7", "y8"]].mean(axis=1),
    }
)
```

## Simple mediation: does X affect Y through M?

```python
rep = pm.mediation(df, x="industrialization", m="democracy60", y="democracy65")
print(rep)  # findings, paths, effects, checks, sources
rep.effect("indirect")  # estimate, bootstrap CI, Sobel test in .extra
print(rep.write_up())  # a results paragraph to edit
```

`print(rep)` names the kind of mediation (complementary, competitive, indirect-only, direct-only;
Zhao, Lynch & Chen, 2010) and reminds you what data alone cannot show.

## Parallel mediators, with covariates

```python
rep = pm.mediation(
    data, x="training", m=["skill", "motivation"], y="performance", covariates=["age", "tenure"]
)
rep.effects_frame("indirect")  # one row per mediator
rep.effects_frame("contrast")  # do the two indirect effects differ?
```

## Serial mediation (X -> M1 -> M2 -> Y)

```python
rep = pm.mediation(data, x="ad", m=["attention", "attitude"], y="purchase", serial=True)
```

Give the mediators in causal order. All paths are tested: through M1 only, M2 only, and M1 then M2.

## Moderation: does the effect of X depend on W?

```python
rep = pm.moderation(data, x="price", w="income", y="intention")
rep.effects_frame("conditional_effect")  # simple slopes at the 16th, 50th and 84th percentiles of W
rep.johnson_neyman  # where along W the effect switches significance
rep.plot()  # Johnson-Neyman plot (needs matplotlib)
```

Use `probe="meansd"` for the mean and one SD either side, or `values={"income": [2, 5, 8]}` for your
own values. A 0/1 moderator is probed at 0 and 1.

## Two moderators, and three-way interactions

```python
pm.moderation(data, x="price", w="income", z="female", y="intention")  # model 2
pm.moderation(data, x="price", w="income", z="female", y="intention", three_way=True)  # model 3
```

## Moderated mediation

```python
pm.moderated_mediation(data, x="training", m="skill", y="performance", w="experience", stage="a")  # model 7
pm.moderated_mediation(data, x="training", m="skill", y="performance", w="experience", stage="b")  # model 14
pm.moderated_mediation(data, x="training", m="skill", y="performance", w="experience", stage="ab")  # model 58
pm.moderated_mediation(data, x="training", m="skill", y="performance", w="experience", stage="ac")  # model 8
pm.moderated_mediation(
    data, x="training", m="skill", y="performance", w="experience", z="support"
)  # model 21
```

The report gives the conditional indirect effects at low, middle and high W, the index of moderated
mediation (Hayes, 2015) with its bootstrap interval, and the high-minus-low difference.

## Mediated moderation

```python
rep = pm.mediated_moderation(data, x="training", w="experience", m="skill", y="performance")
```

The X-by-W interaction splits exactly into a part through M and a direct part.

## Any PROCESS model by number

```python
pm.process(data, x="x", y="y", m="m", w="w", model=59)
```

Available: 1, 2, 3, 4, 5, 6, 7, 8, 14, 15, 21, 58, 59.

## Match SPSS PROCESS output exactly

PROCESS does not center by default; plainmetrics centers the variables in products. Centering does not
change interactions, conditional effects or indirect effects, only the lower-order coefficients. To get
the same coefficient table as PROCESS: `center=False`. For robust standard errors like PROCESS's
`hc=3`: `hc="HC3"`. For bias-corrected intervals: `ci_type="bc"`.

## Decide what to do next

```python
print(pm.advise(rep))
```

The advisor weighs the regression checks of every equation together with the findings, for example when
the Sobel test and the bootstrap disagree, or an interaction is not significant.
