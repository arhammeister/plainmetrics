# How to check that your questionnaire scales are reliable

Recipes for `pm.reliability()` and the single measures. For every field, see the
[reference](../reference/reliability.md); for what the numbers mean and why they differ, see the
[explanation](../explanation/reliability.md).

## Check one scale

Pass the item columns of one scale (one column per question, one row per person):

```python
import plainmetrics as pm

df = pm.datasets.holzinger()  # real data: 301 school children, 9 tests of 3 abilities
rep = pm.reliability(df[["x4", "x5", "x6"]])
print(rep)          # every measure explained, with a table at the top
rep.table()         # alpha, standardized alpha, omega, rho_A, rho_C and AVE
rep.items()         # loading, item-total correlation and alpha if deleted, per item
```

## Check several scales at once (and HTMT)

```python
scales = {
    "visual": ["x1", "x2", "x3"],
    "textual": ["x4", "x5", "x6"],
    "speed": ["x7", "x8", "x9"],
}
rep = pm.reliability(df, scales)
rep.table()   # one row per scale
rep.htmt()    # heterotrait-monotrait ratios between every pair of scales
```

With two or more scales, HTMT (discriminant validity) is added. Use `htmt_threshold=0.90`
for ideas that are close by nature.

## Reverse-code negatively worded questions

If a question is worded the other way ("I often feel bored at work" in a satisfaction scale),
reverse it before computing:

```python
rep = pm.reliability(df, scales, reverse=["q3", "q7"], scale_range=(1, 5))
```

plainmetrics also warns when an item moves against the rest of its scale, and names it.

## Only one measure

```python
pm.cronbach_alpha(df[["x4", "x5", "x6"]])     # with the Feldt 95% interval and alpha if deleted
pm.omega(df[["x4", "x5", "x6"]])              # McDonald's omega
pm.composite_reliability(df[["x4", "x5", "x6"]])  # rho_C
pm.rho_a(df[["x4", "x5", "x6"]])              # rho_A
pm.ave(df[["x4", "x5", "x6"]])                # average variance extracted
pm.htmt(df, scales)                           # HTMT; kind="htmt2" for the geometric version
```

## Use rho_A with weights from a PLS-SEM model

SmartPLS computes rho_A with the outer weights of the whole PLS model. If you have them, pass
them in item order:

```python
pm.rho_a(df[["x4", "x5", "x6"]], weights=[0.38, 0.39, 0.37])
```

## Decide what to do when the measures disagree

```python
advice = pm.advise(rep)
print(advice)
```

For example, alpha below 0.70 while omega is above it: the advisor explains the options
(report omega, drop the weakest item, keep and note the limitation), suggests one for your data
and cites the sources.

## Write it up

```python
print(rep.write_up())
print(pm.advise(rep).write_up())
```
