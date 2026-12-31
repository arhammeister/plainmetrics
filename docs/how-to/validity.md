# How to check the validity of a questionnaire

Reliability (`pm.reliability`) says whether the items of a scale agree with each other. Validity says whether
they measure the right idea. plainmetrics 0.5.0 adds the validity checks most theses report.

## Content validity: ask experts before you collect data

Give 3 to 10 experts your items and ask them to rate each one. Put the ratings in a table: one row per expert,
one column per item.

```python
import pandas as pd
import plainmetrics as pm

ratings = pd.DataFrame(
    {  # 1 = not relevant ... 4 = highly relevant
        "trust_1": [4, 4, 3, 4, 4, 3],
        "trust_2": [4, 3, 4, 4, 2, 4],
        "trust_3": [1, 2, 2, 3, 1, 2],
    }
)
cvi = pm.content_validity(ratings)
print(cvi)  # verdict, meaning and what to do next
cvi.details["items"]  # I-CVI, modified kappa and the cut-off per item
```

Here `trust_3` falls below the cut-off (0.78 with six experts), so rewrite or drop it.

Other ways experts can rate items:

```python
# Lawshe: 1 = not necessary, 2 = useful but not essential, 3 = essential (8 experts)
essential = pd.DataFrame({"trust_1": [3, 3, 3, 3, 3, 3, 3, 2], "trust_2": [3, 2, 3, 1, 3, 2, 3, 2]})
print(pm.lawshe_cvr(essential))

# Aiken's V on any scale, for example 1-5, with an interval
scores = pd.DataFrame({"trust_1": [5, 5, 4, 5, 4, 5, 5], "trust_2": [2, 3, 1, 4, 2, 3, 2]})
print(pm.aikens_v(scores, low=1, high=5))
```

## Criterion validity: does the scale go with an outside measure?

```python
df = pm.datasets.load("corp_rep")
res = pm.criterion_validity(df, ["like_1", "like_2", "like_3"], "cusl_1")
print(res)
```

Add `controls=[...]` to see whether the scale adds to predictors you already have (incremental validity), and
`kind="predictive"` when the criterion was measured later.

## Nomological validity: does the scale behave as theory says?

```python
res = pm.nomological_validity(
    df,
    constructs={
        "like": ["like_1", "like_2", "like_3"],
        "cusa": "cusa",
        "loyalty": ["cusl_1", "cusl_2", "cusl_3"],
    },
    expected={("like", "cusa"): "+", ("cusa", "loyalty"): "+"},
)
print(res)
```

Each relation is supported when it has the expected sign and stays significant after a Holm correction.

## Then

- Check reliability and convergent/discriminant validity: `pm.reliability(df, scales={...})`.
- Test the full model: `pm.pls_sem(...)` or `pm.sem(...)`.
