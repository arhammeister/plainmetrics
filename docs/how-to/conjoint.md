# How to run a conjoint analysis

Recipes for `pm.conjoint()` (rating- or ranking-based conjoint), `pm.choice_conjoint()` (choice-based
conjoint) and `pm.conjoint_design()` (building the profiles). Each one is a few lines you can copy. For every
argument and attribute, see the [reference](../reference/conjoint.md); for what the numbers mean and where the
thresholds come from, see the [explanation](../explanation/conjoint.md). A tutorial in Bahasa Indonesia is
[here](../id/conjoint.md).

## Rating-based conjoint in one call

Your data must be in long form: one row per person and profile, a column per attribute and the rating.

```python
import plainmetrics as pm

tea = pm.datasets.load("tea_conjoint")  # 100 people rated 13 tea profiles from 0 to 10
fit = pm.conjoint(
    tea,
    "rating",
    ["price", "variety", "kind", "aroma"],
    respondent="respondent",
    levels={"price": ["low", "medium", "high"]},  # optional: the order of the levels
)
print(fit)  # what the method is, part-worths, importance, fit, then every check
```

`print(fit)` and `pm.explain(fit)` give the same reading. `fit.summary()` is shorter.

## Get the numbers as tables

```python
fit.partworths             # part-worth of every level (whole sample), with SE and CI
fit.importance             # importance in %: 'average' (per person, then averaged) and 'aggregate'
fit.individual_partworths  # one row per person; ready for segmentation
fit.respondent_fit         # R2, adjusted R2, Pearson and Kendall of each person's model
fit.coefficients           # the pooled regression
fit.fit_stats              # R2, F test, profile-level Pearson r and Kendall tau
fit.ideal_profile, fit.ideal_utility
```

## Ranks instead of ratings

If 1 means "best", say so; plainmetrics turns ranks into scores (score = number of profiles + 1 - rank), as
R's `conjoint::caRankToScore` does.

```python
fit = pm.conjoint(data, "rank", ["price", "brand"], respondent="id", response_type="rank")
```

## Dummy coding instead of effects coding

```python
fit = pm.conjoint(tea, "rating", ["price", "variety", "kind", "aroma"], respondent="respondent", coding="dummy")
```

With dummy coding the first level of each attribute is 0 and the others are compared with it. Importance and
predictions do not change.

## Check that price utility falls as price rises

```python
fit = pm.conjoint(tea, "rating", ["price", "variety", "kind", "aroma"], respondent="respondent",
                  levels={"price": ["low", "medium", "high"]}, ordered={"price": "decreasing"})
[r for r in fit.checks if r.key == "conjoint_reversals"]
```

## Holdout profiles

Mark ratings that should not be used for estimation with a True/False column. They are used only to test the
predictions (Pearson, Kendall's tau and hit rate).

```python
tea["holdout"] = tea["profile"].isin([11, 12, 13])
fit = pm.conjoint(tea, "rating", ["price", "variety", "kind", "aroma"], respondent="respondent", holdout="holdout")
fit.holdout_stats
```

## Market simulation

```python
products = {
    "Premium leafy": {"price": "high", "variety": "black", "kind": "leafy", "aroma": "yes"},
    "Budget bags": {"price": "low", "variety": "black", "kind": "bags", "aroma": "no"},
}
sim = fit.simulate(products)  # first choice, share of preference (BTL) and logit
print(sim)
sim.shares
sim.plot()
```

`fit.utility(products)` gives the total utility (predicted rating) of any profile;
`fit.utility(products, individual=True)` gives one row per person. To copy R's `conjoint::caLogit` exactly,
use `fit.simulate(products, rules="logit", exclude_negative_logit=True)`.

## Cluster-robust standard errors

Each person gives many ratings, so the pooled standard errors are a little too narrow. With `respondent`,
cluster-robust ones are always in `fit.coefficients["se_robust"]`; `robust=True` bases the intervals on them.

```python
fit = pm.conjoint(tea, "rating", ["price", "variety", "kind", "aroma"], respondent="respondent", robust=True)
```

## Remove careless respondents (as a sensitivity check)

```python
fit.poor_fit                   # people whose adjusted R2 is 0 or less, or who gave one rating to everything
fit2 = fit.without_poor_fit()  # the same analysis without them
fit.importance, fit2.importance
```

## Look for segments

```python
parts = fit.individual_partworths.drop(columns="constant")
# cluster the part-worths, e.g. with pm.kmeans(parts, k=3), then describe each group
```

## Choice-based conjoint (CBC)

Long form again: one row per alternative shown, a 0/1 column for the chosen one, and a column that numbers the
choice sets.

```python
train = pm.datasets.load("train_choice")  # 235 travellers, 2,929 choices between two trips
cbc = pm.choice_conjoint(
    train,
    "chosen",
    ["time", "change", "comfort"],
    choice_set="choice_set",
    respondent="respondent",          # standard errors clustered by person
    price="price",                    # numeric price -> willingness to pay
    linear=["time", "change"],        # entered as numbers, one coefficient each
    levels={"comfort": ["low", "medium", "high"]},
)
print(cbc)
cbc.coefficients  # coefficient, model SE, robust SE, z, p, CI
cbc.wtp           # willingness to pay with delta-method CIs
cbc.fit_stats     # log-likelihood, LR test, McFadden pseudo R2, hit rate
cbc.simulate({"A": {"time": 120, "change": 0, "comfort": "high", "price": 20},
              "B": {"time": 150, "change": 1, "comfort": "low", "price": 12}})
```

## A "none of these" option

Add a row per set for the no-choice alternative and mark it in a True/False column (its attribute cells can be
empty):

```python
cbc = pm.choice_conjoint(data, "chosen", ["brand", "size"], choice_set="task", respondent="id",
                         price="price", none="is_none")
cbc.coefficients.loc["none"]   # how attractive buying nothing is
cbc.simulate(products, include_none=True)   # shares that include people who buy nothing
```

## Build the profiles for a new study

```python
design = pm.conjoint_design({"price": ["15k", "20k", "25k"], "size": ["S", "M", "L"],
                             "sugar": ["less", "normal", "extra"], "ice": ["less", "normal", "extra"]},
                            n_profiles=9)
print(design)        # D-efficiency (100% here: an orthogonal array like the L9), balance, checks
design.profiles      # the 9 profiles to show
```

Leave `n_profiles` out for the full factorial.

## Plots

```python
fit.plot("partworths")   # one bar chart per attribute
fit.plot("importance")
fit.plot("fit")          # each person's R2
cbc.plot("wtp")
```

## Decide what to do about the checks

```python
print(pm.advise(fit))    # e.g. segments or not, removing careless respondents, reversed price utility
print(pm.advise(cbc))
```

## Write it up

```python
print(fit.write_up())          # English
print(fit.write_up("id"))      # Bahasa Indonesia
print(fit.explain(language="id"))
```
