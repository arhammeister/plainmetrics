# Tutorial: compare groups, step by step

This tutorial walks through one small study from start to finish. A company
trained three groups of sales staff in different ways (`L`, `M`, `H`) and
counted the deals each person closed. Did the training make a difference?

We use R's `warpbreaks` data as a stand-in: `breaks` is the outcome and
`tension` the three groups.

```python
import pandas as pd
import plainmetrics as pm

df = pd.read_csv("warpbreaks.csv")  # columns: breaks, wool, tension
```

## Step 1: look before you test

```python
fig = pm.plot_groups(df, y="breaks", group="tension")
```

Each box shows the middle half of a group, the dots show every value, and
the blue diamond shows the average with its 95% confidence interval.

## Step 2: check the assumptions

```python
print(pm.group_assumptions(df, y="breaks", group="tension"))
```

This runs a Shapiro-Wilk test in each group (are the values bell-shaped?)
and the Brown-Forsythe test (do the groups have the same spread?), and
counts outliers.

## Step 3: let plainmetrics choose the test

```python
print(pm.which_test(df, y="breaks", group="tension"))
```

You get the options (A, B, C, D), when each fits, what it gains and costs,
code to run it, and a suggestion with the reason and its sources.

## Step 4: run it, with the post-hoc test, in one call

```python
report = pm.compare(df, "breaks", "tension")
print(report)
```

`compare()` checks the assumptions, runs the chosen test (for example
Welch's ANOVA), and when that finds a clear difference, runs the right
post-hoc test (Games-Howell after Welch's ANOVA, Dunn after Kruskal-Wallis)
to show which pairs differ.

## Step 5: read the result

Every result says what was checked, the numbers, the verdict, what it means
and what to do next, with an effect size and its confidence interval:

```text
[sig] Welch's ANOVA
Checks: Whether the averages of 3 separate groups differ. ...
Numbers: F = 5.802, p-value = 0.007, alpha = 0.05, eta squared = 0.220 (95% CI 0.040 to 0.395), large
Verdict: The 3 group averages are not all the same (F(2, 32.32) = 5.802, p = 0.007). ...
```

`[sig]` marks a clear difference and `[ns]` no clear difference. Add
`level="student"` to `explain()` to see how the verdict follows from the
numbers, or `language="id"` for Bahasa Indonesia.

## Step 6: report it

```python
r = pm.anova_oneway(df, y="breaks", group="tension", method="welch")
r.statistic, r.details["df1"], r.details["df2"], r.p_value
r.effect  # eta squared with its confidence interval
```

Next: the [how-to recipes](../how-to/group-tests.md) cover paired data,
counts, ranks and every post-hoc test.
