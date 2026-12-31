# How to compare groups

Short recipes. Each returns a result you can `print()`. For every option see
the [reference](../reference/group-tests.md); for why the defaults are what
they are, see the [explanation](../explanation/choosing-tests.md).

## Two separate groups

```python
pm.ttest(a, b)                       # Welch's t-test (the safe default)
pm.ttest(a, b, equal_var=True)       # Student's t-test
pm.ttest(data=df, y="score", group="class")
pm.mann_whitney(a, b)                # rank-based; Hodges-Lehmann shift with CI
pm.brunner_munzel(a, b)              # rank-based, safe with unequal spreads
pm.permutation_test(a, b)            # exact or Monte Carlo, no shape assumption
```

## One group against a target

```python
pm.ttest(x, mu=70)
pm.wilcoxon_signed_rank(x, mu=70)
pm.sign_test(x, mu=70)               # median with a distribution-free CI
```

## The same cases measured twice

```python
pm.ttest(before, after, paired=True)
pm.wilcoxon_signed_rank(before, after)
pm.sign_test(before, after)
pm.mcnemar(table)                    # yes/no answers before and after
```

## Three or more separate groups

```python
pm.anova_oneway(df, y="score", group="class")                    # classic
pm.anova_oneway(df, y="score", group="class", method="welch")    # unequal spreads
pm.kruskal_wallis(df, y="score", group="class")                  # ranks
pm.jonckheere_terpstra(low, mid, high, alternative="greater")    # ordered groups
```

## Which pairs differ (post-hoc tests)

```python
pm.posthoc(df, y="score", group="class")                          # Tukey HSD
pm.posthoc(df, y="score", group="class", method="games-howell")   # unequal spreads
pm.posthoc(df, y="score", group="class", method="dunn")           # after Kruskal-Wallis
pm.posthoc(df, y="score", group="class", method="dunnett", control="placebo")
print(pm.which_posthoc("anova", equal_spread=False))              # help choosing
```

All methods: `tukey`, `lsd`, `bonferroni`, `sidak`, `holm`, `hochberg`,
`hommel`, `BH`, `BY`, `scheffe`, `snk`, `duncan`, `regwq`, `gt2`, `gabriel`,
`dunnett`, `games-howell`, `tamhane`, `dunnett-t3`, `welch-t`, `dunn`,
`conover`, `nemenyi`, `dscf`, `mann-whitney`, `van-der-waerden`,
`dunn-control`.

## Several conditions on the same cases

```python
pm.rm_anova(long_df, y="score", within="time", subject="id")       # with Mauchly, GG and HF
pm.rm_anova(long_df, y="score", within="time", subject="id", between="group")  # mixed ANOVA
pm.friedman(wide_df)              # rows = cases, columns = conditions
pm.quade(wide_df)
pm.page_trend(wide_df)            # ordered conditions
pm.posthoc_blocks(wide_df, method="nemenyi")
```

## Two or more factors, covariates, several outcomes

```python
pm.anova(df, y="sales", between=["region", "promo"])              # Type III by default
pm.ancova(df, y="post", group="method", covariates="pre")         # adjusted means and slopes check
pm.manova(df, ["sat", "loyalty"], between="segment")              # Pillai, Wilks, Hotelling, Roy
pm.plot_interaction(df, "sales", "region", "promo")
```

## Counts and categories

```python
pm.chi_square(df, x="gender", y="choice")      # Cramer's V and adjusted residuals
pm.fisher_exact(table)                         # exact, any table size
pm.chi_square_gof([20, 30, 50], probs=[0.3, 0.3, 0.4])
pm.cochran_q(binary_df)                        # yes/no in 3+ conditions
pm.cochran_armitage(table)                     # trend in a share
pm.cochran_mantel_haenszel(list_of_2x2)        # controlling for strata
pm.posthoc_proportions(successes, totals)      # which shares differ
```

## Spreads, shapes and trends

```python
pm.levene(a, b, c)            # Brown-Forsythe (median) by default
pm.fligner_killeen(a, b, c)   # robust to non-normal data
pm.ansari_bradley(a, b); pm.mood_scale(a, b); pm.siegel_tukey(a, b)
pm.ks_test(a, b); pm.cramer_von_mises(a, b); pm.anderson_ksamp(a, b, c)
pm.runs_test(series); pm.mann_kendall(series); pm.cox_stuart(series)
```

## Correlation without a straight-line assumption

```python
pm.spearman(x, y); pm.kendall(x, y); pm.goodman_kruskal_gamma(x, y); pm.somers_d(x, y)
pm.theil_sen(x, y)            # a slope that outliers cannot drag around
```

## Adjust your own p-values

```python
pm.p_adjust([0.01, 0.04, 0.03], method="holm")   # same as R's p.adjust
```
