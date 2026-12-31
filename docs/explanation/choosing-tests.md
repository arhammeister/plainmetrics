# Explanation: choosing a test for group comparisons

## Why Welch is the default

The classic t-test and ANOVA assume every group has the same spread. When
spreads differ and group sizes differ too, their p-values can be badly wrong.
Welch's versions drop that assumption. When spreads really are equal they
lose almost nothing, so plainmetrics uses Welch's t-test by default and
`which_test()` suggests Welch's ANOVA (Delacre, Lakens and Leys, 2017;
Delacre and others, 2019).

## Averages or ranks?

Tests on averages (t-tests, ANOVA) answer "is the average different?" Rank
tests (Mann-Whitney, Kruskal-Wallis) answer "do values in one group tend to
be higher?" Rank tests do not need bell-shaped data and shrug off outliers.
With 30 or more values per group, averages become close to bell-shaped
anyway, so tests on averages are usually fine (Fagerland, 2012). With small,
skewed groups or ordered ratings, rank tests fit better. Mann-Whitney tests
medians only when both groups have the same shape; Brunner-Munzel drops that
assumption.

## Why post-hoc tests adjust p-values

Each test at alpha = 0.05 has a 5% chance of a false alarm. Six pairs of
four groups give six chances, so the chance of at least one false alarm is
far above 5%. Post-hoc methods keep that overall chance at 5%. Tukey does
this exactly for all pairs; Dunnett for comparisons with one control; Holm
for any set of tests and always beats Bonferroni; Benjamini-Hochberg instead
controls the share of false findings, which suits many exploratory tests.

## Effect sizes and their intervals

A p-value says whether a difference is clear, not how big it is. Every
result reports an effect size with a confidence interval: Cohen's d for two
averages, eta squared for ANOVA, the rank-biserial correlation for rank
tests, Cramer's V for tables. Size words follow Cohen (1988): for d, 0.2 is
small, 0.5 medium and 0.8 large.

## Exact or approximate p-values

Rank tests have exact p-values for small samples without ties, and plainmetrics
uses them in the same cases as R (`method="auto"`). With ties, or larger
samples, the normal approximation with a continuity correction is used.
Resampling tests (`permutation_test`, `bootstrap_ci`) are seeded so the same
data always give the same answer.

## Sources

Brunner and Munzel (2000); Cohen (1988); Conover (1999); Delacre, Lakens and
Leys (2017); Delacre and others (2019); Dunn (1964); Fagerland (2012); Games
and Howell (1976); Hollander, Wolfe and Chicken (2014); Maxwell, Delaney and
Kelley (2018). Full references are in `pm.which_test(...).references`.
