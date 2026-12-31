# Reference: group comparisons, nonparametric and post-hoc tests

Every function returns a `TestResult` (a `Result` with English and Bahasa
Indonesia text, an effect size with its confidence interval, and sometimes a
`table`) or a `Report` of several. All numbers are checked in the test suite
against the reference named here.

Common arguments: `alpha` (default 0.05), `conf_level` (0.95),
`alternative` (`"two-sided"`, `"greater"`, `"less"`). Groups can be given as
separate arrays, a dict, or `data=` with `y=` and `group=` columns.

## t-tests

| Function | What it tests | Effect sizes | Reference |
|---|---|---|---|
| `ttest(x, y=None, mu=, paired=, equal_var=)` | one call for all t-tests | as below | R `t.test` |
| `one_sample_ttest(x, mu)` | average vs a target | Cohen's d, Hedges' g (CIs) | `t.test`, `effectsize::cohens_d` |
| `independent_ttest(a, b, equal_var=False)` | two separate groups (Welch by default) | Cohen's d, Hedges' g | `t.test`, `effectsize` |
| `paired_ttest(x, y)` | two measurements of the same cases | Cohen's d_z, Hedges' g | `t.test(paired = TRUE)` |

## ANOVA family

| Function | What it tests | Reference |
|---|---|---|
| `anova_oneway(..., method="classic" / "welch" / "brown-forsythe")` | 3+ group averages; eta, omega, epsilon squared, Cohen's f | `oneway.test`, `effectsize`, statsmodels |
| `anova(data, y, between, covariates=, typ=3)` | factorial ANOVA / ANCOVA, Type I, II, III | `car::Anova` (contr.sum) |
| `ancova(data, y, group, covariates)` | adds slopes check and adjusted means | `car::Anova`, `emmeans` |
| `rm_anova(data, y, within, subject, between=, correction="auto")` | repeated measures and mixed designs; Mauchly, Greenhouse-Geisser, Huynh-Feldt; partial and generalized eta squared | `afex::aov_ez`, `car` |
| `manova(data, outcomes, between, typ=3, statistic="Pillai")` | several outcomes together; all four statistics | `summary.manova`, `car::Manova` |
| `box_m`, `levene` (center median/mean/trimmed), `bartlett`, `group_assumptions` | assumption checks | `biotools::boxM`, `car::leveneTest`, `bartlett.test` |

## Counts and categories

| Function | Reference |
|---|---|
| `chi_square` (Pearson or likelihood ratio, Yates for 2 x 2; Cramer's V with CI; adjusted residuals) | `chisq.test`, `effectsize::cramers_v` |
| `chi_square_gof` (Cohen's w) | `chisq.test(p = )` |
| `fisher_exact` (2 x 2 with exact odds-ratio CI; any r x c, exact enumeration) | `fisher.test` |
| `mcnemar` (exact or chi-square), `bowker`, `stuart_maxwell` | `mcnemar.test`, `binom.test`, `coin::mh_test` |
| `cochran_q` (Kendall's W) | `rstatix::cochran_qtest` |
| `cochran_armitage`, `linear_by_linear` | `prop.trend.test`, `coin::lbl_test` |
| `cochran_mantel_haenszel` (common odds ratio, Breslow-Day) | `mantelhaen.test`, statsmodels |
| `binomial_test` (Clopper-Pearson CI, Cohen's h) | `binom.test` |

## Nonparametric tests

| Function | Question | Reference |
|---|---|---|
| `sign_test` | median vs mu, or paired direction | `binom.test`, `coin::sign_test` |
| `wilcoxon_signed_rank` | one sample or paired; exact or normal; Hodges-Lehmann CI; matched rank-biserial | `wilcox.test`, `effectsize` |
| `mann_whitney` | two groups; W, rank-biserial (= Cliff's delta), probability of superiority, HL shift | `wilcox.test`, `effectsize` |
| `brunner_munzel` | two groups, unequal spreads | scipy |
| `kruskal_wallis` | k groups; epsilon squared (bootstrap CI), eta squared (H) | `kruskal.test`, `effectsize`, `rstatix` |
| `van_der_waerden`, `savage_test` | k groups, normal and exponential scores | `coin::normal_test`, `coin::savage_test` |
| `moods_median` | k medians | `chisq.test` on the median table |
| `jonckheere_terpstra` | ordered groups; exact or normal | `kSamples::jt.test` |
| `friedman`, `quade`, `page_trend`, `kendalls_w` | blocked designs | `friedman.test`, `quade.test`, scipy |
| `fligner_killeen`, `ansari_bradley`, `mood_scale`, `siegel_tukey`, `klotz_test`, `conover_squared_ranks` | spread | `fligner.test`, `ansari.test`, `mood.test`, `coin` |
| `ks_test`, `cramer_von_mises`, `anderson_ksamp` | whole distributions | `ks.test`, `goftest::cvm.test`, `kSamples::ad.test` |
| `runs_test`, `wald_wolfowitz`, `mann_kendall`, `cox_stuart` | randomness and trend | `tseries::runs.test`, `cor.test`, `binom.test` |
| `spearman`, `kendall` (tau-b, tau-c), `goodman_kruskal_gamma`, `somers_d` | rank correlation with CIs | `cor.test`, scipy |
| `permutation_test`, `bootstrap_test`, `bootstrap_ci` | resampling (seeded) | `coin::oneway_test`, Efron & Tibshirani (1993) |
| `theil_sen`, `cliffs_delta`, `vargha_delaney_a`, `hodges_lehmann` | robust slope and effect sizes | scipy, `effectsize`, `wilcox.test` |

`cramer_von_mises(x)` with one series (or a fitted model) and no `dist=` or `params=` checks the bell shape, with the mean and spread estimated from the data (`nortest::cvm.test`, see the normality page). Give `dist=` or `params=` to test against a fully named distribution (`goftest::cvm.test`), or a second sample to compare two samples.

## Post-hoc tests

`posthoc(..., method=, p_adjust_method="holm", control=None)` for separate
groups; `posthoc_blocks(wide, method=)` for repeated measures;
`posthoc_cochran(binary)`; `posthoc_proportions(successes, totals)`;
`p_adjust(p, method)` (as R's `p.adjust`).

| Method | When | Reference |
|---|---|---|
| `tukey` | all pairs, equal spreads | `TukeyHSD` |
| `lsd`, `bonferroni`, `sidak`, `holm`, `hochberg`, `hommel`, `BH`, `BY` | pooled t with an adjustment | `pairwise.t.test` |
| `scheffe` | any contrast | PMCMRplus (via scikit-posthocs) |
| `snk`, `regwq` | stepwise range tests | `mutoss::snk`, `mutoss::regwq` |
| `duncan` | stepwise, harmonic mean n | Harter (1960) table, PMCMRplus |
| `gt2`, `gabriel`, `dunnett-t3` | studentized maximum modulus | `mvtnorm` |
| `dunnett` | each group vs a control | `multcomp` |
| `games-howell`, `tamhane`, `welch-t` | unequal spreads | `rstatix`, PMCMRplus |
| `dunn`, `conover`, `nemenyi`, `dscf`, `van-der-waerden`, `mann-whitney`, `dunn-control` | after Kruskal-Wallis | `rstatix::dunn_test`, PMCMRplus, `pairwise.wilcox.test` |
| blocks: `nemenyi`, `conover`, `siegel`, `miller`, `quade`, `wilcoxon`, `paired-t` | after Friedman, Quade, RM ANOVA | PMCMRplus, `pairwise.wilcox.test`, `pairwise.t.test` |

## Choosing and one-call helpers

- `which_test(data=None, y=, group=, outcome=, groups=, paired=, normal=, equal_spread=, min_group_size=, ordered_groups=)` returns a `Decision`.
- `which_posthoc(after=, equal_spread=, equal_sizes=, control=, planned=, complex_contrasts=)` returns a `Decision`.
- `compare(data, y, group, subject=None, control=None)` checks, chooses, tests and runs the post-hoc test.
- `advise(pm.group_assumptions(...))` weighs the assumption checks and suggests the test.
- Plots: `plot_groups`, `plot_interaction`, `plot_posthoc`.

## Known differences from R

- Hodges-Lehmann intervals with ties: R finds them with `uniroot`, which can
  stop inside a flat step of the step function; plainmetrics finds the exact
  step. Without ties (the exact case) both agree exactly.
- Fisher's odds-ratio interval: R's `uniroot` tolerance gives about four
  significant digits; plainmetrics solves to full precision.
- Dunnett p-values come from numerical integration of the multivariate t
  (as `multcomp`), accurate to about three decimals in both.
- Anderson-Darling k-sample p-values interpolate Scholz and Stephens' table
  (as scipy); `kSamples` uses a longer table. They agree to about two
  significant digits.
