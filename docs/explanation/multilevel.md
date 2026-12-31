# Explanation: multilevel models

What a multilevel model is, why each number in `print(fit)` matters, and where
the thresholds come from. Recipes are in the [how-to guide](../how-to/multilevel.md);
every argument is in the [reference](../reference/multilevel.md).

## What the method is

Many datasets come in groups: students in schools, repeated measurements of
the same people, employees in firms, villages in districts. Rows from the same
group tend to be alike. An ordinary regression treats every row as a fresh,
independent piece of information, so with grouped data its standard errors are
too small and its p-values look stronger than they are.

A multilevel model (also called a mixed model, a hierarchical linear model or
a random-effects model) adds the groups to the model:

- **Fixed effects** are the average relationships, the same as the
  coefficients of an ordinary regression: "one more day without sleep goes
  with a 10.5 ms slower reaction, on average".
- **Random effects** say how much groups differ around those averages. A
  *random intercept* gives each group its own starting point; a *random
  slope* gives each group its own effect of a predictor. The model does not
  estimate a separate number for each group as a dummy variable would;
  it estimates how spread out the groups are (a variance), and then predicts
  each group's own value from that.

Two levels are the usual case: level 1 is the rows (students, measurements),
level 2 is the groups (schools, people). Nested groups (classes in schools)
add a third level.

## Estimation: REML or ML

plainmetrics fits the model with statsmodels `MixedLM` by REML (restricted
maximum likelihood) by default. REML corrects the variance estimates for the
fixed effects that were estimated first, much as dividing by n - 1 instead of
n corrects an ordinary variance; it matters most with few groups (McNeish &
Stapleton, 2016). ML (maximum likelihood) is needed to compare models with
different fixed effects, so `compare_multilevel` refits by ML in that case,
as R's `anova()` does (Bates et al., 2015).

## Fixed effects and Satterthwaite degrees of freedom

The test of a fixed effect is a t-test, but how many degrees of freedom it has
is not obvious in a multilevel model: an effect of a school-level predictor is
estimated from 160 schools, not 7,185 students. Satterthwaite's method
approximates the degrees of freedom from how uncertain the variance estimates
are. plainmetrics computes it the way R's lmerTest does (Kuznetsova et al.,
2017): the Hessian (curvature) of the REML or ML deviance with respect to the
variance parameters gives their asymptotic covariance, and the gradient of each
fixed effect's sampling variance with respect to those parameters gives the
degrees of freedom. The Hessian is computed analytically, and it agrees with
lmerTest to about 1e-5 on the lme4 examples. With many groups the
Satterthwaite t-test and the plain z-test agree; with few groups, the t-test
is wider and fairer.

If the Hessian cannot be inverted (variances exactly at the boundary),
plainmetrics falls back to Wald z-tests and says so.

A predictor with several categories has one coefficient per category beyond
the reference. `fit.anova()` tests them together with an F test whose
denominator degrees of freedom come from the multi-dimensional version of
Satterthwaite's method used by lmerTest (Kuznetsova et al., 2017): the
contrast is rotated to independent directions, each direction gets its own
degrees of freedom, and these are combined into one.

`std_estimate` puts each effect in standard deviations (estimate x SD of the
predictor / SD of the outcome), to compare predictors on different scales.

## Random part: variances, SDs and their intervals

The reading turns each variance into a range a student can picture. If the
group effects are bell-shaped, about 95% of groups lie within 1.96 standard
deviations of the average: for the sleepstudy, the slopes of Days run from
about -1.1 to 22.1 ms per day around the average 10.5.

Confidence intervals for the SDs are Wald intervals on the log scale, and for
correlations on the Fisher z (atanh) scale, so they stay inside the possible
range. They use the same asymptotic covariance as the Satterthwaite degrees of
freedom; they equal what you get in R by applying the delta method to
lmerTest's `vcov_varpar`, and for random-intercept models they equal
`nlme::intervals()`. They are approximate, especially for small variances.

`fit.profile_ci()` gives profile-likelihood intervals instead: for each
parameter, the values whose profile deviance (the deviance minimised over all
other parameters) lies within the chi-squared(1) cut-off (3.84 for 95%) of the
minimum. Like lme4's `confint(fit, method = "profile")`, the profile uses the
ML deviance, also for REML fits. Profile intervals need not be symmetric, and
for a variance close to 0 the lower limit is 0, which a Wald interval on the
log scale can never show.

## Singular fits

A fit is *singular* when a variance is estimated as 0 or a correlation as +1
or -1: the data cannot support the random part as written. plainmetrics uses
lme4's rule (`isSingular`: a diagonal element of the relative Cholesky factor
below 1e-4) and also flags correlations beyond +/-0.99, because statsmodels'
optimiser stops just short of the boundary where lme4 reaches it. The usual
remedy is a simpler random part: drop the slope with zero variance, or fit it
uncorrelated (Bates et al., 2015; Matuschek et al., 2017).

## ICC and design effect

The intraclass correlation (ICC) of the empty model (no predictors, only a
random intercept) is the share of the variance that lies between groups:

    ICC = between-group variance / (between-group variance + within-group variance)

It is also the correlation between two rows from the same group. For the High
School and Beyond data it is 0.18 (Raudenbush & Bryk, 2002).

The design effect turns the ICC into a statement about information:

    design effect = 1 + (average group size - 1) x ICC     (Kish, 1965)

A design effect of 8.9 means that an analysis ignoring the schools acts as if
it had almost nine times more independent information than it has. Muthén &
Satorra (1995) suggest that below 2 ignoring the clustering does little harm;
plainmetrics then says that multilevel modelling may not be needed and offers
OLS with cluster-robust standard errors (Cameron & Miller, 2015) as the
simpler alternative. Whether the groups differ at all is tested by a
likelihood-ratio test of the random intercept against an ordinary regression
(REML, as `lmerTest::ranova`), with the p-value halved because a variance
cannot be below 0 (Self & Liang, 1987).

For the fitted model, the adjusted and unadjusted ICC follow
`performance::icc` (Nakagawa et al., 2017): adjusted = random variance /
(random + residual); unadjusted = random variance / (fixed + random +
residual). With random slopes, the random variance counts each slope at the
observed values of its predictor (Johnson, 2014).

## R squared

Marginal R squared is the share of variance explained by the fixed effects;
conditional R squared is the share explained by fixed and random effects
together (Nakagawa & Schielzeth, 2013), as `performance::r2_nakagawa`.

Variance explained can also be read level by level against the empty model:

- **Proportional reduction in variance** (Raudenbush & Bryk, 2002): how much
  the within-group variance and the intercept variance shrink. They can be
  negative, because adding a predictor that varies mainly within groups can
  make the estimated between-group variance grow.
- **Snijders & Bosker (2012) R squared**: level 1 = 1 - (sigma2 +
  tau2) / (sigma2_0 + tau2_0), the improvement in predicting single rows;
  level 2 = 1 - (sigma2 / n + tau2) / (sigma2_0 / n + tau2_0), the improvement
  in predicting group means, with n a typical group size (plainmetrics uses
  the harmonic mean). For models with random slopes, Snijders and Bosker
  advise computing these from the random-intercept version, which
  plainmetrics refits for you.

## Group effects (BLUPs)

BLUPs (best linear unbiased predictions) are each group's predicted
deviation from the average. They are *shrunk* toward 0: a group with few rows,
or a large residual variance, is pulled more toward the average, because there
is less information about it. Their conditional SDs show how uncertain each
prediction is; the caterpillar plot draws them with intervals.

## Random slopes: add, keep or drop?

Leaving out a random slope for an effect that truly varies between groups
makes the p-value of that effect too small (Barr et al., 2013). But a random
part that is too rich for the data does not converge or is singular, and costs
power (Matuschek et al., 2017). plainmetrics tests each candidate slope with a
likelihood-ratio test of the model with and without it.

Because the null hypothesis puts a variance at its lower limit 0, the usual
chi-squared p-value is too large. Adding one random effect to a model with q
correlated random effects adds q + 1 parameters, and the test statistic then
follows a 50:50 mixture of chi-squared distributions with q and q + 1 degrees
of freedom (Self & Liang, 1987; Stram & Lee, 1994; Snijders & Bosker, 2012). Both p-values are reported: `p_value` (mixture) and `p_naive`.

## Checks and their thresholds

| Check | Rule | Source |
| --- | --- | --- |
| Number of groups | below 5: too few to estimate a between-group variance; 5 to 29: usable with REML and Satterthwaite df, group-level variances imprecise; 30 or more: fine (50 or more for precise group-level variances) | McNeish & Stapleton (2016); Maas & Hox (2005) |
| ICC | design effect below 2: clustering matters little | Muthén & Satorra (1995) |
| Singular fit | relative Cholesky diagonal below 1e-4, or correlation beyond +/-0.99 | Bates et al. (2015) |
| Normality of level-1 residuals | Shapiro-Wilk (D'Agostino-Pearson above 5,000 rows); fixed effects are robust to non-normality | Maas & Hox (2004) |
| Normality of random effects | Shapiro-Wilk on the BLUPs, when there are 8 or more groups | Maas & Hox (2004) |
| Equal spread across groups | Brown-Forsythe (median-centred Levene) test of the residuals by group | |
| Centring | flagged when a row-level predictor's group means differ more than chance (one-way ANOVA, p < 0.05), 5% to 95% of its variation is between groups, and its group mean is not in the model (a plainmetrics rule of thumb) | Enders & Tofighi (2007) |

## Centring

A row-level predictor such as a student's SES often differs between groups
too (some schools are richer). Its slope in a model without the group mean
mixes the within-school effect and the between-school effect, which can
differ a lot (in the High School and Beyond data, 2.19 within schools and
5.25 for the school mean). Enders & Tofighi (2007) recommend:

- **Centring within groups** (subtract each group's mean) and adding the group
  mean as a level-2 predictor, when the within-group effect is the question.
  `pm.group_center()` makes both columns.
- **Grand-mean centring** (subtract the overall mean) for an effect adjusted
  for the other predictors, or when a level-2 effect controlling for the
  level-1 predictor is the question. It also makes the intercept meaningful
  when 0 is outside the observed range.

## How plainmetrics was checked

Every number was compared with R 4.3.3 (lme4 1.1-35.1, lmerTest 3.1-3,
performance 0.10.8, nlme 3.1-164) on the shipped datasets; the tests name the
R code next to each number. One deliberate difference: for an *uncorrelated*
random slope (`(x || g)` in lme4), performance 0.10.8 leaves the slope's
variance out of its random-effect variance, while plainmetrics counts it, as
performance itself does for a correlated slope (Johnson, 2014); the ICC and R
squared of such models therefore differ from performance's.

## References

- Barr, D. J., Levy, R., Scheepers, C., & Tily, H. J. (2013). Random effects structure for confirmatory hypothesis testing: Keep it maximal. Journal of Memory and Language, 68(3), 255-278.
- Bates, D., Mächler, M., Bolker, B., & Walker, S. (2015). Fitting linear mixed-effects models using lme4. Journal of Statistical Software, 67(1), 1-48.
- Cameron, A. C., & Miller, D. L. (2015). A practitioner's guide to cluster-robust inference. Journal of Human Resources, 50(2), 317-372.
- Enders, C. K., & Tofighi, D. (2007). Centering predictor variables in cross-sectional multilevel models: A new look at an old issue. Psychological Methods, 12(2), 121-138.
- Johnson, P. C. D. (2014). Extension of Nakagawa & Schielzeth's R2GLMM to random slopes models. Methods in Ecology and Evolution, 5(9), 944-946.
- Kish, L. (1965). Survey Sampling. Wiley.
- Kuznetsova, A., Brockhoff, P. B., & Christensen, R. H. B. (2017). lmerTest package: Tests in linear mixed effects models. Journal of Statistical Software, 82(13), 1-26.
- Maas, C. J. M., & Hox, J. J. (2004). Robustness issues in multilevel regression analysis. Statistica Neerlandica, 58(2), 127-137.
- Maas, C. J. M., & Hox, J. J. (2005). Sufficient sample sizes for multilevel modeling. Methodology, 1(3), 86-92.
- Matuschek, H., Kliegl, R., Vasishth, S., Baayen, H., & Bates, D. (2017). Balancing Type I error and power in linear mixed models. Journal of Memory and Language, 94, 305-315.
- McNeish, D. M., & Stapleton, L. M. (2016). The effect of small sample size on two-level model estimates: A review and illustration. Educational Psychology Review, 28(2), 295-314.
- Muthén, B. O., & Satorra, A. (1995). Complex sample data in structural equation modeling. Sociological Methodology, 25, 267-316.
- Nakagawa, S., & Schielzeth, H. (2013). A general and simple method for obtaining R2 from generalized linear mixed-effects models. Methods in Ecology and Evolution, 4(2), 133-142.
- Nakagawa, S., Johnson, P. C. D., & Schielzeth, H. (2017). The coefficient of determination R2 and intra-class correlation coefficient from generalized linear mixed-effects models revisited and expanded. Journal of the Royal Society Interface, 14(134), 20170213.
- Raudenbush, S. W., & Bryk, A. S. (2002). Hierarchical Linear Models: Applications and Data Analysis Methods (2nd ed.). Sage.
- Self, S. G., & Liang, K.-Y. (1987). Asymptotic properties of maximum likelihood estimators and likelihood ratio tests under nonstandard conditions. Journal of the American Statistical Association, 82(398), 605-610.
- Snijders, T. A. B., & Bosker, R. J. (2012). Multilevel Analysis: An Introduction to Basic and Advanced Multilevel Modeling (2nd ed.). Sage.
- Stram, D. O., & Lee, J. W. (1994). Variance components testing in the longitudinal mixed effects model. Biometrics, 50(4), 1171-1177.
