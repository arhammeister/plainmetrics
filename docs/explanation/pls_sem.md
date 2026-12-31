# Explanation: PLS-SEM, step by step

This page explains what `pm.pls_sem()` does, why each number matters and
where every threshold comes from. Recipes: [how-to](../how-to/pls_sem.md).
Every argument and table: [reference](../reference/pls_sem.md). Bahasa
Indonesia: [tutorial](../id/pls_sem.md).

## What PLS-SEM is

Many theses measure ideas that cannot be observed directly, such as
satisfaction, trust or loyalty, with several questionnaire items each. These
ideas are called **constructs** (or latent variables). A PLS-SEM model has two
parts:

- the **measurement model** (outer model): which items measure which
  construct;
- the **structural model** (inner model): which constructs affect which.

PLS-SEM (partial least squares structural equation modelling) turns the items
of each construct into one score, a weighted sum of the items, and then runs
regressions between the scores. It needs no normal distribution, copes with
small and moderate samples and with formative constructs, and focuses on
explaining and predicting the outcomes (Hair et al., 2022).

### Reflective, formative and single-item constructs

- **Reflective** (`=~`, mode A): the items are interchangeable signs of the
  construct; if satisfaction rises, all satisfaction items rise. The items
  should correlate highly.
- **Formative** (`<~`, mode B): the items are different parts that together
  form the construct, such as price, service and location forming store image.
  They need not correlate, and dropping one changes what the construct means.
- **Single item**: one question measures the construct (`CUSA =~ cusa`).

## How the numbers are computed

The PLS algorithm (Lohmöller, 1989) alternates two steps until the outer
weights stop changing:

1. **Outer step**: each construct score is a weighted sum of its standardized
   items.
2. **Inner step**: each construct gets a proxy from the constructs it is
   connected to. The *path* scheme (default) weights predecessors by
   regression coefficients and successors by correlations; the *factor*
   scheme uses correlations; the *centroid* scheme uses only the sign of the
   correlations. The three give very similar results.
3. **New outer weights**: mode A takes the correlation of each item with the
   proxy; mode B the regression weights of the proxy on the items. The weights
   are scaled so each score has variance 1.

The algorithm stops when the sum of absolute changes of the weights is below
`tol` (1e-7). Then **loadings** are the correlations of items with their
construct score and **path coefficients** are regressions among the scores.
This is exactly seminr 2.6.0's algorithm (`estimate_pls` with `composite()`
constructs), which reproduces the numbers of the PLS-SEM primer.

## Step 1: reflective measurement

| Number | What it is | Rule of thumb | Source |
|---|---|---|---|
| Loading | Correlation of an item with its construct. Squared, it is the **indicator reliability**: the share of the item explained by the construct. | 0.708 or more (0.708 squared = 0.50). 0.40 to 0.708: remove only if that lifts AVE or composite reliability above its threshold and the item is not needed for content validity. Below 0.40: remove. | Hair et al. (2022, ch. 4); Hair, Risher et al. (2019) |
| Cronbach's alpha | Internal consistency assuming equal loadings; a lower bound. | 0.70 or more (0.60 to 0.70 acceptable in exploratory research) | Hair et al. (2022) |
| rho_C (composite reliability) | Internal consistency weighted by loadings; an upper bound. | 0.70 to 0.95; 0.95 or more means near-duplicate items | Hair et al. (2022) |
| rho_A | Reliability of Dijkstra and Henseler, usually between alpha and rho_C, the best single estimate. | 0.70 to 0.95 | Dijkstra & Henseler (2015) |
| AVE (average variance extracted) | Mean of the squared loadings: how much of its items' variation the construct explains on average. | 0.50 or more | Fornell & Larcker (1981); Hair et al. (2022) |

## Step 2: discriminant validity

Constructs must be really different from each other.

- **HTMT** (heterotrait-monotrait ratio) divides the average correlation
  between items of two different constructs by the geometric mean of the
  average correlations within each construct. Near 1, the two constructs
  behave like one. Use 0.85 for clearly distinct concepts and 0.90 for
  similar ones (Henseler et al., 2015). Better still, judge the upper bound of
  the bootstrap interval (Franke & Sarstedt, 2019; Hair et al., 2022): the
  check uses the one-sided 95% upper bound, `upper_95`. As in seminr, absolute
  correlations are used.
- **Fornell-Larcker criterion**: the square root of a construct's AVE should
  exceed its correlations with the other constructs (Fornell & Larcker, 1981).
  Henseler et al. (2015) showed it often misses problems, so it is reported
  as a supplement.
- **Cross-loadings**: each item should correlate most with its own construct.
  Weak on its own, but it points to the item behind an HTMT problem.

HTMT and Fornell-Larcker are meant for reflective constructs, so the checks
use reflective and single-item constructs; `fit.htmt` still holds every pair,
as seminr shows it.

## Step 1b: formative measurement

| Number | What it is | Rule of thumb | Source |
|---|---|---|---|
| Outer VIF | How much an item is predicted by the other items of the same construct. | Below 3 fine; 3 to 5 possibly a problem; 5 or more critical | Hair et al. (2022, ch. 5) |
| Outer weight | The item's own (relative) contribution, with its bootstrap interval. | Significant: keep | Hair et al. (2022, ch. 5) |
| Outer loading | The item's total (absolute) contribution. | A non-significant weight with a loading of 0.50 or more: keep. Loading below 0.50 and not significant: consider removing, only if theory allows. | Cenfetelli & Bassellier (2009); Hair et al. (2022) |

Reliability, AVE and HTMT do not apply to formative constructs; the
reliability table shows NaN for them. Convergent validity of a formative
construct is checked with a redundancy analysis against a global item (see the
how-to).

## Step 3: the structural model

| Number | What it is | Rule of thumb | Source |
|---|---|---|---|
| Inner VIF | Overlap of the constructs that predict the same outcome. | Below 3 fine; 3 to 5 possibly a problem; 5 or more critical | Hair et al. (2022, ch. 6) |
| Path coefficient | Standardized effect: standard deviations the outcome moves when the predictor moves one, others fixed. | Significant when the bootstrap interval leaves out 0 | Hair et al. (2022, ch. 6) |
| R-squared | Share of an outcome's variation explained by its predictors. | 0.75 substantial, 0.50 moderate, 0.25 weak; depends on the field | Hair et al. (2011; 2022) |
| Adjusted R-squared | R-squared corrected for the number of predictors. | | |
| f-squared | Drop in R-squared when one predictor is removed and the model refitted, over the unexplained part. | 0.02 small, 0.15 medium, 0.35 large | Cohen (1988) |
| AIC, BIC | Information criteria of each outcome's regression, for comparing models (lower is better), with seminr's formulas. | | |

### Significance by bootstrapping

PLS-SEM does not assume a distribution, so standard errors come from the
**bootstrap**: rows are drawn with replacement, the model is refitted
(5,000 times by default, as Hair et al., 2022, recommend), and the spread of
the estimates is the standard error. Reported for every path, weight,
loading, HTMT, total and indirect effect:

- `se`: standard deviation of the bootstrap estimates;
- `t`: estimate divided by `se`;
- `p`: two-sided p-value from `t` with the normal curve, which is what the
  1.65 / 1.96 / 2.57 critical values used by Hair et al. (2022) assume;
- `p_boot`: the share of resamples on the other side of zero, times two, as
  seminr reports it;
- `ci_low`, `ci_high`: percentile interval (R's default quantile).

Significance (`significant`) is read from the interval. Near the 0.05 line the
interval and the normal-curve p-value can disagree slightly; the reading says
so, and Hair et al. (2022) advise going by the interval. When missing answers
are replaced by the mean, they are replaced within each resample, as seminr
does. Resamples that cannot be estimated (for example an item with no
variation in that resample) are dropped and counted.

### Mediation

An **indirect effect** is the product of the paths along a chain, such as
COMP -> CUSA -> CUSL. Its bootstrap interval needs no normality, unlike the
Sobel test. The type of mediation follows Zhao, Lynch and Chen (2010), as in
Hair et al. (2022, ch. 7): if the indirect and the direct effect are both
significant, mediation is *complementary* (same sign) or *competitive*
(opposite signs), which are partial mediation; only the indirect effect:
*indirect-only* (full mediation); only the direct effect: *direct-only*; none:
*no effect*.

### Moderation

A **moderator** changes the strength of an effect, for example switching
costs weakening the effect of satisfaction on loyalty. `pm.pls_sem` uses the
**two-stage approach**, which Hair et al. (2022, ch. 7) recommend as the
default: a first model without the interaction gives the construct scores,
their product becomes the single item of the interaction term, and the second
stage estimates the full model. As in seminr, the interaction score keeps the
standard deviation of the product (its loading equals that standard
deviation), so the interaction path reads as the change in the predictor's
effect when the moderator rises by one standard deviation. The **simple
slopes** give the predictor's effect at the moderator's mean and one standard
deviation below and above: slope = predictor path + interaction path x level.
Interaction effects are usually small, so Hair et al. (2022), following
Kenny, describe f-squared of 0.005, 0.01 and 0.025 as small, medium and large.
The f-squared of the predictor and the moderator themselves is not defined in
a model with their interaction (seminr reports none either).

## Step 4: predictive power (PLSpredict)

R-squared shows how well the model explains the data it was fitted on.
**PLSpredict** (Shmueli et al., 2016; 2019) asks how well it predicts cases it
has not seen: the data are split into k folds (10), each fold is predicted
from a model estimated on the others, and this is repeated (10 times).

1. **Q2_predict** = 1 - (squared prediction errors of PLS) / (squared errors
   of the training-sample mean). Above 0 means PLS beats the naive mean.
2. Compare the prediction errors of PLS with a linear regression (LM) of the
   same items on the antecedents' items. Use **RMSE**, or **MAE** when the
   prediction errors are highly skewed (`error_skew` in the metrics). PLS better
   on all items: high predictive power; on the majority: medium; on a
   minority: low; on none: no predictive power (Shmueli et al., 2019).

The default technique, "DA", predicts each construct from its direct
antecedents (seminr's default); "EA" predicts from the exogenous constructs
only.

## Higher-order constructs

A higher-order construct is built from lower-order constructs, such as
"Perception" from "Quality" and "Value". `pm.pls_sem` uses the **disjoint
two-stage approach** (Sarstedt et al., 2019), as seminr's
`higher_composite(..., method = two_stage)`:

1. First stage: the higher-order construct is replaced by its lower-order
   constructs (its antecedents point to each of them; each points to its
   outcomes). Their scores are saved, and their measurement is judged here
   (`fit.first_stage`, check `pls_hoc_first_stage`).
2. Second stage: the lower-order scores are the items of the higher-order
   construct (mode A with `=~`, mode B with `<~`), and the structural model is
   estimated.

The bootstrap repeats both stages in each resample. PLSpredict has no
published solution for higher-order models, so it is refused there.

## Sample size

The "10-times rule" (ten times the largest number of arrows pointing at a
construct) is known to be too weak a guide. Kock and Hadaya (2018) propose the
**inverse square root method**: to detect a path coefficient p with 80% power
at the 5% level, n must be at least (2.486 / p)^2. The check turns this round:
with n cases, paths of 2.486 / sqrt(n) or larger can be detected, and it names
the paths that are smaller and not significant, which may reflect too little
power rather than no effect.

## What the advice weighs

`pm.advise(fit)` looks at the checks together and explains the real
dilemmas of PLS-SEM, with options A, B, C:

- **a weak reflective item**: keep it for content validity when AVE and
  composite reliability already pass, or remove it when the loading is below
  0.40 or removing it lifts AVE above 0.50 (Hair et al., 2022);
- **discriminant validity problems**: use 0.90 for conceptually close
  constructs, remove or reword cross-loading items, or merge constructs
  (Henseler et al., 2015); weak items are fixed first, because they raise
  HTMT;
- **formative collinearity or weak weights**: keep items that cover the
  content, remove near-duplicates, or build a higher-order construct;
- **weak R-squared, small paths or modest predictive power**: findings to
  report honestly, not errors.

PLSpredict is refused for models with interaction terms; run it on the
main-effects model.

## Checked against R

The numbers were compared with R 4.3.3 and seminr 2.6.0 on the corporate
reputation data (simple and extended models of the primer, with mean
replacement of the 11 missing answers) and on the ECSI mobile phone data
(path and factor schemes, and with a formative Image construct): outer
weights, loadings, path coefficients, R-squared, adjusted R-squared, alpha,
rho_A, rho_C, AVE, HTMT, Fornell-Larcker, cross-loadings, item and inner VIF,
f-squared, total and indirect effects, AIC, BIC, construct scores and the
number of iterations agree to about 1e-12. The centroid scheme agrees with R
plspm's algorithm to 1e-8. PLSpredict with leave-one-out agrees with seminr's
`predict_pls` (RMSE, MAE of PLS and LM, and Q2_predict) to 1e-10, for both the
DA and EA techniques. The two-stage higher-order model agrees with seminr's
`higher_composite`, and the two-stage moderation model agrees with seminr's
`interaction_term(..., method = two_stage)` (paths, R-squared, loadings,
f-squared, inner VIF, HTMT). Bootstrap results agree with seminr within Monte Carlo
error (the random numbers differ).

## References

- Cenfetelli, R. T., & Bassellier, G. (2009). Interpretation of formative measurement in information systems research. *MIS Quarterly, 33*(4), 689-707.
- Cohen, J. (1988). *Statistical Power Analysis for the Behavioral Sciences* (2nd ed.). Lawrence Erlbaum.
- Dijkstra, T. K., & Henseler, J. (2015). Consistent partial least squares path modeling. *MIS Quarterly, 39*(2), 297-316.
- Fornell, C., & Larcker, D. F. (1981). Evaluating structural equation models with unobservable variables and measurement error. *Journal of Marketing Research, 18*(1), 39-50.
- Franke, G., & Sarstedt, M. (2019). Heuristics versus statistics in discriminant validity testing: A comparison of four procedures. *Internet Research, 29*(3), 430-447.
- Hair, J. F., Hult, G. T. M., Ringle, C. M., & Sarstedt, M. (2022). *A Primer on Partial Least Squares Structural Equation Modeling (PLS-SEM)* (3rd ed.). Sage.
- Hair, J. F., Ringle, C. M., & Sarstedt, M. (2011). PLS-SEM: Indeed a silver bullet. *Journal of Marketing Theory and Practice, 19*(2), 139-152.
- Hair, J. F., Risher, J. J., Sarstedt, M., & Ringle, C. M. (2019). When to use and how to report the results of PLS-SEM. *European Business Review, 31*(1), 2-24.
- Henseler, J., Ringle, C. M., & Sarstedt, M. (2015). A new criterion for assessing discriminant validity in variance-based structural equation modeling. *Journal of the Academy of Marketing Science, 43*(1), 115-135.
- Kock, N., & Hadaya, P. (2018). Minimum sample size estimation in PLS-SEM: The inverse square root and gamma-exponential methods. *Information Systems Journal, 28*(1), 227-261.
- Lohmöller, J.-B. (1989). *Latent Variable Path Modeling with Partial Least Squares*. Physica.
- Sarstedt, M., Hair, J. F., Cheah, J.-H., Becker, J.-M., & Ringle, C. M. (2019). How to specify, estimate, and validate higher-order constructs in PLS-SEM. *Australasian Marketing Journal, 27*(3), 197-211.
- Shmueli, G., Ray, S., Velasquez Estrada, J. M., & Chatla, S. B. (2016). The elephant in the room: Predictive performance of PLS models. *Journal of Business Research, 69*(10), 4552-4564.
- Shmueli, G., Sarstedt, M., Hair, J. F., Cheah, J.-H., Ting, H., Vaithilingam, S., & Ringle, C. M. (2019). Predictive model assessment in PLS-SEM: Guidelines for using PLSpredict. *European Journal of Marketing, 53*(11), 2322-2347.
- Tenenhaus, M., Esposito Vinzi, V., Chatelin, Y.-M., & Lauro, C. (2005). PLS path modeling. *Computational Statistics & Data Analysis, 48*(1), 159-205.
- Zhao, X., Lynch, J. G., & Chen, Q. (2010). Reconsidering Baron and Kenny: Myths and truths about mediation analysis. *Journal of Consumer Research, 37*(2), 197-206.

## SRMR, Q-squared and BCa (added in 0.5.0)

**SRMR** compares the correlations between your items with the correlations the model implies. The smaller the
gap, the better; below 0.08 is good. In PLS-SEM it is a supporting number, because PLS does not aim to reproduce
the correlations the way covariance-based SEM does.

**Q-squared by blindfolding** hides a few answers at a time, re-estimates the model and predicts the hidden
answers from the construct's predictors. Above 0 means the model predicts better than simply using the average.

**BCa intervals** are bootstrap intervals that correct for bias and skew in the bootstrap results. When a
percentile interval and a BCa interval disagree about 0, the effect is borderline.
