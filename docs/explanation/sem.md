# Explanation: what CFA and SEM tell you

This page explains the method, why each number matters, and where every threshold comes from.
For code, see the [how-to guide](../how-to/sem.md) and the [reference](../reference/sem.md).

## The idea

Many things a thesis studies cannot be measured directly: job satisfaction, trust, brand
loyalty, mathematical ability. Each is a **latent variable** (also called a construct or
factor), measured by several **indicators** (questionnaire items or tests). An item's answer is
part construct and part something else (wording, mood, error).

- **Confirmatory factor analysis (CFA)** writes down which items belong to which construct and
  tests whether the data agree: do the items of a construct move together, and are the
  constructs distinct? This is the **measurement model** (in PLS terms, the outer model).
- **Structural equation modelling (SEM)** adds arrows between the constructs (regressions), the
  **structural model** (inner model). Because the constructs are measured with several items,
  the arrows are estimated free of measurement error.

Covariance-based SEM, the kind lavaan, AMOS, LISREL and Mplus fit, chooses the parameters so
that the covariances the model implies are as close as possible to the covariances in the data
(Bollen, 1989; Kline, 2016). plainmetrics reproduces lavaan 0.6 (Rosseel, 2012): maximum
likelihood with the sample covariance matrix divided by N and standard errors from the expected
information matrix.

## Identification and degrees of freedom

The data hold p(p+1)/2 variances and covariances for p items. Each free parameter uses one up;
what is left over is the **degrees of freedom (df)**. With df < 0 there are more unknowns than
facts and the model has no unique answer (it is not identified). With df = 0 the model copies
the data exactly (saturated), so its fit cannot be tested. Each factor needs a scale: by default
its first loading is fixed to 1 (marker variable); `std_lv=True` fixes its variance to 1 instead.
A factor needs three items to be identified on its own; a two-item factor is identified only
through its correlation with other factors and is fragile (Brown, 2015; Kline, 2016).

## Estimation problems

- **Non-convergence**: the optimiser did not settle; no number can be trusted.
- **Heywood case**: an impossible value, such as a negative error variance or a standardised
  loading above 1. Causes are small samples, outliers, two-item factors and wrong models. If the
  negative variance's confidence interval includes zero it may be sampling noise; if not, the
  model is likely misspecified (Kolenikov & Bollen, 2012).

## Model fit

| Index | What it measures | Guideline |
|---|---|---|
| Chi-square | Whether the model reproduces the covariances exactly | p > 0.05; but with large samples it rejects almost every model (Kline, 2016) |
| CFI | Improvement over a model where nothing is related | ≥ 0.95 good (Hu & Bentler, 1999); ≥ 0.90 the older rule (Bentler & Bonett, 1980) |
| TLI | As CFI, with a penalty for complexity | ≥ 0.95 (Hu & Bentler, 1999) |
| RMSEA | Misfit per degree of freedom, with a 90% interval and p-close (H0: RMSEA ≤ 0.05) | ≤ 0.06 good (Hu & Bentler, 1999); ≤ 0.08 reasonable, ≥ 0.10 poor (Browne & Cudeck, 1993) |
| SRMR | The average residual correlation (lavaan's Bentler version) | ≤ 0.08 (Hu & Bentler, 1999) |

The cutoffs are guidelines from simulations, not laws: Marsh, Hau and Wen (2004) show they can
be too strict or too lenient depending on the model. Read the indices together, and look at
the residual correlations to see where a model misses. With few df and small samples RMSEA is
often too high.

AIC and BIC compare models fitted to the same data (lower is better). GFI, AGFI, NFI, IFI, RNI,
RMR, CRMR, ECVI and Hoelter's critical N are also in `fit.fit_measures`, named as lavaan.

### Comparing nested models

Two models are **nested** when one is the other with some parameters fixed or made equal. The
chi-square difference (likelihood-ratio) test asks whether those restrictions make the fit
significantly worse; lavaan also reports the RMSEA of the difference. With MLR, plain chi-squares
cannot simply be subtracted, so the Satorra-Bentler (2001) scaled difference is used, lavaan's
default; in small samples its correction can fail, and then AIC and BIC are the guide.

## Measurement quality

- **Standardised loading**: the correlation of an item with its construct; its square is the
  item's R-squared. Hair et al. (2019) suggest 0.70 or more and 0.50 at the least.
- **Composite reliability (omega)**: the share of the variance of the summed items that comes
  from the construct, (Σλ)²ψ divided by the observed variance of the sum (McDonald, 1999; as
  semTools `compRelSEM()`). 0.70 or more is good (Hair et al., 2019). Unlike Cronbach's alpha it
  does not assume equal loadings.
- **AVE (average variance extracted)**: the average share of each item's variance explained by
  the construct (as semTools `AVE()`). 0.50 or more shows **convergent validity** (Fornell &
  Larcker, 1981).
- **Discriminant validity**: constructs should be distinct. **HTMT**, the heterotrait-monotrait
  ratio, is the mean correlation between items of two constructs divided by the geometric mean
  of the mean correlations within each construct; below 0.85 is good (Henseler et al., 2015).
  **HTMT2** uses geometric means throughout (Roemer et al., 2021; semTools' default). A factor
  correlation above 0.85 also signals trouble (Brown, 2015). The **Fornell-Larcker** rule asks
  that each construct's AVE exceed its squared correlations; it is strict and HTMT is the more
  trusted test (Henseler et al., 2015). When one construct predicts the other (for example the
  same construct measured twice) a high correlation can reflect a strong effect.
  In a **second-order model** (for example `g =~ visual + textual + speed`) the correlation of a
  first-order factor with `g` is its second-order loading, so those pairs are left out of the
  discriminant-validity checks; `fit.reliability_higher` gives `omega_L1`, the share of the
  variance of all of `g`'s items that `g` explains (as `semTools::compRelSEM(fit, higher = "g")`).

## Modification indices and residuals

A **modification index (MI)** is the expected drop in chi-square if one fixed parameter (a
cross-loading `=~` or a residual covariance `~~`) were freed; **EPC** is its expected value and
`sepc.all` its standardised value (lavaan `modindices()`). 3.84 is significant at 0.05; values
above 10 are often discussed. A **residual correlation** is the observed minus the model-implied
correlation; beyond 0.10 it deserves a look (Kline, 2016). A **standardised residual**
(`fit.residuals("standardized")`) divides each covariance residual by its standard error, so it
reads as a z-statistic: beyond about 2.58 in absolute value the model clearly misses that pair
(Brown, 2015); in large samples even small misses pass this line. Both show *where* a model misses, not
*what* is true. Adding parameters because the data suggest them fits this sample by chance and
fails in the next (MacCallum et al., 1992): add only changes you can justify by theory or item
wording, one at a time, and report each.

## Structural paths, R-squared and indirect effects

Each regression has an unstandardised coefficient (in the variables' units) and a standardised
one (std.all: change in standard deviations of the outcome for a one standard deviation change
of the predictor). **R-squared** is the share of an outcome explained by its predictors.

An **indirect effect** (mediation) is the product of the paths, a*b, defined with labels and
`:=`. Its standard error comes from the delta method (Sobel, 1982), but a product is often
skewed, so a **percentile bootstrap** interval is preferred (Preacher & Hayes, 2008):
`fit.bootstrap(2000)` resamples the respondents and refits the model each time.

## Standardised solution

`std.lv` scales only the latent variables to variance 1; `std.all` scales every variable;
`std.nox` scales every variable except observed predictors (useful for a 0/1 dummy such as
gender, whose "one standard deviation" has no meaning).
Residual covariances are shown as correlations (lavaan's `cov.std`). Standard errors of
standardised values use the delta method, as lavaan's `standardizedSolution()`.

## Normality, MLR and sample size

Maximum likelihood assumes multivariate normal data. **Mardia's tests** check multivariate
skewness and kurtosis (Mardia, 1970; as `psych::mardia`). With non-normal data, especially heavy
tails, the ML chi-square is too large and standard errors too small (Curran et al., 1996).
**MLR** keeps the ML estimates but uses Huber-White (sandwich) standard errors and the
Yuan-Bentler scaled chi-square (Yuan & Bentler, 2000), with robust CFI/TLI (Brosseau-Liard &
Savalei, 2014) and robust RMSEA (Brosseau-Liard et al., 2012), exactly as lavaan's
`estimator = "MLR"`. **MLM** is the older Satorra-Bentler correction (Satorra & Bentler, 1994):
robust standard errors from the expected information and the distribution-free covariance of
the sample covariances, and the Satorra-Bentler scaled chi-square, as lavaan's
`estimator = "MLM"`. Both give the same estimates as ML; MLR also works with missing data in
other software, so it is the usual choice, but some fields still ask for the Satorra-Bentler
chi-square by name. The **Bollen-Stine bootstrap** (Bollen & Stine, 1992) gives a chi-square
p-value without assuming normality: the data are transformed so that the model fits them
exactly, resampled, and the model refitted; the p-value is the share of bootstrap chi-squares
above the observed one (`fit.bollen_stine()`, as lavaan's `test = "bollen.stine"`).

SEM needs reasonably large samples: about 200 cases is typical and 10 to 20 cases per free
parameter is a common guide; below 100 estimates are unstable (Kline, 2016).

## Missing data: listwise deletion or FIML

Listwise deletion drops every respondent with a missing answer, which wastes data and can bias
results unless the data are missing completely at random. **Full-information maximum
likelihood (FIML)** uses every available answer: each respondent contributes the likelihood of
the items they answered, so results stay unbiased when data are missing at random (the chance of
a missing answer depends only on things that were measured). With FIML the item means become
parameters, the chi-square compares the model with the unrestricted model estimated by the EM
algorithm, and standard errors come from the observed information, all as lavaan's
`missing = "ml"` (Enders, 2010).

## Measurement invariance: comparing groups fairly

Group comparisons on a construct (a t-test on scale scores, a latent mean difference, a
multi-group path model) assume that the items measure the construct the same way in every
group. Measurement invariance tests this in steps, each adding equality constraints across
groups (Vandenberg & Lance, 2000; Putnick & Bornstein, 2016):

1. **Configural**: the same items load on the same factors. If this fails, the construct has a
   different structure in some group.
2. **Metric** (weak): equal loadings. Needed to compare relationships (correlations, paths)
   across groups.
3. **Scalar** (strong): equal loadings and intercepts. Needed to compare means. With equal
   intercepts the factor means of the other groups are free and measured against the first
   group.
4. **Strict**: also equal residual variances. Needed only to compare observed scale scores as if
   they were equally reliable.

Each level is compared with the one before. The chi-square difference test is very sensitive in
large samples, so the change in fit is judged too: a drop in CFI larger than 0.010 (Cheung &
Rensvold, 2002) or a rise in RMSEA larger than 0.015 (Chen, 2007) means that the level does not
hold. When the chi-square is significant but CFI and RMSEA barely change, plainmetrics says the
tests disagree and lets you decide. When a level fails, freeing the one or two parameters that
differ (**partial invariance**, Byrne, Shavelson & Muthén, 1989) usually keeps the comparison
meaningful, as long as most items stay equal. In lavaan, as here, a model label names the same
parameter in every group, so a labelled loading is equal across groups at every level.

## Factor scores

`fit.factor_scores()` uses the regression method, `Cov(factor, items) Σ⁻¹ (items − mean)`, as
lavaan's `lavPredict()`: it gives the best guess of each person's factor value, but the scores
are pulled towards the mean and their correlations differ from the model's.
`fit.factor_scores(method="bartlett")` uses Bartlett's method, `(Λ'Θ⁻¹Λ)⁻¹ Λ'Θ⁻¹ (items − mean)`:
each score is unbiased for the person's true value, which suits scores used later as outcomes
(DiStefano, Zhu & Mîndrilă, 2009). Scores are estimates with error either way; use the SEM
itself, not regressions on scores, for your hypotheses.

## References

- Bentler, P. M., & Bonett, D. G. (1980). Significance tests and goodness of fit in the analysis of covariance structures. *Psychological Bulletin, 88*(3), 588-606.
- Bollen, K. A. (1989). *Structural Equations with Latent Variables*. Wiley.
- Bollen, K. A., & Stine, R. A. (1992). Bootstrapping goodness-of-fit measures in structural equation models. *Sociological Methods & Research, 21*(2), 205-229.
- Brosseau-Liard, P. E., & Savalei, V. (2014). Adjusting incremental fit indices for nonnormality. *Multivariate Behavioral Research, 49*(5), 460-470.
- Brosseau-Liard, P. E., Savalei, V., & Li, L. (2012). An investigation of the sample performance of two nonnormality corrections for RMSEA. *Multivariate Behavioral Research, 47*(6), 904-930.
- Brown, T. A. (2015). *Confirmatory Factor Analysis for Applied Research* (2nd ed.). Guilford Press.
- Browne, M. W., & Cudeck, R. (1993). Alternative ways of assessing model fit. In K. A. Bollen & J. S. Long (Eds.), *Testing Structural Equation Models* (pp. 136-162). Sage.
- Byrne, B. M., Shavelson, R. J., & Muthén, B. (1989). Testing for the equivalence of factor covariance and mean structures: The issue of partial measurement invariance. *Psychological Bulletin, 105*(3), 456-466.
- Chen, F. F. (2007). Sensitivity of goodness of fit indexes to lack of measurement invariance. *Structural Equation Modeling, 14*(3), 464-504.
- Cheung, G. W., & Rensvold, R. B. (2002). Evaluating goodness-of-fit indexes for testing measurement invariance. *Structural Equation Modeling, 9*(2), 233-255.
- Curran, P. J., West, S. G., & Finch, J. F. (1996). The robustness of test statistics to nonnormality and specification error in confirmatory factor analysis. *Psychological Methods, 1*(1), 16-29.
- DiStefano, C., Zhu, M., & Mîndrilă, D. (2009). Understanding and using factor scores: Considerations for the applied researcher. *Practical Assessment, Research, and Evaluation, 14*, Article 20.
- Enders, C. K. (2010). *Applied Missing Data Analysis*. Guilford Press.
- Fornell, C., & Larcker, D. F. (1981). Evaluating structural equation models with unobservable variables and measurement error. *Journal of Marketing Research, 18*(1), 39-50.
- Hair, J. F., Black, W. C., Babin, B. J., & Anderson, R. E. (2019). *Multivariate Data Analysis* (8th ed.). Cengage.
- Henseler, J., Ringle, C. M., & Sarstedt, M. (2015). A new criterion for assessing discriminant validity in variance-based structural equation modeling. *Journal of the Academy of Marketing Science, 43*(1), 115-135.
- Holzinger, K. J., & Swineford, F. A. (1939). A study in factor analysis: The stability of a bi-factor solution. *Supplementary Educational Monographs, 48*. University of Chicago.
- Hu, L., & Bentler, P. M. (1999). Cutoff criteria for fit indexes in covariance structure analysis: Conventional criteria versus new alternatives. *Structural Equation Modeling, 6*(1), 1-55.
- Kline, R. B. (2016). *Principles and Practice of Structural Equation Modeling* (4th ed.). Guilford Press.
- Kolenikov, S., & Bollen, K. A. (2012). Testing negative error variances: Is a Heywood case a symptom of misspecification? *Sociological Methods & Research, 41*(1), 124-167.
- MacCallum, R. C., Roznowski, M., & Necowitz, L. B. (1992). Model modifications in covariance structure analysis: The problem of capitalization on chance. *Psychological Bulletin, 111*(3), 490-504.
- Mardia, K. V. (1970). Measures of multivariate skewness and kurtosis with applications. *Biometrika, 57*(3), 519-530.
- Marsh, H. W., Hau, K.-T., & Wen, Z. (2004). In search of golden rules. *Structural Equation Modeling, 11*(3), 320-341.
- McDonald, R. P. (1999). *Test Theory: A Unified Treatment*. Lawrence Erlbaum.
- Preacher, K. J., & Hayes, A. F. (2008). Asymptotic and resampling strategies for assessing and comparing indirect effects in multiple mediator models. *Behavior Research Methods, 40*(3), 879-891.
- Putnick, D. L., & Bornstein, M. H. (2016). Measurement invariance conventions and reporting: The state of the art and future directions for psychological research. *Developmental Review, 41*, 71-90.
- Roemer, E., Schuberth, F., & Henseler, J. (2021). HTMT2-an improved criterion for assessing discriminant validity in structural equation modeling. *Industrial Management & Data Systems, 121*(12), 2637-2650.
- Rosseel, Y. (2012). lavaan: An R package for structural equation modeling. *Journal of Statistical Software, 48*(2), 1-36.
- Satorra, A., & Bentler, P. M. (1994). Corrections to test statistics and standard errors in covariance structure analysis. In A. von Eye & C. C. Clogg (Eds.), *Latent Variables Analysis: Applications for Developmental Research* (pp. 399-419). Sage.
- Satorra, A., & Bentler, P. M. (2001). A scaled difference chi-square test statistic for moment structure analysis. *Psychometrika, 66*(4), 507-514.
- Sobel, M. E. (1982). Asymptotic confidence intervals for indirect effects in structural equation models. *Sociological Methodology, 13*, 290-312.
- Vandenberg, R. J., & Lance, C. E. (2000). A review and synthesis of the measurement invariance literature: Suggestions, practices, and recommendations for organizational research. *Organizational Research Methods, 3*(1), 4-70.
- Yuan, K.-H., & Bentler, P. M. (2000). Three likelihood-based methods for mean and covariance structure analysis with nonnormal missing data. *Sociological Methodology, 30*(1), 165-200.
