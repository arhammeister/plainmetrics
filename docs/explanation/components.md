# Explanation: principal components, PCR and PLS regression

This page explains what `pm.pca()`, `pm.pcr()` and `pm.pls_regression()` do, why each number matters, and
where the rules of thumb in the checks come from. For code, see the [how-to guide](../how-to/components.md)
and the [reference](../reference/components.md).

## Principal component analysis (PCA)

When several variables measure related things (murder, assault and rape arrests; or ten survey items on
satisfaction), they share much of their variation. PCA replaces them with new variables, called
**components**. Each component is a weighted sum of the original variables. The first component is the
weighted sum with the largest possible variance; the second has the largest variance of what is left and
is uncorrelated with the first; and so on (Jolliffe, 2002). With p variables there are at most p components,
and together they carry all the variation.

**Scaling.** If variables are in different units (dollars and percentages), the one with the biggest
numbers would dominate. Scaling every variable to standard deviation 1 (PCA of the correlation matrix,
`scale=True`, the default) makes them count equally. Leave the data unscaled (covariance matrix) only when
all variables share one unit and their size matters, such as spectra (Jolliffe, 2002, Section 3.3).

**Eigenvalue.** The variance a component carries. With scaled data every variable carries 1, so the total is
p and an eigenvalue of 2.5 means the component carries as much as two and a half variables. `% variance` is
the eigenvalue divided by the total.

**Loadings and correlations.** R's `rotation` (our `loadings`) are the weights of the weighted sum. The
correlation of each variable with each component (our `correlations`, SPSS's "component matrix") is easier
to read: variables with large correlations of the same sign move together on that component and give it its
meaning. The sign of a whole component is arbitrary; we make the largest weight positive. `cos2` is the
squared correlation; `contributions` is each variable's share (in %) of a component.

**Communality.** The share of a variable's variance carried by the kept components: the sum of its squared
correlations with them. Hair et al. (2019) suggest 0.5 or more; a lower value means the kept components
describe that variable poorly.

### How many components to keep

There is no single correct rule, so the reading shows several and the advice weighs them:

- **Kaiser rule** (Kaiser, 1960): keep components with an eigenvalue above 1, i.e. carrying more than one
  variable's worth. For unscaled data the line is the average eigenvalue (Jolliffe, 2002). It tends to keep
  too many components when there are many variables, and an eigenvalue of 0.99 versus 1.01 is an arbitrary
  line, so borderline components are pointed out.
- **Broken-stick rule** (Jackson, 1993): keep a component while its share of variance is larger than it
  would be if the total were split at random; the expected shares are (1/p) times the sum of 1/i for
  i = k, ..., p. In Jackson's comparison it found the right number more often than the Kaiser rule.
- **Variance target**: keep enough components to carry 70% to 90% of the variance (Jolliffe, 2002,
  Section 6.1.1). The check flags less than 70%.
- **Scree plot** (Cattell, 1966): plot the eigenvalues and keep those before the curve flattens
  (`fit.plot("scree")` also draws the Kaiser and broken-stick lines).

Choose components you can name, and report the rule you used.

### Rotation

After choosing k components, rotating them can make each variable load mainly on one component, which makes
the components easier to name. **Varimax** (Kaiser, 1958, as R's `stats::varimax` with Kaiser
normalisation) keeps them uncorrelated; **promax** (power 4, R's `stats::promax`) lets them correlate and
reports pattern loadings plus the correlations between components. Rotation moves variance between the kept
components but not their total. We follow `psych::principal`: components are ordered by their sum of squared
loadings and signed so that each column sums to a positive number. With promax the sums of squared loadings
overlap and cannot be added up to a total.

### Sample size

Hair et al. (2019) suggest at least 50 rows, preferably 100 or more, and at least 5 rows per variable.
With fewer, loadings can change a lot from sample to sample, so read them as a description of this sample.
`fit.bootstrap()` gives percentile bootstrap intervals for the eigenvalues and shares of variance
(on bootstrap inference in PCA see Jolliffe, 2002, Section 3.7) that show how stable they are.

## Unusual rows: Hotelling T2 and Q residuals

Two numbers describe how unusual each row is (in PCA, PCR and PLS alike):

- **Hotelling's T2** is the squared distance of a row from the centre inside the space of the kept
  components, each component scaled by its variance. A high T2 row is extreme but follows the main pattern;
  it can pull the components towards itself. Its 99% limit for rows used to fit the model is
  ((n - 1)^2 / n) times the 99% point of a Beta(a/2, (n - a - 1)/2) distribution, with a components (Tracy,
  Young & Mason, 1992).
- **Q** (squared prediction error) is the squared distance between a row and its description by the kept
  components: the part the components cannot describe. A high Q row follows a pattern of its own. Its limit
  uses the eigenvalues left out (Jackson & Mudholkar, 1979).

About 1 row in 100 crosses a 99% limit by chance. So the check only calls it a problem when more rows cross
than chance explains (binomial test at 5%) or when a row crosses the limit adjusted for the number of rows
(1 - 0.01/n, a Bonferroni adjustment). Fewer crossings are listed but marked as within chance.

## Principal component regression (PCR)

When predictors overlap strongly (multicollinearity), ordinary regression coefficients become unstable:
small changes in the data change them a lot, and their signs can even flip. With more predictors than rows,
ordinary regression cannot be estimated at all. PCR first runs a PCA of the predictors and then regresses
the outcome on the first few components, which are uncorrelated (Jolliffe, 2002, Chapter 8). The
coefficients of the components are turned back into coefficients of the original predictors, so the model
predicts from the original variables.

PCR's weakness is that components are ordered by how much of the predictors' variation they carry, not by
how well they predict the outcome; a small component can matter most (Jolliffe, 1982). The `pcr_interpret`
check looks for components left out that are more strongly related to the outcome than a kept one.

## PLS regression

PLS (partial least squares) regression also replaces the predictors with a few components, but builds each
component to have the largest covariance with the outcome (Wold, Sjostrom & Eriksson, 2001). So it usually
needs fewer components than PCR to predict as well. With several outcomes (PLS2) the components serve all
outcomes together. We implement the two algorithms of R's `pls` package (Mevik & Wehrens, 2007): the kernel
algorithm (Dayal & MacGregor, 1997; R's default) and NIPALS with orthogonal scores, which give the same
coefficients, and SIMPLS (de Jong, 1993), which gives the same model for one outcome and a slightly different
one for several. SIMPLS has no loading weights, so VIP is not available with it (as in R). This is PLS regression, not PLS-SEM, which estimates path models between latent constructs.

**Weights, loadings, scores.** The weights (`weights`) build the scores (`x_scores`) from the predictors;
the X loadings (`x_loadings`) describe how the predictors relate to the scores; the Y loadings
(`y_loadings`) turn scores into predictions. These are R's `loading.weights`, `scores`, `loadings` and
`Yloadings`.

**VIP** (variable importance in projection; Wold, Johansson & Cocchi, 1993) adds up how much each predictor
contributes to the components, weighted by how much of the outcome each component explains:
VIP_j = sqrt(p x sum_a SS_a (w_ja / ||w_a||)^2 / sum_a SS_a), where SS_a is q_a^2 times t_a't_a (summed over
outcomes for PLS2). This is the formula of R's `plsVarSel::VIP`. The average squared VIP is always 1, so
VIP above 1 means more important than average, the usual cut-off (Chong & Jun, 2005; Mehmood et al., 2012).
A low VIP does not prove that a predictor has no effect. Dropping low-VIP predictors and refitting on the
same data makes the model look better than it is, so check it with new data or fresh cross-validation
(Mehmood et al., 2012).

## Cross-validation and the number of components

More components always fit the data used to fit the model better, so the fitted R2 cannot choose the number.
**Cross-validation** splits the rows into parts (folds); each part is predicted by a model fitted on the
other parts. With leave-one-out each row is its own part, so there is no randomness. The folds follow R's
`cvsegments` exactly for `"consecutive"` and `"interleaved"`; random folds have the same layout but use
numpy's random numbers, so set `seed` to repeat them. In each fold the predictors are re-scaled with the
standard deviations of that fold's training rows, as R does.

- **RMSEP** (root mean squared error of prediction) is the typical size of a prediction error, in the
  outcome's units. `rmsep_cv` uses cross-validated predictions; `rmsep_adjcv` is the bias-corrected version
  of Mevik and Cederkvist (2004); `rmsep_train` uses the fitted values. The row for 0 components is the error
  of predicting with the mean (for CV, the leave-one-out mean, as in R).
- **Q2** is R2 computed from cross-validated predictions: 1 - PRESS / total sum of squares. 1 is perfect, 0
  is no better than the mean. Eriksson et al. (2006) call Q2 above 0.5 good and above 0.9 excellent.
- **One-sigma rule**: choose the fewest components whose CV error is within one standard error of the lowest
  (Hastie, Tibshirani & Friedman, 2009, Section 7.10). Differences within one standard error are within the
  noise of cross-validation, so the simpler model is safer. It is our default; R's `selectNcomp` offers it
  next to the randomization test (R's own default).
- **Randomization test** (van der Voet, 1994): for each smaller model, randomly swap its squared errors with
  those of the best model and see how often the difference is as large as observed. The smallest model whose
  p-value is above 0.01 is chosen.
- With several outcomes R defines no rule; we apply the chosen rule to each outcome and take the largest
  number, so every outcome is predicted close to its best.

**Overfitting.** When the model fits much better than it predicts, part of the fit is noise. As a rule of
thumb the gap between fitted R2 and Q2 should not exceed 0.2 to 0.3 (Eriksson et al., 2006); the check
flags above 0.3 and marks 0.2 to 0.3 as a grey zone.

## Coefficients and their uncertainty

`coefficients()` are on the original units: the change in the outcome for a one-unit rise in a predictor,
the others held equal. Use them to predict. `coefficients(scale="standardized")` are per standard deviation
of each predictor (what R's `coef()` reports with `scale = TRUE`); `"beta"` also divides by the outcome's
standard deviation, so effects can be compared across predictors.

PCR and PLS give no exact standard errors. `jackknife()` follows Martens and Martens (2000) and R's
`jack.test`: each cross-validation fold gives its own coefficients, and their spread, times (folds - 1),
estimates the variance. The t value has (folds - 1) degrees of freedom. These p-values are approximate,
most trustworthy with leave-one-out or many folds, and should be read as a guide rather than proof.

## Why use components at all?

The `comp_why` check reports the overlap between predictors. A VIF (variance inflation factor) above 10
(Hair et al., 2019) or a condition number above 30 (Belsley, Kuh & Welsch, 1980) is serious overlap. (We
compute the condition number from the correlation matrix of the predictors, which gives smaller values than
Belsley's uncentred version, so read it as a rough guide.) More predictors than rows makes ordinary regression
impossible. Both are good reasons for PCR or PLS. If predictors hardly overlap, ordinary regression gives standard errors and p-values
and is easier to report. Ridge regression (Hoerl & Kennard, 1970) is a third option that shrinks all
coefficients smoothly instead of dropping components; Frank and Friedman (1993) found it often predicts as
well as PCR and PLS. plainmetrics does not fit ridge regression; statsmodels can with
`OLS(...).fit_regularized(alpha=..., L1_wt=0)`.

## How the numbers were checked

Every number was compared with R 4.3.3: `prcomp` and `princomp` on USArrests (sdev, rotation, scores);
factoextra's `get_pca_var` (correlations, cos2, contributions); `psych::principal` (varimax and promax
loadings, communalities, component correlations, scores); the `pls` package 2.8-3 on yarn, mtcars and
oliveoil, with the kernel, NIPALS and SIMPLS algorithms (coefficients for every number of components, R2 and RMSEP for train, CV and adjCV, `explvar`,
scores, loadings, weights, Y loadings, cross-validated predictions, `selectNcomp` with both methods,
`predict`, `jack.test`); and `plsVarSel::VIP`. Agreement is to 1e-6 or better, with component signs aligned.
Hotelling T2, the Q limit and the broken-stick values were checked against hand computations of the
published formulas.

## References

- Belsley, D. A., Kuh, E., & Welsch, R. E. (1980). *Regression Diagnostics*. Wiley.
- Cattell, R. B. (1966). The scree test for the number of factors. *Multivariate Behavioral Research, 1*(2), 245-276.
- Chong, I.-G., & Jun, C.-H. (2005). Performance of some variable selection methods when multicollinearity is present. *Chemometrics and Intelligent Laboratory Systems, 78*(1-2), 103-112.
- de Jong, S. (1993). SIMPLS: An alternative approach to partial least squares regression. *Chemometrics and Intelligent Laboratory Systems, 18*(3), 251-263.
- Dayal, B. S., & MacGregor, J. F. (1997). Improved PLS algorithms. *Journal of Chemometrics, 11*(1), 73-85.
- Eriksson, L., Johansson, E., Kettaneh-Wold, N., Trygg, J., Wikstrom, C., & Wold, S. (2006). *Multi- and Megavariate Data Analysis, Part I* (2nd ed.). Umetrics.
- Frank, I. E., & Friedman, J. H. (1993). A statistical view of some chemometrics regression tools. *Technometrics, 35*(2), 109-135.
- Hair, J. F., Black, W. C., Babin, B. J., & Anderson, R. E. (2019). *Multivariate Data Analysis* (8th ed.). Cengage.
- Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning* (2nd ed.). Springer.
- Hoerl, A. E., & Kennard, R. W. (1970). Ridge regression: Biased estimation for nonorthogonal problems. *Technometrics, 12*(1), 55-67.
- Jackson, D. A. (1993). Stopping rules in principal components analysis. *Ecology, 74*(8), 2204-2214.
- Jackson, J. E., & Mudholkar, G. S. (1979). Control procedures for residuals associated with principal component analysis. *Technometrics, 21*(3), 341-349.
- Jolliffe, I. T. (1982). A note on the use of principal components in regression. *Applied Statistics, 31*(3), 300-303.
- Jolliffe, I. T. (2002). *Principal Component Analysis* (2nd ed.). Springer.
- Kaiser, H. F. (1958). The varimax criterion for analytic rotation in factor analysis. *Psychometrika, 23*(3), 187-200.
- Kaiser, H. F. (1960). The application of electronic computers to factor analysis. *Educational and Psychological Measurement, 20*(1), 141-151.
- Martens, H., & Martens, M. (2000). Modified jack-knife estimation of parameter uncertainty in bilinear modelling by partial least squares regression (PLSR). *Food Quality and Preference, 11*(1-2), 5-16.
- Mehmood, T., Liland, K. H., Snipen, L., & Saebo, S. (2012). A review of variable selection methods in partial least squares regression. *Chemometrics and Intelligent Laboratory Systems, 118*, 62-69.
- Mevik, B.-H., & Cederkvist, H. R. (2004). Mean squared error of prediction (MSEP) estimates for PCR and PLSR. *Journal of Chemometrics, 18*(9), 422-429.
- Mevik, B.-H., & Wehrens, R. (2007). The pls package: Principal component and partial least squares regression in R. *Journal of Statistical Software, 18*(2), 1-23.
- Tracy, N. D., Young, J. C., & Mason, R. L. (1992). Multivariate control charts for individual observations. *Journal of Quality Technology, 24*(2), 88-95.
- van der Voet, H. (1994). Comparing the predictive accuracy of models using a simple randomization test. *Chemometrics and Intelligent Laboratory Systems, 25*(2), 313-323.
- Wold, S., Johansson, E., & Cocchi, M. (1993). PLS: Partial least squares projections to latent structures. In H. Kubinyi (Ed.), *3D QSAR in Drug Design* (pp. 523-550). ESCOM.
- Wold, S., Sjostrom, M., & Eriksson, L. (2001). PLS-regression: A basic tool of chemometrics. *Chemometrics and Intelligent Laboratory Systems, 58*(2), 109-130.
