# Explanation: exploratory factor analysis

This page explains what an exploratory factor analysis (EFA) does, what each
number in `pm.efa()` means, where the thresholds in the checks come from, and
how plainmetrics was checked against R. Recipes: [how-to](../how-to/efa.md);
every argument: [reference](../reference/efa.md).

## What EFA is for

Questionnaire items that measure the same idea move together: people who say
they "get angry easily" also tend to say they "get irritated easily". EFA
looks for a small number of hidden **factors** that explain these patterns of
correlation. You then name each factor from the items that load on it
(for example "neuroticism"). EFA is *exploratory*: it finds the structure. To
test a structure you already expect, use confirmatory factor analysis (CFA)
on new data.

EFA is not the same as principal component analysis (PCA). PCA summarises
all the variation of the items; EFA explains only the shared part and leaves
each item its own unique part (u2).

## The steps and the numbers

1. **Suitability.** The **KMO** (Kaiser-Meyer-Olkin measure of sampling
   adequacy) compares the correlations between items with their partial
   correlations (what is left between two items once all the others are taken
   out). If partial correlations are as big as the plain ones, the items do
   not share a common core. Kaiser (1974) labels KMO values: .90+ marvellous,
   .80s meritorious, .70s middling, .60s mediocre, .50s miserable, below .50
   unacceptable. The **MSA** is the same index for a single item; items below
   .50 are candidates to drop. **Bartlett's test of sphericity** (Bartlett,
   1950) asks whether all correlations could be zero. It is nearly always
   significant in large samples, so it is a minimum condition only.
2. **Number of factors.** An **eigenvalue** is how much of all the items'
   variation one factor or component explains. **Parallel analysis**
   (Horn, 1965) keeps the factors whose eigenvalue is larger than the 95th
   percentile of eigenvalues from random data of the same size; it is among
   the most accurate rules (Hayton et al., 2004). The **Kaiser rule**
   (eigenvalues above 1; Kaiser, 1960) is popular but often keeps too many
   factors (Fabrigar et al., 1999). Velicer's (1976) **MAP test** removes one
   component at a time and stops where the average squared partial correlation
   is smallest. When they disagree, compare the neighbouring solutions and
   keep the one whose factors make the most sense (Fabrigar et al., 1999).
3. **Extraction.** `minres` (minimum residual) finds loadings that make the
   reproduced correlations as close as possible to the observed ones; `uls` is
   the same idea and gives the same answer; `ml` (maximum likelihood) also
   gives a chi-square test of fit but assumes roughly normal data; `pa`
   (principal axis) repeats an eigen-decomposition with communalities on the
   diagonal until they stop changing.
4. **Rotation.** The first solution is hard to read (the first factor takes a
   bit of every item). Rotation turns the factors so that each item loads
   mainly on one. **Oblique** rotations (oblimin, promax, geomin) let factors
   correlate; **orthogonal** ones (varimax, quartimax) force them to be
   uncorrelated. In the social sciences factors are usually related, so
   oblique is the safer default; Tabachnick and Fidell (2019) suggest oblique
   when factor correlations reach .32 or more.
5. **Reading the loadings.** A **loading** is how strongly a factor drives an
   item (like a correlation, from -1 to 1). With oblique rotations the
   **pattern** loadings (`fit.loadings`) are the unique effect of each factor
   and the **structure** loadings (`fit.structure`) are plain item-factor
   correlations; interpret the pattern. **h2** (communality) is the share of
   an item's variation the factors explain; **u2 = 1 - h2** is its unique
   part. **Complexity** (Hofmann, 1978) is about how many factors an item
   loads on: 1 is ideal. Negative loadings usually mark reverse-worded items.
6. **Variance explained.** SS loadings is the sum of squared loadings of a
   factor; divided by the number of items it is the proportion of variance.
7. **Fit.** **RMSR** is the root mean square of the residual correlations
   (observed minus reproduced); psych also reports it corrected for degrees
   of freedom. The **chi-square** (likelihood) uses Bartlett's correction; the
   **empirical chi-square** is the sum of squared residuals times the number
   of people. **TLI** (Tucker-Lewis index) compares the model with one that has
   no factors; **RMSEA** is the misfit per degree of freedom with a 90%
   interval; **BIC** helps compare numbers of factors (lower is better). Hu and
   Bentler (1999) suggest residuals of .08 or less, RMSEA of .06 or less and
   TLI of .95 or more; Browne and Cudeck (1993) call RMSEA up to .08
   reasonable. In EFA these are guides, not pass/fail tests.
8. **Reliability.** For each factor, Cronbach's (1951) alpha of the items
   whose main loading is on it (negatively loading items reversed). Nunnally
   (1978) asks for .70; Hair et al. (2019) accept .60 in exploratory work.
9. **Factor scores.** `regression` (Thurstone) scores correlate best with the
   factors; `bartlett` scores are conditionally unbiased (they centre on each person's own factor level); `tenberge` scores keep the factor
   correlations. The correlation of regression scores with the factors should
   be high (.80 or more), and the minimum correlation of possible scores
   (2R2 - 1) above 0 (Grice, 2001).

## The checks and their sources

| Check | Rule | Source |
|---|---|---|
| KMO | Below .50 unacceptable, .50s miserable | Kaiser (1974) |
| Item MSA | Below .50: consider dropping | Kaiser (1974) |
| Bartlett | Must be significant | Bartlett (1950) |
| Sample size | At least 100 people and 5 per item (10 preferred); low communalities need more | Hair et al. (2019); MacCallum et al. (1999) |
| Number of factors | Parallel analysis vs Kaiser vs MAP | Horn (1965); Kaiser (1960); Velicer (1976); Fabrigar et al. (1999); Hayton et al. (2004) |
| Heywood case | Communality of 1 or more is impossible | psych warns of ultra-Heywood cases (Revelle, 2024) |
| Weak items | Communality below .20, top loading below .40 | Child (2006); Hair et al. (2019) |
| Cross-loadings | Two loadings of .32 or more; main loading less than .20 above the next | Tabachnick & Fidell (2019); Howard (2016) |
| Items per factor | At least 3 items with main loading .40+ | Costello & Osborne (2005) |
| Rotation | Oblique when factor correlations reach .32 | Tabachnick & Fidell (2019) |
| Fit | RMSR .08, RMSEA .06/.08, TLI .95/.90 | Hu & Bentler (1999); Browne & Cudeck (1993) |
| Alpha | .70 (or .60 in exploratory work) | Nunnally (1978); Hair et al. (2019) |

## How the advice works

`pm.advise(fit)` weighs the checks and gives one decision for the EFA, for the
most pressing dilemma, in this order: items not fit to factor (drop low-MSA
items, check coding, or do not factor); an improper solution (Heywood case or
non-convergence: one factor fewer, drop the item, or switch to minres); the
rules for the number of factors disagree (follow parallel analysis, compare
neighbouring solutions, or the Kaiser rule); problem items (drop one at a
time, keep for content validity, or change the number of factors); and
orthogonal versus oblique rotation. Other flagged checks are listed under
"Also note".

## How the numbers were checked

Every number was compared with R 4.3.3, psych 2.4.1 and GPArotation
2024.2-1. plainmetrics follows psych's code step by step: the same starting
values (1 - SMC), the same optimiser settings (L-BFGS-B with parscale 0.01,
factr 1e7, bounds .005 to 1), the same rotation algorithms (gradient
projection from GPArotation, `stats::varimax`, psych's Kaiser-normalised
promax), the same sign and order rules, the same fit formulas
(`psych::fa.stats`, including the pairwise-count version of the empirical
chi-square) and the same score formulas (`psych::factor.scores`). On
psych::bfi and Harman74.cor, loadings, communalities, factor correlations, fit
statistics and scores agree to about 1e-12. Parallel analysis uses random
numbers, so its simulated eigenvalues match psych only in size; the observed
eigenvalues match exactly. The test file `tests/test_efa.py` lists every
comparison with the R code.

## What is not included

- Polychoric and tetrachoric correlations (psych's `cor="poly"`) are not
  available. Use `correlation="spearman"` for Likert items, or compute the
  polychoric matrix elsewhere and pass it with `n_obs`.
- Omega (hierarchical) reliability and bifactor rotations are out of scope.
- Bootstrapped confidence intervals for loadings (psych's `n.iter`) are not
  included.
- Equamax, simplimax, target and other less common rotations are not
  included.

## References

- Bartlett, M. S. (1950). Tests of significance in factor analysis. *British Journal of Psychology (Statistical Section), 3*(2), 77-85.
- Browne, M. W., & Cudeck, R. (1993). Alternative ways of assessing model fit. In K. A. Bollen & J. S. Long (Eds.), *Testing Structural Equation Models* (pp. 136-162). Sage.
- Child, D. (2006). *The Essentials of Factor Analysis* (3rd ed.). Continuum.
- Costello, A. B., & Osborne, J. W. (2005). Best practices in exploratory factor analysis. *Practical Assessment, Research, and Evaluation, 10*(7), 1-9.
- Cronbach, L. J. (1951). Coefficient alpha and the internal structure of tests. *Psychometrika, 16*(3), 297-334.
- Fabrigar, L. R., Wegener, D. T., MacCallum, R. C., & Strahan, E. J. (1999). Evaluating the use of exploratory factor analysis in psychological research. *Psychological Methods, 4*(3), 272-299.
- Grice, J. W. (2001). Computing and evaluating factor scores. *Psychological Methods, 6*(4), 430-450.
- Hair, J. F., Black, W. C., Babin, B. J., & Anderson, R. E. (2019). *Multivariate Data Analysis* (8th ed.). Cengage.
- Hayton, J. C., Allen, D. G., & Scarpello, V. (2004). Factor retention decisions in exploratory factor analysis. *Organizational Research Methods, 7*(2), 191-205.
- Hofmann, R. J. (1978). Complexity and simplicity as objective indices descriptive of factor solutions. *Multivariate Behavioral Research, 13*(2), 247-250.
- Horn, J. L. (1965). A rationale and test for the number of factors in factor analysis. *Psychometrika, 30*(2), 179-185.
- Howard, M. C. (2016). A review of exploratory factor analysis decisions and overview of current practices. *International Journal of Human-Computer Interaction, 32*(1), 51-62.
- Hu, L., & Bentler, P. M. (1999). Cutoff criteria for fit indexes in covariance structure analysis. *Structural Equation Modeling, 6*(1), 1-55.
- Kaiser, H. F. (1960). The application of electronic computers to factor analysis. *Educational and Psychological Measurement, 20*(1), 141-151.
- Kaiser, H. F. (1974). An index of factorial simplicity. *Psychometrika, 39*(1), 31-36.
- MacCallum, R. C., Widaman, K. F., Zhang, S., & Hong, S. (1999). Sample size in factor analysis. *Psychological Methods, 4*(1), 84-99.
- Nunnally, J. C. (1978). *Psychometric Theory* (2nd ed.). McGraw-Hill.
- Revelle, W. (2024). *psych: Procedures for Psychological, Psychometric, and Personality Research* (R package version 2.4.1). Northwestern University.
- Tabachnick, B. G., & Fidell, L. S. (2019). *Using Multivariate Statistics* (7th ed.). Pearson.
- Velicer, W. F. (1976). Determining the number of components from the matrix of partial correlations. *Psychometrika, 41*(3), 321-327.
