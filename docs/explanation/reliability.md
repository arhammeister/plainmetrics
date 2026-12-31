# Why there are so many reliability numbers, and which one to trust

Imagine five questions that all try to measure job satisfaction. If a person who strongly agrees
with one question also tends to agree with the others, the questions "hang together", and their
average is a dependable score. Reliability puts a number on how much they hang together: 0 means
the score is pure noise, 1 means no noise at all.

## Alpha: the oldest and strictest

Cronbach's alpha (1951) assumes every question measures satisfaction **equally well**. When that
is true, alpha is exactly right. When some questions are much better than others (unequal
loadings), alpha comes out too low. That is why alpha and the other measures can disagree.

Standardized alpha does the same calculation on correlations instead of raw answers. It differs
from raw alpha when items have very different spreads.

## Omega and rho_C: letting each item have its own strength

McDonald's omega and composite reliability (rho_C, also called Joreskog's rho) fit a small
model in which each question gets its own **loading**: how strongly it reflects the shared idea.
Then reliability is the share of the score that comes from the shared idea.

- **Omega** describes the score you actually use: the plain sum or average of the answers.
- **rho_C** weights each item by its standardized loading. It is the number SmartPLS and most
  marketing and management papers report as "composite reliability".

When loadings are equal, alpha, omega and rho_C agree. When they differ, McNeish (2018) and Hayes
and Coutts (2020) suggest reporting omega (or rho_C) rather than alpha.

## rho_A: in between

Dijkstra and Henseler (2015) proposed rho_A for PLS-SEM. It usually lies between alpha (often too
low) and rho_C (often a little too high in PLS, because PLS loadings are inflated). SmartPLS
computes it with the weights of the whole PLS model; plainmetrics uses those weights if you give
them, and otherwise the weights of the scale on its own.

## AVE: convergent validity

Average variance extracted is the mean of the squared standardized loadings. An AVE of 0.50 means
the shared idea explains half of what the items measure, on average (Fornell & Larcker, 1981). A
scale can be reliable (many items) and still have a low AVE (each item weak).

## HTMT: are two scales really different?

If "satisfaction" and "loyalty" correlate almost as strongly between their scales as within them,
respondents may not see them as different ideas. HTMT divides the average correlation between the
scales by the average correlation within them (Henseler, Ringle & Sarstedt, 2015). Below 0.85 (or
0.90 for close ideas) the scales count as distinct. HTMT2 uses geometric means and behaves better
when loadings differ (Roemer, Schuberth & Henseler, 2021).

## What to do next

- Reliability below 0.70: look for questions that need reverse-coding first, then for one weak
  question (alpha if item deleted, loadings).
- Above 0.95: some questions may repeat each other.
- AVE below 0.50: look at questions with loadings below 0.708.
- `pm.advise(pm.reliability(...))` weighs all of this for your data and suggests one option.

## Sources

- Cronbach, L. J. (1951). Coefficient alpha and the internal structure of tests. *Psychometrika*, 16(3), 297-334.
- Dijkstra, T. K., & Henseler, J. (2015). Consistent partial least squares path modeling. *MIS Quarterly*, 39(2), 297-316.
- Feldt, L. S., Woodruff, D. J., & Salih, F. A. (1987). Statistical inference for coefficient alpha. *Applied Psychological Measurement*, 11(1), 93-103.
- Fornell, C., & Larcker, D. F. (1981). Evaluating structural equation models with unobservable variables and measurement error. *Journal of Marketing Research*, 18(1), 39-50.
- Hair, J. F., Hult, G. T. M., Ringle, C. M., & Sarstedt, M. (2022). *A Primer on Partial Least Squares Structural Equation Modeling (PLS-SEM)* (3rd ed.). Sage.
- Hayes, A. F., & Coutts, J. J. (2020). Use omega rather than Cronbach's alpha for estimating reliability. But... *Communication Methods and Measures*, 14(1), 1-24.
- Henseler, J., Ringle, C. M., & Sarstedt, M. (2015). A new criterion for assessing discriminant validity in variance-based structural equation modeling. *Journal of the Academy of Marketing Science*, 43(1), 115-135.
- Joreskog, K. G. (1971). Statistical analysis of sets of congeneric tests. *Psychometrika*, 36(2), 109-133.
- McDonald, R. P. (1999). *Test Theory: A Unified Treatment*. Lawrence Erlbaum.
- McNeish, D. (2018). Thanks coefficient alpha, we'll take it from here. *Psychological Methods*, 23(3), 412-433.
- Nunnally, J. C., & Bernstein, I. H. (1994). *Psychometric Theory* (3rd ed.). McGraw-Hill.
- Roemer, E., Schuberth, F., & Henseler, J. (2021). HTMT2: An improved criterion for assessing discriminant validity in structural equation modeling. *Industrial Management & Data Systems*, 121(12), 2637-2650.
