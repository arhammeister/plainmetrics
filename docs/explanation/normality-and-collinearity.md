# Why there are so many normality and collinearity tests

## Normality: each test looks at something different

A bell curve has a set shape: no lean (skew 0) and tails of a set weight
(kurtosis 3). A sample can miss that shape in many ways, and each test is
best at spotting some of them.

- **Shape-only tests** (skewness, kurtosis, Bonett-Seier) look at one thing
  and say which way it is off. They tell you *what* to fix: a log for a long
  right tail, robust methods for heavy tails.
- **Gap tests** (Kolmogorov-Smirnov, Lilliefors, Cramer-von Mises,
  Anderson-Darling) compare the data's running share with a bell curve's.
  Anderson-Darling weighs the tails most, so it catches outliers best.
- **Line tests** (Shapiro-Wilk, Shapiro-Francia, Ryan-Joiner) ask how
  straight the normal probability plot is. Shapiro-Wilk is usually the most
  powerful in small samples.
- **Bin tests** (Pearson chi-square) group values first and lose
  information. They are there because some courses still teach them.

So when tests disagree, the departure is usually mild, and a plot will show
where it is. In a regression with many rows, non-normal errors matter less
than students fear: coefficients stay unbiased and p-values are close to
right. `pm.advise()` weighs this for you.

## Multivariate normality is more than normal variables

Two variables can each be bell-shaped while their scatter plot is not a
smooth oval. Methods such as maximum likelihood SEM need the oval. Mardia's
kurtosis matters most for SEM (Bentler's rule: worry when it is large),
Henze-Zirkler is the best all-round test, and Royston joins Shapiro-Wilk
tests of each variable.

## Collinearity: size, location and significance

- **Size** (VIF, tolerance, GVIF, Klein's rule) says how much a predictor
  overlaps with the others. This is what decides whether to act.
- **Location** (condition indices and variance proportions) says which
  coefficients share a near-repeat, including the constant. Belsley's rule
  needs both a high index and two or more coefficients that have more than
  half their variance in it.
- **Significance** (Farrar-Glauber) asks whether any link exists. With many
  rows it finds links that do not matter, so plainmetrics never calls it
  serious on its own.

Overlap blurs individual coefficients but does not harm predictions, so the
right fix depends on your goal.

## Sources

Anscombe and Glynn (1983); Belsley, Kuh and Welsch (1980); Bonett and Seier
(2002); D'Agostino (1970); Farrar and Glauber (1967); Fox and Monette (1992);
Gujarati and Porter (2009, Ch. 10); Henze and Zirkler (1990); Klein (1962);
Korkmaz, Goksuluk and Zararsiz (2014); Kovacs, Petres and Toth (2005);
Lilliefors (1967); Mardia (1970); Royston (1992); Ryan and Joiner (1976);
Stephens (1986); Theil (1971).
