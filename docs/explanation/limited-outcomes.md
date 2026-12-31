# Which model fits your outcome, and what its checks mean

Ordinary regression (OLS) assumes the outcome can be any number and moves
smoothly. Many outcomes in real research are not like that. This page explains
which model suits which kind of outcome, why, and what each check is looking
for. For the code, see the [how-to recipes](../how-to/limited-outcomes.md).

## Start from what the outcome looks like

| Your outcome | Example | Model | Why not OLS |
|---|---|---|---|
| Ordered categories | Satisfaction 1 to 5 | Ordered logit or probit | The gap between 1 and 2 need not equal the gap between 4 and 5. |
| Options with no order | Bus, car or train | Multinomial logit | There is no "more" or "less" between options. |
| Yes/no within matched groups or choice sets | Case and its matched controls | Conditional logit | Group traits you did not measure would bias a plain logit. |
| A number that piles up at a limit | Hours worked, with many at 0 | Tobit | OLS treats the pile of zeros as real values and pulls the line flat. |
| A number seen only inside limits | A survey of people earning over 20,000 | Truncated regression | The rows beyond the limit are missing, not zero. |
| A number seen for a selected group | Wages, seen only for people who work | Heckman | People who work may differ in ways that also change the wage. |
| A share strictly between 0 and 1 | Budget share spent on food | Beta regression | Predictions could go below 0 or above 1, and the spread shrinks near the ends. |
| A share where 0 and 1 happen | Pass rate of a school | Fractional logit or probit | Beta regression cannot take exact 0s and 1s. |
| A count with many zeros | Doctor visits in a year | Zero-inflated or hurdle model | A plain Poisson cannot make that many zeros. |
| Repeated measures of the same people | Smoking at five waves | GEE or random effects logit/probit | Rows of the same person are not independent, so plain standard errors are too small. |

## Ordered outcomes and the parallel lines idea

An ordered logit imagines a hidden score. Cut points split the score into
categories. Each predictor moves the score up or down by the same amount
whatever cut point you look at: one odds ratio for "2 or more against 1" and
for "5 against 4 or less". This is the parallel lines (proportional odds)
assumption.

The **Brant test** fits a separate yes/no model at each cut point and asks
whether the slopes differ more than chance allows. If they do for one
predictor, that predictor's effect depends on where on the scale you are. The
advisor then offers a partial proportional odds model (let that one predictor
vary), a multinomial logit (give up the order), or keeping the model and
reporting the test, when the differences are small in size. With many rows the
test flags tiny differences, so look at the size of the cut-point effects too.

## Unordered options and IIA

A multinomial logit says the odds between two options do not depend on what
other options exist: independence of irrelevant alternatives (IIA). The classic
puzzle: if a "red bus" and a "blue bus" are both offered, a model with IIA
would take riders from the car as much as from the other bus.

The **Hausman-McFadden test** drops one option, refits, and asks whether the
remaining coefficients moved. The test is known to reject too often in small
samples and can even give negative values (Cheng and Long, 2007), so the
advisor treats one rejection as a reason to look at how the options were
designed, not as proof. Options that are close substitutes point to a nested
logit.

## Censoring, truncation and selection

These three are easy to mix up.

- **Censored** (Tobit): you have every row, but some values were pushed to the
  limit. A person who would like to work negative hours shows up as 0.
- **Truncated**: rows beyond the limit are not in the data at all.
- **Selected** (Heckman): whether a row has an outcome depends on a separate
  choice, such as taking a job.

A Tobit coefficient is the effect on the hidden outcome. What you observe
moves less, because some rows stay at the limit. plainmetrics shows both, plus
how the chance of being inside the limits changes.

Tobit leans hard on a bell-shaped hidden outcome with equal spread. If either
fails, the estimates are wrong, not only the standard errors. The **conditional
moment tests** (Pagan and Vella, 1989) check normality, equal spread and
missing curves. If one fails, the advisor offers a Cragg two-part model or
Powell's CLAD, which do not need the bell shape.

Heckman models two equations at once: who is selected, and the outcome for
those selected. **rho** is how strongly the unseen reasons for each are linked.
The **selection test** asks whether rho is zero. If it is, a plain regression
on the selected rows is fine. The model is only trustworthy with an
**exclusion restriction**: a variable that changes selection but not the
outcome. Without one, the model rests only on the bell shape, and the
correction term is nearly a copy of the predictors. The identification check
looks for both problems (Puhani, 2000).

## Proportions

**Beta regression** models the mean share and how spread out the shares are
(the precision). The **precision test** asks whether the spread changes with a
predictor; if it does, modelling it gives better standard errors.

**Fractional logit** (Papke and Wooldridge, 1996) only models the mean and uses
robust standard errors, so it is safe when you are unsure of the shape and
when 0s and 1s occur. The **RESET** check asks whether the mean needs curves or
interactions.

## Many zeros: two stories

- **Zero-inflated**: some people are "always zero" (they never go to a doctor)
  and the rest follow a count model that can also give zero.
- **Hurdle**: everyone first decides zero or not; those who cross the hurdle
  have a count of at least one.

Pick the story that matches how your zeros arise. The **Vuong test** compares
a zero model with a plain Poisson or negative binomial. It is an imperfect
test for this use (Wilson, 2015), so look at AIC and at whether the "always
zero" story makes sense too. The **overdispersion test** asks whether the count
part needs the extra spread of a negative binomial.

## Repeated measures: GEE or random effects

Both handle rows of the same person, but they answer different questions.

- **GEE** gives the population average effect: how the share of smokers
  changes across everyone if age goes up by one. It needs a guess at how rows
  of a person are correlated (the working correlation), but its robust standard
  errors stay right even if the guess is off. **QIC** compares guesses; a gap of
  more than 2 is worth acting on. Robust standard errors need enough people:
  with fewer than about 40 clusters they are too small (Mancl and DeRouen,
  2001).
- **Random effects logit or probit** gives the effect for a given person.
  Its coefficients are larger than GEE's for the same data, which is expected,
  not a contradiction. The **random effect test** asks whether people really
  differ, and the **intraclass correlation** says what share of the variation is
  between people.
- **Fixed effects (conditional) logit** removes every trait of a person that
  does not change over time, measured or not, but only people whose outcome
  changes add information.

## What is not here yet

Mixed (random parameters) logit, nested logit, partial proportional odds and
plots for these models are planned for later versions. The advisor already
names nested logit and partial proportional odds as options, with what they
would cost you.

## Sources

- Brant, R. (1990). Assessing proportionality in the proportional odds model
  for ordinal logistic regression. *Biometrics*, 46(4), 1171-1178.
- Cheng, S., & Long, J. S. (2007). Testing for IIA in the multinomial logit
  model. *Sociological Methods & Research*, 35(4), 583-600.
- Hausman, J., & McFadden, D. (1984). Specification tests for the multinomial
  logit model. *Econometrica*, 52(5), 1219-1240.
- Heckman, J. J. (1979). Sample selection bias as a specification error.
  *Econometrica*, 47(1), 153-161.
- Pagan, A., & Vella, F. (1989). Diagnostic tests for models based on
  individual data. *Journal of Applied Econometrics*, 4(S1), S29-S59.
- Puhani, P. (2000). The Heckman correction for sample selection and its
  critique. *Journal of Economic Surveys*, 14(1), 53-68.
- Ferrari, S., & Cribari-Neto, F. (2004). Beta regression for modelling rates
  and proportions. *Journal of Applied Statistics*, 31(7), 799-815.
- Papke, L. E., & Wooldridge, J. M. (1996). Econometric methods for fractional
  response variables. *Journal of Applied Econometrics*, 11(6), 619-632.
- Vuong, Q. H. (1989). Likelihood ratio tests for model selection and
  non-nested hypotheses. *Econometrica*, 57(2), 307-333.
- Wilson, P. (2015). The misuse of the Vuong test for non-nested models to
  test for zero-inflation. *Economics Letters*, 127, 51-53.
- Liang, K.-Y., & Zeger, S. L. (1986). Longitudinal data analysis using
  generalized linear models. *Biometrika*, 73(1), 13-22.
- Pan, W. (2001). Akaike's information criterion in generalized estimating
  equations. *Biometrics*, 57(1), 120-125.
- Mancl, L. A., & DeRouen, T. A. (2001). A covariance estimator for GEE with
  improved small-sample properties. *Biometrics*, 57(1), 126-134.
