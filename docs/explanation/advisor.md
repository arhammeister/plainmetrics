# How the advisor weighs mixed results

Checks often disagree, and that is normal. Each test looks for a different
thing, some are stronger than others, and with several tests at the 5% level
one can flag a problem by chance. A list of verdicts leaves you to sort that
out. The advisor sorts it out for you, out loud, and says where each rule
comes from so you can check it.

## The three questions it asks

1. **Which check deserves more weight here?** Some tests are stronger, some
   only look at one feature, and some break down in small or large samples.
2. **What else did the other checks find?** One fix often solves two
   problems. A wrong shape can make the spread look uneven. A few unusual
   rows can make the errors look lopsided.
3. **What does each option cost, for these data?** Robust standard errors
   cost little in a large sample. Dropping a predictor costs a lot if it
   belongs in the model.

## The rules, family by family

**Shape of the model (RESET).** RESET says something is wrong, not what. A
squared term is the smallest change that captures a curve (Gujarati & Porter,
2009, Ch. 13). When the spread is also uneven and the outcome is always
positive, logs are suggested, because they often fix both (Wooldridge, 2020,
Ch. 6). This family comes first, because fixing the shape can change every
other check.

**Overlapping predictors (VIF).** A high VIF only lowers the precision of the
predictors that overlap; the others are unaffected (Wooldridge, 2020, Ch. 3).
So the advisor looks at what the overlap actually did:

- If the overlapping predictors still have clear effects, it suggests keeping
  them: the overlap did no harm (Wooldridge, 2020; O'Brien, 2007).
- If they are unclear one by one but clearly matter together (a joint F test,
  computed as R's `car::linearHypothesis` does), it suggests combining them,
  because that is the sign they carry the same information (Hair et al., 2019).
- If even together they add little, dropping the one with the highest VIF
  costs little, with a reminder to check theory first.
- If the overlap comes from squares or interactions of the same variable, it
  suggests centring (Iacobucci et al., 2016).
- If one predictor is an exact mix of others (infinite VIF, or a design matrix
  that is not of full rank), one must go (Gujarati & Porter, 2009, Ch. 10).
- If your goal is prediction, overlap does not matter.

**Influential rows (Cook's distance).** Above 1 is the classic sign of a row
that moves the fitted line by itself (Cook, 1977; Cook & Weisberg, 1982). R's
diagnostic plots also mark 0.5, so the advisor treats 0.5 to 1 as worth a
look. Rows above 4/n alone get no decision, since most data sets have some. The advice
follows Aguinis et al. (2013): check rows for errors first, and report genuine
ones with and without. If the errors are also not bell-shaped, a robust
regression handles both.

**Uneven spread (Breusch-Pagan, White, Goldfeld-Quandt).** The tests look for
different patterns: straight-line, curved, and low against high. Robust
standard errors are right whether the spread is even or not (Wooldridge, 2020,
Ch. 8), so when the tests disagree you lose little by using them and gain a
lot if the flag is real. Long and Ervin (2000) recommend the HC3 version,
especially below 250 observations. When the errors are also linked over time,
Newey-West standard errors handle both (Newey & West, 1987).

**Errors linked over time (Durbin-Watson, Breusch-Godfrey, Ljung-Box).**
Durbin-Watson only looks one step back, uses a rough 1.5 to 2.5 rule of thumb
and is not valid with a lagged outcome. Breusch-Godfrey checks several lags
and gives a p-value, so the advisor follows it when they disagree (Wooldridge,
2020, Ch. 12; Gujarati & Porter, 2009, Ch. 12). Newey-West standard errors are
the default fix; the number of lags follows the Newey and West (1994) rule,
the floor of 4 (n/100)^(2/9). When RESET also fails, missing dynamics are the
likely cause, so adding a lag is suggested.

**Bell shape (six normality tests).** Power studies rank Shapiro-Wilk and
Anderson-Darling as the best at spotting real departures (Razali & Wah, 2011;
Yap & Sim, 2011), so the advisor leans on Shapiro-Wilk, Shapiro-Francia and
Anderson-Darling when the tests disagree. For a regression, the bell shape
matters little with 100 or more observations (Wooldridge, 2020, Ch. 5); Lumley
et al. (2002) found that "large enough" is often under 100. In small samples
the advice depends on the cause: influential rows, a long right tail (skew
above 1, Bulmer, 1979) in a positive outcome, or neither (bootstrap, Efron &
Tibshirani, 1993).

**Yes/no models.** Hosmer-Lemeshow (calibration), the link test (shape) and
AUC (telling yes from no) answer different questions (Hosmer et al., 2013).
Separation is fixed first (Firth, 1993; Heinze & Schemper, 2002). In samples
above 1,000, Hosmer-Lemeshow flags tiny misfits (Paul et al., 2013), so when
the link test is fine the model is kept. A modest AUC is no fault when the aim
is to estimate an effect.

**Count models.** Extra spread alone produces extra zeros, so when both flag,
negative binomial is tried first (Cameron & Trivedi, 2013). Underdispersion
needs robust standard errors, since negative binomial cannot model it.

**Panel models.** Fixed effects is right whether or not unit traits are linked
to the predictors; it only costs precision. So when the Hausman and F tests
point different ways, fixed effects is the safe choice (Wooldridge, 2020,
Ch. 14). When the Hausman test breaks down, the Mundlak form gives a robust
answer (Wooldridge, 2010, Ch. 10). Standard errors should be clustered by unit
(Cameron & Miller, 2015).

**Instrumental variables.** An invalid instrument is fixed first. Weak
instruments (first-stage F below 10, Staiger & Stock, 1997) call for LIML and
weak-instrument-robust tests (Stock & Yogo, 2005). With strong instruments and
no sign of endogeneity, OLS is more precise (Wooldridge, 2020, Ch. 15).

**Stationarity (ADF and KPSS).** The two tests start from opposite
assumptions (Kwiatkowski et al., 1992). When ADF says steady and KPSS says it
wanders, a trend or a break is the usual cause (Perron, 1989). When neither
can decide, differencing is the safer mistake, since treating a wandering
series as steady can produce links that are not there (Granger & Newbold,
1974).

**Cointegration.** Johansen tests all series together and does not depend on
which one is on the left, so the advisor follows it when Engle-Granger
disagrees (Enders, 2015, Ch. 6).

**Bayesian sampling and fit.** One failed sampler check is enough not to
trust the draws (Vehtari et al., 2021; Betancourt, 2017). Divergences call for
a higher target_accept and then a non-centred form. A failed posterior
predictive check calls for a different likelihood (Gelman et al., 2020); high
Pareto k alone calls for K-fold cross-validation (Vehtari et al., 2017).

## What it does not do

- It does not know your theory. Whether two predictors measure one idea, or
  whether a variable must stay in the model, is your call; the advice says
  when that matters.
- It never applies a fix for you. Each option comes with code to try it.
- The write-up describes the suggested choices as if applied, as a template.
  Edit it to say what you did.

## Sources

The full list is in `plainmetrics._advice_core.SOURCES`, and each decision's
`references` gives the ones it used.
