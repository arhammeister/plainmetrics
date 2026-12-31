# Choosing a method from your research question

Most students know their question before they know the name of the method.
"Does price affect loyalty through trust?" is a mediation question. "Did the
new policy raise sales?" is a causal design question. `pm.which_method()`
turns the question into the method by asking about four things, the same
four that method textbooks start from (Tabachnick & Fidell, 2019; Field, 2018).

## 1. What does the outcome look like?

The outcome (Y) decides the family of models, because each family is built
for one kind of number.

- A **number** that can take many values (sales, a score) suits linear
  regression.
- One **ordered rating** (a single 1-5 answer) has an order but its steps may
  not be equal, so the ordered logit fits (Agresti, 2013).
- **Yes/no** needs a model that keeps chances between 0 and 1: the logit
  (Hosmer et al., 2013).
- **Categories with no order** (brands) need each category to have its own
  effects: the multinomial logit (Long & Freese, 2014).
- A **count** of events cannot be negative and is often spread out:
  Poisson first, then negative binomial if the check says so (Cameron &
  Trivedi, 2013).
- A **share** from 0 to 1 needs a model that stays inside those limits:
  the fractional logit (Papke & Wooldridge, 1996).
- **Time until an event** must count the people who have not had the event
  yet: survival models (Kleinbaum & Klein, 2012).

An average of several questionnaire items is a number, not a rating.

## 2. How were the data collected?

The same people seen several times are not independent, so the method has
to allow for it: panel models for units over several periods (Wooldridge,
2010), cluster-robust errors or GEE for people nested in groups (Cameron &
Miller, 2015), time series models for one series over time (Enders, 2015),
and spatial models for places that affect their neighbours (Anselin, 1988).

## 3. What is the question about?

- **How X affects Y**: a regression for the outcome type.
- **Through what** (a mediator) or **for whom** (a moderator): the
  regression-based PROCESS models with bootstrap intervals (Hayes, 2022).
- **Whether groups differ**: the group tests, chosen by `pm.which_test()`.
- **The effect of a treatment or policy**: a design that builds a fair
  comparison, such as difference-in-differences, matching, a cutoff or an
  instrument (Angrist & Pischke, 2009).
- **Forecasting, efficiency, reliability or sample size**: the tool built for
  that job.

## 4. Are the variables questionnaire constructs?

A construct such as trust, measured by several items, must first be shown
to be reliable and valid (Nunnally & Bernstein, 1994). plainmetrics does that
with `pm.reliability()`. To model the constructs directly, use CFA or CB-SEM
(`pm.cfa`, `pm.sem`) to test a theory with fit indices, or PLS-SEM
(`pm.pls_sem`) for prediction, smaller samples and formative constructs;
`pm.path_diagram(fit)` draws either model.

## Why options and not one answer

The picker always shows the alternatives and when each fits, because some
facts only the student knows: whether the rating is a single item, whether
the treated group was chosen at random, whether the series wanders. The
suggestion is a starting point. The checks listed under **Next step** tell
you whether to move to another option, and `pm.advise()` weighs those
checks when they disagree.

## What the picker does not do

It cannot see your data, so it cannot know whether assumptions hold; that
is what the checks are for. It does not choose your variables or your theory.
For methods that are planned but not in plainmetrics yet it says so and names
the version, instead of pointing to code that does not exist.
