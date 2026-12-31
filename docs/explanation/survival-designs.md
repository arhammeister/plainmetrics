# Explanation: why these checks, and how to read them

## Survival analysis

**Censoring.** Some people leave a study before the event happens. We know
they were event-free until then, but not after. Kaplan-Meier and Cox use
that partial information instead of throwing it away. This only works if
people leave for reasons unrelated to their risk, which is why the report
counts censored cases and warns when most are censored.

**Events, not people.** The information in survival data comes from the
events. With fewer than about 10 events per coefficient a Cox model gets
unsteady (Peduzzi et al., 1995), so `cox()` reports events per predictor.

**Proportional hazards.** A Cox hazard ratio says "at every moment, this
group's risk is 1.5 times the other group's". If the true effect is strong
early and fades later, one number hides that. The Grambsch-Therneau test asks
whether each effect drifts over time; `report.plot()` shows how. The fix
depends on the question: stratify on a control variable, split follow-up into
periods, or use a parametric model with time ratios.

**Parametric shapes.** Weibull lets the risk rise or fall steadily;
exponential keeps it flat; log-normal and log-logistic let it rise then fall.
AIC compares them on the same data (a gap under 2 is a tie).

## Difference-in-differences

The change in the untreated group stands in for what would have happened to
the treated group without treatment. That is only fair if both groups would
have moved in parallel. Nobody can see the treated group's untreated future,
so we check the past: if the groups were already drifting apart before
treatment, the assumption is in doubt (Roth et al., 2023). A passed check
supports the design but cannot prove it.

**Staggered timing.** When units start treatment at different times, the
usual two-way fixed effects regression also compares newly treated units with
units treated earlier. If effects grow over time, those comparisons can pull
the estimate down or even flip its sign (Goodman-Bacon, 2021). The report
counts start dates and points to estimators built for this (Callaway &
Sant'Anna, 2021).

**Clusters.** Outcomes of the same unit over time are linked, so standard
errors are clustered by unit. With fewer than about 30 clusters even
clustered errors are too small (Cameron & Miller, 2015).

## Matching and weighting

Treated and untreated groups often differ before treatment. The propensity
score is each case's chance of treatment given the covariates; matching or
weighting on it makes the groups alike on everything measured. The test of
success is balance: a standardised mean difference under 0.1 for every
covariate (Austin, 2009). Two limits remain: nothing balances what was not
measured, and cases with no comparable case in the other group (poor overlap)
cannot be compared fairly.

## Spatial dependence

Nearby places are often alike. If the regression errors cluster on the map,
the rows are not independent: standard errors are too small, and if the
outcome spills over between neighbours, the coefficients are biased. Moran's I
measures the clustering. The robust LM tests tell the two causes apart
(Anselin et al., 1996): a spillover of the outcome (spatial lag) or an
unmeasured cause that clusters (spatial error). In a lag model a change in one
place echoes through its neighbours, so read the direct, indirect and total
effects rather than the coefficients (LeSage & Pace, 2009).

## PPML and gravity

Taking logs of trade drops every zero and, when the spread of trade grows
with its size, biases the estimates. Poisson pseudo-maximum likelihood models
the average on a multiplying scale without logs, keeps the zeros, and with
robust standard errors stays valid whatever the spread (Santos Silva &
Tenreyro, 2006). Exporter-time and importer-time fixed effects stand in for
"multilateral resistance", as structural gravity theory asks (Yotov et al.,
2016). The RESET test checks the shape of the model.

## What is not included yet

Regression discontinuity, synthetic control and generalized additive models
(GAMs) are planned for later daily versions. They are not in 0.4.0 because
they could not be checked against reference software to the same standard
tonight.
