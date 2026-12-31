# Claims reserving explained

## The problem

A car crash in December 2024 may be reported in January 2025, repaired in March and settled in
court in 2027. So the claims of one year (the **origin** or accident year) keep growing for years.
An insurer must keep money for all of that now. The part not yet known is called **IBNR**: claims
that have happened but are not yet reported or fully paid.

A **claims triangle** shows what is known: row = origin year, column = how many periods later we
looked. Older years have more columns filled in, so the table has a triangle shape. Reserving means
filling in the empty bottom-right part.

## Chain ladder: let the past growth repeat

For each step (period 1 to 2, 2 to 3, ...) the chain ladder works out a **development factor**:
the total of the later column divided by the total of the earlier column, over the years that have
both. A factor of 1.8 means claims grow by 80% in that step. Multiplying the factors from a year's
latest column to the end gives its cumulative factor; latest x cumulative factor = **ultimate**,
the final amount. Ultimate - latest = IBNR.

It works when the future grows like the past. It fails when something changed: faster payments,
new claims staff, a court ruling, a change in how case reserves are set.

## How sure is it? Mack's standard error

Thomas Mack (1993) showed how to measure the chain ladder's uncertainty without assuming any
distribution. Two things can go wrong:

- **process risk**: even with the right factors, future claims are random;
- **parameter risk**: the factors themselves are estimated from few numbers.

Their combination is the **Mack standard error**. Divided by the IBNR it gives the CV (coefficient
of variation): 10% is fairly sure, 50% or more is very uncertain. The last factor usually rests on
one number, so its spread (sigma) is borrowed from the two before it by Mack's rule.

## Bornhuetter-Ferguson: do not over-trust young years

For the newest year only a small share of claims is in (say 11%), so the chain ladder multiplies one
early number by a large factor (say 9). One odd early number then gives a wild ultimate. BF (1972)
uses the data only as far as it is reported: IBNR = premium x expected loss ratio x share not yet
reported. In other words BF ultimate = Z x chain ladder ultimate + (1 - Z) x expected ultimate, with
Z = 1 / cumulative factor. If the expected loss ratio equals the chain ladder's own, BF and chain
ladder agree exactly.

## Cape Cod: the loss ratio from your own data

BF needs an expected loss ratio from outside (pricing, the market). Cape Cod (Stanard 1985,
Buhlmann) estimates it from the triangle: all claims so far divided by the **used-up premium**
(premium x share reported). Gluck (1997) added a **trend** (claims inflation) and a **decay** that
lets nearby years count more; decay = 0 gives back the chain ladder.

## Bootstrap: the whole range

England & Verrall (2002) treat the chain ladder as a statistical model (the over-dispersed Poisson).
They measure how far each cell is from the model (Pearson residuals), shuffle those residuals to
make thousands of new triangles that look like yours, redo the chain ladder on each, and add random
future claims. The spread of the results is the **prediction error**; the percentiles (75%, 99.5%)
show how bad things could get. Solvency II style rules use the 99.5% level ("1 year in 200"),
though over one year rather than until every claim is settled, as here.

## Limits

- All methods assume the future develops like the past. Check the triangle first.
- A tail factor is a judgement; plainmetrics does not fit tail curves yet (planned for 0.6.0), and
  tails below 1 are not supported yet.
- The bootstrap results differ slightly from R's because the random numbers differ; the summary
  agrees within simulation error.

## References

- Mack, T. (1993). Distribution-free calculation of the standard error of chain ladder reserve
  estimates. *ASTIN Bulletin* 23(2), 213-225.
- Bornhuetter, R. & Ferguson, R. (1972). The actuary and IBNR. *PCAS* 59.
- Stanard, J. (1985). A simulation test of prediction errors of loss reserve estimation techniques.
  *PCAS* 72.
- Gluck, S. (1997). Balancing development and trend in loss reserve analysis. *PCAS* 84.
- England, P. & Verrall, R. (2002). Stochastic claims reserving in general insurance. *British
  Actuarial Journal* 8(3), 443-518.
- Friedland, J. (2010). *Estimating Unpaid Claims Using Basic Techniques*. Casualty Actuarial
  Society.
- Gesmann, M. et al. ChainLadder: Statistical Methods and Models for Claims Reserving in General
  Insurance (R package), used to check every number.
