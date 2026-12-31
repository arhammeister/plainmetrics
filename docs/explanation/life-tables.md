# Life tables and life insurance explained

## A life table follows a group through life

Imagine 100,000 people born on the same day. Each year some of them die. Write down how many are
still alive at every birthday: that column is **lx**. The number who die between two birthdays is
**dx**, and dx divided by lx is **qx**, the chance of dying in that year of age. Everything else
follows from these:

- **px** = 1 - qx, the chance of reaching the next birthday;
- **tpx**, the chance of living t more years, is l(x+t) / l(x);
- **ex**, life expectancy, adds up the years the group still lives (Tx) and divides by lx.

Real data do not come as a group followed from birth. They come as **deaths** and **exposure**: the
years lived by everyone watched at one age (a person watched for half a year counts 0.5). Deaths
divided by exposure is the **central death rate m**. If deaths are spread evenly over each year
(UDD, uniform distribution of deaths) then q = m / (1 + m/2); if the force of mortality (the
death rate at each moment) is constant within the year, q = 1 - exp(-m). For small rates the two
are almost the same.

Between birthdays we need a rule. plainmetrics, like the lifecontingencies package in R, uses a
straight line between l(x) and l(x+1) (UDD). That is why the complete life expectancy is the curtate
one (whole years only) plus a half.

## Graduation: from rough rates to a smooth curve

With 1,000 people at an age and a true death rate of 1%, you expect 10 deaths but you will often
see 6 or 14. So crude rates jump up and down by chance, while the true rates should rise smoothly
with age. **Graduation** smooths them. Two kinds:

- **Whittaker-Henderson** balances two goals: stay close to the crude rates (weighted by how much
  data each age has) and keep the curve smooth (small differences of order 2 or 3). `h` sets the
  balance. The answer is one matrix equation, so it is exact and fast.
- **Mortality laws** assume a shape. Gompertz (1825): the death rate grows by the same percentage
  each year, mu(x) = B c^x. Makeham (1860) adds a constant A for deaths that do not depend on age
  (accidents). They are fitted by assuming deaths at each age are Poisson with mean
  exposure x mu, and choosing the parameters that make the deaths seen most likely.

A graduation must still fit the data. The **chi-square test** adds up z^2, where
z = (actual - expected) / sqrt(expected) at each age. A small p-value (below 0.05) means the smooth
curve misses something. Look at the signs too: many ages in a row with more deaths than expected
show a shape the curve does not follow. Too much smoothing fails the test; too little keeps the
noise.

## Forecasting: death rates change over time

People live longer each decade, so a table made from past years makes annuities look too cheap.
**Lee-Carter** (1992) writes the log death rate as a(x) + b(x) k(t): a(x) is the usual level at
each age, k(t) is one index of how mortality changes over time, and b(x) says how strongly each age
follows it. k is forecast as a random walk with drift: each year it moves by the average past
change plus a random step, so the range of possible futures widens. **CBD** (Cairns, Blake and Dowd,
2006) is built for older ages: logit q is a straight line in age, with a level k1(t) and a slope
k2(t) that both move over time.

Limits: both models assume the future trend is like the past one. A pandemic, a new medicine or a
change in data collection can break that. With few years of data the drift is very uncertain.

## Several causes of leaving

In a pension plan people leave by death, disability or resignation. The rates seen in the plan are
**dependent**: someone who resigns can no longer die in the plan. The **single-decrement rate** asks
what the death rate would be with no resignations. Under UDD in the multiple-decrement table,
q'(j) = 1 - (p_total)^(q(j) / q_total). It is always a little above the dependent rate.

## Checking a table: actual versus expected

An insurer that uses a national table should check it against its own customers. A/E = actual
deaths / expected deaths. Deaths are counts, so the confidence interval uses the exact Poisson
distribution (Garwood's interval), which works even for small counts or zero deaths.

## Money: present values and the equivalence principle

A promise to pay in the future is worth less today for two reasons: interest (100 today grows to
106 in a year at 6%, so 106 next year is worth 100 now) and chance (the payment may never be
made). The **actuarial present value** multiplies each possible payment by its discount factor
v^t = 1 / (1 + i)^t and by its probability, and adds them up.

- A **life annuity** pays while the person is alive: a-due = sum of v^k kpx.
- **Whole-life insurance** pays on death: A = sum of v^(k+1) times the chance of dying in year k+1.
- A **pure endowment** pays only if alive after n years: nEx = v^n npx.
- An **endowment** pays on death within n years or on survival to the end: term + nEx.

The **equivalence principle** sets the yearly premium so that the value today of all expected
premiums equals the value of all expected benefits: P = benefit x A / a-due. With a level premium
the insurer collects more than the risk in early years and less later, so it must keep the
difference: the **reserve**. The prospective reserve looks forward (benefits still to come minus
premiums still to come); the retrospective reserve looks back (premiums received minus benefits
paid, grown with interest, shared among the survivors). They are equal when the premium follows
the equivalence principle, which is a good check. The retrospective form divides by the chance of
still being alive, so at extreme ages (fewer than 1 in a million alive) plainmetrics leaves it
blank.

Monthly payments need the value between birthdays: under UDD the exact answer is
a(m) = alpha(m) a - beta(m) (1 - nEx); Woolhouse's formula is a close approximation that uses the
force of mortality.

## Limits of these simple models

These are **net** values: no costs, commissions or profit. Interest is one fixed rate. Pensions
have no pay rises or inflation, and members who die before retiring get nothing back. Real
products need gross premiums, interest scenarios and the rules of the plan. The point of the simple
model is to see clearly what drives the price: interest, age and mortality.

## References

- Bowers, N. L., Gerber, H. U., Hickman, J. C., Jones, D. A. and Nesbitt, C. J. (1997).
  *Actuarial Mathematics*, 2nd ed. Society of Actuaries. (Illustrative Life Table; chapters 3-8, 10.)
- Dickson, D. C. M., Hardy, M. R. and Waters, H. R. (2013). *Actuarial Mathematics for Life
  Contingent Risks*, 2nd ed. Cambridge University Press.
- Macdonald, A. S., Richards, S. J. and Currie, I. D. (2018). *Modelling Mortality with Actuarial
  Applications*. Cambridge University Press.
- Lee, R. D. and Carter, L. R. (1992). Modeling and forecasting U.S. mortality. *Journal of the
  American Statistical Association* 87, 659-671.
- Cairns, A. J. G., Blake, D. and Dowd, K. (2006). A two-factor model for stochastic mortality with
  parameter uncertainty. *Journal of Risk and Insurance* 73, 687-718.
- Spedicato, G. A. (2013). The lifecontingencies package. *The R Journal* 5(2).
