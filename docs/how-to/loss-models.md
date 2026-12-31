# How to model losses, policies and risk

An insurer wants to know three things about its claims: **how big** each one can be, **how much the
policy pays** of it, and **how big the total** of a whole year can get. These recipes use
`plainmetrics.loss_models` and `plainmetrics.risk_theory`; each task is one call.

Words you will meet:

- **severity**: the size of one loss. **Frequency**: how many losses there are.
- **deductible**: the part of each loss the policyholder pays first. **Limit**: the largest loss the
  policy covers.
- **truncation**: losses below the deductible were never reported, so they are missing from the data.
- **censoring**: a loss at the limit is only known to be "at least the limit".
- **VaR** (value at risk): a line the loss stays under most of the time, for example 99 times in 100.
  **TVaR** (tail value at risk): the average of the times it goes over that line.

## Fit a distribution to your losses

```python
from plainmetrics.loss_models import fit_losses

claims = [141, 16, 46, 40, 351, 259, 317, 1511, 107, 567]
fit = fit_losses(claims)
print(fit.summary())
print(fit.tables["fits"][["distribution", "parameters", "aic", "ks"]].round(2).to_string(index=False))
```

```text
[=] Fitting loss distributions: The exponential distribution fits best (scale = 335.5; AIC = 138.31). But lognormal, pareto, loglogistic, weibull, gamma are almost as good (AIC within 2), so the data cannot really choose between them.
distribution                       parameters    aic   ks
 exponential                    scale = 335.5 138.31 0.17
   lognormal meanlog = 5.0749, sdlog = 1.3006 139.13 0.14
      pareto shape = 3.0394, scale = 704.4433 139.49 0.13
 loglogistic shape = 1.3008, scale = 165.3234 139.74 0.14
     weibull shape = 0.8413, scale = 303.6527 139.74 0.12
       gamma shape = 0.8011, scale = 418.7989 139.96 0.14
```

Ten losses are too few to tell the curves apart: that is an honest answer, not a failure. Lower AIC
is better; `fit.plot()` draws the data against the best three curves. The "pareto" is the Pareto
type II (Lomax) used by most loss-model books and by R's actuar package.

## Fit losses with a deductible and a limit

Say every policy has a deductible of 500 and a limit of 5,000. Losses of 500 or less never reached
you, and "5000" really means "5000 or more". Give the whole loss (before the deductible is taken off):

```python
losses = [620, 750, 980, 1200, 1500, 1850, 2300, 2900, 3600, 4400, 5000, 5000]
fit2 = fit_losses(losses, ("gamma", "lognormal", "weibull"), truncation=500, censoring=5000)
print(fit2.tables["fits"][["distribution", "parameters", "aic"]].round(2).to_string(index=False))
```

```text
distribution                       parameters    aic
     weibull    shape = 0.8437, scale = 2,099 179.65
       gamma    shape = 0.6857, scale = 3,166 179.65
   lognormal meanlog = 7.4634, sdlog = 1.0364 179.68
```

Different deductibles per policy? Give one per loss: `truncation=[500, 0, 1000, ...]`. Different
limits? Give True/False flags: `censoring=[False, True, ...]` (True means "at least this much").

## Fit grouped losses (counts per range)

When you only know how many losses fell in each range, give the range boundaries and the counts.
These are the grouped dental claims of Klugman, Panjer and Willmot; the last group is open:

```python
import math

groups = fit_losses([0, 25, 50, 100, 150, 250, 500, 1000, 1500, 2500, math.inf],
                    counts=[30, 31, 57, 42, 65, 84, 45, 10, 11, 3])
print(groups.tables["fits"][["distribution", "aic", "chi_square", "p_value"]].round(3).to_string(index=False))
```

```text
distribution      aic  chi_square  p_value
      pareto 1569.193       5.293    0.624
   lognormal 1574.807      10.768    0.149
 loglogistic 1576.362      11.180    0.131
     weibull 1582.334      20.072    0.005
       gamma 1588.643      32.142    0.000
 exponential 1595.118      66.247    0.000
```

A chi-square p-value below 0.05 means the curve does not match the counts.

## What does a policy pay?

Give a fitted result (its best curve is used) or a distribution and its parameters:

```python
from plainmetrics.loss_models import coverage

pay = coverage(fit, deductible=100, limit=1000, coinsurance=0.8, inflation=0.05)
print(pay.summary())
print(pay.tables["payments"].round(2).to_string(index=False))
```

```text
[=] Coverage: deductible, limit and coinsurance: On average the policy pays 196 per loss. Only 75.3% of losses lead to a payment, and those payments average 260.
           measure  per_loss  per_payment
  expected payment    195.69       259.92
          variance  48261.94     47408.21
standard deviation    219.69       217.73
```

"Per loss" counts the losses that pay nothing as zeros; "per payment" only the losses that pay.
`pay.values["ler"]` is the loss elimination ratio (the share of the average loss the deductible
removes). Use `franchise=True` for a franchise deductible (once a loss is above it, all of it is paid):

```python
fr = coverage("gamma", {"shape": 2, "scale": 500}, deductible=200, franchise=True)
print(round(fr.values["per_loss"], 2))
```

```text
992.07
```

## How big can a whole year of claims get?

Say a year has on average 10 claims (Poisson), each gamma with mean 2,000:

```python
from plainmetrics.loss_models import aggregate_loss

year = aggregate_loss("poisson", {"lambda": 10}, "gamma", {"shape": 2, "scale": 1000})
print(year.summary())
print(year.tables["risk"].round({"var": 0, "tvar": 0}).to_string(index=False))
```

```text
[=] Aggregate loss (total claims): The total averages 20,000 (standard deviation 7,746). In 1 year out of 200 it is above 43,520 (VaR at 99.5%), and in those bad years it averages 47,138 (TVaR).
 level     var    tvar
 0.900 30300.0 35008.0
 0.950 33800.0 38129.0
 0.990 40820.0 44598.0
 0.995 43520.0 47138.0
```

The default uses the Panjer recursion (exact up to a small grid step). For a negative binomial
number of claims use `"negbin"` with `{"size": 4, "mean": 10}`; to simulate instead, add
`method="simulation"`. `year.values["stop_loss"]` gives the stop-loss premium E[(S - d)+] for the
retentions in `retention=` (the mean total when left out).

## VaR and TVaR

From data, from a distribution, or from an `aggregate_loss` result:

```python
from plainmetrics.risk_theory import risk_measures

print(risk_measures(claims, levels=(0.5, 0.8)).tables["risk"].to_string(index=False))
r = risk_measures("lognormal", {"meanlog": 7, "sdlog": 0.9}, levels=(0.95, 0.99))
print(r.summary())
print(risk_measures(year, levels=(0.95, 0.99)).values["var"])
```

```text
 level   var   tvar
   0.5 141.0  601.0
   0.8 351.0 1039.0
[=] Value at risk and tail value at risk: VaR at 99.0% is 8,899: the loss is above it only 1 time in 100. When it is, it averages 12,641 (TVaR).
[33800.0, 40820.0]
```

## Two risks that move together (copulas)

Motor and home claims from the same storms rise and fall together. Give paired data (to measure
how strongly, with Kendall's tau) and a distribution for each risk:

```python
from plainmetrics.risk_theory import copula_sum

motor = [3260, 291, 472, 604, 364, 373, 1412, 767, 940, 3114, 1088, 3951, 3251, 1063, 2699, 1174, 392, 659]
home = [2913, 138, 232, 151, 187, 189, 1327, 530, 465, 2341, 424, 1839, 1785, 1283, 1764, 690, 100, 407]
both = copula_sum(motor, home, family="gumbel",
                  marginals=(("gamma", {"shape": 2, "scale": 700}), ("lognormal", {"meanlog": 6.3, "sdlog": 0.9})))
print(both.summary())
```

```text
[!!] Sum of two dependent risks (copula): At 99.0%, the VaR of the total is 9,126 with this dependence, against 6,692 if the risks were independent (+36.4%) and 9,168 if they always moved together. TVaR: 11,732 against 8,462.
```

Families: `"gaussian"`, `"t"`, `"clayton"` (small losses together), `"gumbel"` (big losses together)
and `"frank"`. Without data, give `tau=0.5` yourself.

## The chance of ruin

Claims arrive at random and premiums come in 20% above the expected claims. How likely is the money
to ever run out, starting from 0, 2,000 or 10,000?

```python
from plainmetrics.risk_theory import ruin_probability

ruin = ruin_probability("exponential", {"scale": 1000}, loading=0.2, initial_surplus=[0, 2000, 10000])
print(ruin.summary())
print(ruin.tables["ruin"].round(4).to_string(index=False))
```

```text
[!!] Probability of ruin (Cramer-Lundberg): Starting with 0, the chance of ever being ruined is 83.33%.
 initial_surplus  lundberg_bound  exact
             0.0          1.0000 0.8333
          2000.0          0.7165 0.5971
         10000.0          0.1889 0.1574
```

Give `horizon=5` (and `rate=`, the number of claims per unit of time) to also simulate the chance of
ruin within 5 units of time. For heavy-tailed claims (lognormal, Pareto) there is no exact formula
and no Lundberg bound, so use the simulation.
