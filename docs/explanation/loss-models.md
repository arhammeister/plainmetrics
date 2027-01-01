# Understanding loss models and risk theory

## Why a curve and not just the data?

Ten or a hundred past losses tell you about ordinary losses, but an insurer worries most about the
rare, huge ones that may not be in the data yet. A fitted curve (a **distribution**) fills in the
gaps and lets you ask questions the data alone cannot answer, such as "what if the deductible were
200 instead of 100?".

`fit_losses` uses **maximum likelihood**: it picks the parameter values under which the losses you
saw are most likely. **AIC** and **BIC** then compare curves; they reward a good fit and punish
extra parameters, so lower is better. When two curves are within 2 AIC points, the data cannot really
choose between them, and plainmetrics says so.

## Missing small losses and capped large ones

Real loss data is rarely complete:

- With a deductible of 500, nobody reports a loss of 300. The data is **truncated**. Fitting as if
  small losses never happen makes every loss look bigger than it is. The fix is to divide each
  loss's likelihood by S(500), the chance of a loss above 500.
- With a limit of 5,000, a loss of 8,000 is recorded as 5,000. The data is **censored**. For such a
  loss we only know it was at least 5,000, so its likelihood is S(5000), the chance of a loss that big.
- With **grouped** data we only know how many losses fell in each range, so each range adds
  count x log(chance of that range).

These are the likelihoods of Klugman, Panjer and Willmot (KPW), chapter 13. The **KS** statistic is
the biggest gap between the data's curve and the fitted curve; **AD** is similar but weighs the
tails more; for grouped data the **chi-square** test compares counts. Their textbook p-values assume
the parameters were known in advance, so for KS and AD use them to compare curves, not as tests.

## What a policy pays

For a loss X, a deductible d, a limit u and coinsurance a, the insurer pays a(min(X, u) - d) when
X > d and nothing otherwise. Everything follows from the **limited expected value** E[min(X, c)], the
average loss if every loss were capped at c:

- expected payment per loss = a(E[min(X, u)] - E[min(X, d)]);
- expected payment per payment = that divided by S(d), the chance that a loss is above d;
- loss elimination ratio = E[min(X, d)] / E[X], the share of the average loss the deductible removes.

With inflation r, every loss grows by (1 + r), which is the same as shrinking d and u by (1 + r). A
deductible makes payments grow faster than losses (leverage); a limit makes them grow slower.

## The total of a year

The total S = X1 + ... + XN mixes two kinds of chance: how many claims (N) and how big each one is
(X). Its mean is E[N] E[X] and its variance is E[N] Var(X) + Var(N) E[X]^2. For the whole
distribution, plainmetrics puts the claim size on a fine grid and uses the **Panjer recursion**,
which builds the chances of S step by step for Poisson, negative binomial and binomial N (KPW 9.6).
The "unbiased" grid keeps the mean exactly. Simulation is the alternative when the grid would be huge.

## VaR and TVaR

**VaR at 99%** is the amount the loss stays under 99 times out of 100. It says nothing about how bad
the other 1 time is. **TVaR at 99%** is the average of those worst cases, so it also sees a heavy
tail. TVaR is "coherent": the TVaR of a sum is never more than the sum of the TVaRs, which matches
the idea that spreading risk cannot make it worse. VaR does not always have this property.

## Dependence and copulas

Two risks can each look harmless and still be dangerous together, if their bad years come at the same
time. A **copula** describes how two risks move together without changing how each one behaves on its
own. plainmetrics measures the link with **Kendall's tau** (from -1 to 1) and turns it into the copula's
parameter with Nelsen's formulas: Gaussian rho = sin(pi tau / 2), Clayton theta = 2 tau / (1 - tau),
Gumbel theta = 1 / (1 - tau), and Frank by solving tau = 1 + 4(D1(theta) - 1) / theta. Gumbel ties the
large values together (upper tail dependence), Clayton the small ones, Gaussian and Frank neither.
The answer compares the copula with independence and with perfect dependence (comonotonic), which
gives the largest VaR in most practical cases.

## Ruin

In the Cramer-Lundberg model, claims come at random times and premiums come in steadily at
(1 + theta) times the expected claims. **Ruin** means the surplus falls below zero at some moment.
For claims whose moment generating function exists, the **adjustment coefficient** R solves
M_X(R) = 1 + (1 + theta) E[X] R, and the **Lundberg bound** says psi(u) <= exp(-R u). For exponential
claims the exact answer is psi(u) = exp(-theta u / ((1 + theta) mu)) / (1 + theta); for Erlang claims
plainmetrics uses the matrix formula of Asmussen, as actuar does. Heavy-tailed claims (lognormal,
Pareto) have no R: ruin then becomes less likely only slowly as u grows, and the simulation over a
fixed horizon is the tool.

## Limits

- The six severity curves cover most textbook needs; mixtures, splices and the generalised Pareto
  for extreme values are not included yet.
- The KS and AD statistics need one deductible and one limit for all losses.
- The copula is fitted by Kendall's tau only (not by maximum likelihood), for two risks.
- Ruin assumes a constant premium rate and claims that arrive as a Poisson process.

## References

- Klugman, S. A., Panjer, H. H. and Willmot, G. E., *Loss Models: From Data to Decisions*, Wiley.
- Nelsen, R. B., *An Introduction to Copulas*, Springer.
- Asmussen, S. and Albrecher, H., *Ruin Probabilities*, World Scientific.
- Dutang, C., Goulet, V. and Pigeon, M., "actuar: An R package for actuarial science", *Journal of
  Statistical Software* 25(7), 2008.
