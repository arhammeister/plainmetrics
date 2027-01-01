# Understanding insurance pricing

An insurer must set a price before it knows what claims will cost. Pricing answers three questions, and
plainmetrics has one function for each: *who should pay more?* (`pricing_glm`), *should prices go up or down
overall?* (`rate_indication`) and *how far can we trust our own numbers?* (`credibility`). Recipes are in the
[how-to page](../how-to/insurance-pricing.md) and every argument is in the
[reference](../reference/insurance-pricing.md).

## Who should pay more: relativities

Young drivers crash more often than middle-aged drivers. A city car is stolen more often than a village car. A
*rating factor* is a fact about the policy that changes its expected cost, like age group or region.

Pricing models cost as a product of multipliers:

    expected claims = base value x relativity(age group) x relativity(region) x ...

The *base group* (for example 25-59 year olds in the city) has relativity 1 on every factor. A relativity of 1.8
means "1.8 times the base group's value, everything else the same"; 0.8 means 20% less. Multiplying, not adding,
is what a *log link* does: the model fits log(expected value) = b0 + b1 + ..., so exp(b) is the relativity.

**Frequency** (claims per policy year) uses a Poisson model. Policies are not all covered for a full year, so
the model gets `log(exposure)` as an *offset*: a fixed part of the formula with no coefficient. That says
"twice the time covered, twice the expected claims" without having to estimate it.

**Severity** (cost of one claim) uses a Gamma model: costs are positive and big claims vary more than small
ones. Only rows with claims are used, and an average over three claims counts three times.

**Pure premium** (claim cost per policy year) can be modelled in one step with a *Tweedie* model with power p
between 1 and 2. It is a Poisson number of Gamma-sized claims, so it allows many exact zeros (no claim) and a
long tail of costs. p = 1.5 is a common start; p near 1 behaves more like the frequency model, near 2 more like
severity. Frequency relativities times severity relativities are close to, but not exactly, the pure premium
relativities.

The interval next to each relativity shows how sure we are. If it includes 1, the data cannot yet tell that
level apart from the base group. A level with no claims at all cannot be estimated (its relativity would be 0):
merge it with a similar level.

**Limits.** The model assumes each factor multiplies the cost the same way whatever the other factors are (no
interactions); add a combined factor such as `age_region` if you suspect otherwise. Rare levels give wide
intervals. The relativities describe the past portfolio, not the cause of the claims.

## Should prices go up or down: the overall rate indication

The *loss ratio* is claims divided by premium. Out of every 100 of premium, the insurer needs some for variable
expenses V (commission, premium tax) and profit Q; what is left, 1 - V - Q, is the *permissible loss ratio*.
Fixed expenses F (rent, salaries) also have to be covered. So the loss ratio method says

    indicated change = (projected loss ratio + F) / (1 - V - Q) - 1.

"Projected" means the past losses have been made comparable with the future period:

1. **Development** - recent claims are not finished yet. Age-to-ultimate factors (from a reserving method such as
   `pm.chain_ladder`) grow reported losses to their *ultimate* (final) value.
2. **LAE** - loss adjustment expense, the cost of handling claims (lawyers, loss adjusters).
3. **Trend** - claims get more expensive over time (repair costs, medical costs); trend factors move each year's
   losses to the period the new rates will cover. Premium can be trended too.
4. **On-level premium** - past premium is restated at today's rates, so a past price change does not distort the
   loss ratio. Give `earned_premium` already on-level.

The *pure premium method* does the same per unit of exposure: indicated average rate = (pure premium + fixed
expense per exposure) / (1 - V - Q). It needs exposures rather than on-level premium, and gives the same answer
when the inputs agree: in Werner & Modlin's illustration both methods give +2.1% (65% loss ratio, 6.5% fixed,
25% variable, 5% profit; or 65.00 pure premium, 6.50 fixed per exposure, 100 current average premium).

## How far to trust your own numbers: credibility

A small group's experience bounces around by luck. Credibility blends it with something steadier, the
*complement* (a larger group, the industry, the current rate):

    estimate = Z x own experience + (1 - Z) x complement,   0 <= Z <= 1.

**Limited fluctuation credibility** asks: how many claims before our own figure is within k (say 5%) of the
truth with probability p (say 90%)? For a Poisson number of claims the answer is n_full = (z / k)^2, where z is
the normal value with (1 + p) / 2 below it: (1.645 / 0.05)^2 = 1,082 claims, the famous textbook number. For
claim cost the standard is multiplied by CV^2, and for pure premium by (1 + CV^2), where CV is the coefficient of
variation of one claim's cost (standard deviation / mean, for example from `pm.fit_losses`). Below the standard,
Z = sqrt(n / n_full) (the "square root rule"). It is simple, but the 90% and 5% are choices, not facts.

**Buhlmann credibility** lets the data choose Z. It compares two kinds of variation:

- s^2, the *within* variance: how much one group's yearly figure jumps around (noise);
- a, the *between* variance: how much the groups' true long-run means really differ (signal).

Then Z = n / (n + k) with k = s^2 / a, where n is the number of years. Lots of noise (big s^2) or groups that are
all alike (small a) give a small Z; many years give a Z close to 1. **Buhlmann-Straub** allows a weight for each
year (exposure, number of policies): the weight replaces n, so a group with lots of exposure gets a high Z.
Both are *empirical Bayes* estimates: the best straight-line blend of own experience and collective mean, with s^2
and a estimated from all the groups together. If the estimate of a comes out negative, the groups differ no more
than chance would make them, so Z = 0 for every group (as `actuar` does). Hachemeister's data (5 US states, 12
quarters of bodily injury claims) is the classic test case; plainmetrics reproduces `actuar::cm()` on it to 12
digits.

## References

- Werner, G. & Modlin, C. *Basic Ratemaking*, Casualty Actuarial Society (5th ed., 2016): ch. 8 overall
  indication, ch. 10 multivariate classification, ch. 12 credibility.
- Ohlsson, E. & Johansson, B. (2010). *Non-Life Insurance Pricing with Generalized Linear Models*. Springer.
- Klugman, S., Panjer, H. & Willmot, G. *Loss Models: From Data to Decisions*, Wiley: the credibility chapters
  (limited fluctuation, greatest accuracy, empirical Bayes).
- Buhlmann, H. & Gisler, A. (2005). *A Course in Credibility Theory and its Applications*. Springer, ch. 4.
- Hachemeister, C. A. (1975). Credibility for regression models with application to trend. In *Credibility:
  Theory and Applications*, Academic Press.
- Dutang, C., Goulet, V. & Pigeon, M. (2008). actuar: An R package for actuarial science. *Journal of Statistical
  Software* 25(7).
