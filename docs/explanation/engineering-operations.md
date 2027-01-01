# Explanation: quality, reliability and operations ideas in plain words

## Stable is not the same as good

A **control chart** asks: is the process behaving the same as usual? Every process wobbles a little
(common causes). A point outside the limits, or a strange pattern such as 8 points in a row above the
centre line, means something unusual happened (a special cause) that is worth finding.

**Capability** asks a different question: does the usual wobble fit inside the customer's limits?
A process can be stable and still make bad parts (it is steady but too wide or off-centre). Check
stability first; a capability number from an unstable process describes nothing that will last.

- **Cp** compares the width of the limits with the width of the process (6 standard deviations).
- **Cpk** also looks at centring: the distance from the mean to the nearest limit, in units of 3
  standard deviations. Cp much bigger than Cpk means "move the mean to the middle".
- **Pp and Ppk** use all the variation, including slow drifts between subgroups; Cp and Cpk use only the
  short-term variation inside subgroups.
- **Sigma level** turns defects per million into the Six Sigma scale, with the usual 1.5-sigma
  allowance for long-term drift (3.4 per million is 6 sigma).

## Is the ruler good enough?

A **gage R&R** study splits the variation you see into the real differences between parts and the
measuring error: repeatability (the gage) and reproducibility (the people). If the measuring error is
more than 30% of what you see, charts and capability numbers are blurred by the gage itself.

## How long things last

Life data often include units that have not failed yet (censored). Throwing them away makes parts look
worse than they are; plainmetrics uses them. The **Weibull shape beta** tells the story: below 1, early
failures (fix production); about 1, random failures (keep spares); above 1, wear-out (replace before the
**B10 life**, the time by which 10% have failed).

## Forecasts and stock

Every forecast is wrong; the question is by how much and whether it is wrong in the same direction.
**MAD** is the average miss; the **tracking signal** grows when misses keep going one way, a sign the
method misses a trend or season. **EOQ** balances ordering often (ordering cost) against holding a lot
(holding cost); its total cost curve is flat, so a rounded order size costs almost nothing extra.
**Safety stock** covers the uncertainty of demand during the lead time; the last few percent of service
level cost the most stock.

## Queues

When servers are busy most of the time, waiting time grows very fast: going from 80% to 95% busy can
multiply the wait several times. That is why one extra server often cuts queues sharply.

## Choosing between options

**AHP** turns "which matters more, and by how much?" into weights and checks that the answers agree
with each other (consistency ratio below 0.10). **TOPSIS** ranks options by how close they are to an
imagined best option. When two options are close, **weight sensitivity** shows how much a weight would
have to change to swap them.

## Uncertainty

**Monte Carlo** simulation replaces single guesses with ranges and runs the calculation thousands of
times. Report P10, P50 and P90 instead of one number, and look at which input moves the result most:
that is where better information pays off.

## Do two methods agree?

A high correlation does not mean two methods agree: a method that always reads 10% high still correlates
perfectly. **Bland-Altman** looks at the differences instead: their average (the bias) and the range that
holds 95% of them (the limits of agreement). You decide whether that range is small enough for your use.
**Deming** and **Passing-Bablok** regression ask the same question as a line: agreement means a slope of 1
and an intercept of 0.

## Checking a sample instead of the whole lot

An **acceptance sampling plan** checks n items and accepts the lot when at most c are defective. No plan is
perfect, so the **OC curve** shows the chance of accepting a lot at every quality level: good lots (at the
AQL) should be accepted almost always, bad lots (at the LTPD) rarely. A **tolerance interval** is different
from a confidence interval: it covers most of the items, not just the average.

## Experiments that change several things at once

Changing one factor at a time is slow and misses interactions, such as a temperature that only matters at
a long time. A **factorial design** changes all factors together in a planned pattern, so every run tells
you about every factor. When there are many factors, a **fractional** or **Plackett-Burman** design screens
them in fewer runs, at the price of mixing (aliasing) some interactions. Once the few important factors are
known, a **response surface** design finds the best settings when the effect curves.

