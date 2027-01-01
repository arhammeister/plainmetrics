# Engineering fields, geology and geophysics in plain words

Engineers and geoscientists ask different questions, but many of the tools underneath are the same. A flood,
a wind gust and a solar flare are all "rare big values". A gold grade, a groundwater level and a soil moisture
reading are all "values at places". So plainmetrics builds each tool once and lets every field use it.

## Rare big values: return periods

A **100-year flood** is a flood so big that, in any one year, there is a 1 in 100 chance of one that size or
bigger. It can happen two years in a row. Over 50 years the chance of at least one is about 40%.

To estimate it we fit a curve to the biggest value of each year. The **GEV** curve has three settings: where it
sits, how wide it is, and how heavy its upper tail is. The **Gumbel** curve is a GEV with a medium tail.
With daily data, **peaks over threshold** uses every value above a high line instead of one per year, which
gives more data to learn from.

Every design value comes with a range. With 30 years of data, the 100-year value is always uncertain, and
the range shows by how much. Design with the upper end when failure is costly.

## Values at places: kriging

Close places tend to have similar values. The **variogram** measures how quickly that likeness fades with
distance. Where it levels off (the **range**), two points no longer tell you much about each other. The
**nugget** is the jump at zero distance: measurement error plus variation at very short distances.

**Kriging** estimates a new place as a weighted mean of the measured ones. It picks the weights from the
variogram so the estimate has no built-in bias and the smallest possible error. It also says how big that error
could be, which **inverse distance weighting** (IDW) cannot do. Block kriging estimates the average over a
mining block instead of at a single point.

Check any map with **leave-one-out**: hide each point, estimate it from the rest, and look at the errors.

## Signals: frequencies

A **power spectrum** shows which rhythms a signal contains: a peak at 50 Hz is mains hum, a peak at 12 Hz might be
a machine's shaft. A **Butterworth filter** keeps the rhythms you want and removes the rest. Running it
forwards and then backwards stops it from shifting events in time. **STA/LTA** compares the short-term energy with
the long-term level, so it flags sudden arrivals such as earthquake waves.

## Uncertainty: how sure is the answer?

Real inputs are never exact. **Uncertainty propagation** carries their spread into the result. The quick
**Taylor** (GUM) rule works when the formula is close to a straight line near the inputs. **Latin hypercube
sampling** runs the formula many times with inputs spread evenly over their ranges, and it works for any formula.

**Sobol indices** split the result's spread into the part each input causes. Spend your effort measuring the
inputs with the largest share.

**FORM** asks: how far is the "average" design from failure, counted in standard deviations? That distance is the
**reliability index** beta. A beta of 3 means a chance of failure of about 1 in 700. **Fault trees** link part
failures through AND and OR gates to find the chance the whole system fails. **Minimal cut sets** are the smallest
groups of parts whose failure is enough.

## Directions and orientations

Angles wrap around: 350 and 10 degrees are 20 degrees apart, not 340. So their mean is not (350 + 10) / 2 = 180 but
0 (north). Circular statistics average the directions as arrows. The **mean resultant length** runs from 0 (no
preferred direction) to 1 (all the same).

Planes in rocks (beds, joints, faults) are written as **strike and dip**. plainmetrics uses the **right-hand
rule**: face along the strike and the plane dips to your right. Each plane is turned into its **pole**, the line at
right angles to it. The **Fisher mean** is the average pole. **alpha95** is the cone that holds the true mean
with 95% confidence. A **girdle** (poles spread along a band) points to folding. The axis of the band is the fold
axis.

## Compositions

Percentages of a rock, a sediment or a budget always add up to 100. If one part goes up, others must go down, so
ordinary correlations and means can mislead. **Log-ratios** (clr, alr, ilr) turn the parts into numbers that can
move freely, so ordinary statistics work again. The centre of compositions is the **geometric mean** of each part,
closed to 100%.

## Inversion

Geophysics measures effects (travel times, gravity, voltages) and wants the causes (speeds, densities,
resistivities). **Inversion** finds causes that explain the effects. When many models fit equally well,
**regularisation** adds a preference, such as "smooth", and the **L-curve** picks how strong that preference should
be. The **resolution matrix** shows which parts of the model the data really decide. A row close to "1 here,
0 elsewhere" is well resolved.

## What the numbers do not tell you

- A fitted curve only knows the years you gave it. A changing climate or a new dam can change the future.
- Kriging assumes the variogram is the same across the whole area. Split the area if the geology changes.
- A small chance of failure is still a chance. Reliability numbers compare designs; they do not guarantee safety.
- Sample datasets here are simulated. Use your own measurements for real decisions.
