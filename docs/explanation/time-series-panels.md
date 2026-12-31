# Explanation: why these checks, and how to read them

This page explains the ideas behind the 0.4.0 time series, panel, system,
filter and efficiency tools in plain words.

## Data that remember

Most regression checks assume each row is a fresh draw. Data over time
remember: this month looks like last month. That memory is useful (it lets you
forecast) but it changes what can go wrong.

- **Leftover patterns.** If the errors still follow a pattern over time, the
  model has missed part of the memory. The Ljung-Box test (one series) and the
  portmanteau test (a VAR) look for this. After an ARIMA, the test must allow
  for the terms the model already used, so plainmetrics subtracts them from
  the degrees of freedom.
- **Stability.** A model is stable when a shock fades away. In maths, every
  root of the model's polynomial must lie outside the unit circle (or every
  eigenvalue inside it). A root on 1 means the data wander (a unit root) and
  the usual numbers no longer hold. Seasonal terms are measured per season,
  so a seasonal MA of 0.95 is read correctly and not as a false alarm.
- **Wandering together.** Two series can each wander but stay close to each
  other in the long run, like a person walking a dog. That is cointegration.
  A VECM models the leash; the Johansen trace test counts the leashes; the
  bounds test of an ARDL checks for one without first deciding whether each
  series wanders.

## Volatility that clusters

Financial returns are often calm for weeks, then wild for days. The average
may not change, but the risk does. GARCH models the risk itself: today's
variance depends on yesterday's surprise (alpha) and yesterday's variance
(beta). Their sum is the **persistence**, and `ln(0.5) / ln(persistence)` is
the **half-life** of a burst of risk. Persistence at or within 0.001 of 1
means shocks practically never fade (integrated GARCH), which is often a sign
of a break in the data rather than a real feature.

After a GARCH, the McLeod-Li and ARCH tests on the standardised errors ask
whether any clustering is left. The Engle-Ng sign bias test asks whether bad
news raises risk more than good news, which a plain GARCH cannot capture.

## Regimes

A Markov switching model lets the data move between states, such as calm and
crisis, and estimates the chance of each state at each date. The regimes are
only useful if each date clearly belongs to one. The regime classification
measure (RCM) is 0 when every date is clear and 100 when the model cannot
tell. Above 50 the regimes are weak.

## Groups of equations

When several equations are estimated on the same units, their errors can be
related (a shock that raises demand may also lower supply). SUR uses that
link to make each estimate more precise; 3SLS does the same with instruments.
If the errors are not related, the gain is zero, which is what the
Breusch-Pagan LM test checks.

## Panels where the past matters

In a panel with a lagged outcome, fixed effects are biased when there are few
periods (Nickell bias). Arellano-Bond GMM differences away the fixed effect
and uses older levels as instruments for the differenced lag. Two things must
hold:

1. **No order-2 correlation** in the differenced errors. Order-1 correlation
   is expected, because differencing creates it.
2. **Valid, not too many, instruments.** The Sargan/Hansen test checks
   validity. With too many instruments it loses power and its p-value drifts
   towards 1, so a p-value above 0.99 is a warning, not good news. Keep the
   number of instruments below the number of units (Roodman, 2009).

## Filters: what each one keeps

A filter splits a series into a smooth part and the rest. They differ in what
they call "smooth":

| Filter | Keeps as trend | Good for | Caution |
|---|---|---|---|
| Hodrick-Prescott | A smooth curve, smoothness set by lambda | Business cycles in GDP | The ends move when new data arrive; use `one_sided=True` in real time |
| Hamilton | What you could forecast two years ahead | A regression-based cycle with no end-point problem | Loses the first h + p − 1 periods |
| Baxter-King, Christiano-Fitzgerald, Butterworth | Swings longer than `high` periods | Isolating 1.5- to 8-year cycles | Baxter-King loses K periods at each end |
| Beveridge-Nelson | The long-run forecast | Permanent versus temporary shocks | Depends on the AR order |
| STL, classical decomposition | Trend and a repeating season | Monthly or quarterly data with seasons | Classical needs a fixed season; STL can let it change |
| Moving average, exponential smoothing, ETS | A smoothed level (and slope, season) | Short-term forecasting | Smoothing lags behind turning points |
| Kalman (unobserved components) | A level (and slope, season, cycle) that can wander | Noisy data with a slowly changing level | Results depend on the components you choose |

## Efficiency

**DEA** compares each unit with the best mix of other units, using only
inputs and outputs. A score of 1 means no other combination does better.
It needs no shape for the frontier, but treats all noise as inefficiency.

**Stochastic frontier analysis** splits the error into noise (either sign)
and inefficiency (one sign only). That is only possible if the errors lean the
right way: for a production frontier the OLS errors should lean left
(negative skew). If they lean the wrong way, the model finds no inefficiency
and collapses to OLS (Waldman, 1982).

## Nonlinear curves

Nonlinear least squares fits a curve whose shape you choose, such as the
Michaelis-Menten curve for enzyme speed. If the points sit above the curve in
some places and below it in others, the shape is wrong; the runs test counts
those stretches. plainmetrics only takes the curve as a Python function, never
as text to evaluate, so no code can be slipped in through a formula string.

## Sources

- Box, G. E. P., Jenkins, G. M., Reinsel, G. C., & Ljung, G. M. (2015). *Time Series Analysis* (5th ed.). Wiley.
- Lütkepohl, H. (2005). *New Introduction to Multiple Time Series Analysis*. Springer.
- Johansen, S. (1995). *Likelihood-Based Inference in Cointegrated Vector Autoregressive Models*. Oxford University Press.
- Pesaran, M. H., Shin, Y., & Smith, R. J. (2001). Bounds testing approaches to the analysis of level relationships. *Journal of Applied Econometrics*, 16(3), 289-326.
- Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. *Journal of Econometrics*, 31(3), 307-327.
- Engle, R. F., & Ng, V. K. (1993). Measuring and testing the impact of news on volatility. *Journal of Finance*, 48(5), 1749-1778.
- Hamilton, J. D. (1989). A new approach to the economic analysis of nonstationary time series and the business cycle. *Econometrica*, 57(2), 357-384.
- Ang, A., & Bekaert, G. (2002). Regime switches in interest rates. *Journal of Business & Economic Statistics*, 20(2), 163-182.
- Zellner, A. (1962). An efficient method of estimating seemingly unrelated regressions. *JASA*, 57(298), 348-368.
- Arellano, M., & Bond, S. (1991). Some tests of specification for panel data. *Review of Economic Studies*, 58(2), 277-297.
- Roodman, D. (2009). A note on the theme of too many instruments. *Oxford Bulletin of Economics and Statistics*, 71(1), 135-158.
- Hamilton, J. D. (2018). Why you should never use the Hodrick-Prescott filter. *Review of Economics and Statistics*, 100(5), 831-843.
- Kumbhakar, S. C., & Lovell, C. A. K. (2000). *Stochastic Frontier Analysis*. Cambridge University Press.
- Waldman, D. M. (1982). A stationary point for the stochastic frontier likelihood. *Journal of Econometrics*, 18(2), 275-279.
- Bates, D. M., & Watts, D. G. (1988). *Nonlinear Regression Analysis and Its Applications*. Wiley.
