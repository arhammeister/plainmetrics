# Why the same number means different things in different fields

A correlation of 0.20 between job satisfaction and performance is a solid finding in management; in
1988 Cohen would have called it small. A reading programme that raises test scores by 0.10 standard
deviations is a real success in education (Kraft, 2020), though Cohen's labels would call it tiny.
Effect sizes only mean something next to what is usual for that kind of research.

So plainmetrics asks for your field. Psychology, management and marketing use the benchmarks of
Gignac and Szodorai (2016), 0.10, 0.20 and 0.30, which match what these fields actually publish
(the median published correlation in applied psychology and management is about 0.16; Bosco et al.,
2015). Education uses Kraft's (2020) benchmarks for programme effects. Economics and finance usually
judge size in the variables' own units, such as a percentage change, rather than in standard units, so
the advice reminds you to ask whether an effect is economically meaningful (McCloskey & Ziliak, 1996).
Health research asks whether a change is clinically meaningful.

## Roles matter as much as numbers

The same regression answers different questions depending on what each variable is for:

- A **control** is there to make a comparison fairer. Its coefficient is not an effect you study, so it
  should not be read as one (the "table 2 fallacy", Westreich & Greenland, 2013), and overlap among
  controls does not need fixing (Allison, 2012).
- A **mediator** entered as an ordinary predictor turns the effect of X into its direct effect only and
  leaves the indirect path untested. Mediation needs its own test.
- A **moderator** without a product term only tests its own effect, not whether it changes the effect of
  X.

Telling plainmetrics the roles lets it catch these mix-ups and point to the right analysis.

## Sources

- Allison, P. (2012). When can you safely ignore multicollinearity? *Statistical Horizons*.
- Bosco, F. A., Aguinis, H., Singh, K., Field, J. G., & Pierce, C. A. (2015). Correlational effect size benchmarks. *Journal of Applied Psychology*, 100(2), 431-449.
- Cohen, J. (1988). *Statistical Power Analysis for the Behavioral Sciences* (2nd ed.). Erlbaum.
- Gignac, G. E., & Szodorai, E. T. (2016). Effect size guidelines for individual differences researchers. *Personality and Individual Differences*, 102, 74-78.
- Kenny, D. A. (2018). Moderator variables. davidakenny.net/cm/moderation.htm.
- Kraft, M. A. (2020). Interpreting effect sizes of education interventions. *Educational Researcher*, 49(4), 241-253.
- McCloskey, D. N., & Ziliak, S. T. (1996). The standard error of regressions. *Journal of Economic Literature*, 34(1), 97-114.
- Podsakoff, P. M., MacKenzie, S. B., Lee, J.-Y., & Podsakoff, N. P. (2003). Common method biases in behavioral research. *Journal of Applied Psychology*, 88(5), 879-903.
- Westreich, D., & Greenland, S. (2013). The table 2 fallacy. *American Journal of Epidemiology*, 177(4), 292-298.
