# Dummy variables and power, in plain words

## Dummy variables

A regression needs numbers, so a group label such as region is turned into 0/1 columns: one for Bali
(1 if the row is from Bali), one for Sumatra, and so on. One group is left out on purpose: the
**reference group**. Each dummy's coefficient is then the difference between its group and the reference,
holding the other predictors fixed.

If you keep a column for every group and the model has a constant, the columns add up to 1 in every row,
exactly like the constant. The model then cannot separate them: this is the **dummy variable trap**.
Leaving one group out fixes it.

**Seasonal dummies** do the same for quarters, months or weekdays, so a regression can allow for a
regular seasonal pattern.

The **Chow test** (Chow, 1960) asks whether one regression fits two parts of the data (before and after a
policy, two regions), or whether the coefficients differ. It assumes the errors spread the same in both
parts.

## Power

**Power** is the chance that a study finds an effect that really exists. It depends on three things:
how large the effect is, how many people you have, and the significance level. The usual target is 80%
(Cohen, 1988), which still misses 1 real effect in 5.

Effect sizes use Cohen's standard measures: d for two means (0.2, 0.5, 0.8 as small, medium, large),
f for several means (0.10, 0.25, 0.40), f2 for regression (0.02, 0.15, 0.35), r for correlations and w for
chi-square tests (0.10, 0.30, 0.50). Pick the effect size from earlier studies or from the smallest effect
that would matter in practice, not from your own result: power computed from the observed effect only
restates the p-value (Hoenig & Heisey, 2001).

## Sources

- Chow, G. C. (1960). Tests of equality between sets of coefficients in two linear regressions. *Econometrica*, 28(3), 591-605.
- Cohen, J. (1988). *Statistical Power Analysis for the Behavioral Sciences* (2nd ed.). Erlbaum.
- Faul, F., Erdfelder, E., Buchner, A., & Lang, A.-G. (2009). Statistical power analyses using G*Power 3.1. *Behavior Research Methods*, 41(4), 1149-1160.
- Hoenig, J. M., & Heisey, D. M. (2001). The abuse of power: The pervasive fallacy of power calculations for data analysis. *The American Statistician*, 55(1), 19-24.
