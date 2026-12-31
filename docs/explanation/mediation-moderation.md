# Mediation and moderation in plain words

## Mediation: the "how" question

Say a training course (X) improves job performance (Y). *How*? Perhaps it raises skill (M), and skill
raises performance. That chain is **mediation**: X -> M -> Y.

Two regressions measure it. Path **a** is how much M changes when X rises by one. Path **b** is how much
Y changes when M rises by one, holding X fixed. The **indirect effect** is a times b. What is left of the
X effect is the **direct effect** (c'). Together they make the **total effect**: c = c' + ab.

To test whether ab is different from zero, plainmetrics resamples your rows thousands of times (the
**bootstrap**) and looks at the middle 95% of the ab values. If that interval leaves out zero, the data
support mediation (Preacher & Hayes, 2008). The older **Sobel test** assumes ab is bell-shaped, which a
product rarely is, so it is shown only as a second check (Hayes & Scharkow, 2013). You do not need a
significant total effect first; that old rule (Baron & Kenny) is no longer recommended (Zhao, Lynch &
Chen, 2010).

## Moderation: the "when" or "for whom" question

Say a price cut (X) raises buying intention (Y), but more for people with low income (W). The effect
of X *depends on* W: that is **moderation**. It is tested with a product term X x W in the regression.

If the product term is significant, plainmetrics **probes** it two ways. **Simple slopes** show the
effect of X at low, middle and high W. The **Johnson-Neyman** technique finds the exact value of W
where the effect of X switches between significant and not (Bauer & Curran, 2005).

Interactions are usually small: the median effect size in 30 years of research was f2 = 0.002
(Aguinis et al., 2005), so Kenny (2018) suggests 0.005, 0.01 and 0.025 as small, medium and large.

**Mean-centering** subtracts the average from X and W before multiplying. It does not change the
interaction or the simple slopes; it only makes the coefficient of X mean "the effect of X at an average
W" (Aiken & West, 1991).

## Moderated mediation and mediated moderation

**Moderated mediation**: the indirect effect itself depends on W. If W changes path a, the indirect
effect is (a1 + a3 W) b, a straight line in W, and its slope a3 b is the **index of moderated
mediation** (Hayes, 2015). If its interval leaves out zero, the indirect effect differs across W. If W
changes both a and b, the indirect effect curves in W, so plainmetrics tests the difference between
high and low W instead.

**Mediated moderation**: the X x W interaction on Y happens *because* it first changes M. The total
interaction splits exactly into a part through M (a3 x b) and a direct part (Muller, Judd & Yzerbyt,
2005). Hayes (2015) shows it is the same model as moderated mediation, read from the other side.

## What data cannot show

All of these are patterns in data. They are consistent with a mechanism or a dependence, but they do not
prove one. Another variable could drive both M and Y, or M could be a result of Y. The causal story
rests on your theory and design: was X randomly assigned? Was M measured before Y (Bullock, Green &
Ha, 2010)? Every plainmetrics report says this, so that your thesis says it too.

## Sources

- Aguinis, H., Beaty, J. C., Boik, R. J., & Pierce, C. A. (2005). Effect size and power in assessing moderating effects of categorical variables using multiple regression: A 30-year review. *Journal of Applied Psychology*, 90(1), 94-107.
- Aiken, L. S., & West, S. G. (1991). *Multiple Regression: Testing and Interpreting Interactions*. Sage.
- Bauer, D. J., & Curran, P. J. (2005). Probing interactions in fixed and multilevel regression. *Multivariate Behavioral Research*, 40(3), 373-400.
- Bullock, J. G., Green, D. P., & Ha, S. E. (2010). Yes, but what's the mechanism? (Don't expect an easy answer). *Journal of Personality and Social Psychology*, 98(4), 550-558.
- Edwards, J. R., & Lambert, L. S. (2007). Methods for integrating moderation and mediation. *Psychological Methods*, 12(1), 1-22.
- Hayes, A. F. (2015). An index and test of linear moderated mediation. *Multivariate Behavioral Research*, 50(1), 1-22.
- Hayes, A. F. (2022). *Introduction to Mediation, Moderation, and Conditional Process Analysis* (3rd ed.). Guilford Press.
- Hayes, A. F., & Scharkow, M. (2013). The relative trustworthiness of inferential tests of the indirect effect in statistical mediation analysis. *Psychological Science*, 24(10), 1918-1927.
- Johnson, P. O., & Neyman, J. (1936). Tests of certain linear hypotheses and their application to some educational problems. *Statistical Research Memoirs*, 1, 57-93.
- Kenny, D. A. (2018). Moderator variables. davidakenny.net/cm/moderation.htm.
- Muller, D., Judd, C. M., & Yzerbyt, V. Y. (2005). When moderation is mediated and mediation is moderated. *Journal of Personality and Social Psychology*, 89(6), 852-863.
- Preacher, K. J., & Hayes, A. F. (2008). Asymptotic and resampling strategies for assessing and comparing indirect effects in multiple mediator models. *Behavior Research Methods*, 40(3), 879-891.
- Preacher, K. J., & Kelley, K. (2011). Effect size measures for mediation models. *Psychological Methods*, 16(2), 93-115.
- Preacher, K. J., Rucker, D. D., & Hayes, A. F. (2007). Addressing moderated mediation hypotheses. *Multivariate Behavioral Research*, 42(1), 185-227.
- Sobel, M. E. (1982). Asymptotic confidence intervals for indirect effects in structural equation models. *Sociological Methodology*, 13, 290-312.
- Zhao, X., Lynch, J. G., & Chen, Q. (2010). Reconsidering Baron and Kenny: Myths and truths about mediation analysis. *Journal of Consumer Research*, 37(2), 197-206.
