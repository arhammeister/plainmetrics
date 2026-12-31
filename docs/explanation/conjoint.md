# Explanation: conjoint analysis

## What it is

Conjoint analysis finds out what people value in a product without asking them directly. Ask "is price
important?" and everyone says yes. Instead, people see whole products (**profiles**), each made of
**attributes** (price, flavour, size) set at certain **levels** (Rp15k, Rp20k, Rp25k). From how they rate,
rank or choose these products, the analysis works out a **part-worth utility** for every level: how much that
level adds to, or takes away from, the appeal of a product (Green & Srinivasan, 1978, 1990).

plainmetrics offers the two main kinds:

- **Rating- or ranking-based conjoint** (`pm.conjoint`, the traditional full-profile method). Each person rates
  or ranks every profile. A regression with the levels as dummy-type columns splits each rating into
  part-worths. Because every person rates many profiles, each person gets their own part-worths.
- **Choice-based conjoint** (`pm.choice_conjoint`, CBC). Each person picks one product from each of several
  small sets, as in a shop. McFadden's (1974) conditional logit finds the part-worths that best explain the
  choices: the probability of picking a product is exp(its utility) divided by the sum of exp(utility) over the
  products in the set (Louviere & Woodworth, 1983; Train, 2009).

## The numbers and why they matter

**Part-worths.** With effects coding (the default, as R's conjoint package), the part-worths of each attribute
add up to zero: a positive value means the level is liked more than the attribute's average level. With dummy
coding the first level is zero and the others are differences from it. Both give the same predictions and the
same importance. In CBC the part-worths are on the logit scale: a difference of 1 multiplies the odds of
choosing one product over another by about 2.7.

**Constant.** In rating conjoint, the predicted rating of an average profile (effects coding). A choice model
has no constant, because only differences in utility between the products in a set matter.

**Importance.** The range of an attribute's part-worths (best minus worst level) as a share of the sum of all
ranges. It says how much the attribute *can* change appeal, given the levels you tested: widen the price range
and price becomes more important. plainmetrics reports importance worked out for each person and then averaged
(as R's `conjoint::caImportance`, the usual report) and from the whole-sample part-worths. They differ when
people like opposite levels: opposite tastes cancel in the aggregate but not in the average. In CBC only the
whole-sample version exists (individual part-worths need hierarchical Bayes, see Gaps below).

**Total utility and the ideal profile.** The constant plus the part-worths of a profile's levels is its
predicted rating (rating conjoint) or its utility (CBC). The profile with the best level of every attribute is
the ideal profile.

**Fit (rating conjoint).** R2 of the pooled regression is usually low (0.09 for the tea data), because one set
of part-worths is forced on people with different tastes. The mean R2 of the individual models is much higher.
Following SPSS-style conjoint output, plainmetrics also correlates the mean observed rating of each profile with
its predicted utility (Pearson's r, and Kendall's tau, which looks only at the order). Holdout profiles, left out
of estimation, test predictive validity (Hair et al., 2019).

**Fit (CBC).** The log-likelihood is compared with a model where every alternative is equally likely: the
likelihood-ratio test says whether the attributes explain the choices at all. McFadden's pseudo R2
(1 - LL/LL0) is much lower than a regression R2; values of 0.2 to 0.4 already count as an excellent fit
(McFadden, 1979). The hit rate is the share of sets where the alternative with the highest predicted utility was
the one chosen; compare it with the chance rate (1 / number of alternatives).

**Standard errors.** In CBC each person makes several choices, so their choices are not independent. With
`respondent`, plainmetrics uses cluster-robust (sandwich) standard errors by person, the same as
`survival::clogit(..., cluster = id)`. In rating conjoint, the pooled least-squares standard errors (what R's `lm()` and
the conjoint package print) treat every rating as independent and are therefore somewhat too narrow;
plainmetrics also reports cluster-robust ones (CR1, as `sandwich::vcovCL`) and uses them with `robust=True`.

**The "none" option.** Many CBC studies let people choose "none of these". That alternative gets zeros in every
attribute column and its own constant, which measures how attractive buying nothing is compared with an average
product (effects coding). Simulations can then include it, so shares allow for people who would buy nothing
(Orme, 2010).

**Willingness to pay (WTP).** With a numeric price, WTP = -(change in utility) / (price coefficient): the money
amount that has the same effect on choice as the change. Its confidence interval comes from the delta method
(Hensher et al., 2015). WTP is only meaningful when the price coefficient is clearly negative; near zero, the
ratio explodes.

**Market simulation.** Total utilities of competing products are turned into shares: *first choice* (each person
picks their best product), *share of preference* (BTL: utility / sum of utilities; people with a negative
utility are left out, as R's conjoint package does) and *logit* (exp(utility) / sum). The logit rule assumes
independence of irrelevant alternatives (IIA): a new product draws share from all others in proportion, so two
near-identical products together look stronger than they are (Train, 2009). Shares show relative appeal, not
a sales forecast (Orme, 2010).

**Designs.** A full factorial shows every combination of levels; a fraction shows a subset. D-efficiency
compares a design with an ideal orthogonal, balanced design of the same size (100%), using orthonormal coding:
100 / (N x det((X'X)^-1)^(1/p)) (Kuhfeld et al., 1994). plainmetrics picks fractions by Fedorov's (1972)
exchange method; for four 3-level attributes in 9 profiles it finds an orthogonal array with 100% efficiency,
like Taguchi's L9.

## Thresholds used by the checks, and their sources

| Check | Threshold | Source |
|---|---|---|
| Profiles per person | at least as many as values to estimate; 1.5 times as many recommended | Orme (2010) |
| Poor fit | adjusted R2 of 0 or less; flag when more than 20% of people, or anyone straight-lines | plainmetrics rule (adjusted R2 of 0 = no better than chance) |
| Differences between people | F test (Chow test) at alpha | Chow (1960) |
| Reversals | wrong order in the whole-sample part-worths, or 25% or more of people | plainmetrics rule |
| Level balance | a level shown more than twice as often as another; correlation 0.5 or more | plainmetrics rule, motivated by Kuhfeld et al. (1994) |
| Number of levels | any difference in the number of levels is reported | Wittink, Krishnamurthi & Reibstein (1990) |
| Dominance | one attribute with 50% or more of the importance | plainmetrics rule; compensatory assumption in Hair et al. (2019) |
| CBC sample size | respondents x tasks x alternatives / largest number of levels of 500 or more | Johnson & Orme (1996); Orme (2010) |
| CBC fit | likelihood-ratio test at alpha; pseudo R2 of 0.2 to 0.4 is excellent | McFadden (1979) |
| Design | D-efficiency of 80% or more and 1.5 times as many profiles as values | plainmetrics rule; Orme (2010) |

## How plainmetrics was checked

Every number was compared with R 4.3.3: the functions of the CRAN package conjoint 1.42 on its tea data
(part-worths, importance 24.76 / 32.22 / 27.15 / 15.88 %, individual and total utilities, and the max-utility,
BTL and logit simulators), `lm()` with sum and treatment contrasts (R2, F, standard errors, holdout predictions,
the F test of differences), `sandwich::vcovCL` (cluster-robust standard errors), and `survival::clogit` plus `msm::deltamethod` on the Train data (coefficients,
model and cluster-robust standard errors, log-likelihoods, WTP and its standard errors, and the 'none' option), all to at least 1e-8
(1e-5 for printed R output). Full tables are in the project's integration notes and test file.

## Gaps

Not included (yet): hierarchical Bayes and latent-class CBC (individual or segment part-worths from choices),
randomized first choice and other simulator rules, Fieller or Krinsky-Robb intervals for WTP, interaction
effects between attributes, adaptive conjoint (ACA) and MaxDiff, and choice-set (CBC) design generation;
`conjoint_design` builds full-profile designs.

## References

- Chow, G. C. (1960). Tests of equality between sets of coefficients in two linear regressions. *Econometrica, 28*(3), 591-605.
- Fedorov, V. V. (1972). *Theory of Optimal Experiments*. Academic Press.
- Green, P. E., & Srinivasan, V. (1978). Conjoint analysis in consumer research: Issues and outlook. *Journal of Consumer Research, 5*(2), 103-123.
- Green, P. E., & Srinivasan, V. (1990). Conjoint analysis in marketing: New developments with implications for research and practice. *Journal of Marketing, 54*(4), 3-19.
- Hair, J. F., Black, W. C., Babin, B. J., & Anderson, R. E. (2019). *Multivariate Data Analysis* (8th ed.). Cengage.
- Hensher, D. A., Rose, J. M., & Greene, W. H. (2015). *Applied Choice Analysis* (2nd ed.). Cambridge University Press.
- Johnson, R. M., & Orme, B. K. (1996). How many questions should you ask in choice-based conjoint studies? Sawtooth Software Research Paper Series.
- Kuhfeld, W. F., Tobias, R. D., & Garratt, M. (1994). Efficient experimental design with marketing research applications. *Journal of Marketing Research, 31*(4), 545-557.
- Louviere, J. J., & Woodworth, G. (1983). Design and analysis of simulated consumer choice or allocation experiments: An approach based on aggregate data. *Journal of Marketing Research, 20*(4), 350-367.
- McFadden, D. (1974). Conditional logit analysis of qualitative choice behavior. In P. Zarembka (Ed.), *Frontiers in Econometrics* (pp. 105-142). Academic Press.
- McFadden, D. (1979). Quantitative methods for analysing travel behaviour of individuals: Some recent developments. In D. A. Hensher & P. R. Stopher (Eds.), *Behavioural Travel Modelling* (pp. 279-318). Croom Helm.
- Orme, B. K. (2010). *Getting Started with Conjoint Analysis: Strategies for Product Design and Pricing Research* (2nd ed.). Research Publishers.
- Rossi, P. E., Allenby, G. M., & McCulloch, R. (2005). *Bayesian Statistics and Marketing*. Wiley.
- Train, K. E. (2009). *Discrete Choice Methods with Simulation* (2nd ed.). Cambridge University Press.
- Wittink, D. R., Krishnamurthi, L., & Reibstein, D. J. (1990). The effect of differences in the number of attribute levels on conjoint results. *Marketing Letters, 1*(2), 113-123.
- Bak, A., & Bartlomowicz, T. (2012). Conjoint analysis method and its implementation in conjoint R package. In J. Pociecha & R. Decker (Eds.), *Data Analysis Methods and its Applications* (pp. 239-248). C.H. Beck.
