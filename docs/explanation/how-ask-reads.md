# How pm.ask reads a question, and the Word report's numbers

## Simple word rules, no guessing

`pm.ask` does not send your question anywhere and does not use an AI model.
It follows a few fixed rules, so the same question always gives the same
answer:

1. **Find the columns.** Each column name is looked for in the question,
   with `_` read as a space and upper or lower case ignored. A single word
   of a longer name counts only when it belongs to one column. If a word
   fits two columns, `pm.ask` stops and asks which one you mean.
2. **Find the linking words.** Words such as *affects*, *on*, *terhadap*
   and *memengaruhi* come before the outcome; *affected by* and
   *dipengaruhi oleh* come after it. *Through*, *via* and *melalui* name a
   mediator; *depends on* and *dimoderasi oleh* a moderator; *differ by* and
   *berbeda menurut* a group comparison.
3. **Give each column a role**, then run `pm.analyze` with those roles.

When a rule cannot settle a role (no linking word, or only "the
relationship between A and B", which has no direction), it runs nothing.
A wrong guess about which variable is the outcome would give a result that
looks fine but answers a different question, which is worse than asking.

## The numbers in the Word report

The APA-style table and paragraph take every number straight from the
fitted model: the coefficient, its standard error, *t* or *z*, the *p*-value,
the confidence interval, *F* or the likelihood-ratio χ², and R² or
McFadden's pseudo R². These are the same numbers R gives: the test suite
checks them against `summary(lm(mpg ~ wt + hp, mtcars))` and
`glm(am ~ hp + wt, binomial, mtcars)`.

APA style writes *p* and R² without the leading zero (*p* = .032) and
*p* < .001 for very small values. Coefficients get two decimals, or more
when two decimals would show a small value as 0.00. The confidence
intervals of a logistic regression are Wald intervals, as in R's
`confint.default()`.

## Two languages at once

`pm.language("both")` makes every printed result run twice, once in each
language, and join the two texts under the headings "English" and "Bahasa
Indonesia". Text that has no translation yet is shown once.
