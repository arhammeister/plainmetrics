# How `pm.analyze` chooses and what it does to your data

`pm.analyze` is a shortcut for the steps an experienced analyst takes
anyway: look at the outcome, pick the model that suits it, fit it, explain it
and check it. Knowing the steps helps you describe your method in a thesis.

## The choice of method

The choice depends on what your `y` looks like and what you asked for.

- **A number** (sales, a score, an average of Likert items) is explained with
  linear regression, the textbook model for a number outcome.
- **Two values** (yes/no, bought/did not buy, 0/1) are explained with logistic
  regression, which models the chance of "yes". A straight line could
  predict chances below 0 or above 1; the logistic curve cannot.
- **Three or more text groups** could be ordered (low, medium, high) or not
  (brand A, B, C). Only you know which, so nothing is fitted; you get both
  options with their code.
- **`group=`** asks whether groups differ. The bell shape and the spread in
  each group decide between the t-test or ANOVA family and the rank-based
  tests ([why](choosing-tests.md)).
- **`mediator=` and `moderator=`** run the PROCESS models that most
  management and marketing studies report
  ([in plain words](mediation-moderation.md)).

The same rules are behind [`pm.which_method`](which-method.md); `result.choice`
shows its full list of options, so you can see what else would fit and why
the first one was picked.

## What happens to your data on the way

Everything done to the data is listed under "About your data" in the result,
so you can report it:

- Rows with an empty cell in the columns used are left out (listwise
  deletion), and the count is shown.
- A text predictor becomes groups, each compared with the first group.
- A two-value outcome is coded 1 and 0, and the result says which is which.
- Column names with spaces or symbols are tidied before they go into the
  model.

## Why this is safe

A model formula is read by the formula engine, which can run Python. A
column name such as `__import__('os')` in a downloaded file must never reach
it. So `pm.analyze` only puts names into a formula after they pass a strict
check (letters, digits and `_`), and tidies any other name first. `pm.load`
reads only CSV and Excel files, never runs anything inside them, and refuses
files over 100 MB.
