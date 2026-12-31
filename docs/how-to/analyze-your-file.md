# Analyse your own file

Short recipes for `pm.load` and `pm.analyze`. For a first walk-through, see
the [quick start](../tutorials/quick-start.md).

## Read a CSV or Excel file

```python
data = pm.load("survey.csv")  # comma or semicolon separated, found for you
data = pm.load("survey.xlsx")  # the first sheet
data = pm.load("survey.xlsx", sheet="Wave 2")  # another sheet, by name or position
data = pm.load("survey.csv", clean_names=False)  # keep the column names exactly as written
```

In Google Colab, `pm.load()` opens an upload button. A DataFrame you already
have works too: `pm.load(df)` tidies it and describes the columns.

## Look at the columns again

```python
print(pm.check_data(data))
```

## Run a regression without writing a formula

```python
pm.analyze(data, y="loyalty", x=["price", "trust", "gender"])
```

- A number `y` gets linear regression (OLS). A `y` with two values (yes/no,
  0/1, pass/fail) gets logistic regression; the result says which value
  counts as 1.
- A text `x` such as gender is used as groups: each group is compared with
  the first one, and the result says which.
- Rows with an empty cell in these columns are left out; the result says how
  many.
- `result.code` holds the statsmodels code that gives the same model.

## Compare groups

```python
pm.analyze(data, y="score", group="class")
```

This runs [`pm.compare`](group-tests.md): it checks the bell shape and equal
spread, picks the test and runs its follow-up test.

## Mediation and moderation

```python
pm.analyze(data, y="loyalty", x="price", mediator="trust")  # PROCESS model 4
pm.analyze(data, y="loyalty", x="price", mediator=["trust", "image"])  # parallel mediators
pm.analyze(data, y="loyalty", x="price", moderator="age")  # PROCESS model 1
pm.analyze(data, y="loyalty", x="price", mediator="trust", moderator="age")  # model 7
```

For covariates and other PROCESS models, use
[`pm.mediation` and `pm.moderation`](mediation-moderation.md) directly.

## Save the tables

```python
result = pm.analyze(data, y="loyalty", x=["price", "trust"])
result.save("results.xlsx")
```

## Messages you may see, and the fix

| Message starts with | What to do |
|---|---|
| There is no column called 'Loyality'. Did you mean 'loyalty'? | Use the suggested name. Names are printed by `pm.load`. |
| 'gender' (y) holds text such as ['M', 'F'], but a number is needed here | Make 0/1 columns: `data = pm.make_dummies(data, "gender")`. |
| 3 of 80 rows have an empty cell | Nothing, or fill the empty cells in your file to keep those rows. |
| One of the X columns predicts buy perfectly | An X is another way of writing Y. Leave it out. |
| File 'survy.csv' was not found ... Did you mean 'survey.csv'? | Fix the spelling, or upload the file in Colab's folder panel. |

Every message is also available in Bahasa Indonesia after `pm.language("id")`.
